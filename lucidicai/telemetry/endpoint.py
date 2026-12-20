"""Calls through Lucidic Endpoint, the LLM gateway.

Endpoint records every call that passes through it as a Lucidic event. When the SDK instruments the same client, the
call would be recorded twice: once from the SDK's own span and once by Endpoint. So, for a request to Endpoint, the
SDK:

1. adds `X-Lucidic-Session` (the active session's id) and `X-Lucidic-Parent-Event` (the current parent event's id),
   so Endpoint writes the call into this session, under the right parent. A header the caller set is never replaced,
   and nothing is added to a request to any other host. Endpoint drops every `X-Lucidic-*` header before it forwards,
   so the provider never sees them;
2. marks the call's LLM span `lucidic.via_endpoint`. The exporter sends no event for a marked span: Endpoint's event
   is the only one.

A request goes to Endpoint when its host is `endpoint.lucidic.ai` or one listed in `LUCIDIC_ENDPOINT_HOSTS` (comma
separated, `host` or `host:port`, for a self-hosted Endpoint), or its path starts `/t/lce_` (the token-in-the-URL
form).

The headers are added in a hook on `httpx` and `httpx2` clients' `send`, which the OpenAI, Anthropic and Google GenAI
SDKs use, and on `aiohttp`'s `ClientSession`, which Google GenAI's async client uses when aiohttp is installed.

Finding the span. Not every instrumentation makes its span current while the client sends (OpenAI chat does;
Anthropic, Gemini and OpenAI Responses don't), and OpenAI Responses creates its span only after the reply, with its
start time set back to before the request. So `ContextCaptureProcessor.on_start` tells this module about each LLM
span as it starts (`note_span_start`), and the hook marks the newest one still open in the same context (thread or
asyncio task), and the open LLM spans it is nested in (LangChain's span around OpenAI's). A send with no open LLM
span leaves a pending mark that the next LLM span started in that context takes if it began before the send (the
Responses case).

`LUCIDIC_ENDPOINT_KEEP_SDK_EVENTS=true` keeps the SDK's own events for calls through Endpoint (the headers are still
sent). Use it where Endpoint doesn't record calls (its tracing is off for the org or the token), or both would be
missing.
"""

from __future__ import annotations

import contextvars
import os
import re
import threading
import time
import weakref
from typing import Any, Optional, Tuple

from ..utils.logger import debug, truncate_id

ENDPOINT_HOST = "endpoint.lucidic.ai"
HOSTS_ENV = "LUCIDIC_ENDPOINT_HOSTS"
KEEP_SDK_EVENTS_ENV = "LUCIDIC_ENDPOINT_KEEP_SDK_EVENTS"
PATH_TOKEN_PREFIX = "/t/lce_"

SESSION_HEADER = "X-Lucidic-Session"
PARENT_EVENT_HEADER = "X-Lucidic-Parent-Event"
VIA_ENDPOINT = "lucidic.via_endpoint"

# Endpoint refuses a call (400) whose session or parent header breaks this rule, so a value that does is not sent.
_HEADER_VALUE = re.compile(r"[A-Za-z0-9._:\-]{1,128}")

# The LLM spans started in this context and maybe still open, oldest first: (span id, parent span id, weak
# reference). Weak, so the context never keeps a span alive; ended spans are pruned as new ones start.
_llm_spans: contextvars.ContextVar[tuple] = contextvars.ContextVar("lucidic.endpoint.llm_spans", default=())
# When this context last sent to Endpoint with no open LLM span (time.time_ns()), for a span created after its call.
_pending_send: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar(
    "lucidic.endpoint.pending_send", default=None
)

_hosts_cache: Tuple[Optional[str], frozenset] = (None, frozenset())


# ----- Recognising Endpoint -----


def endpoint_hosts() -> frozenset:
    """`endpoint.lucidic.ai` and the entries of LUCIDIC_ENDPOINT_HOSTS, lowercased."""
    global _hosts_cache
    raw = os.getenv(HOSTS_ENV) or ""
    cached_raw, hosts = _hosts_cache
    if cached_raw != raw:
        entries = {part.strip().lower().rstrip(".") for part in raw.split(",")}
        hosts = frozenset({ENDPOINT_HOST} | {entry for entry in entries if entry})
        _hosts_cache = (raw, hosts)
    return hosts


def is_endpoint(host: Optional[str], port: Optional[int], path: Optional[str]) -> bool:
    """Whether a request to this host, port and path goes to Endpoint."""
    if path and path.startswith(PATH_TOKEN_PREFIX):
        return True
    if not host:
        return False
    host = host.lower().rstrip(".")
    hosts = endpoint_hosts()
    if host in hosts:
        return True
    return port is not None and f"{host}:{port}" in hosts


def is_endpoint_url(url: Any) -> bool:
    """Whether an httpx / httpx2 / yarl URL, or a URL string, goes to Endpoint."""
    if isinstance(url, str):
        from urllib.parse import urlsplit

        parts = urlsplit(url)
        try:
            port = parts.port
        except ValueError:
            port = None
        return is_endpoint(parts.hostname, port, parts.path)
    return is_endpoint(getattr(url, "host", None), getattr(url, "port", None), getattr(url, "path", None))


def keep_sdk_events() -> bool:
    return (os.getenv(KEEP_SDK_EVENTS_ENV) or "").strip().lower() in ("1", "true", "yes", "on")


def valid_header_value(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEADER_VALUE.fullmatch(value))


# ----- The call's span -----


def _recording(ref: weakref.ref) -> Any:
    span = ref()
    try:
        return span if span is not None and span.is_recording() else None
    except Exception:
        return None


def _ids(span: Any) -> Tuple[Optional[int], Optional[int]]:
    try:
        own = span.get_span_context().span_id
    except Exception:
        own = None
    parent = getattr(span, "parent", None)
    return own, getattr(parent, "span_id", None)


def note_span_start(span: Any) -> None:
    """Called for each LLM span as it starts, in the context that starts it."""
    own, parent = _ids(span)
    kept = tuple(entry for entry in _llm_spans.get() if _recording(entry[2]) is not None)
    _llm_spans.set(kept + ((own, parent, weakref.ref(span)),))
    pending = _pending_send.get()
    if pending is None:
        return
    _pending_send.set(None)
    start = getattr(span, "start_time", None)
    if start is not None and start <= pending:
        # a span created after its call (OpenAI Responses), with its start set back to before the request
        _mark(span)


def _call_spans() -> list:
    """The open LLM spans a send in this context belongs to: the newest one still open, then each open LLM span it
    is nested in (LangChain's span around an OpenAI one, for example). Never a span that merely is still open, such
    as an earlier call's unread stream."""
    entries = _llm_spans.get()
    open_entries = [(own, parent, span) for own, parent, ref in entries for span in [_recording(ref)] if span]
    if not open_entries:
        return []
    own, parent, span = open_entries[-1]
    found = [span]
    by_id = {entry[0]: entry for entry in open_entries if entry[0] is not None}
    seen = {own}
    while parent is not None and parent in by_id and parent not in seen:
        seen.add(parent)
        _, parent, ancestor = by_id[parent]
        found.append(ancestor)
    return found


def _mark(span: Any) -> None:
    try:
        span.set_attribute(VIA_ENDPOINT, True)
    except Exception as e:
        debug(f"[Endpoint] Could not mark span: {e}")


def is_marked(attributes: Any) -> bool:
    """Whether a finished span's attributes say Endpoint records its call, and the SDK should send no event."""
    try:
        return bool(attributes and attributes.get(VIA_ENDPOINT)) and not keep_sdk_events()
    except Exception:
        return False


# ----- The session and parent -----


def _span_attribute(span: Any, key: str) -> Optional[str]:
    try:
        value = (span.attributes or {}).get(key) if span is not None else None
    except Exception:
        return None
    return value if isinstance(value, str) and value else None


def _lucidic_context(span: Any) -> Tuple[Optional[str], Optional[str]]:
    """The session and parent event the call belongs to: what the span captured when it started, else the context's,
    in the order the exporter reads them."""
    from ..sdk.context import current_parent_event_id, current_session_id

    session_id = _span_attribute(span, "lucidic.session_id") or current_session_id.get(None)
    parent_id = _span_attribute(span, "lucidic.parent_event_id") or current_parent_event_id.get(None)
    if not session_id or not parent_id:
        try:
            from .context_bridge import extract_lucidic_context

            baggage_session, baggage_parent = extract_lucidic_context()
        except Exception:
            baggage_session, baggage_parent = None, None
        session_id = session_id or baggage_session
        parent_id = parent_id or baggage_parent
    if not session_id:
        try:
            from ..sdk.init import get_session_id

            session_id = get_session_id()
        except Exception:
            session_id = None
    return session_id, parent_id


def _headers_to_add(present, span: Any) -> dict:
    """The headers to add, given `present(name)`: whether the request already carries a header."""
    session_id, parent_id = _lucidic_context(span)
    add = {}
    if present(SESSION_HEADER):
        # the caller chose the session; a parent from this SDK session may not be in it
        return add
    if session_id and valid_header_value(session_id):
        add[SESSION_HEADER] = session_id
        if parent_id and valid_header_value(parent_id) and not present(PARENT_EVENT_HEADER):
            add[PARENT_EVENT_HEADER] = parent_id
    elif session_id:
        debug(f"[Endpoint] Session id {truncate_id(session_id)} breaks Endpoint's header rule; not sent")
    return add


def _on_endpoint_send(present, set_header) -> None:
    """For a request to Endpoint: add the session and parent headers, and mark the call's spans."""
    spans = _call_spans()
    for name, value in _headers_to_add(present, spans[0] if spans else None).items():
        set_header(name, value)
    for span in spans:
        _mark(span)
    if not spans:
        _pending_send.set(time.time_ns())


def prepare_request(request: Any) -> None:
    """The httpx / httpx2 send hook's work, for one request. Never raises."""
    try:
        if not is_endpoint_url(request.url):
            return
        headers = request.headers
        _on_endpoint_send(lambda name: name in headers, headers.__setitem__)
    except Exception as e:
        debug(f"[Endpoint] Send hook failed: {e}")


# ----- The hooks -----

_lock = threading.Lock()
_originals: dict = {}


def _patch_httpx_like(module: Any) -> None:
    sync_send = module.Client.send
    async_send = module.AsyncClient.send
    if getattr(sync_send, "_lucidic_endpoint_hook", False):
        return

    def send(self, request, *args, **kwargs):
        prepare_request(request)
        return sync_send(self, request, *args, **kwargs)

    async def asend(self, request, *args, **kwargs):
        prepare_request(request)
        return await async_send(self, request, *args, **kwargs)

    for wrapper, original in ((send, sync_send), (asend, async_send)):
        wrapper._lucidic_endpoint_hook = True
        wrapper.__wrapped__ = original
        wrapper.__name__ = original.__name__
        wrapper.__doc__ = original.__doc__
    _originals[(module.__name__, "Client")] = (module.Client, sync_send)
    _originals[(module.__name__, "AsyncClient")] = (module.AsyncClient, async_send)
    module.Client.send = send
    module.AsyncClient.send = asend


def _aiohttp_headers(session: Any, url: Any, kwargs: dict):
    """The request's URL and a header lookup over the session's and the call's headers, for the aiohttp hook."""
    from multidict import CIMultiDict

    base = getattr(session, "_base_url", None)
    target = url
    try:
        import yarl

        target = yarl.URL(url) if isinstance(url, str) else url
        if base is not None and not target.is_absolute():
            target = base.join(target)
    except Exception:
        pass
    merged = CIMultiDict(getattr(session, "headers", None) or {})
    merged.update(CIMultiDict(kwargs.get("headers") or {}))
    return target, merged


def _patch_aiohttp(aiohttp: Any) -> None:
    original = aiohttp.ClientSession._request
    if getattr(original, "_lucidic_endpoint_hook", False):
        return

    def _call_headers(session, str_or_url, kwargs):
        try:
            target, merged = _aiohttp_headers(session, str_or_url, kwargs)
            if not is_endpoint_url(target):
                return
            from multidict import CIMultiDict

            call_headers = CIMultiDict(kwargs.get("headers") or {})

            def set_header(name, value):
                call_headers[name] = value

            _on_endpoint_send(lambda name: name in merged, set_header)
            kwargs["headers"] = call_headers
        except Exception as e:
            debug(f"[Endpoint] aiohttp send hook failed: {e}")

    async def _request(self, method, str_or_url, *args, **kwargs):
        _call_headers(self, str_or_url, kwargs)
        return await original(self, method, str_or_url, *args, **kwargs)

    _request._lucidic_endpoint_hook = True
    _request.__wrapped__ = original
    _originals[("aiohttp", "ClientSession")] = (aiohttp.ClientSession, original)
    aiohttp.ClientSession._request = _request


def install() -> None:
    """Hook every httpx, httpx2 and aiohttp client in the process, once. Safe to call again."""
    with _lock:
        for name in ("httpx", "httpx2"):
            try:
                module = __import__(name)
            except ImportError:
                continue
            try:
                _patch_httpx_like(module)
            except Exception as e:
                debug(f"[Endpoint] Could not hook {name}: {e}")
        try:
            import aiohttp
        except ImportError:
            aiohttp = None
        if aiohttp is not None:
            try:
                _patch_aiohttp(aiohttp)
            except Exception as e:
                debug(f"[Endpoint] Could not hook aiohttp: {e}")


def uninstall() -> None:
    """Put the original send methods back (for tests)."""
    with _lock:
        for (module_name, cls_name), (cls, original) in list(_originals.items()):
            attr = "_request" if module_name == "aiohttp" else "send"
            setattr(cls, attr, original)
        _originals.clear()

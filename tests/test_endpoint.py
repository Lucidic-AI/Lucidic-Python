"""Recognising Lucidic Endpoint, the headers the send hook adds, which spans it marks, and the exporter's drop.

The real provider SDKs against a fake provider are in test_endpoint_providers.py.
"""
import asyncio
import threading

import httpx
import httpx2
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from types import SimpleNamespace

from lucidicai.sdk.context import current_parent_event_id, current_session_id
from lucidicai.telemetry import endpoint
from lucidicai.telemetry.context_capture_processor import ContextCaptureProcessor
from lucidicai.telemetry.lucidic_exporter import LucidicSpanExporter

SESSION = "6f1c2a4e-7b1d-4c55-9a0e-2f8d3b9c1e70"
PARENT = "0b7e9d2c-3a41-4f6b-8c5d-1e2f3a4b5c6d"
TOKEN = "lce_" + "b" * 46


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(endpoint.HOSTS_ENV, raising=False)
    monkeypatch.delenv(endpoint.KEEP_SDK_EVENTS_ENV, raising=False)


@pytest.fixture
def bound():
    tokens = [current_session_id.set(SESSION), current_parent_event_id.set(PARENT)]
    yield
    current_parent_event_id.reset(tokens[1])
    current_session_id.reset(tokens[0])


@pytest.fixture
def hooked():
    endpoint.install()
    yield
    endpoint.uninstall()


@pytest.fixture
def tracer():
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(ContextCaptureProcessor())
    provider.add_span_processor(SimpleSpanProcessor(spans))
    return SimpleNamespace(tracer=provider.get_tracer("test"), spans=spans)


def _recording_client(module):
    """An httpx or httpx2 client whose transport records each request's headers."""
    seen = []

    def handler(request):
        seen.append(dict(request.headers))
        return module.Response(200, json={})

    return module.Client(transport=module.MockTransport(handler)), seen


# ----- Recognition -----


@pytest.mark.parametrize("url, expected", [
    ("https://endpoint.lucidic.ai/openai/v1/chat/completions", True),
    ("https://ENDPOINT.lucidic.ai./openai/v1/chat/completions", True),
    (f"https://anything.example/t/{TOKEN}/openai/v1/chat/completions", True),
    (f"http://127.0.0.1:8080/t/{TOKEN}/anthropic/v1/messages", True),
    ("https://api.openai.com/v1/chat/completions", False),
    ("https://endpoint.lucidic.ai.evil.example/openai/v1", False),
    ("https://evil.example/endpoint.lucidic.ai/openai/v1", False),
    ("https://evil.example/x/t/lce_abc/openai/v1", False),
    ("https://evil.example/t/lcx_abc/openai/v1", False),
    ("not a url", False),
])
def test_recognises_endpoint_by_host_or_path_token(url, expected):
    assert endpoint.is_endpoint_url(url) is expected
    if url.startswith("http"):
        assert endpoint.is_endpoint_url(httpx.URL(url)) is expected
        assert endpoint.is_endpoint_url(httpx2.URL(url)) is expected


def test_lucidic_endpoint_hosts_adds_hosts(monkeypatch):
    monkeypatch.setenv(endpoint.HOSTS_ENV, " gateway.corp.example , Proxy.Internal:8443,,")
    assert endpoint.is_endpoint_url("https://gateway.corp.example/openai/v1")
    assert endpoint.is_endpoint_url("https://proxy.internal:8443/openai/v1")
    assert not endpoint.is_endpoint_url("https://proxy.internal:9000/openai/v1")
    assert endpoint.is_endpoint_url("https://endpoint.lucidic.ai/openai/v1")
    monkeypatch.setenv(endpoint.HOSTS_ENV, "")
    assert not endpoint.is_endpoint_url("https://gateway.corp.example/openai/v1")


# ----- Headers -----


@pytest.mark.parametrize("module", [httpx, httpx2], ids=["httpx", "httpx2"])
def test_headers_go_to_endpoint_and_nowhere_else(module, hooked, bound):
    client, seen = _recording_client(module)
    client.get("https://endpoint.lucidic.ai/openai/v1/models")
    client.get("https://api.openai.com/v1/models")
    client.get(f"https://gw.example/t/{TOKEN}/openai/v1/models")
    assert seen[0]["x-lucidic-session"] == SESSION and seen[0]["x-lucidic-parent-event"] == PARENT
    assert "x-lucidic-session" not in seen[1] and "x-lucidic-parent-event" not in seen[1]
    assert seen[2]["x-lucidic-session"] == SESSION


@pytest.mark.parametrize("module", [httpx, httpx2], ids=["httpx", "httpx2"])
def test_async_clients_are_hooked(module, hooked, bound):
    seen = []

    async def handler(request):
        seen.append(dict(request.headers))
        return module.Response(200, json={})

    async def run():
        async with module.AsyncClient(transport=module.MockTransport(handler)) as client:
            await client.get("https://endpoint.lucidic.ai/anthropic/v1/models")
            await client.get("https://api.anthropic.com/v1/models")

    asyncio.run(run())
    assert seen[0]["x-lucidic-session"] == SESSION
    assert "x-lucidic-session" not in seen[1]


def test_no_session_no_headers(hooked):
    client, seen = _recording_client(httpx2)
    client.get("https://endpoint.lucidic.ai/openai/v1/models")
    assert "x-lucidic-session" not in seen[0] and "x-lucidic-parent-event" not in seen[0]


def test_a_session_without_a_parent_sends_only_the_session(hooked):
    token = current_session_id.set(SESSION)
    try:
        client, seen = _recording_client(httpx2)
        client.get("https://endpoint.lucidic.ai/openai/v1/models")
    finally:
        current_session_id.reset(token)
    assert seen[0]["x-lucidic-session"] == SESSION
    assert "x-lucidic-parent-event" not in seen[0]


def test_values_endpoint_would_refuse_are_not_sent(hooked):
    """Endpoint answers 400 to a session or parent header that breaks its rule; the call must not break."""
    tokens = [current_session_id.set("my session/1"), current_parent_event_id.set(PARENT)]
    try:
        client, seen = _recording_client(httpx2)
        client.get("https://endpoint.lucidic.ai/openai/v1/models")
        current_session_id.set(SESSION)
        current_parent_event_id.set("x" * 129)
        client.get("https://endpoint.lucidic.ai/openai/v1/models")
    finally:
        current_parent_event_id.reset(tokens[1])
        current_session_id.reset(tokens[0])
    assert "x-lucidic-session" not in seen[0] and "x-lucidic-parent-event" not in seen[0]
    assert seen[1]["x-lucidic-session"] == SESSION and "x-lucidic-parent-event" not in seen[1]


def test_the_callers_headers_are_never_replaced(hooked, bound):
    client, seen = _recording_client(httpx2)
    client.get("https://endpoint.lucidic.ai/openai/v1/models", headers={"X-Lucidic-Parent-Event": "theirs"})
    client.get("https://endpoint.lucidic.ai/openai/v1/models", headers={"x-lucidic-session": "their-run"})
    assert seen[0]["x-lucidic-session"] == SESSION and seen[0]["x-lucidic-parent-event"] == "theirs"
    # a session the caller chose gets no parent from this SDK session
    assert seen[1]["x-lucidic-session"] == "their-run" and "x-lucidic-parent-event" not in seen[1]


def test_the_hook_never_breaks_a_request(hooked, bound, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("bug")

    monkeypatch.setattr(endpoint, "_headers_to_add", boom)
    client, seen = _recording_client(httpx2)
    assert client.get("https://endpoint.lucidic.ai/openai/v1/models").status_code == 200


def test_install_is_idempotent_and_uninstall_restores():
    original = httpx2.Client.send
    endpoint.install()
    endpoint.install()
    try:
        assert httpx2.Client.send.__wrapped__ is original
        assert httpx.AsyncClient.send._lucidic_endpoint_hook
    finally:
        endpoint.uninstall()
    assert httpx2.Client.send is original


def test_threads_keep_their_own_sessions(hooked):
    client, seen = _recording_client(httpx2)
    lock = threading.Lock()

    def worker(session):
        current_session_id.set(session)
        with lock:
            client.get("https://endpoint.lucidic.ai/openai/v1/models")

    threads = [threading.Thread(target=worker, args=(f"run-{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(h["x-lucidic-session"] for h in seen) == ["run-0", "run-1", "run-2", "run-3"]


# ----- Which spans are marked -----


def _llm_span(tracer, name="openai.chat", **kwargs):
    return tracer.tracer.start_span(name, attributes={"gen_ai.provider.name": "openai"}, **kwargs)


def test_the_open_llm_span_is_marked_even_when_not_current(hooked, bound, tracer):
    client, _ = _recording_client(httpx2)
    span = _llm_span(tracer)  # started, not made current: as the Anthropic and Gemini instrumentations do
    client.get("https://endpoint.lucidic.ai/anthropic/v1/messages")
    span.end()
    [finished] = tracer.spans.get_finished_spans()
    assert finished.attributes[endpoint.VIA_ENDPOINT] is True


def test_a_direct_call_marks_nothing(hooked, bound, tracer):
    client, _ = _recording_client(httpx2)
    span = _llm_span(tracer)
    client.get("https://api.openai.com/v1/chat/completions")
    span.end()
    assert endpoint.VIA_ENDPOINT not in tracer.spans.get_finished_spans()[0].attributes


def test_an_enclosing_llm_span_is_marked_but_not_an_earlier_open_one(hooked, bound, tracer):
    client, _ = _recording_client(httpx2)
    earlier = _llm_span(tracer, "anthropic.chat")  # an earlier call's stream, still unread
    outer = _llm_span(tracer, "ChatOpenAI.chat")
    with trace.use_span(outer, end_on_exit=False):
        inner = _llm_span(tracer, "openai.chat")
    client.get("https://endpoint.lucidic.ai/openai/v1/chat/completions")
    for span in (inner, outer, earlier):
        span.end()
    marked = {s.name: s.attributes.get(endpoint.VIA_ENDPOINT) for s in tracer.spans.get_finished_spans()}
    assert marked == {"openai.chat": True, "ChatOpenAI.chat": True, "anthropic.chat": None}


def test_an_ended_span_is_not_marked(hooked, bound, tracer):
    client, _ = _recording_client(httpx2)
    _llm_span(tracer).end()
    client.get("https://endpoint.lucidic.ai/openai/v1/models")
    assert endpoint.VIA_ENDPOINT not in tracer.spans.get_finished_spans()[0].attributes


def test_a_span_created_after_its_call_takes_the_pending_mark(hooked, bound, tracer):
    """OpenAI Responses: the span is created after the reply, its start set back to before the request."""
    import time

    client, _ = _recording_client(httpx2)
    started = time.time_ns()
    client.get("https://endpoint.lucidic.ai/openai/v1/responses")
    _llm_span(tracer, start_time=started).end()
    # a later span, started after the send, is another call's
    client.get("https://endpoint.lucidic.ai/openai/v1/models")
    _llm_span(tracer).end()
    first, second = tracer.spans.get_finished_spans()
    assert first.attributes.get(endpoint.VIA_ENDPOINT) is True
    assert endpoint.VIA_ENDPOINT not in second.attributes


def test_the_header_session_is_the_one_the_span_captured(hooked, tracer):
    """The exporter would use the span's captured session; the header names the same one."""
    client, seen = _recording_client(httpx2)
    token = current_session_id.set(SESSION)
    span = _llm_span(tracer)
    current_session_id.set("another-session")
    try:
        client.get("https://endpoint.lucidic.ai/openai/v1/chat/completions")
    finally:
        span.end()
        current_session_id.reset(token)
    assert seen[0]["x-lucidic-session"] == SESSION


# ----- The exporter -----


class _Events:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return "evt"


def _exported(attributes):
    events = _Events()
    exporter = LucidicSpanExporter()
    exporter.register_client(SimpleNamespace(_client_id="c1", _resources={"events": events}))
    span = SimpleNamespace(
        name="openai.chat", events=[], start_time=1_000_000_000, end_time=2_000_000_000,
        status=SimpleNamespace(status_code=trace.StatusCode.UNSET, description=None),
        attributes={"lucidic.session_id": SESSION, "lucidic.client_id": "c1", "gen_ai.request.model": "gpt-4o-mini",
                    "gen_ai.prompt.0.role": "user", "gen_ai.prompt.0.content": "Hi", **attributes},
    )
    exporter._process_span(span)
    return events.calls


def test_the_exporter_drops_a_marked_span():
    assert _exported({endpoint.VIA_ENDPOINT: True}) == []
    assert len(_exported({})) == 1


def test_keep_sdk_events_keeps_a_marked_span(monkeypatch):
    monkeypatch.setenv(endpoint.KEEP_SDK_EVENTS_ENV, "true")
    assert len(_exported({endpoint.VIA_ENDPOINT: True})) == 1


# ----- The client installs the hook -----


def test_lucidicai_installs_the_hook_without_providers(monkeypatch):
    from lucidicai import LucidicAI
    from lucidicai.core.config import reset_config

    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    for name in ("LUCIDIC_REQUIRE_BASE_URL", "LUCIDIC_BASE_URL", "LUCIDIC_REGION", "LUCIDIC_PRODUCTION"):
        monkeypatch.delenv(name, raising=False)
    reset_config()
    endpoint.uninstall()
    original = httpx2.Client.send
    try:
        client = LucidicAI(api_key="test-key", agent_id="agent-1", base_url="https://lucidic.byoc.test/api")
        assert httpx2.Client.send._lucidic_endpoint_hook and httpx2.Client.send.__wrapped__ is original
        client.close()
    finally:
        endpoint.uninstall()
        reset_config()

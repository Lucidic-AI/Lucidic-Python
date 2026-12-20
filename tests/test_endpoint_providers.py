"""Calls through Lucidic Endpoint, with the real provider SDKs and the SDK's own instrumentation, against a fake
provider on 127.0.0.1.

For each client (OpenAI chat, streamed chat, Responses, async; Anthropic, streamed, async; Gemini, streamed, async
over httpx and over aiohttp):

* a call to Endpoint carries the session and parent headers, its span is marked, and the exporter sends no event;
* the same call to another host carries neither header, and the exporter sends its event as before.
"""
import asyncio
import itertools
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from lucidicai.sdk.context import current_client, current_parent_event_id, current_session_id
from lucidicai.telemetry import endpoint, telemetry_init
from lucidicai.telemetry.context_capture_processor import ContextCaptureProcessor
from lucidicai.telemetry.lucidic_exporter import LucidicSpanExporter

SESSION = "6f1c2a4e-7b1d-4c55-9a0e-2f8d3b9c1e70"
PARENT = "0b7e9d2c-3a41-4f6b-8c5d-1e2f3a4b5c6d"
TOKEN = "lce_" + "A" * 46
_RESPONSE_IDS = itertools.count(1)


# ----- A fake provider -----


def _sse(events):
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()


def _named_sse(events):
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()


CHAT = {"id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini-2024-07-18",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi there."}}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}}
CHAT_CHUNKS = [
    {"id": "chatcmpl-2", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o-mini-2024-07-18",
     "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]},
    {"id": "chatcmpl-2", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o-mini-2024-07-18",
     "choices": [{"index": 0, "delta": {"content": " there."}, "finish_reason": "stop"}]},
    {"id": "chatcmpl-2", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o-mini-2024-07-18",
     "choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}},
]
RESPONSE = {"id": "resp_1", "object": "response", "created_at": 0, "status": "completed",
            "model": "gpt-4o-mini-2024-07-18", "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "output": [{"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                        "content": [{"type": "output_text", "text": "Hi there.", "annotations": []}]}],
            "usage": {"input_tokens": 9, "output_tokens": 3, "total_tokens": 12,
                      "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}}
MESSAGE = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5",
           "content": [{"type": "text", "text": "Hi there."}], "stop_reason": "end_turn", "stop_sequence": None,
           "usage": {"input_tokens": 9, "output_tokens": 3}}
MESSAGE_EVENTS = [
    ("message_start", {"type": "message_start", "message": {**MESSAGE, "content": [], "stop_reason": None,
                                                            "usage": {"input_tokens": 9, "output_tokens": 1}}}),
    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                             "delta": {"type": "text_delta", "text": "Hi there."}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                       "usage": {"output_tokens": 3}}),
    ("message_stop", {"type": "message_stop"}),
]
GEMINI = {"candidates": [{"content": {"role": "model", "parts": [{"text": "Hi there."}]}, "finishReason": "STOP",
                          "index": 0}],
          "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 3, "totalTokenCount": 12},
          "modelVersion": "gemini-2.0-flash", "responseId": "r1"}


class FakeProvider:
    """Records each request's path and headers; replies as OpenAI, Anthropic or Gemini would."""

    def __init__(self):
        self.requests = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                request = json.loads(body or b"{}")
                fake.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}})
                stream = bool(request.get("stream"))
                path = self.path.split("?")[0]
                if path.endswith("/chat/completions"):
                    reply, kind = (_sse(CHAT_CHUNKS) + b"data: [DONE]\n\n", "sse") if stream else (CHAT, "json")
                elif path.endswith("/responses"):
                    # a new id each time: the instrumentation keeps responses by id, process-wide
                    reply, kind = {**RESPONSE, "id": f"resp_{next(_RESPONSE_IDS)}"}, "json"
                elif path.endswith("/messages"):
                    reply, kind = (_named_sse(MESSAGE_EVENTS), "sse") if stream else (MESSAGE, "json")
                elif path.endswith(":streamGenerateContent"):
                    reply, kind = _sse([GEMINI]), "sse"
                elif path.endswith(":generateContent"):
                    reply, kind = GEMINI, "json"
                else:
                    self.send_response(404)
                    self.send_header("content-length", "0")
                    self.end_headers()
                    return
                data = json.dumps(reply).encode() if kind == "json" else reply
                self.send_response(200)
                self.send_header("content-type", "application/json" if kind == "json" else "text/event-stream")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def base(self, via_endpoint, fmt):
        root = f"http://127.0.0.1:{self.port}"
        return f"{root}/t/{TOKEN}/{fmt}" if via_endpoint else f"{root}/{fmt}"


@pytest.fixture(scope="module")
def provider_server():
    fake = FakeProvider()
    fake.thread.start()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


# ----- The SDK's instrumentation, on a tracer provider of our own -----


class FakeEvents:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return "evt-1"


# The methods openllmetry's OpenAI uninstrument leaves wrapped with openai 3.x: they follow a module openai no longer
# has in one try block, so the ImportError skips them. Left in place, another test's wrapper (and tracer) stays
# stacked on these, and a Responses call makes its span there instead of here.
_OPENAI_LEFTOVERS = [
    ("openai.resources.responses", "Responses", ("create", "retrieve", "parse", "cancel")),
    ("openai.resources.responses", "AsyncResponses", ("create", "retrieve", "parse", "cancel")),
    ("openai.resources.beta.chat.completions", "Completions", ("parse",)),
    ("openai.resources.beta.chat.completions", "AsyncCompletions", ("parse",)),
]


def _strip_leftover_openai_wrappers():
    import importlib

    for module_name, cls_name, methods in _OPENAI_LEFTOVERS:
        try:
            cls = getattr(importlib.import_module(module_name), cls_name)
        except (ImportError, AttributeError):
            continue
        for method in methods:
            value = cls.__dict__.get(method)
            while value is not None and hasattr(value, "_self_wrapper") and hasattr(value, "__wrapped__"):
                value = value.__wrapped__
                setattr(cls, method, value)


@pytest.fixture(scope="module")
def instrumented():
    """The SDK's instrumentors for OpenAI, Anthropic and Google, once for the module, writing to an in-memory
    exporter through the SDK's ContextCaptureProcessor. (openllmetry's OpenAI uninstrument doesn't remove every
    wrapper with openai 3.x, so instrumenting per test would stack them.)"""
    from opentelemetry.instrumentation.anthropic import AnthropicInstrumentor
    from opentelemetry.instrumentation.openai import OpenAIInstrumentor
    from opentelemetry.instrumentation.openai.shared.config import Config

    singletons = [OpenAIInstrumentor(), AnthropicInstrumentor()]
    providers = ["openai", "anthropic"]
    try:
        from opentelemetry.instrumentation.google_generativeai import GoogleGenerativeAiInstrumentor

        singletons.append(GoogleGenerativeAiInstrumentor())
        providers.append("google")
    except ImportError:
        pass
    # an earlier test may have instrumented these process-wide singletons with another provider
    for inst in singletons:
        if inst.is_instrumented_by_opentelemetry:
            inst.uninstrument()
    _strip_leftover_openai_wrappers()

    spans = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(ContextCaptureProcessor())
    tracer_provider.add_span_processor(SimpleSpanProcessor(spans))
    saved_hook = Config.upload_base64_image
    saved_instrumentors = telemetry_init._global_instrumentors
    instrumentors = {}
    telemetry_init._global_instrumentors = instrumentors
    try:
        telemetry_init.instrument_providers(providers, tracer_provider, {})
        yield spans
    finally:
        for inst in instrumentors.values():
            if inst is not None:
                inst.uninstrument()
        telemetry_init._global_instrumentors = saved_instrumentors
        Config.upload_base64_image = saved_hook


@pytest.fixture
def traced(instrumented, provider_server):
    """A session, parent and client bound, the Endpoint hook installed, and nothing recorded yet."""
    endpoint.install()
    events = FakeEvents()
    client = SimpleNamespace(_client_id="c1", _resources={"events": events})
    tokens = [current_session_id.set(SESSION), current_parent_event_id.set(PARENT), current_client.set(client)]
    instrumented.clear()
    provider_server.requests.clear()
    try:
        yield SimpleNamespace(spans=instrumented, events=events, client=client, server=provider_server)
    finally:
        current_client.reset(tokens[2])
        current_parent_event_id.reset(tokens[1])
        current_session_id.reset(tokens[0])
        endpoint.uninstall()


def _export(traced):
    """Run the SDK's exporter over the finished LLM spans; returns (spans, events it sent)."""
    exporter = LucidicSpanExporter()
    exporter.register_client(traced.client)
    finished = [s for s in traced.spans.get_finished_spans()]
    for span in finished:
        exporter._process_span(span)
    return finished, traced.events.calls


def _assert_one_call(traced, via_endpoint, output_tokens=3):
    [request] = traced.server.requests
    headers = request["headers"]
    finished, events = _export(traced)
    [span] = finished
    if via_endpoint:
        assert request["path"].startswith(f"/t/{TOKEN}/")
        assert headers.get("x-lucidic-session") == SESSION
        assert headers.get("x-lucidic-parent-event") == PARENT
        assert span.attributes.get(endpoint.VIA_ENDPOINT) is True
        assert events == []
    else:
        assert "x-lucidic-session" not in headers
        assert "x-lucidic-parent-event" not in headers
        assert endpoint.VIA_ENDPOINT not in span.attributes
        [event] = events
        assert event["session_id"] == SESSION
        assert event["parent_event_id"] == PARENT
        assert event["input_tokens"] == 9 and event["output_tokens"] == output_tokens
    return span


MESSAGES = [{"role": "user", "content": "Say hi."}]


# ----- OpenAI -----


@pytest.mark.parametrize("via_endpoint", [True, False], ids=["endpoint", "direct"])
def test_openai_chat(traced, via_endpoint):
    import openai

    client = openai.OpenAI(api_key="sk-test", base_url=traced.server.base(via_endpoint, "openai") + "/v1",
                           max_retries=0)
    reply = client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    assert reply.choices[0].message.content == "Hi there."
    _assert_one_call(traced, via_endpoint)


@pytest.mark.parametrize("via_endpoint", [True, False], ids=["endpoint", "direct"])
def test_openai_chat_streamed(traced, via_endpoint):
    import openai

    client = openai.OpenAI(api_key="sk-test", base_url=traced.server.base(via_endpoint, "openai") + "/v1",
                           max_retries=0)
    stream = client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES, stream=True,
                                            stream_options={"include_usage": True})
    text = "".join((c.choices[0].delta.content or "") for c in stream if c.choices)
    assert text == "Hi there."
    _assert_one_call(traced, via_endpoint)


@pytest.mark.parametrize("via_endpoint", [True, False], ids=["endpoint", "direct"])
def test_openai_responses(traced, via_endpoint):
    """The Responses instrumentation creates its span after the reply: the pending mark finds it."""
    import openai

    client = openai.OpenAI(api_key="sk-test", base_url=traced.server.base(via_endpoint, "openai") + "/v1",
                           max_retries=0)
    reply = client.responses.create(model="gpt-4o-mini", input="Say hi.")
    assert reply.output_text == "Hi there."
    _assert_one_call(traced, via_endpoint)


@pytest.mark.parametrize("via_endpoint", [True, False], ids=["endpoint", "direct"])
def test_openai_chat_async(traced, via_endpoint):
    import openai

    async def run():
        client = openai.AsyncOpenAI(api_key="sk-test", base_url=traced.server.base(via_endpoint, "openai") + "/v1",
                                    max_retries=0)
        reply = await client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
        await client.close()
        return reply

    assert asyncio.run(run()).choices[0].message.content == "Hi there."
    _assert_one_call(traced, via_endpoint)


def test_openai_concurrent_async_calls_mark_their_own_spans(traced):
    """Two tasks at once, one to Endpoint and one direct: each span gets its own request's treatment."""
    import openai

    async def call(via_endpoint):
        client = openai.AsyncOpenAI(api_key="sk-test", base_url=traced.server.base(via_endpoint, "openai") + "/v1",
                                    max_retries=0)
        await client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
        await client.close()

    async def run():
        await asyncio.gather(call(True), call(False), call(True), call(False))

    asyncio.run(run())
    finished, events = _export(traced)
    assert len(finished) == 4
    marked = [s for s in finished if s.attributes.get(endpoint.VIA_ENDPOINT)]
    assert len(marked) == 2
    assert all(str(s.attributes.get("gen_ai.openai.api_base", "")).find(f"/t/{TOKEN}/") >= 0 for s in marked)
    assert len(events) == 2
    endpoint_requests = [r for r in traced.server.requests if r["path"].startswith("/t/")]
    direct_requests = [r for r in traced.server.requests if not r["path"].startswith("/t/")]
    assert len(endpoint_requests) == 2 and len(direct_requests) == 2
    assert all(r["headers"].get("x-lucidic-session") == SESSION for r in endpoint_requests)
    assert not any("x-lucidic-session" in r["headers"] for r in direct_requests)


def test_a_header_the_caller_set_is_kept(traced):
    import openai

    client = openai.OpenAI(api_key="sk-test", base_url=traced.server.base(True, "openai") + "/v1", max_retries=0,
                           default_headers={"X-Lucidic-Session": "my-run-7", "X-Lucidic-Parent-Event": "my-step"})
    client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    [request] = traced.server.requests
    assert request["headers"]["x-lucidic-session"] == "my-run-7"
    assert request["headers"]["x-lucidic-parent-event"] == "my-step"
    # still Endpoint's call to record: the SDK sends nothing of its own
    finished, events = _export(traced)
    assert finished[0].attributes.get(endpoint.VIA_ENDPOINT) is True and events == []


def test_keep_sdk_events_keeps_the_sdks_event(traced, monkeypatch):
    import openai

    monkeypatch.setenv(endpoint.KEEP_SDK_EVENTS_ENV, "true")
    client = openai.OpenAI(api_key="sk-test", base_url=traced.server.base(True, "openai") + "/v1", max_retries=0)
    client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    [request] = traced.server.requests
    assert request["headers"]["x-lucidic-session"] == SESSION
    finished, events = _export(traced)
    assert len(events) == 1


def test_a_host_listed_in_lucidic_endpoint_hosts(traced, monkeypatch):
    import openai

    monkeypatch.setenv(endpoint.HOSTS_ENV, f"gateway.example.internal, 127.0.0.1:{traced.server.port}")
    client = openai.OpenAI(api_key="sk-test", base_url=f"http://127.0.0.1:{traced.server.port}/openai/v1",
                           default_headers={"X-Lucidic-Token": TOKEN}, max_retries=0)
    client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
    [request] = traced.server.requests
    assert request["headers"]["x-lucidic-session"] == SESSION
    finished, events = _export(traced)
    assert finished[0].attributes.get(endpoint.VIA_ENDPOINT) is True and events == []


# ----- Anthropic -----


@pytest.mark.parametrize("via_endpoint", [True, False], ids=["endpoint", "direct"])
def test_anthropic_messages(traced, via_endpoint):
    import anthropic

    client = anthropic.Anthropic(api_key="sk-ant-test", base_url=traced.server.base(via_endpoint, "anthropic"),
                                 max_retries=0)
    reply = client.messages.create(model="claude-sonnet-4-5", max_tokens=64, messages=MESSAGES)
    assert reply.content[0].text == "Hi there."
    _assert_one_call(traced, via_endpoint)


@pytest.mark.parametrize("via_endpoint", [True, False], ids=["endpoint", "direct"])
def test_anthropic_messages_streamed(traced, via_endpoint):
    import anthropic

    client = anthropic.Anthropic(api_key="sk-ant-test", base_url=traced.server.base(via_endpoint, "anthropic"),
                                 max_retries=0)
    stream = client.messages.create(model="claude-sonnet-4-5", max_tokens=64, messages=MESSAGES, stream=True)
    text = "".join(e.delta.text for e in stream if e.type == "content_block_delta")
    assert text == "Hi there."
    # the instrumentation adds message_start's placeholder output token to message_delta's total (1 + 3); the
    # provider's own count, which Endpoint records, is 3
    _assert_one_call(traced, via_endpoint, output_tokens=4)


@pytest.mark.parametrize("via_endpoint", [True, False], ids=["endpoint", "direct"])
def test_anthropic_messages_async(traced, via_endpoint):
    import anthropic

    async def run():
        client = anthropic.AsyncAnthropic(api_key="sk-ant-test",
                                          base_url=traced.server.base(via_endpoint, "anthropic"), max_retries=0)
        reply = await client.messages.create(model="claude-sonnet-4-5", max_tokens=64, messages=MESSAGES)
        await client.close()
        return reply

    assert asyncio.run(run()).content[0].text == "Hi there."
    _assert_one_call(traced, via_endpoint)


# ----- Gemini (google-genai) -----


def _genai_client(traced, via_endpoint, **http_options):
    genai = pytest.importorskip("google.genai")
    from google.genai import types

    return genai.Client(api_key="test-key", http_options=types.HttpOptions(
        base_url=traced.server.base(via_endpoint, "gemini") + "/", **http_options))


@pytest.mark.parametrize("via_endpoint", [True, False], ids=["endpoint", "direct"])
def test_gemini_generate_content(traced, via_endpoint):
    client = _genai_client(traced, via_endpoint)
    reply = client.models.generate_content(model="gemini-2.0-flash", contents="Say hi.")
    assert reply.text == "Hi there."
    _assert_one_call(traced, via_endpoint)


@pytest.mark.parametrize("via_endpoint", [True, False], ids=["endpoint", "direct"])
def test_gemini_generate_content_streamed(traced, via_endpoint):
    client = _genai_client(traced, via_endpoint)
    text = "".join(chunk.text or "" for chunk in client.models.generate_content_stream(
        model="gemini-2.0-flash", contents="Say hi."))
    assert text == "Hi there."
    _assert_one_call(traced, via_endpoint)


@pytest.mark.parametrize("via_endpoint", [True, False], ids=["endpoint", "direct"])
def test_gemini_generate_content_async_over_aiohttp(traced, via_endpoint):
    """google-genai's async client sends through aiohttp when it is installed."""
    pytest.importorskip("aiohttp")
    client = _genai_client(traced, via_endpoint)
    assert client._api_client._use_aiohttp()

    async def run():
        return await client.aio.models.generate_content(model="gemini-2.0-flash", contents="Say hi.")

    assert asyncio.run(run()).text == "Hi there."
    _assert_one_call(traced, via_endpoint)


@pytest.mark.parametrize("via_endpoint", [True, False], ids=["endpoint", "direct"])
def test_gemini_generate_content_async_over_httpx(traced, via_endpoint):
    import httpx

    client = _genai_client(traced, via_endpoint, async_client_args={"transport": httpx.AsyncHTTPTransport()})
    assert not client._api_client._use_aiohttp()

    async def run():
        return await client.aio.models.generate_content(model="gemini-2.0-flash", contents="Say hi.")

    assert asyncio.run(run()).text == "Hi there."
    _assert_one_call(traced, via_endpoint)

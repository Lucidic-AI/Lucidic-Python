"""require_base_url / LUCIDIC_REQUIRE_BASE_URL: never fall back to Lucidic SaaS.

In a self-hosted (BYOC) deployment an agent with no base URL would otherwise send
prompts and outputs to https://backend.lucidic.ai/api. With the flag on, a missing
base URL or any region raises from ``NetworkConfig.from_env``, which the client,
``get_config()`` and the legacy modules all go through. The raise must survive
production mode and error suppression, before any ``HttpClient`` is built. Flag
off, nothing changes. No test here touches the network: requests are mocked
with respx.
"""
import asyncio
import json
import logging
import threading

import httpx
import pytest
import respx

import lucidicai.client as client_module
from lucidicai import LucidicAI
from lucidicai.api.client import HttpClient
from lucidicai.core.config import (
    DEBUG_URL,
    REGION_URLS,
    NetworkConfig,
    Region,
    SDKConfig,
    get_config,
    reset_config,
)
from lucidicai.sdk import event as sdk_event
from lucidicai.sdk.context import current_client, current_session_id
from lucidicai.sdk.shutdown_manager import ShutdownManager

_BYOC_URL = "https://lucidic.byoc.test/api"
_SAAS_US = "https://backend.lucidic.ai/api"
_SAAS_INDIA = "https://in.backend.lucidic.ai/api"
_ENV = (
    "LUCIDIC_REQUIRE_BASE_URL", "LUCIDIC_BASE_URL", "LUCIDIC_REGION", "LUCIDIC_DEBUG",
    "LUCIDIC_PRODUCTION", "LUCIDIC_SUPPRESS_ERRORS", "LUCIDIC_API_KEY", "LUCIDIC_AGENT_ID",
)
_NO_URL = "no base URL was given"


@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    # SDKConfig.from_env loads a .env from the cwd; keep a developer's out of these tests.
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    reset_config()
    yield
    reset_config()


@pytest.fixture
def built(monkeypatch):
    """Every HttpClient that LucidicAI builds (still the real class)."""
    calls = []

    class _Recording(HttpClient):
        def __init__(self, config=None):
            calls.append(config)
            super().__init__(config)

    monkeypatch.setattr(client_module, "HttpClient", _Recording)
    return calls


@pytest.fixture
def flag(monkeypatch):
    monkeypatch.setenv("LUCIDIC_REQUIRE_BASE_URL", "true")


@pytest.fixture
def production(monkeypatch):
    monkeypatch.setenv("LUCIDIC_PRODUCTION", "true")
    monkeypatch.setenv("LUCIDIC_SUPPRESS_ERRORS", "true")


def _client(**kwargs):
    kwargs.setdefault("api_key", "test-key")
    return LucidicAI(**kwargs)


def _registered_clients():
    return len(ShutdownManager()._clients)


class TestFlagSetNoURL:
    """Flag set and no URL: init raises (production too)."""

    def test_env_flag_raises(self, flag, built):
        before = _registered_clients()
        with pytest.raises(ValueError, match=_NO_URL):
            _client()
        assert built == []
        assert _registered_clients() == before

    def test_raises_with_production_env_and_suppression(self, flag, production, built):
        before = _registered_clients()
        with pytest.raises(ValueError, match=_NO_URL):
            _client()
        assert built == []
        assert _registered_clients() == before

    def test_raises_with_production_arg(self, flag, built):
        with pytest.raises(ValueError, match=_NO_URL):
            _client(production=True)
        assert built == []

    def test_kwarg_alone_raises(self, built):
        with pytest.raises(ValueError, match=_NO_URL):
            _client(require_base_url=True)
        assert built == []

    def test_kwarg_alone_raises_in_production(self, production, built):
        with pytest.raises(ValueError, match=_NO_URL):
            _client(require_base_url=True, production=True)
        assert built == []

    def test_kwarg_false_does_not_turn_env_flag_off(self, flag, built):
        with pytest.raises(ValueError, match=_NO_URL):
            _client(require_base_url=False)
        assert built == []

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_blank_url_counts_as_missing(self, flag, monkeypatch, built, blank):
        monkeypatch.setenv("LUCIDIC_BASE_URL", blank)
        with pytest.raises(ValueError, match=_NO_URL):
            _client(base_url=blank or None)
        assert built == []

    def test_message_names_the_fix(self, flag):
        with pytest.raises(ValueError) as ei:
            _client()
        msg = str(ei.value)
        assert "LUCIDIC_REQUIRE_BASE_URL" in msg
        assert "LUCIDIC_BASE_URL" in msg
        assert "will not fall back to Lucidic SaaS" in msg

    def test_legacy_get_config_raises(self, flag):
        # Code that runs without a client (e.g. HttpClient() with no config) reads config here.
        with pytest.raises(ValueError, match=_NO_URL):
            get_config()

    def test_legacy_http_client_without_config_raises(self, flag):
        # HttpClient() with no config reads get_config(), so it can't default to SaaS.
        with pytest.raises(ValueError, match=_NO_URL):
            HttpClient()


class TestFlagSetWithURL:
    """Flag set and a URL given: the SDK uses that URL."""

    @respx.mock
    def test_env_url_is_used(self, flag, monkeypatch, built):
        monkeypatch.setenv("LUCIDIC_BASE_URL", _BYOC_URL)
        route = respx.get(f"{_BYOC_URL}/ping").mock(return_value=httpx.Response(200, json={}))
        client = _client()
        try:
            assert client.config.network.base_url == _BYOC_URL
            assert client.config.network.region is None
            assert len(built) == 1 and built[0] is client.config
            # A real request goes to the BYOC URL (anything else would be unmocked and fail).
            client._http.get("ping")
            assert route.called
        finally:
            client.close()

    def test_env_url_is_used_in_production(self, flag, production, monkeypatch, built):
        monkeypatch.setenv("LUCIDIC_BASE_URL", _BYOC_URL)
        client = _client()
        try:
            assert client.config.network.base_url == _BYOC_URL
            assert len(built) == 1
        finally:
            client.close()

    def test_kwarg_and_base_url_arg(self, built):
        client = _client(require_base_url=True, base_url=_BYOC_URL)
        try:
            assert client.config.network.base_url == _BYOC_URL
            assert client._http.base_url == _BYOC_URL
        finally:
            client.close()

    def test_env_flag_and_base_url_arg(self, flag, built):
        client = _client(base_url=_BYOC_URL)
        try:
            assert client.config.network.base_url == _BYOC_URL
        finally:
            client.close()

    def test_legacy_get_config_uses_env_url(self, flag, monkeypatch):
        monkeypatch.setenv("LUCIDIC_BASE_URL", _BYOC_URL)
        assert get_config().network.base_url == _BYOC_URL


class TestRegionRejected:
    """region only ever picks a SaaS URL, so the flag rejects it, base URL or not."""

    def test_region_arg(self, flag, built):
        with pytest.raises(ValueError, match="region 'india' is not allowed"):
            _client(region="india")
        assert built == []

    def test_region_env(self, flag, monkeypatch, built):
        monkeypatch.setenv("LUCIDIC_REGION", "us")
        with pytest.raises(ValueError, match="region 'us' is not allowed"):
            _client()
        assert built == []

    def test_region_with_base_url(self, flag, monkeypatch, built):
        monkeypatch.setenv("LUCIDIC_BASE_URL", _BYOC_URL)
        with pytest.raises(ValueError, match="region 'us' is not allowed"):
            _client(region="us")
        assert built == []

    def test_region_with_kwarg_in_production(self, production, built):
        with pytest.raises(ValueError, match="region 'us' is not allowed"):
            _client(require_base_url=True, base_url=_BYOC_URL, region="us", production=True)
        assert built == []


class TestFlagUnset:
    """Flag unset: behaviour is unchanged."""

    def test_default_is_saas_us(self):
        net = NetworkConfig.from_env()
        assert net.base_url == _SAAS_US
        assert net.region is Region.US

    def test_region_arg(self):
        net = NetworkConfig.from_env(region="india")
        assert net.base_url == _SAAS_INDIA
        assert net.region is Region.INDIA

    def test_region_env(self, monkeypatch):
        monkeypatch.setenv("LUCIDIC_REGION", "india")
        assert NetworkConfig.from_env().base_url == _SAAS_INDIA

    def test_invalid_region_still_raises(self):
        with pytest.raises(ValueError, match="Invalid region"):
            NetworkConfig.from_env(region="mars")

    def test_env_url(self, monkeypatch):
        monkeypatch.setenv("LUCIDIC_BASE_URL", _BYOC_URL)
        assert NetworkConfig.from_env().base_url == _BYOC_URL

    def test_base_url_beats_region_with_warning(self, caplog):
        with caplog.at_level(logging.WARNING, logger="Lucidic"):
            net = NetworkConfig.from_env(region="india", base_url=_BYOC_URL)
        assert net.base_url == _BYOC_URL
        assert net.region is None
        assert "ignoring region 'india'" in caplog.text

    @pytest.mark.parametrize("value", ["false", "0", "no", "off", "", "  "])
    def test_falsy_env_values(self, monkeypatch, value):
        monkeypatch.setenv("LUCIDIC_REQUIRE_BASE_URL", value)
        assert NetworkConfig.from_env().base_url == _SAAS_US

    def test_client_defaults_to_saas(self, built):
        client = _client()
        try:
            assert client.config.network.base_url == _SAAS_US
            assert client.config.network.region is Region.US
            assert len(built) == 1
        finally:
            client.close()

    def test_client_region(self, built):
        client = _client(region="india")
        try:
            assert client.config.network.base_url == REGION_URLS[Region.INDIA]
        finally:
            client.close()


class TestDebugStillWins:
    def test_debug_uses_localhost_without_raising(self, flag, monkeypatch):
        monkeypatch.setenv("LUCIDIC_DEBUG", "true")
        config = SDKConfig.from_env()
        assert config.network.base_url == DEBUG_URL


class TestEnvParsing:
    @pytest.mark.parametrize("value", ["true", "TRUE", "True", "1", "yes", "on", " true "])
    def test_truthy_values_turn_it_on(self, monkeypatch, value):
        monkeypatch.setenv("LUCIDIC_REQUIRE_BASE_URL", value)
        with pytest.raises(ValueError, match=_NO_URL):
            NetworkConfig.from_env()

    @pytest.mark.parametrize("value", ["ture", "enabled", "2"])
    def test_unrecognized_value_raises_instead_of_reading_as_off(self, monkeypatch, value):
        monkeypatch.setenv("LUCIDIC_REQUIRE_BASE_URL", value)
        with pytest.raises(ValueError, match="must be true or false"):
            NetworkConfig.from_env()


_SESSION = "5e55a0b1-0000-4000-8000-00000000cafe"
_SETUPS = {
    "env_flag_code_url": ({"LUCIDIC_REQUIRE_BASE_URL": "true"}, {"base_url": _BYOC_URL}),
    "kwarg_flag_code_url": ({}, {"base_url": _BYOC_URL, "require_base_url": True}),
    "env_flag_env_url": ({"LUCIDIC_REQUIRE_BASE_URL": "true", "LUCIDIC_BASE_URL": _BYOC_URL}, {}),
    "no_flag_code_url": ({}, {"base_url": _BYOC_URL}),
}


@pytest.fixture
def registry(monkeypatch):
    # Start with no client registered or bound, so only this test's clients count.
    manager = ShutdownManager()
    monkeypatch.setattr(manager, "_clients", {})
    tokens = (current_client.set(None), current_session_id.set(None))
    yield manager._clients
    current_session_id.reset(tokens[1])
    current_client.reset(tokens[0])


class TestModuleLevelEvents:
    """create_event / acreate_event / emit_event use the client's settings, not a config rebuilt from env."""

    @pytest.fixture
    def backend(self):
        # Anything outside the client's URL is unmocked, so respx fails the request.
        with respx.mock(base_url=_BYOC_URL, assert_all_called=False) as router:
            router.post("/initsession").mock(return_value=httpx.Response(201, json={"session_id": _SESSION}))
            router.post("/events", name="events").mock(return_value=httpx.Response(201, json={}))
            yield router

    @pytest.fixture(params=list(_SETUPS), ids=list(_SETUPS))
    def client(self, request, monkeypatch, registry, backend):
        env, kwargs = _SETUPS[request.param]
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        client = _client(agent_id="agent-1", **kwargs)
        assert client.config.network.base_url == _BYOC_URL
        yield client
        client.close()

    @staticmethod
    def _sent(backend):
        return [json.loads(call.request.content) for call in backend["events"].calls]

    def test_create_event_in_a_session_reaches_the_clients_url(self, client, backend):
        with client.sessions.create(session_name="s", auto_end=False):
            sdk_event.create_event(type="generic", details="sync")
        [body] = self._sent(backend)
        assert body["session_id"] == _SESSION
        assert body["payload"]["details"] == "sync"

    def test_acreate_event_in_a_session_reaches_the_clients_url(self, client, backend):
        with client.sessions.create(session_name="s", auto_end=False):
            asyncio.run(sdk_event.acreate_event(type="generic", details="async"))
        [body] = self._sent(backend)
        assert body["session_id"] == _SESSION
        assert body["payload"]["details"] == "async"

    def test_emit_event_from_its_worker_thread_reaches_the_clients_url(self, client, backend):
        # The worker thread has no client bound, so this covers the registered-client lookup.
        with client.sessions.create(session_name="s", auto_end=False):
            sdk_event.emit_event(type="generic", details="background")
        sdk_event.flush(timeout=5)
        [body] = self._sent(backend)
        assert body["session_id"] == _SESSION
        assert body["payload"]["details"] == "background"

    @respx.mock
    def test_blob_threshold_comes_from_the_client(self, registry):
        events = respx.post(f"{_BYOC_URL}/events").mock(
            return_value=httpx.Response(201, json={"blob_url": "https://blob.byoc.test/put"}))
        upload = respx.put("https://blob.byoc.test/put").mock(return_value=httpx.Response(200))
        client = _client(agent_id="agent-1", base_url=_BYOC_URL, blob_threshold=2048)
        try:
            sdk_event.create_event(type="generic", session_id=_SESSION, details="x" * 4096)
        finally:
            client.close()
        assert json.loads(events.calls.last.request.content)["needs_blob"] is True
        assert upload.called

    def test_without_a_client_the_event_is_dropped_with_a_warning(self, registry, flag, caplog):
        # Nothing can be sent, so the env-only config (which raises here: flag set, no URL) is not read.
        with caplog.at_level(logging.WARNING, logger="Lucidic"):
            sync_id = sdk_event.create_event(type="generic", session_id=_SESSION, details="nowhere to send")
            async_id = asyncio.run(sdk_event.acreate_event(type="generic", session_id=_SESSION, details="nowhere"))
        assert sync_id and async_id
        assert caplog.text.count("no client registered") == 2


_URL_A = "https://a.byoc.test/api"
_URL_B = "https://b.byoc.test/api"
_SESSION_A = "5e55a0b1-0000-4000-8000-00000000000a"
_SESSION_B = "5e55a0b1-0000-4000-8000-00000000000b"
_BLOB_URLS = {_URL_A: "https://blob.a.test/put", _URL_B: "https://blob.b.test/put", _SAAS_US: "https://blob.saas.test/put"}
# Over the second client's blob threshold (2048), under the default one.
_MEDIUM = "x" * 4096
# (env, first client kwargs, second client kwargs); the second client owns the session.
_TWO_CLIENTS = {
    "env_flag": ({"LUCIDIC_REQUIRE_BASE_URL": "true"}, {"base_url": _URL_A}, {"base_url": _URL_B}),
    "no_flag": ({}, {"base_url": _URL_A}, {"base_url": _URL_B}),
    "kwarg_flag_on_second_only": ({}, {}, {"base_url": _URL_B, "require_base_url": True}),
}


class _TwoClients:
    """Two registered clients; the second one owns the session.

    The first registered client is never the session's client here, so a lookup that ignores
    the session's client sends to the wrong URL, with the wrong key and blob threshold.
    """

    @pytest.fixture
    def backends(self, registry):
        # Anything outside these URLs is unmocked, so respx fails the request.
        with respx.mock(assert_all_called=False) as router:
            for url, session in ((_URL_A, _SESSION_A), (_URL_B, _SESSION_B), (_SAAS_US, _SESSION_A)):
                router.post(f"{url}/initsession").mock(return_value=httpx.Response(201, json={"session_id": session}))
                router.post(f"{url}/events").mock(return_value=httpx.Response(201, json={"blob_url": _BLOB_URLS[url]}))
                router.post(f"{url}/endsession").mock(return_value=httpx.Response(200, json={}))
                router.put(_BLOB_URLS[url]).mock(return_value=httpx.Response(200))
            yield router

    @pytest.fixture(params=list(_TWO_CLIENTS), ids=list(_TWO_CLIENTS))
    def clients(self, request, monkeypatch, backends):
        env, first_kwargs, second_kwargs = _TWO_CLIENTS[request.param]
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        first = LucidicAI(api_key="key-a", agent_id="agent-a", **first_kwargs)
        second = LucidicAI(api_key="key-b", agent_id="agent-b", blob_threshold=2048, **second_kwargs)
        yield first, second
        second.close()
        first.close()

    @pytest.fixture
    def second(self, clients):
        return clients[1]

    @pytest.fixture
    def uncaught(self, monkeypatch):
        """Hand an exception to the excepthook, without the shutdown and the chained hook."""
        manager = ShutdownManager()
        monkeypatch.setattr(manager, "_handle_shutdown", lambda trigger: None)
        monkeypatch.setattr(manager, "_previous_excepthook", lambda *args: None)

        def report(message):
            try:
                raise RuntimeError(message)
            except RuntimeError as exc:
                manager._exception_handler(type(exc), exc, exc.__traceback__)
        return report

    @pytest.fixture
    def logged(self, caplog):
        caplog.set_level(logging.WARNING, logger="Lucidic")
        return caplog

    @staticmethod
    def _events(router):
        """(host, Authorization, session_id, needs_blob) of each event POST, on any host."""
        sent = []
        for call in router.calls:
            if call.request.url.path.endswith("/events"):
                body = json.loads(call.request.content)
                sent.append((call.request.url.host, call.request.headers["authorization"], body["session_id"], body["needs_blob"]))
        return sent

    @classmethod
    def _assert_sent_by_second(cls, router):
        blob_hosts = [call.request.url.host for call in router.calls if call.request.method == "PUT"]
        assert cls._events(router) == [("b.byoc.test", "Api-Key key-b", _SESSION_B, True)]
        assert blob_hosts == ["blob.b.test"]

    @classmethod
    def _assert_sent_by_first(cls, router, first):
        # The first client keeps the default blob threshold, so the medium payload goes inline.
        host = httpx.URL(first.config.network.base_url).host
        assert cls._events(router) == [(host, "Api-Key key-a", _SESSION_A, False)]
        assert [call.request.url.host for call in router.calls if call.request.method == "PUT"] == []

    @classmethod
    def _assert_dropped(cls, router, logged):
        assert cls._events(router) == []
        assert "no client registered" in logged.text


class TestEventsUseTheSessionsClient(_TwoClients):
    """With two clients, module-level events in the second client's session go through that client."""

    def test_create_event_goes_through_the_sessions_client(self, second, backends):
        with second.sessions.create(session_name="s", auto_end=False):
            sdk_event.create_event(type="generic", details=_MEDIUM)
        self._assert_sent_by_second(backends)

    def test_acreate_event_goes_through_the_sessions_client(self, second, backends):
        with second.sessions.create(session_name="s", auto_end=False):
            asyncio.run(sdk_event.acreate_event(type="generic", details=_MEDIUM))
        self._assert_sent_by_second(backends)

    def test_emit_event_goes_through_the_sessions_client(self, second, backends):
        # The worker thread starts with an empty context, so the client has to be handed over.
        with second.sessions.create(session_name="s", auto_end=False):
            sdk_event.emit_event(type="generic", details=_MEDIUM)
        sdk_event.flush(timeout=5)
        self._assert_sent_by_second(backends)

    def test_uncaught_exception_event_goes_through_the_sessions_client(self, second, backends, uncaught):
        with second.sessions.create(session_name="s", auto_end=False):
            uncaught(_MEDIUM)
        self._assert_sent_by_second(backends)

    def test_config_and_sender_stay_one_client_if_it_closes_in_between(self, second, backends, monkeypatch):
        # The client is looked up once per event, so closing it after its config is read cannot switch the sender.
        config_of = sdk_event._get_event_config

        def config_then_close(*client):
            config = config_of(*client)
            second.close()
            return config

        monkeypatch.setattr(sdk_event, "_get_event_config", config_then_close)
        with second.sessions.create(session_name="s", auto_end=False):
            sdk_event.create_event(type="generic", details=_MEDIUM)
        self._assert_sent_by_second(backends)

    def test_thread_without_a_bound_client_uses_the_client_that_has_the_session(self, second, backends):
        # A new thread starts with an empty context, so only the session id points to the client.
        with second.sessions.create(session_name="s", auto_end=False) as session:
            worker = threading.Thread(target=sdk_event.create_event, kwargs=dict(
                type="generic", session_id=session.session_id, details=_MEDIUM))
            worker.start()
            worker.join()
        self._assert_sent_by_second(backends)


class TestClosedClientDoesNotLendItsSession(_TwoClients):
    """After the session's client closes, its events are dropped, never sent by the first client.

    close() unregisters the client but leaves it bound to the context it was used in.
    """

    def test_create_event(self, second, backends, logged):
        with second.sessions.create(session_name="s", auto_end=False):
            second.close()
            sdk_event.create_event(type="generic", details="after close")
        self._assert_dropped(backends, logged)

    def test_acreate_event(self, second, backends, logged):
        with second.sessions.create(session_name="s", auto_end=False):
            second.close()
            asyncio.run(sdk_event.acreate_event(type="generic", details="after close"))
        self._assert_dropped(backends, logged)

    def test_uncaught_exception(self, second, backends, logged, uncaught):
        with second.sessions.create(session_name="s", auto_end=False):
            second.close()
            uncaught("after close")
        self._assert_dropped(backends, logged)

    def test_emit_event_still_queued_when_the_client_closes(self, second, backends, logged, monkeypatch):
        # close() does not wait for module-level emits; hold the worker until the client is closed.
        closed = threading.Event()
        send = sdk_event.acreate_event

        async def send_after_close(*args, **kwargs):
            closed.wait(5)
            return await send(*args, **kwargs)

        monkeypatch.setattr(sdk_event, "acreate_event", send_after_close)
        with second.sessions.create(session_name="s", auto_end=False):
            sdk_event.emit_event(type="generic", details="queued")
            second.close()
            closed.set()
        sdk_event.flush(timeout=5)
        self._assert_dropped(backends, logged)


def _emit_and_flush(**kwargs):
    sdk_event.emit_event(**kwargs)
    sdk_event.flush(timeout=5)


_SENDERS = {
    "create_event": sdk_event.create_event,
    "acreate_event": lambda **kwargs: asyncio.run(sdk_event.acreate_event(**kwargs)),
    "emit_event": _emit_and_flush,
}


@pytest.mark.parametrize("send", list(_SENDERS.values()), ids=list(_SENDERS))
class TestExplicitSessionIdGoesToItsClient(_TwoClients):
    """An event for another client's open session goes through that client, not the bound one.

    A session created without ``with`` stays bound, so after one session on each client the
    last one's client is bound while the other session's id can still be passed explicitly.
    """

    def test_second_clients_session_while_the_first_is_bound(self, clients, backends, send):
        first, second = clients
        session = second.sessions.create(session_name="b", auto_end=False)
        first.sessions.create(session_name="a", auto_end=False)
        send(type="generic", session_id=session.session_id, details=_MEDIUM)
        self._assert_sent_by_second(backends)

    def test_first_clients_session_while_the_second_is_bound(self, clients, backends, send):
        first, second = clients
        session = first.sessions.create(session_name="a", auto_end=False)
        second.sessions.create(session_name="b", auto_end=False)
        send(type="generic", session_id=session.session_id, details=_MEDIUM)
        self._assert_sent_by_first(backends, first)

"""LucidicAI Client - Instance-based SDK for AI observability.

This module provides the main LucidicAI class, which is the entry point
for all SDK operations. Each client instance maintains its own state,
HTTP connections, and telemetry context.

Example:
    from lucidicai import LucidicAI

    client = LucidicAI(api_key="...", agent_id="...", providers=["openai"])

    with client.create_session(session_name="My Session") as session:
        @client.event
        def my_function():
            # LLM calls are automatically tracked
            pass
        my_function()
"""

import asyncio
import logging
import os
import threading
import uuid
from typing import Any, Callable, Dict, Iterable, List, Optional, TypeVar, Union

from .api.client import HttpClient
from .api.resources.agents import AgentsResource
from .api.resources.evaluator_results import EvaluatorResultsResource
from .api.resources.evaluators import EvaluatorsResource
from .api.resources.projects import ProjectsResource
from .api.resources.resources import ResourcesResource
from .api.resources.session import SessionResource
from .api.resources.usage import UsageResource
from .api.resources.event import EventResource
from .api.resources.dataset import DatasetResource
from .api.resources.experiment import ExperimentResource
from .api.resources.prompt import PromptResource
from .api.resources.feature_flag import FeatureFlagResource
from .api.resources.evals import (
    EVAL_FLUSH_TIMEOUT_SECONDS,
    EvalsResource,
    validate_flush_timeout,
)
from .api.resources.evosim import EvoSimsResource
from .api.resources.mock_call import MockCallResource
from .api.resources.rollout_jobs import RolloutJobsResource
from .sdk.training_modules.resource import TrainingModulesResource
from .sdk.tools.resource import ToolsResource
from .core.config import SDKConfig
from .core.errors import LucidicError
from .session_obj import Session
from .sdk.shutdown_manager import ShutdownManager, SessionState

logger = logging.getLogger("Lucidic")

F = TypeVar("F", bound=Callable[..., Any])


def get_shutdown_manager() -> ShutdownManager:
    """Get the singleton ShutdownManager instance."""
    return ShutdownManager()


class LucidicAI:
    """Instance-based Lucidic AI client for observability.

    Each LucidicAI instance maintains its own:
    - HTTP connections and configuration
    - API resources (sessions, events, datasets)
    - Active sessions
    - Telemetry registration

    Multiple clients can coexist with different configurations.

    Args:
        api_key: Lucidic API key. Falls back to LUCIDIC_API_KEY env var.
        agent_id: Agent identifier. Falls back to LUCIDIC_AGENT_ID env var.
        providers: List of LLM providers to instrument (e.g., ["openai", "anthropic"]).
        auto_end: Whether sessions auto-end on context exit or process shutdown.
        production: If True, suppress SDK errors. If None, checks LUCIDIC_PRODUCTION env var.
        region: Deployment region ("us", "india"). Falls back to LUCIDIC_REGION env var.
        base_url: Custom base URL for API requests. Takes precedence over region.
                  Falls back to LUCIDIC_BASE_URL env var.
        eval_flush_timeout: Seconds close()/aclose() wait for in-flight
                  evals.emit() posts (default 5.0). close() blocks up to this long.
                  It is also the default wait for a session's own posts in
                  sessions.end()/aend()/finish(), Session.end() and leaving a
                  session's ``with`` block. 0 means no wait.
        require_base_url: If True, refuse to fall back to Lucidic SaaS: raise unless
                  base_url or LUCIDIC_BASE_URL is set, and reject region. Also on when
                  LUCIDIC_REQUIRE_BASE_URL is true. Raises even in production mode.
        **kwargs: Additional configuration options passed to SDKConfig.

    Raises:
        ValueError: If required configuration is missing, invalid, or region is unrecognized,
                  or require_base_url is on and no base URL is given or a region is.

    Example:
        # Basic usage
        client = LucidicAI(api_key="...", agent_id="...")

        # With providers for auto-instrumentation
        client = LucidicAI(
            api_key="...",
            agent_id="...",
            providers=["openai", "anthropic"]
        )

        # Production mode (suppress errors)
        client = LucidicAI(
            api_key="...",
            agent_id="...",
            production=True
        )

        # India region
        client = LucidicAI(
            api_key="...",
            agent_id="...",
            region="india"
        )

        # Custom base URL (e.g., self-hosted deployment)
        client = LucidicAI(
            api_key="...",
            agent_id="...",
            base_url="https://custom.example.com/api"
        )

        # Self-hosted (BYOC): never fall back to Lucidic SaaS
        client = LucidicAI(
            base_url="https://lucidic.internal.example.com/api",
            require_base_url=True
        )
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        agent_id: Optional[str] = None,
        providers: Optional[List[str]] = None,
        auto_end: bool = True,
        production: Optional[bool] = None,
        region: Optional[str] = None,
        base_url: Optional[str] = None,
        eval_flush_timeout: float = EVAL_FLUSH_TIMEOUT_SECONDS,
        require_base_url: bool = False,
        **kwargs,
    ):
        # Generate unique client ID for telemetry routing
        self._client_id = str(uuid.uuid4())

        # Resolve production mode: arg > env > default (False)
        if production is None:
            production = os.getenv("LUCIDIC_PRODUCTION", "").lower() in ("true", "1")
        self._production = production
        self._eval_flush_timeout = validate_flush_timeout(eval_flush_timeout)

        # Build configuration. Errors here raise even in production mode (only
        # validate() errors below are downgraded to a log), so a require_base_url
        # failure stops us before the HttpClient exists.
        self._config = SDKConfig.from_env(
            api_key=api_key,
            agent_id=agent_id,
            auto_end=auto_end,
            region=region,
            base_url=base_url,
            require_base_url=require_base_url,
            **kwargs,
        )

        # Validate configuration
        errors = self._config.validate()
        if errors:
            error_msg = f"Invalid configuration: {', '.join(errors)}"
            if self._production:
                logger.error(f"[LucidicAI] {error_msg}")
                # In production mode, allow initialization but mark as invalid
                self._valid = False
            else:
                raise ValueError(error_msg)
        else:
            self._valid = True

        # Initialize HTTP client
        self._http = HttpClient(self._config)

        # Initialize API resources
        self._resources: Dict[str, Any] = {
            "agents": AgentsResource(self._http),
            "evaluators": EvaluatorsResource(self._http, self._config.agent_id),
            "evaluator_results": EvaluatorResultsResource(self._http),
            "projects": ProjectsResource(self._http),
            "resources": ResourcesResource(self._http),
            "usage": UsageResource(self._http),
            "sessions": SessionResource(self._http, self, self._config, self._production),
            "events": EventResource(self._http, self._production),
            "datasets": DatasetResource(self._http, self._config.agent_id, self._production),
            "experiments": ExperimentResource(self._http, self._config.agent_id, self._production),
            "prompts": PromptResource(self._http, self._config, self._production),
            "feature_flags": FeatureFlagResource(self._http, self._config.agent_id, self._production),
            "evals": EvalsResource(self._http, self._production),
            "evosims": EvoSimsResource(self._http, self._config.agent_id, self._production),
            "mock_calls": MockCallResource(self._http, self._production),
            "rollout_jobs": RolloutJobsResource(self._http, self._config.agent_id),
        }

        self._resources["training_modules"] = TrainingModulesResource(client=self)

        # client.tools — namespace for @mockable + adapter
        # registration. ToolsResource is constructed BEFORE the buffer
        # is drained so the client.tools property resolves correctly.
        self._resources["tools"] = ToolsResource(client=self)

        # Drain any @mockable decorations that ran before this client
        # existed (the typical "decorate at module import, instantiate
        # client in main()" pattern). Multi-client edge case: whichever
        # client constructs first claims the buffer.
        from .sdk.tools.registry import drain_buffer_into
        drained = drain_buffer_into(self)
        if drained:
            logger.debug(
                f"[LucidicAI] drained {drained} pre-init @mockable decoration(s) "
                f"into client.tools registry"
            )

        # Active sessions for this client
        self._sessions: Dict[str, Session] = {}
        self._session_lock = threading.Lock()

        # Store providers list
        self._providers = providers or []

        # Calls through Lucidic Endpoint get this session's headers, and Endpoint's event replaces the SDK's own
        # (telemetry/endpoint.py). Installed with or without providers: an uninstrumented client still gets the headers.
        try:
            from .telemetry import endpoint as _endpoint
            _endpoint.install()
        except Exception as e:
            logger.debug(f"[LucidicAI] Endpoint send hook not installed: {e}")

        # Initialize telemetry if providers specified
        if self._providers:
            self._initialize_telemetry()

        # Register with shutdown manager
        shutdown_manager = get_shutdown_manager()
        shutdown_manager.register_client(self)

        logger.info(
            f"[LucidicAI] Initialized client {self._client_id[:8]}... "
            f"(production={self._production}, providers={self._providers})"
        )

    def _initialize_telemetry(self) -> None:
        """Initialize telemetry and register this client."""
        try:
            from .telemetry.telemetry_manager import get_telemetry_manager

            manager = get_telemetry_manager()
            manager.ensure_initialized(self._providers)
            manager.register_client(self)
            logger.debug(f"[LucidicAI] Registered with telemetry manager")
        except Exception as e:
            if self._production:
                logger.error(f"[LucidicAI] Failed to initialize telemetry: {e}")
            else:
                raise

    @property
    def client_id(self) -> str:
        """Get the unique client identifier."""
        return self._client_id

    @property
    def config(self) -> SDKConfig:
        """Get the client configuration."""
        return self._config

    @property
    def agent_id(self) -> Optional[str]:
        """Get the agent ID."""
        return self._config.agent_id

    @property
    def eval_flush_timeout(self) -> float:
        """Seconds close() waits for in-flight evals.emit() posts by default.

        Also the default wait for a session's own posts when it ends:
        sessions.end()/aend()/finish(), Session.end() and leaving its ``with`` block.
        """
        return self._eval_flush_timeout

    @property
    def is_valid(self) -> bool:
        """Check if the client is properly configured."""
        return self._valid

    @property
    def agents(self) -> AgentsResource:
        """Access agent reads: ``list()`` / ``get(id)`` + ``tool_catalog(id)``.

        Enumerate the org's agents (discover their ``agent_id`` s), read one
        back, or inspect an agent's tool catalog. (A client still needs an
        ``agent_id`` to construct today; a read-only bootstrap mode is a planned
        follow-up.)
        """
        return self._resources["agents"]

    @property
    def evaluators(self) -> EvaluatorsResource:
        """Access evaluator reads: ``list()`` / ``get(id)``,
        ``evals(id)`` (one evaluator's result distribution), and ``result(id)``
        (a single evaluator result by id).

        Distinct from ``client.evals`` (ad-hoc score ``emit``).
        """
        return self._resources["evaluators"]

    @property
    def evaluator_results(self) -> EvaluatorResultsResource:
        """Read a single evaluator result by its id:
        ``client.evaluator_results.get(eval_id)``.

        Keyed by an ``EvalResult`` id — distinct from the evaluator-keyed reads
        on ``client.evaluators``.
        """
        return self._resources["evaluator_results"]

    @property
    def projects(self) -> ProjectsResource:
        """Access project CRUD: ``list`` / ``create`` / ``get`` /
        ``update`` / ``delete``. Org-scoped; ``delete`` un-projects agents
        (SET_NULL) rather than destroying them.
        """
        return self._resources["projects"]

    @property
    def resources(self) -> ResourcesResource:
        """Access SQL-substrate Resource CRUD: ``list`` / ``create`` /
        ``get`` / ``update`` / ``delete``. Org-scoped definitions of external
        services the client mocks at runtime (SQL / API / CUSTOM), attached to
        Datasets and Tools. ``delete`` is protected while the resource is in use.
        """
        return self._resources["resources"]

    @property
    def usage(self) -> UsageResource:
        """Access org-aggregated usage counters:
        ``client.usage.get()`` returns a read-only ``{stat_name: total}`` mapping.
        """
        return self._resources["usage"]

    @property
    def tools(self) -> ToolsResource:
        """Access the client's tool registry + mock dispatch surface.

        ``@client.tools.mockable`` decorates a function; ``client.tools.sync()``
        flushes the registry to the backend. See ``ToolsResource`` for the
        full API.
        """
        return self._resources["tools"]

    @property
    def training_modules(self) -> TrainingModulesResource:
        """Access checkpoint-backed Training Module tools.

        Use ``client.training_modules.tools()`` to discover module tool
        schemas for the active session, and ``client.training_modules.call()``
        to submit + poll a module inference as a normal tool result.
        """
        return self._resources["training_modules"]

    def _has_tools_resource(self) -> bool:
        """True when ``self.tools`` is wired up.

        ``SessionResource`` uses this to gate the auto-call to
        ``ToolsResource._init_session`` — production-mode clients that
        fail validation skip ``_resources`` setup entirely.
        """
        return "tools" in self._resources

    @property
    def experiments(self) -> ExperimentResource:
        """Access experiments resource.

        Example:
            experiment_id = client.experiments.create(
                experiment_name="My Experiment",
                description="Testing new model"
            )
        """
        return self._resources["experiments"]

    @property
    def prompts(self) -> PromptResource:
        """Access prompts resource.

        Example:
            prompt = client.prompts.get(
                prompt_name="greeting",
                variables={"name": "Alice"}
            )
        """
        return self._resources["prompts"]

    @property
    def feature_flags(self) -> FeatureFlagResource:
        """Access feature flags resource.

        Example:
            flag_value = client.feature_flags.get(
                flag_name="new_feature",
                default=False
            )
        """
        return self._resources["feature_flags"]

    @property
    def sessions(self) -> SessionResource:
        """Access sessions resource.

        Example:
            with client.sessions.create(session_name="My Session") as session:
                # Do work
                pass
        """
        return self._resources["sessions"]

    @property
    def events(self) -> EventResource:
        """Access events resource.

        Example:
            event_id = client.events.create(
                type="custom_event",
                data={"key": "value"}
            )
        """
        return self._resources["events"]

    @property
    def datasets(self) -> DatasetResource:
        """Access datasets resource.

        Example:
            dataset = client.datasets.get(dataset_id)
            client.datasets.create(name="My Dataset")
        """
        return self._resources["datasets"]

    @property
    def evals(self) -> EvalsResource:
        """Access evals resource for submitting evaluation results.

        Example:
            client.evals.emit(result=True, name="task_success")
            client.evals.emit(result=0.95, name="accuracy")
            client.evals.emit(result="excellent", name="quality")
        """
        return self._resources["evals"]

    @property
    def evosims(self) -> EvoSimsResource:
        """Access EvoSim run management: ``train`` kickoff, ``list`` /
        ``get`` runs, ``cancel``, ``iteration_instances``, and ``wait_for`` a run to
        a terminal status.

        Example:
            result = client.evosims.train("training_config.json")
        """
        return self._resources["evosims"]

    @property
    def rollout_jobs(self) -> RolloutJobsResource:
        """Claim pull-mode eval-run cases: ``claim()`` / ``aclaim()`` return ``Job`` s.

        ``lucidicai.poll`` claims and runs them for you; use this to hand cases
        to your own queue. See ``RolloutJobsResource`` for the claim timeout.
        """
        return self._resources["rollout_jobs"]

    @property
    def mock_calls(self) -> MockCallResource:
        """Access mock-call resource for fixture-backed tool dispatch.

        Used by client agents under test mode to swap real external calls
        (DB queries, API requests) for replays against pre-built fixtures.
        Resolves the active session's DatasetItem → Dataset → Resource →
        Fixture chain on the backend.

        Example:
            # In a test-mode-gated branch
            rows = client.mock_calls.create("query_sql", sql="SELECT * FROM users")

            # Sentinel-style alternative for unsupported SQL
            rows = client.mock_calls.create_or_none("query_sql", sql=user_query)
            if rows is None:
                return "I can't run that query against the test fixture."
        """
        return self._resources["mock_calls"]

    # ==================== Decorators ====================

    def event(
        self, func: Optional[Callable] = None, **decorator_kwargs
    ) -> Callable[[F], F]:
        """Create an event decorator bound to this client.

        The decorator tracks function calls as events when the current
        context belongs to this client.

        Can be used with or without parentheses:
            @client.event
            def my_function(): ...

            @client.event()
            def my_function(): ...

            @client.event(tags=["important"])
            def my_function(): ...

        Args:
            func: The function to decorate (when used without parentheses).
            **decorator_kwargs: Additional event metadata.

        Returns:
            A decorator function or decorated function.

        Example:
            @client.event
            def process_data(data):
                # Function call is tracked as an event
                return result

            @client.event(tags=["important"])
            async def async_process(data):
                # Async functions are also supported
                return result
        """
        from .sdk.decorators import event as event_decorator

        decorator = event_decorator(client=self, **decorator_kwargs)

        # If func is provided, we're being used without parentheses
        if func is not None:
            return decorator(func)

        # Otherwise, return the decorator for later application
        return decorator

    # ==================== Lifecycle ====================

    def _flush_evals(
        self,
        timeout: Optional[float] = None,
        session_id: Union[str, Iterable[str], None] = None,
    ) -> None:
        """Wait (bounded) for in-flight evals.emit() posts; never raises.

        ``timeout`` defaults to the client's ``eval_flush_timeout``. With a
        ``session_id`` (one id or several), only those sessions' posts are
        waited for.
        """
        try:
            self.evals.flush(
                self._eval_flush_timeout if timeout is None else timeout,
                session_id=session_id,
            )
        except Exception as e:
            logger.debug(f"[LucidicAI] Error flushing evals: {e}")

    async def _aflush_evals(
        self,
        timeout: Optional[float] = None,
        session_id: Union[str, Iterable[str], None] = None,
    ) -> None:
        """Async sibling of ``_flush_evals``; never raises (cancellation passes through)."""
        try:
            await self.evals.aflush(
                self._eval_flush_timeout if timeout is None else timeout,
                session_id=session_id,
            )
        except Exception as e:
            logger.debug(f"[LucidicAI] Error flushing evals: {e}")

    def close(self, eval_flush_timeout: Optional[float] = None) -> None:
        """Close the client and clean up resources.

        This waits for pending evals.emit() posts (blocking up to
        ``eval_flush_timeout`` seconds, default: the client's setting), ends
        all active sessions and unregisters from telemetry.
        """
        if eval_flush_timeout is not None:
            eval_flush_timeout = validate_flush_timeout(eval_flush_timeout)
        self._close(eval_flush_timeout)

    def _close(self, eval_flush_timeout: Optional[float], span_flush: bool = True) -> None:
        """close() past its argument check; span_flush=False when the caller already flushed."""
        logger.info(f"[LucidicAI] Closing client {self._client_id[:8]}...")

        from .telemetry.telemetry_manager import flush_spans

        # spans first, while the exporter can still route them to this client
        if span_flush:
            flush_spans()

        # deliver pending evals.emit() posts while their sessions are still open
        self._flush_evals(eval_flush_timeout)

        # Collect session IDs under lock (don't clear - let end() handle removal)
        with self._session_lock:
            session_ids = list(self._sessions.keys())

        # End sessions WITHOUT holding lock (HTTP calls can be slow)
        # end() will acquire lock and pop each session from _sessions;
        # the flush above already waited for every session's evals
        for session_id in session_ids:
            try:
                self.sessions._end(session_id, eval_flush_timeout=0, span_flush=False)
            except Exception as e:
                logger.debug(f"[LucidicAI] Error ending session on close: {e}")

        # Unregister from telemetry
        if self._providers:
            try:
                from .telemetry.telemetry_manager import get_telemetry_manager

                manager = get_telemetry_manager()
                manager.unregister_client(self._client_id)
            except Exception as e:
                logger.debug(f"[LucidicAI] Error unregistering from telemetry: {e}")

        # Unregister from shutdown manager
        try:
            shutdown_manager = get_shutdown_manager()
            shutdown_manager.unregister_client(self._client_id)
        except Exception as e:
            logger.debug(f"[LucidicAI] Error unregistering from shutdown manager: {e}")

        # Close HTTP client
        try:
            self._http.close()
        except Exception as e:
            logger.debug(f"[LucidicAI] Error closing HTTP client: {e}")

        logger.info(f"[LucidicAI] Client {self._client_id[:8]}... closed")

    async def aclose(self, eval_flush_timeout: Optional[float] = None) -> None:
        """Close the client (async version). See close()."""
        if eval_flush_timeout is not None:
            eval_flush_timeout = validate_flush_timeout(eval_flush_timeout)
        logger.info(f"[LucidicAI] Closing async client {self._client_id[:8]}...")

        from .telemetry.telemetry_manager import aflush_spans

        # flush() blocks on thread joins, so keep it off the event loop
        try:
            await aflush_spans()
            await asyncio.get_running_loop().run_in_executor(None, self._flush_evals, eval_flush_timeout)
        except Exception as e:
            # pending evals may be lost; say so where users will see it
            logger.warning(f"[LucidicAI] Flush skipped on async close: {e}")

        # Collect session IDs under lock (don't clear - let aend() handle removal)
        with self._session_lock:
            session_ids = list(self._sessions.keys())

        # End sessions WITHOUT holding lock (HTTP calls can be slow)
        # aend() will acquire lock and pop each session from _sessions;
        # the flush above already waited for every session's evals
        for session_id in session_ids:
            try:
                await self.sessions._aend(session_id, eval_flush_timeout=0, span_flush=False)
            except Exception as e:
                logger.debug(f"[LucidicAI] Error ending session on close: {e}")

        if self._providers:
            try:
                from .telemetry.telemetry_manager import get_telemetry_manager

                manager = get_telemetry_manager()
                manager.unregister_client(self._client_id)
            except Exception as e:
                logger.debug(f"[LucidicAI] Error unregistering from telemetry: {e}")

        try:
            shutdown_manager = get_shutdown_manager()
            shutdown_manager.unregister_client(self._client_id)
        except Exception as e:
            logger.debug(f"[LucidicAI] Error unregistering from shutdown manager: {e}")

        try:
            await self._http.aclose()
        except Exception as e:
            logger.debug(f"[LucidicAI] Error closing HTTP client: {e}")

        logger.info(f"[LucidicAI] Async client {self._client_id[:8]}... closed")

    def __enter__(self) -> "LucidicAI":
        """Enter context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit context manager."""
        self.close()

    async def __aenter__(self) -> "LucidicAI":
        """Enter async context manager."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit async context manager."""
        await self.aclose()

    def __repr__(self) -> str:
        return (
            f"<LucidicAI(id={self._client_id[:8]}..., "
            f"agent_id={self._config.agent_id}, "
            f"sessions={len(self._sessions)})>"
        )

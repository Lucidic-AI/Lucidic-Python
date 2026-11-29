"""Fixtures shared by the whole suite."""
import pytest

from lucidicai.telemetry import telemetry_init
from lucidicai.telemetry.telemetry_manager import get_telemetry_manager


@pytest.fixture
def restore_telemetry():
    """Undo the process-wide telemetry a ``LucidicAI(providers=[...])`` sets up.

    Instrumenting patches the provider library for the whole process, and a second
    ``instrument()`` is a no-op, so a later test that instruments the same library
    with its own tracer provider would get no spans.
    """
    manager = get_telemetry_manager()
    instrumentors = dict(telemetry_init._global_instrumentors)
    state = (manager._tracer_provider, manager._exporter, manager._context_processor, dict(manager._instrumentors))
    yield
    for name, instrumentor in list(telemetry_init._global_instrumentors.items()):
        if name not in instrumentors and instrumentor is not None:
            instrumentor.uninstrument()
    telemetry_init._global_instrumentors.clear()
    telemetry_init._global_instrumentors.update(instrumentors)
    if manager._tracer_provider is not None and manager._tracer_provider is not state[0]:
        manager._tracer_provider.shutdown()
    manager._tracer_provider, manager._exporter, manager._context_processor, manager._instrumentors = state

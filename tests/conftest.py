"""Fixtures shared by the whole suite."""
import pytest
from opentelemetry.instrumentation.openai.shared.config import Config as OpenAIConfig

from lucidicai.telemetry import telemetry_init
from lucidicai.telemetry.telemetry_manager import get_telemetry_manager


@pytest.fixture
def restore_telemetry():
    """Undo the process-wide telemetry a ``LucidicAI(providers=[...])`` sets up.

    Instrumenting patches the provider library for the whole process, and a second
    ``instrument()`` is a no-op, so a later test that instruments the same library
    with its own tracer provider would get no spans.

    Request it after the test's respx fixture: its teardown shuts down the test's
    tracer provider, which exports the last spans while the mocks are still active.
    """
    manager = get_telemetry_manager()
    instrumentors = dict(telemetry_init._global_instrumentors)
    state = (manager._tracer_provider, manager._exporter, manager._context_processor, dict(manager._instrumentors))
    # OpenAIInstrumentor(...) sets this class attribute and uninstrument() keeps it
    upload_base64_image = OpenAIConfig.upload_base64_image
    content_capture_checked = telemetry_init._content_capture_checked
    yield
    try:
        for name, instrumentor in list(telemetry_init._global_instrumentors.items()):
            if name not in instrumentors and instrumentor is not None:
                instrumentor.uninstrument()
        if manager._tracer_provider is not None and manager._tracer_provider is not state[0]:
            manager._tracer_provider.shutdown()
    finally:
        telemetry_init._global_instrumentors.clear()
        telemetry_init._global_instrumentors.update(instrumentors)
        manager._tracer_provider, manager._exporter, manager._context_processor, manager._instrumentors = state
        OpenAIConfig.upload_base64_image = upload_base64_image
        telemetry_init._content_capture_checked = content_capture_checked

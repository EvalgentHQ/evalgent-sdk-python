"""Shared fixtures: a clean OpenTelemetry and SDK per test, a fake Evalgent ingest (pytest-httpx),
and Evalgent's span exporter kept in memory."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace.export import SpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pytest_httpx import HTTPXMock

import evalgent
from evalgent import _client, _config, _tracing
from support import AGENT, INGEST, KEY, Ingest, reset_otel

_ENV = (
    "OTEL_SERVICE_NAME",
    "EVALGENT_OBS_API_KEY",
    "EVALGENT_API_KEY",  # testing's, never read
    "EVALGENT_AGENT_ID",
    "EVALGENT_AGENT_NAME",
    "EVALGENT_INGEST_URL",
    "EVALGENT_BUILD",
    "EVALGENT_ENVIRONMENT",
    "EVALGENT_END_WAIT_S",
    "EVALGENT_ENABLED",
    "EVALGENT_CAPTURE_CONTENT",
    "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT",
    "EVALGENT_TRACE",
    "EVALGENT_DEFER_UPLOAD",
    "EVALGENT_DEFER_TIMEOUT_S",
    "ENVIRONMENT",
    "SERVICE_VERSION",
)


@pytest.fixture(autouse=True)
def clean(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """No Evalgent or Pipecat settings from the shell, fast retries, temporary files in
    tmp_path, and nothing left installed afterwards (LiveKit's tracer included)."""
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_client, "_BACKOFF_S", 0.01)
    # The start-up signal only where a test asks for it (the `started` fixture): the
    # other tests count what the SDK sends.
    monkeypatch.setattr(evalgent, "_send_started", _no_start_up_signal)
    # The start-up fetch of Evalgent's instructions too (the `fetched` fixture).
    monkeypatch.setattr(evalgent, "_fetch_instructions", _no_start_up_signal)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    reset_otel()
    saved: tuple[Any, Any] | None = None
    if "livekit.agents.telemetry" in sys.modules:
        from livekit.agents.telemetry import traces
        from opentelemetry import trace

        tracer: Any = traces.tracer
        saved = (tracer._tracer_provider, tracer._tracer)
        # As at LiveKit's import: following the global provider (a proxy tracer that hasn't
        # bound itself to an earlier test's provider).
        tracer._tracer_provider = trace.get_tracer_provider()
        tracer._tracer = trace.get_tracer("livekit-agents")
    yield
    evalgent._uninstall()  # pyright: ignore[reportPrivateUsage]
    reset_otel()
    if "livekit.agents.telemetry" in sys.modules:
        from livekit.agents.telemetry import traces

        tracer = traces.tracer
        if saved is not None:
            tracer._tracer_provider, tracer._tracer = saved
    if "evalgent.livekit" in sys.modules:
        from evalgent import livekit

        livekit._announcers.clear()  # pyright: ignore[reportPrivateUsage]


def _no_start_up_signal(_state: object, _framework: object) -> None:
    return None


SEND_STARTED = evalgent._send_started  # pyright: ignore[reportPrivateUsage]
FETCH_INSTRUCTIONS = evalgent._fetch_instructions  # pyright: ignore[reportPrivateUsage]


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> None:
    """The start-up signal on, as init() sends it."""
    monkeypatch.setattr(evalgent, "_send_started", SEND_STARTED)


@pytest.fixture
def fetched(monkeypatch: pytest.MonkeyPatch) -> None:
    """The start-up fetch of Evalgent's instructions on, as init() sends it."""
    monkeypatch.setattr(evalgent, "_fetch_instructions", FETCH_INSTRUCTIONS)


@pytest.fixture
def ours(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    """Evalgent's exporter, kept in memory instead of OTLP to the ingest address."""
    exporter = InMemorySpanExporter()

    def make(_config: _config.Config) -> SpanExporter:
        return exporter

    monkeypatch.setattr(_tracing, "_exporter", make)
    return exporter


@pytest.fixture
def ingest(httpx_mock: HTTPXMock) -> Ingest:
    fake = Ingest()
    httpx_mock.add_callback(fake.handle, is_reusable=True, is_optional=True)
    return fake


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The SDK's settings in the environment, as the setup page gives them."""
    monkeypatch.setenv("EVALGENT_OBS_API_KEY", KEY)
    monkeypatch.setenv("EVALGENT_AGENT_ID", AGENT)
    monkeypatch.setenv("EVALGENT_INGEST_URL", INGEST)


@pytest.fixture
def asked(ingest: Ingest) -> None:
    """Evalgent asks for every call's setup (it asks after 3 calls), to check what's
    sent."""
    ingest.asks = True

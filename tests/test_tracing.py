"""Pipecat's spans to Evalgent without changing what the client's exporters see.
The SDK joins OpenTelemetry at the first call's worker; if the client turned Pipecat's
tracing on itself, Pipecat's spans go to its provider and to Evalgent; if not, only to Evalgent
(through the SDK's own provider). Only Pipecat's spans go to Evalgent, each named."""

from __future__ import annotations

import logging
from collections.abc import Callable

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import TraceIdRatioBased
from opentelemetry.trace import ProxyTracerProvider

import evalgent_sdk
from evalgent_sdk._pipecat import as_worker
from pc_support import build, quick
from support import AGENT, Ingest, OpaqueProvider, WrappingProvider


def _spans(worker: object) -> None:
    """One span from each of Pipecat's tracers and one of the client's own, made as the
    worker runs."""
    with as_worker(worker):
        for scope, name in (
            ("pipecat", "llm"),
            ("pipecat.turn", "turn"),
            ("acme.billing", "charge"),
        ):
            trace.get_tracer(scope).start_span(name).end()


def _names(exporter: InMemorySpanExporter) -> list[str]:
    return sorted(s.name for s in exporter.get_finished_spans())


def _setup_tracing() -> Callable[..., bool]:
    """Pipecat's setup_tracing, the function itself (untyped in Pipecat)."""
    from pipecat.utils.tracing import setup

    return vars(setup)["setup_tracing"]


def _clients_provider(**kwargs: object) -> tuple[TracerProvider, InMemorySpanExporter]:
    theirs = InMemorySpanExporter()
    provider = TracerProvider(**kwargs)  # pyright: ignore[reportArgumentType]
    provider.add_span_processor(SimpleSpanProcessor(theirs))
    trace.set_tracer_provider(provider)
    return provider, theirs


def test_tracing_forced_on_reaches_only_evalgent(
    settings: None, ours: InMemorySpanExporter
) -> None:
    """The client didn't turn Pipecat's tracing on, so its exporters see nothing new."""
    provider, theirs = _clients_provider()
    assert evalgent_sdk.init() is True
    worker = build()  # no enable_tracing from the client
    assert worker.turn_trace_observer is not None  # tracing on for Evalgent
    _spans(worker)
    assert evalgent_sdk.flush() is True
    assert trace.get_tracer_provider() is provider  # never replaced
    assert _names(theirs) == ["charge"]  # only the client's own span, as before
    assert _names(ours) == ["llm", "turn"]
    for span in ours.get_finished_spans():
        attributes = dict(span.attributes or {})
        assert attributes["evalgent.agent_id"] == AGENT
        assert attributes["deployment.environment.name"] == "production"
        assert "evalgent.agent_version" not in attributes  # no build set


def test_tracing_the_clients_own_reaches_both(settings: None, ours: InMemorySpanExporter) -> None:
    """The client turned tracing on: its exporters keep getting Pipecat's spans, and Evalgent
    gets them too (only Pipecat's)."""
    provider, theirs = _clients_provider()
    assert evalgent_sdk.init() is True
    worker = build(client_traces=True)
    _spans(worker)
    evalgent_sdk.flush()
    assert trace.get_tracer_provider() is provider
    assert _names(theirs) == ["charge", "llm", "turn"]
    assert _names(ours) == ["llm", "turn"]


def test_tracing_names_build_and_environment(
    settings: None, ours: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALGENT_BUILD", "v14")
    monkeypatch.setenv("ENVIRONMENT", "development")  # Pipecat's: staging
    assert evalgent_sdk.init() is True
    worker = build()
    _spans(worker)
    evalgent_sdk.flush()
    for span in ours.get_finished_spans():
        attributes = dict(span.attributes or {})
        assert attributes["evalgent.agent_version"] == "v14"
        assert attributes["deployment.environment.name"] == "staging"


def test_tracing_no_provider_none_set(settings: None, ours: InMemorySpanExporter) -> None:
    """With no provider anywhere, the SDK's own one carries Pipecat's spans; the global one
    stays unset for the client."""
    assert evalgent_sdk.init() is True
    worker = build()
    _spans(worker)
    evalgent_sdk.flush()
    assert isinstance(trace.get_tracer_provider(), ProxyTracerProvider)
    assert _names(ours) == ["llm", "turn"]


def test_tracing_set_up_after_init_is_the_clients(
    settings: None, ours: InMemorySpanExporter
) -> None:
    """Pipecat's setup_tracing() after init() (before the first worker) sets the client's
    provider as it always did; tracing turned on by the client then reaches both."""
    assert evalgent_sdk.init() is True
    theirs = InMemorySpanExporter()
    assert _setup_tracing()(service_name="acme-agent", exporter=theirs) is True
    provider = trace.get_tracer_provider()
    assert isinstance(provider, TracerProvider)
    worker = build(client_traces=True)
    _spans(worker)
    provider.force_flush()
    evalgent_sdk.flush()
    assert _names(theirs) == ["charge", "llm", "turn"]
    assert _names(ours) == ["llm", "turn"]


def test_tracing_pipecat_setup_before_init(settings: None, ours: InMemorySpanExporter) -> None:
    """The order the old snippet used: Pipecat's setup_tracing() first, then the SDK."""
    theirs = InMemorySpanExporter()
    _setup_tracing()(service_name="acme-agent", exporter=theirs)
    provider = trace.get_tracer_provider()
    assert isinstance(provider, TracerProvider)
    assert evalgent_sdk.init() is True
    worker = build(client_traces=True)
    _spans(worker)
    provider.force_flush()
    evalgent_sdk.flush()
    assert trace.get_tracer_provider() is provider
    assert _names(theirs) == ["charge", "llm", "turn"]
    assert _names(ours) == ["llm", "turn"]


def test_tracing_sampler_warns(
    settings: None, ours: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    """A provider that samples spans out keeps them from Evalgent too: say so."""
    _clients_provider(sampler=TraceIdRatioBased(0.1))
    assert evalgent_sdk.init() is True
    with caplog.at_level(logging.WARNING, logger="evalgent_sdk"):
        worker = build(client_traces=True)
        _spans(worker)
    assert caplog.text.count("samples spans") == 1  # once, not per span


def test_flush_sends_the_spans_held_back(settings: None, ours: InMemorySpanExporter) -> None:
    assert evalgent_sdk.init() is True
    with as_worker(build()):
        trace.get_tracer("pipecat").start_span("tts").end()
    assert ours.get_finished_spans() == ()  # batched
    assert evalgent_sdk.flush() is True
    assert _names(ours) == ["tts"]


def _conversations(exporter: InMemorySpanExporter) -> set[str]:
    return {
        str(dict(s.attributes or {}).get("conversation.id"))
        for s in exporter.get_finished_spans()
        if s.name == "conversation"
    }


async def test_tracing_decided_per_worker(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    """Each worker's spans go where its own arguments say, not where the first
    worker's did: a later call with the client's tracing on reaches the client's exporters,
    and one without it doesn't."""
    _, theirs = _clients_provider()
    assert evalgent_sdk.init() is True
    first = build(conversation_id="c-off")  # the client's tracing off for this call
    second = build(client_traces=True, conversation_id="c-on")
    await quick(second, seconds=0.1)
    await quick(first, seconds=0.1)
    evalgent_sdk.flush()
    assert _conversations(theirs) == {"c-on"}
    assert _conversations(ours) == {"c-on", "c-off"}


def test_tracing_outside_an_observed_worker_is_the_clients(
    settings: None, ours: InMemorySpanExporter
) -> None:
    """A Pipecat span made outside any observed worker (one the SDK didn't
    observe) goes to the client's provider, as without the SDK."""
    _, theirs = _clients_provider()
    assert evalgent_sdk.init() is True
    build()  # an observed worker: the routing is in place
    trace.get_tracer("pipecat").start_span("elsewhere").end()
    evalgent_sdk.flush()
    assert _names(theirs) == ["elsewhere"]
    assert _names(ours) == []


@pytest.mark.parametrize("wrapper", [WrappingProvider, OpaqueProvider], ids=["logfire", "ddtrace"])
def test_tracing_a_non_sdk_provider_keeps_its_spans(
    settings: None,
    ours: InMemorySpanExporter,
    caplog: pytest.LogCaptureFixture,
    wrapper: type[WrappingProvider] | type[OpaqueProvider],
) -> None:
    """High 1: a client provider that isn't the SDK's class (Logfire, ddtrace) keeps every
    span it had; Evalgent joins one it can reach inside, else says once it gets none."""
    theirs = InMemorySpanExporter()
    inner = TracerProvider()
    inner.add_span_processor(SimpleSpanProcessor(theirs))
    trace.set_tracer_provider(wrapper(inner))
    assert evalgent_sdk.init() is True
    with caplog.at_level(logging.WARNING, logger="evalgent_sdk"):
        worker = build(client_traces=True)
        _spans(worker)
        _spans(worker)
    evalgent_sdk.flush()
    assert _names(theirs) == ["charge", "charge", "llm", "llm", "turn", "turn"]
    if wrapper is WrappingProvider:
        assert _names(ours) == ["llm", "llm", "turn", "turn"]
    else:
        assert _names(ours) == []
        assert caplog.text.count("no traces") == 1

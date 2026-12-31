"""The frameworks' spans to Evalgent, without changing what the client's own exporters see.

Nothing happens at ``init()``: the SDK joins OpenTelemetry when the first call is observed,
so a client that sets up its tracing after ``init()`` keeps its own.

**Pipecat.** The SDK turns tracing on in every worker. If the client had turned it on itself
(``enable_tracing=True``), Pipecat's spans go where they always went, the global tracer
provider, and Evalgent's processor is added to it: the client's exporters and Evalgent's both
get them. If the client hadn't, Pipecat's tracers (instrumenting names ``pipecat``,
``pipecat.*``) are given the SDK's own provider, so the client's exporters see nothing new.
Either way only Pipecat's spans go to Evalgent.

**LiveKit.** Its tracer uses the provider the client gave ``livekit.agents.telemetry``, else the
global one; the SDK's processor joins that one. With neither, LiveKit is given the SDK's own
provider, with Evalgent's names as LiveKit's span metadata.

Every span Evalgent gets is named with the agent, its build and its environment:
the agent of the call the span runs in (``_agent.CALL``), else the service's.
A provider that samples spans out warns: Evalgent then sees only the sampled calls.

**The SDK's own spans** (the phone line) are made on a provider of their own with no
processor (``quiet``), then handed to the Evalgent processor the call's framework spans take
(``EvalgentSpans.send``): never to the client's exporters, and in the same export as those
spans or a later one, never an earlier one (Evalgent learns the call's framework from them).
"""

from __future__ import annotations

import logging
import threading
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from typing import Any, Final, Literal, cast

import certifi
import requests
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http import Compression
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace import NoOpTracerProvider, ProxyTracerProvider

from evalgent import _agent, _instructions
from evalgent._config import Config
from evalgent._privacy import Filter

__all__ = ["PIPECAT", "EvalgentSpans", "Tracing", "attributes", "is_pipecat"]

log = logging.getLogger("evalgent")

PIPECAT: Final = "pipecat"  # Pipecat's tracers: "pipecat" and "pipecat.turn"
LIVEKIT: Final = "livekit-agents"  # LiveKit's tracer
_ALWAYS_ON: Final = ("AlwaysOnSampler", "ParentBased{root:AlwaysOnSampler")
EXPORT_TIMEOUT_S: Final = 3.0  # one export to Evalgent, its retries included
_EXPORTER_HEADERS: Final = frozenset({"content-type", "user-agent"})  # the OTLP exporter's own

Scope = Callable[[str], bool]
# A Pipecat worker's route: "own" (the SDK's provider: the client hadn't turned tracing on), "shared"
# (the client's and Evalgent's); set while an observed worker is built and runs.
Route = Literal["own", "shared"]
ROUTE: ContextVar[Route | None] = ContextVar("evalgent_pipecat_route", default=None)


def is_pipecat(name: str) -> bool:
    return name == PIPECAT or name.startswith(PIPECAT + ".")


def is_livekit(name: str) -> bool:
    return name == LIVEKIT


def any_scope(_name: str) -> bool:
    return True


class _Watched(SpanExporter):
    """An exporter whose failures are remembered until the next flush asks. With a
    privacy filter, each batch is filtered (content stripped, the client's hook) on the
    exporter's own thread just before it is sent: never the spans the client's exporters get."""

    def __init__(self, inner: SpanExporter, privacy: Filter | None = None) -> None:
        self._inner = inner
        self._privacy = privacy
        self._failed = False

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            if self._privacy is not None:
                spans = self._privacy.spans(spans)
            result = self._inner.export(spans)
        except Exception:
            self._failed = True
            raise
        if result is not SpanExportResult.SUCCESS:
            self._failed = True
        return result

    def failed(self) -> bool:
        failed, self._failed = self._failed, False
        return failed

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self._inner.force_flush(timeout_millis)


def _in_time(work: Callable[[], bool], deadline: float) -> bool:
    """``work()`` on a daemon thread, waited for until ``deadline`` (``time.monotonic()``):
    OpenTelemetry's flush and shutdown don't keep their timeouts. False when it didn't
    finish in time, failed, or said False."""
    done: list[bool] = []

    def run() -> None:
        try:
            done.append(bool(work()))
        except Exception:
            done.append(False)

    thread = threading.Thread(target=run, name="evalgent-flush", daemon=True)
    thread.start()
    thread.join(max(0.0, deadline - time.monotonic()))
    return bool(done) and done[0]


_DROPPED_MAX: Final = 10_000  # spans of calls not sent, open at once (the oldest forgotten)


def _paused(span: ReadableSpan) -> bool:
    """Whether Evalgent paused the agent this span is for (``pause_agent``)."""
    if not _instructions.STORE.restricts_spans():
        return False
    agent: object = (span.attributes or {}).get("evalgent.agent_id")
    return _instructions.STORE.paused(agent if isinstance(agent, str) else None)


class EvalgentSpans(SpanProcessor):
    """Names one framework's spans and sends them, batched, to Evalgent. A span of a call not
    sent (``_agent.KEPT``: Evalgent paused its agent, or sampled it out, when it started) or of
    an agent paused when it ends goes nowhere."""

    def __init__(
        self,
        exporter: SpanExporter,
        names: Mapping[str, str],
        scope: Scope,
        stamp: Callable[[Span], None] | None = None,
        privacy: Filter | None = None,
    ) -> None:
        self._exporter = _Watched(exporter, privacy)
        self._batch = BatchSpanProcessor(self._exporter)
        self._names = dict(names)
        self._scope = scope
        self._stamp = stamp
        self._lock = threading.Lock()
        self._dropped: dict[int, None] = {}  # span IDs of calls not sent, oldest first

    def failed(self) -> bool:
        """Whether an export failed since the last time this was asked."""
        return self._exporter.failed()

    @property
    def names(self) -> dict[str, str]:
        """Evalgent's names this processor puts on each span (the agent, build, environment)."""
        return dict(self._names)

    def send(self, span: ReadableSpan) -> None:
        """One of the SDK's own spans, ended (named already): queued after the spans this
        processor has already been handed, so exported with them or after them."""
        if not _paused(span):
            self._batch.on_end(span)

    def _ours(self, span: ReadableSpan) -> bool:
        found = span.instrumentation_scope
        return found is not None and self._scope(found.name)

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        if self._ours(span):
            span.set_attributes(self._names)
            agent = _agent.CALL.get()
            if agent:  # the agent of the call this span runs in, over the service's
                span.set_attribute("evalgent.agent_id", agent)
            if self._stamp is not None:
                self._stamp(span)
            if not _agent.KEPT.get() and span.context is not None:
                with self._lock:
                    self._dropped[span.context.span_id] = None
                    while len(self._dropped) > _DROPPED_MAX:
                        del self._dropped[next(iter(self._dropped))]

    def on_end(self, span: ReadableSpan) -> None:
        if not self._ours(span):
            return
        context = span.context
        if context is not None and self._dropped:
            with self._lock:
                if context.span_id in self._dropped:
                    del self._dropped[context.span_id]
                    return
        if not _paused(span):
            self._batch.on_end(span)

    def shutdown(self) -> None:
        self._batch.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self._batch.force_flush(timeout_millis)


class _Stamp(SpanProcessor):
    """Stamps one framework's spans as they start, and does nothing else (the provider's own
    processors send them)."""

    def __init__(self, scope: Scope, stamp: Callable[[Span], None]) -> None:
        self._scope = scope
        self._stamp = stamp

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        found = span.instrumentation_scope
        if found is not None and self._scope(found.name):
            self._stamp(span)

    def on_end(self, span: ReadableSpan) -> None:
        return None

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


def attributes(config: Config) -> dict[str, str]:
    """On every span Evalgent gets. Always the environment: Pipecat's ``setup_tracing()`` puts
    ``deployment.environment`` on the resource, ``development`` unless ``ENVIRONMENT`` is set,
    and a span's own ``deployment.environment.name`` comes first."""
    out = {"evalgent.agent_id": config.agent_id, "deployment.environment.name": config.environment}
    if config.build:
        out["evalgent.agent_version"] = config.build
    return out


def _exporter(config: Config) -> SpanExporter:
    # The headers given here replace OTEL_EXPORTER_OTLP_HEADERS: the client's own collector's
    # credentials never come to Evalgent, and Evalgent's key never goes to it.
    # Everything else is given too, so the client's OTEL_EXPORTER_OTLP_* settings (its own
    # collector's CA, timeout, compression, credential provider) aren't read.
    authorization = f"Bearer {config.api_key}"
    session = requests.Session()
    exporter = OTLPSpanExporter(
        endpoint=f"{config.ingest_url}/v1/traces",
        headers={"authorization": authorization},
        certificate_file=certifi.where(),
        timeout=EXPORT_TIMEOUT_S,  # retries included: a flush at exit can't wait 10 s
        compression=Compression.NoCompression,
        session=session,
    )
    # The client's mutual-TLS certificate (OTEL_EXPORTER_OTLP_CLIENT_*), which the exporter
    # reads when none is given, isn't Evalgent's: none is sent. Up to OpenTelemetry 1.45.2 the
    # exporter keeps it on itself; from 1.45.3 on the session it was given.
    for name in ("_client_cert", "_client_certificate_file", "_client_key_file"):
        if hasattr(exporter, name):
            setattr(exporter, name, None)
    session.cert = None
    session.verify = certifi.where()
    # From 1.45.3 the exporter adds the client's OTEL_EXPORTER_OTLP_HEADERS to the headers given
    # (before, given headers replaced them): only the exporter's own and Evalgent's key are kept.
    client: Any = getattr(exporter, "_client", None)
    headers: Any = getattr(client, "_headers", None)
    if isinstance(headers, dict):
        given = cast("dict[str, str]", headers)
        kept = {key: value for key, value in given.items() if key.lower() in _EXPORTER_HEADERS}
        kept["authorization"] = authorization
        client._headers = kept
    return exporter


def _samples(provider: TracerProvider) -> bool:
    sampler: Any = getattr(provider, "sampler", None)
    try:
        description = str(sampler.get_description()) if sampler is not None else "AlwaysOnSampler"
    except Exception:
        return False
    return not description.startswith(_ALWAYS_ON)


def unset(provider: object) -> bool:
    """No provider of the client's: OpenTelemetry's proxy (none set yet) or its no-op one."""
    return isinstance(provider, ProxyTracerProvider | NoOpTracerProvider)


def sdk_provider(provider: object) -> TracerProvider | None:
    """The SDK provider a client's provider is, or wraps as ``.provider`` (Logfire's does);
    None for one the SDK can't reach (ddtrace's)."""
    for _ in range(3):  # a wrapper of a wrapper
        if isinstance(provider, TracerProvider):
            return provider
        inner: object = getattr(provider, "provider", None)
        if inner is None or inner is provider:
            return None
        provider = inner
    return None


class Tracing:
    """The SDK's processors and its own provider, made when first needed."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._own: TracerProvider | None = None
        self._own_spans: EvalgentSpans | None = None  # the processor on the SDK's own provider
        self._quiet: TracerProvider | None = None
        self._processors: list[EvalgentSpans] = []
        self._joined: weakref.WeakKeyDictionary[TracerProvider, set[str]] = (
            weakref.WeakKeyDictionary()
        )
        # The processor joined to a client's provider, per framework.
        self._joined_spans: weakref.WeakKeyDictionary[TracerProvider, dict[str, EvalgentSpans]] = (
            weakref.WeakKeyDictionary()
        )
        self._get_tracer: Callable[..., trace.Tracer] | None = None
        self._said_none = False

    # The providers.
    def own(self) -> TracerProvider:
        """The SDK's own provider (never the global one): only Evalgent's processor on it."""
        with self._lock:
            if self._own is None:
                self._own = TracerProvider(
                    resource=Resource.create({"service.name": self.config.agent_id}),
                    shutdown_on_exit=False,  # the exit flush shuts it down, in its budget
                )
                self._own_spans = self._add(self._own, any_scope)
            return self._own

    def quiet(self) -> TracerProvider:
        """Where the SDK makes its own spans: a provider with no processor (nothing sees a span
        until it is handed to an Evalgent processor, ``EvalgentSpans.send``), sampling all."""
        with self._lock:
            if self._quiet is None:
                self._quiet = TracerProvider(
                    sampler=ALWAYS_ON,  # never the client's OTEL_TRACES_SAMPLER
                    resource=Resource.create({"service.name": self.config.agent_id}),
                    shutdown_on_exit=False,
                )
            return self._quiet

    def spans_for(self, provider: object | None, framework: str) -> EvalgentSpans:
        """The Evalgent processor a framework's spans take: the one joined to ``provider`` (the
        client's, or a wrapper of it), else the SDK's own provider's."""
        found = sdk_provider(provider) if provider is not None else None
        with self._lock:
            joined = self._joined_spans.get(found) if found is not None else None
            if joined is not None and framework in joined:
                return joined[framework]
        self.own()
        if self._own_spans is None:  # never: it is made with the SDK's own provider
            raise RuntimeError("the SDK's own provider has no Evalgent processor")
        return self._own_spans

    def pipecat_spans(self, route: Route | None) -> EvalgentSpans:
        """The Evalgent processor a Pipecat worker's spans take, by its route."""
        if route == "shared":
            current = trace.get_tracer_provider()
            if not unset(current):
                return self.spans_for(current, PIPECAT)
        return self.spans_for(None, PIPECAT)

    def join(
        self,
        provider: TracerProvider,
        framework: str,
        scope: Scope,
        stamp: Callable[[Span], None] | None = None,
    ) -> None:
        """Evalgent's processor for one framework's spans on the client's provider (once)."""
        with self._lock:
            if provider is self._own or not self.first(provider, framework):
                return
            if _samples(provider):
                log.warning(
                    "evalgent: the tracer provider samples spans; Evalgent gets only the "
                    "sampled calls' traces (calls, details and recordings are unaffected)"
                )
            spans = self._add(provider, scope, stamp)
            self._joined_spans.setdefault(provider, {})[framework] = spans

    def stamp(self, provider: TracerProvider, scope: Scope, stamp: Callable[[Span], None]) -> None:
        """Stamp one framework's spans on a provider (the SDK's own, where the framework
        doesn't name them itself); the stamp never raises."""
        provider.add_span_processor(_Stamp(scope, stamp))

    def _add(
        self, provider: TracerProvider, scope: Scope, stamp: Callable[[Span], None] | None = None
    ) -> EvalgentSpans:
        spans = EvalgentSpans(
            _exporter(self.config),
            attributes(self.config),
            scope,
            stamp,
            Filter(self.config),
        )
        provider.add_span_processor(spans)
        self._processors.append(spans)
        return spans

    # Pipecat.
    def route_pipecat(self) -> None:
        """At the first observed worker: Pipecat's tracers are given out by ``ROUTE``, the
        route of the worker they're asked for in."""
        with self._lock:
            if self._get_tracer is not None:
                return
            original = trace.get_tracer
            self._get_tracer = original

            def get_tracer(name: str, *args: Any, **kwargs: Any) -> trace.Tracer:
                given = kwargs.get("tracer_provider", args[1] if len(args) > 1 else None)
                if given is not None or not is_pipecat(name):
                    return original(name, *args, **kwargs)
                provider = self.pipecat_provider(ROUTE.get())
                if provider is None:  # the client's provider, as it always was
                    return original(name, *args, **kwargs)
                version = kwargs.get("instrumenting_library_version", args[0] if args else None)
                schema = kwargs.get("schema_url", args[2] if len(args) > 2 else None)
                extra = kwargs.get("attributes", args[3] if len(args) > 3 else None)
                return provider.get_tracer(name, version, schema, extra)

            setattr(trace, "get_tracer", get_tracer)  # noqa: B010

    def pipecat_provider(self, route: Route | None) -> TracerProvider | None:
        """Where a worker's Pipecat tracers go: the SDK's own provider, or None for the
        client's: outside an observed worker (as without the SDK), or for a worker the client
        turned tracing on for, when the client has a provider (it keeps every span)."""
        if route is None:
            return None
        if route == "shared":
            current = trace.get_tracer_provider()
            if not unset(current):
                self.join_reachable(current, PIPECAT, is_pipecat)
                return None
        return self.own()

    def join_reachable(
        self,
        provider: object,
        framework: str,
        scope: Scope,
        stamp: Callable[[Span], None] | None = None,
    ) -> bool:
        """Join the client's provider where its SDK provider can be reached (it is one, or
        wraps one as ``.provider``, as Logfire's does); else leave it alone and say, once, that
        Evalgent gets no traces from this process. Never takes the client's spans."""
        found = sdk_provider(provider)
        if found is not None:
            self.join(found, framework, scope, stamp)
            return True
        with self._lock:
            if not self._said_none:
                self._said_none = True
                log.warning(
                    "evalgent: the tracer provider set (%s) isn't one Evalgent can join; "
                    "Evalgent gets no traces from this process (calls, details, recordings "
                    "and the phone line are unaffected)",
                    type(provider).__name__,
                )
        return False

    def first(self, provider: TracerProvider, framework: str) -> bool:
        """True the first time a framework is given this provider (then it's marked)."""
        with self._lock:
            done = self._joined.setdefault(provider, set())
            if framework in done:
                return False
            done.add(framework)
            return True

    # Flush and undo.
    def flush(self, timeout_s: float) -> bool:
        """Send the spans held back, all processors at once, within ``timeout_s``; False when
        one didn't finish in time or an export failed since the last flush."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        processors = list(self._processors)
        results: list[bool] = []

        def flush_one(processor: EvalgentSpans) -> None:
            results.append(_in_time(processor.force_flush, deadline))

        threads = [
            threading.Thread(target=flush_one, args=(p,), name="evalgent-flush", daemon=True)
            for p in processors
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(max(0.0, deadline - time.monotonic()) + 0.05)
        failed = [p.failed() for p in processors]  # read (and cleared) for every processor
        return len(results) == len(processors) and all(results) and not any(failed)

    def shutdown(self, timeout_s: float) -> bool:
        """The SDK's own provider shut down within ``timeout_s`` (the exit flush)."""
        own = self._own
        if own is None:
            return True

        def shutdown() -> bool:
            own.shutdown()
            return True

        return _in_time(shutdown, time.monotonic() + max(0.0, timeout_s))

    def uninstall(self) -> None:
        """Undo the tracer routing (tests); processors stay (OpenTelemetry can't remove them)."""
        with self._lock:
            if self._get_tracer is not None:
                setattr(trace, "get_tracer", self._get_tracer)  # noqa: B010
                self._get_tracer = None

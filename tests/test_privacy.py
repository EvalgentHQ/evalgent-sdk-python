"""Privacy and consent: the kill switch, content capture, the redact hook, the tracing switch
(and a client's own enable_tracing=False), joining a provider the client already set, and
consent-deferred, discarded and aborted recordings, on Pipecat and LiveKit."""

from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import evalgent_sdk
from evalgent_sdk import _config, _pipecat, _privacy
from evalgent_sdk._pipecat import as_worker
from evalgent_sdk._setup import Setup, Tool
from lk_support import ROOM_SID, WeatherAgent, job, one_turn, phone_call, run, session_for
from pc_support import CALL_ID, PROMPT, build, quick
from support import AGENT, KEY, Ingest

RECORDING = f"/v1/calls/{CALL_ID}/recording"
LK_RECORDING = f"/v1/calls/{ROOM_SID}/recording"
CONTENT = {
    "transcript": "my card is 4111",
    "input": '[{"role": "user", "content": "hi"}]',
    "output": "Hello!",
    "text": "Hello!",
    "gen_ai.system_instructions": PROMPT,
    "gen_ai.input.messages": "[]",
    "gen_ai.output.messages": "[]",
    "tool.arguments": '{"city": "Paris"}',
    "tool.result": '{"conditions": "sunny"}',
    "lk.pii.user_transcript": "my card is 4111",
    "lk.pii.function_tool.arguments": "{}",
    "gen_ai.prompt.0.content": "hi",
}
KEPT = {
    "gen_ai.request.model": "gpt-4o-mini",
    "gen_ai.usage.input_tokens": 120,
    "gen_ai.usage.output_tokens": 18,
    "metrics.ttfb": 0.2,
    "tool.function_name": "get_weather",
    "turn.number": 1,
}


def _leftovers(tmp_path: Path) -> list[Path]:
    return sorted(tmp_path.glob("evalgent-*"))


def _clients_provider() -> tuple[TracerProvider, InMemorySpanExporter]:
    theirs = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(theirs))
    trace.set_tracer_provider(provider)
    return provider, theirs


def _llm_span(worker: object) -> None:
    """One Pipecat LLM span with content and its measurements, with an event, as the worker
    runs."""
    with as_worker(worker):
        span = trace.get_tracer("pipecat").start_span("llm", attributes={**CONTENT, **KEPT})
        span.add_event("generation", {"output": "Hello!", "gen_ai.usage.output_tokens": 18})
        span.end()


def _attributes(exporter: InMemorySpanExporter, name: str) -> dict[str, Any]:
    span = next(s for s in exporter.get_finished_spans() if s.name == name)
    return dict(span.attributes or {})


# ----------------------------------------------------------------------------- the kill switch


@pytest.mark.parametrize("how", ["env", "arg"])
async def test_privacy_kill_switch_is_a_no_op(
    settings: None,
    ours: InMemorySpanExporter,
    ingest: Ingest,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
    how: str,
) -> None:
    caplog.set_level(logging.DEBUG, logger="evalgent_sdk")
    worker_class: Any = _pipecat_worker_class()
    before = worker_class.__init__
    if how == "env":
        monkeypatch.setenv("EVALGENT_ENABLED", "false")
        assert evalgent_sdk.init() is False
    else:
        assert evalgent_sdk.init(enabled=False) is False
    assert evalgent_sdk._state is None  # pyright: ignore[reportPrivateUsage]
    assert worker_class.__init__ is before  # nothing patched
    assert not any(t.name == "evalgent-sdk" for t in threading.enumerate())
    worker = build()
    assert getattr(worker, _pipecat.CALL, None) is None
    assert worker.turn_trace_observer is None  # Pipecat's tracing left as the client gave it
    await quick(worker)
    assert ingest.sent == []  # nothing sent
    assert ours.get_finished_spans() == ()
    assert _leftovers(tmp_path) == []
    records = [r for r in caplog.records if r.name == "evalgent_sdk"]
    assert [(r.levelno, "disabled" in r.getMessage()) for r in records] == [(logging.INFO, True)]


async def test_privacy_kill_switch_livekit_observe_is_quiet(
    settings: None, ingest: Ingest, caplog: pytest.LogCaptureFixture
) -> None:
    from evalgent_sdk import livekit as evalgent_livekit

    assert evalgent_sdk.init(enabled=False) is False
    caplog.clear()
    assert evalgent_livekit.observe(job(), session_for(one_turn())) is False
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
    assert ingest.sent == []


def test_privacy_kill_switch_malformed_stays_off(
    settings: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("EVALGENT_ENABLED", "maybe")
    assert evalgent_sdk.init() is False
    assert "EVALGENT_ENABLED is true or false" in caplog.text
    assert evalgent_sdk._state is None  # pyright: ignore[reportPrivateUsage]


def test_privacy_enabled_true_starts(settings: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVALGENT_ENABLED", "true")
    assert evalgent_sdk.init() is True


def _pipecat_worker_class() -> type:
    from pipecat.pipeline.worker import PipelineWorker

    return PipelineWorker


# ----------------------------------------------------------------------------- the settings


def test_privacy_defaults(settings: None) -> None:
    config = _config.load()
    assert config.capture_content is True  # the founder's decision pending: content on
    assert config.redact is None
    assert config.trace is True
    assert config.record is True
    assert config.defer_upload is False
    assert config.defer_timeout_s == 30.0


@pytest.mark.parametrize(
    ("ours", "otel", "expected"),
    [
        ("false", None, False),
        ("0", None, False),
        ("true", "false", True),  # ours first
        (None, "false", False),  # OpenTelemetry's GenAI switch honoured when ours isn't set
        (None, "true", True),
        (None, None, True),
    ],
)
def test_privacy_capture_content_from_the_environment(
    settings: None,
    monkeypatch: pytest.MonkeyPatch,
    ours: str | None,
    otel: str | None,
    expected: bool,
) -> None:
    for name, value in (
        ("EVALGENT_CAPTURE_CONTENT", ours),
        ("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", otel),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert _config.load().capture_content is expected


def test_privacy_arguments_over_the_environment(
    settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALGENT_CAPTURE_CONTENT", "false")
    monkeypatch.setenv("EVALGENT_DEFER_UPLOAD", "false")
    monkeypatch.setenv("EVALGENT_TRACE", "off")
    config = _config.load(capture_content=True, defer_upload=True)
    assert (config.capture_content, config.defer_upload, config.trace) == (True, True, False)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("EVALGENT_CAPTURE_CONTENT", "nope", "EVALGENT_CAPTURE_CONTENT is true or false"),
        ("EVALGENT_DEFER_UPLOAD", "2", "EVALGENT_DEFER_UPLOAD is true or false"),
        ("EVALGENT_DEFER_TIMEOUT_S", "soon", "EVALGENT_DEFER_TIMEOUT_S is a number"),
        ("EVALGENT_DEFER_TIMEOUT_S", "7200", "EVALGENT_DEFER_TIMEOUT_S is 0 to 3600"),
    ],
)
def test_privacy_malformed_settings_refused(
    settings: None, monkeypatch: pytest.MonkeyPatch, name: str, value: str, message: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(_config.ConfigError, match=message):
        _config.load()


def test_privacy_redact_must_be_callable(settings: None) -> None:
    with pytest.raises(_config.ConfigError, match="redact"):
        _config.load(redact="no")  # pyright: ignore[reportArgumentType]


# ----------------------------------------------------------------------------- content


def _config_with(**kwargs: Any) -> _config.Config:
    return _config.Config(api_key=KEY, agent_id=AGENT, ingest_url="http://x.localhost", **kwargs)


def test_privacy_filter_strips_content_keeps_measurements() -> None:
    out = _privacy.Filter(_config_with(capture_content=False)).attributes(
        {**CONTENT, **KEPT, "evalgent.call_id": "c1", "lk.pii.room_name": "r", "user_id": "u"}
    )
    assert out == {**KEPT, "evalgent.call_id": "c1"}


def test_privacy_filter_off_by_default_sends_spans_as_they_are() -> None:
    assert _privacy.Filter(_config_with()).active is False


def test_privacy_capture_content_false_strips_evalgents_copy_only(
    settings: None, ours: InMemorySpanExporter
) -> None:
    """The client's own exporters (a provider it set before init()) still get everything;
    Evalgent's copy has no content, its measurements and events kept, the provider not
    replaced."""
    provider, theirs = _clients_provider()
    assert evalgent_sdk.init(capture_content=False) is True
    worker = build(client_traces=True)
    _llm_span(worker)
    assert evalgent_sdk.flush() is True
    assert trace.get_tracer_provider() is provider  # joined, never replaced
    assert _attributes(theirs, "llm").items() >= {**CONTENT, **KEPT}.items()
    sent = _attributes(ours, "llm")
    assert not set(CONTENT) & set(sent)
    assert sent.items() >= KEPT.items()
    assert sent["evalgent.agent_id"] == AGENT
    span = next(s for s in ours.get_finished_spans() if s.name == "llm")
    assert [(e.name, dict(e.attributes or {})) for e in span.events] == [
        ("generation", {"gen_ai.usage.output_tokens": 18})
    ]


def test_privacy_capture_content_true_sends_content(
    settings: None, ours: InMemorySpanExporter
) -> None:
    assert evalgent_sdk.init() is True
    _llm_span(build())
    evalgent_sdk.flush()
    assert _attributes(ours, "llm").items() >= CONTENT.items()


async def test_privacy_capture_content_false_on_a_real_pipecat_call(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    """Pipecat's own spans (a turn with a tool call): no content attribute reaches Evalgent;
    model, token counts and timings do."""
    from pc_support import one_turn as pc_one_turn

    assert evalgent_sdk.init(capture_content=False) is True
    await pc_one_turn(build())
    evalgent_sdk.flush()
    spans = ours.get_finished_spans()
    assert {"turn", "llm", "tts", "stt"} <= {s.name for s in spans}
    for span in spans:
        names = set(span.attributes or {})
        assert not {n for n in names if _privacy.is_content(n)}, span.name
    llm = _attributes(ours, "llm")
    assert llm["gen_ai.request.model"] == "gpt-4o-mini"
    assert "gen_ai.usage.input_tokens" in llm


async def test_privacy_capture_content_false_on_livekit(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    assert evalgent_sdk.init(capture_content=False) is True
    await run(job(), session_for(one_turn()), WeatherAgent())
    evalgent_sdk.flush()
    spans = ours.get_finished_spans()
    assert spans
    for span in spans:
        for name in span.attributes or {}:
            assert not _privacy.is_content(name), (span.name, name)
        for event in span.events:
            for name in event.attributes or {}:
                assert not _privacy.is_content(name), (span.name, event.name, name)


# ----------------------------------------------------------------------------- redact


def test_privacy_redact_hook_on_every_attribute(settings: None, ours: InMemorySpanExporter) -> None:
    seen: list[str] = []

    def redact(name: str, value: Any) -> Any:
        seen.append(name)
        if name == "transcript":
            return "[redacted]"
        if name == "tool.arguments":
            return None  # dropped
        return value

    assert evalgent_sdk.init(redact=redact) is True
    _llm_span(build())
    evalgent_sdk.flush()
    sent = _attributes(ours, "llm")
    assert sent["transcript"] == "[redacted]"
    assert "tool.arguments" not in sent
    assert sent["gen_ai.request.model"] == "gpt-4o-mini"
    assert sent["evalgent.agent_id"] == AGENT  # Evalgent's own names: never given to the hook
    assert not any(name.startswith("evalgent.") for name in seen)
    assert "output" in seen  # the event's attributes too


def test_privacy_redact_hook_failing_drops_and_warns_once(
    settings: None, ours: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    def redact(name: str, value: Any) -> Any:
        if name in ("transcript", "output"):
            raise ValueError("boom")
        if name == "text":
            return {"not": "an attribute value"}
        return value

    assert evalgent_sdk.init(redact=redact) is True
    _llm_span(build())
    _llm_span(build())
    assert evalgent_sdk.flush() is True  # the export went: nothing raised
    for span in ours.get_finished_spans():
        attributes = dict(span.attributes or {})
        assert not {"transcript", "output", "text"} & set(attributes)
        assert attributes["gen_ai.request.model"] == "gpt-4o-mini"
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    # one warning per processor's hook for failures, whatever the number of attributes
    assert len([w for w in warnings if "redact() failed" in w.getMessage()]) == 1
    assert "boom" not in caplog.text  # never the exception's text


def test_privacy_redact_hook_with_capture_content_false_sees_no_content(
    settings: None, ours: InMemorySpanExporter
) -> None:
    seen: list[str] = []

    def redact(name: str, value: Any) -> Any:
        seen.append(name)
        return value

    assert evalgent_sdk.init(redact=redact, capture_content=False) is True
    _llm_span(build())
    evalgent_sdk.flush()
    assert not set(CONTENT) & set(seen)


# ----------------------------------------------------------------------------- markers

MARKERS = (
    _privacy.CONTENT_WITHHELD,
    _privacy.REDACTED,
    _privacy.REDACTED_KEYS,
    _privacy.RECORDING,
)


def test_privacy_marker_content_withheld(settings: None, ours: InMemorySpanExporter) -> None:
    """capture_content=False: every span Evalgent gets says its content was withheld, the
    client's own exporters see no marker."""
    _provider, theirs = _clients_provider()
    assert evalgent_sdk.init(capture_content=False) is True
    _llm_span(build(client_traces=True))
    evalgent_sdk.flush()
    sent = _attributes(ours, "llm")
    assert sent[_privacy.CONTENT_WITHHELD] is True
    assert _privacy.REDACTED not in sent
    assert _privacy.RECORDING not in sent
    assert not set(MARKERS) & set(_attributes(theirs, "llm"))


def test_privacy_marker_redacted_names_only(settings: None, ours: InMemorySpanExporter) -> None:
    """The hook changed or dropped attributes (on the span or its events): their names,
    sorted, never their values; one it left alone isn't named."""

    def redact(name: str, value: Any) -> Any:
        if name == "transcript":
            return "[redacted]"
        if name in ("tool.arguments", "output"):
            return None
        return value

    assert evalgent_sdk.init(redact=redact) is True
    _llm_span(build())
    evalgent_sdk.flush()
    sent = _attributes(ours, "llm")
    assert sent[_privacy.REDACTED] is True
    assert sent[_privacy.REDACTED_KEYS] == ("output", "tool.arguments", "transcript")
    assert _privacy.CONTENT_WITHHELD not in sent
    assert "4111" not in repr(sent[_privacy.REDACTED_KEYS])


def test_privacy_marker_redact_that_changes_nothing_marks_nothing(
    settings: None, ours: InMemorySpanExporter
) -> None:
    def keep(_name: str, value: Any) -> Any:
        return value

    assert evalgent_sdk.init(redact=keep) is True
    _llm_span(build())
    evalgent_sdk.flush()
    assert not set(MARKERS) & set(_attributes(ours, "llm"))


def _drop(_name: str, _value: Any) -> None:
    return None


def _yes(_call: str) -> bool:
    return True


def test_privacy_marker_redacted_keys_capped() -> None:
    flt = _privacy.Filter(_config_with(redact=_drop))
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    span = provider.get_tracer("t").start_span(
        "s", attributes={f"k{i:03d}" + "x" * 200: i for i in range(50)}
    )
    span.end()
    out = dict(flt.span(exporter.get_finished_spans()[0]).attributes or {})
    keys = out[_privacy.REDACTED_KEYS]
    assert isinstance(keys, tuple)
    keys = [str(k) for k in keys]  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    assert len(keys) == _privacy.REDACTED_KEYS_MAX
    assert all(len(k) <= 100 for k in keys)
    assert keys == sorted(keys)


def test_privacy_marker_recording_off(settings: None, ours: InMemorySpanExporter) -> None:
    """record=False: the spans say the recording is off by the customer's choice."""
    assert evalgent_sdk.init(record=False) is True
    _llm_span(build())
    evalgent_sdk.flush()
    sent = _attributes(ours, "llm")
    assert sent[_privacy.RECORDING] == _privacy.RECORDING_OFF
    assert sent["transcript"] == CONTENT["transcript"]  # content still goes
    assert _privacy.CONTENT_WITHHELD not in sent


def test_privacy_no_marker_by_default(settings: None, ours: InMemorySpanExporter) -> None:
    assert evalgent_sdk.init() is True
    _llm_span(build())
    evalgent_sdk.flush()
    assert not set(MARKERS) & set(_attributes(ours, "llm"))
    assert _privacy.Filter(_config_with(record=_yes)).active is False


def test_privacy_redact_on_the_announced_setup() -> None:
    def redact(name: str, value: Any) -> Any:
        if name == "setup.prompt":
            return value.replace("4111", "[card]")
        if name == "setup.tool.parameters":
            return None
        return value

    setup = Setup(
        "pipecat",
        prompt="Customer card 4111.",
        tools=(Tool("lookup", "Look up 4111", {"type": "object"}),),
    )
    out = _privacy.redacted_setup(setup, _config_with(redact=redact))
    assert out.prompt == "Customer card [card]."
    assert out.tools[0].parameters is None
    assert out.tools[0].description == "Look up 4111"
    assert out.fingerprint != setup.fingerprint  # taken from what is sent


def test_privacy_redact_failing_on_the_setup_drops_the_prompt() -> None:
    def redact(name: str, value: Any) -> Any:
        raise RuntimeError

    setup = Setup("pipecat", prompt="secret", tools=(Tool("t", "d", {"type": "object"}),))
    out = _privacy.redacted_setup(setup, _config_with(redact=redact))
    assert out.prompt is None
    assert (out.tools[0].description, out.tools[0].parameters) == (None, None)


async def test_privacy_redact_on_a_pipecat_announcement(
    settings: None, ours: InMemorySpanExporter, asked: None, ingest: Ingest
) -> None:
    def redact(name: str, value: Any) -> Any:
        return "[prompt]" if name == "setup.prompt" else value

    assert evalgent_sdk.init(redact=redact) is True
    await quick(build())
    announcement = next(s for s in ingest.sent if s.path.endswith("/announcements")).json()
    details = ingest.to("/v1/calls")[0].json()
    assert announcement["setup"]["prompt"] == "[prompt]"
    assert PROMPT not in str(announcement)
    assert details["setup_id"] == announcement["setup_id"]  # the same setup everywhere


# ----------------------------------------------------------------------------- tracing


async def test_privacy_trace_false_sends_no_spans_and_leaves_pipecat_alone(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    assert evalgent_sdk.init(trace=False) is True
    worker = build()
    assert worker.turn_trace_observer is None  # not turned on
    await quick(worker)
    evalgent_sdk.flush()
    assert ours.get_finished_spans() == ()  # not even the phone line
    assert ingest.to("/v1/calls")  # the call's details and recording still go
    assert ingest.to(RECORDING)


def test_privacy_trace_false_keeps_the_clients_own_tracing(
    settings: None, ours: InMemorySpanExporter
) -> None:
    _provider, theirs = _clients_provider()
    assert evalgent_sdk.init(trace=False) is True
    worker = build(client_traces=True)
    assert worker.turn_trace_observer is not None
    _llm_span(worker)
    evalgent_sdk.flush()
    assert [s.name for s in theirs.get_finished_spans()] == ["llm"]
    assert ours.get_finished_spans() == ()


async def test_privacy_clients_enable_tracing_false_is_kept(
    settings: None,
    ours: InMemorySpanExporter,
    ingest: Ingest,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="evalgent_sdk")
    assert evalgent_sdk.init() is True
    worker = build(enable_tracing=False)
    assert worker.turn_trace_observer is None  # the client's choice, not overridden
    assert "enable_tracing=False given" in caplog.text
    await quick(worker)
    evalgent_sdk.flush()
    assert {s.name for s in ours.get_finished_spans()} <= {"evalgent.phone_line"}
    assert ingest.to("/v1/calls")


async def test_privacy_trace_false_on_livekit(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    assert evalgent_sdk.init(trace=False) is True
    await run(job(), session_for(one_turn()), WeatherAgent())
    evalgent_sdk.flush()
    assert ours.get_finished_spans() == ()
    assert ingest.to("/v1/calls")


# ----------------------------------------------------------------------------- consent


async def test_privacy_defer_upload_without_consent_discards(
    settings: None,
    ours: InMemorySpanExporter,
    ingest: Ingest,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="evalgent_sdk")
    assert evalgent_sdk.init(defer_upload=True, defer_timeout_s=0.3) is True
    await quick(build())
    assert evalgent_sdk.flush(5) is True
    assert ingest.to("/v1/calls")  # the details aren't held up
    assert ingest.to(RECORDING) == []  # never uploaded without consent
    assert _leftovers(tmp_path) == []  # and deleted
    assert "no upload_recording()" in caplog.text


async def test_privacy_defer_upload_with_consent_during_the_call(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, tmp_path: Path
) -> None:
    assert evalgent_sdk.init(defer_upload=True, defer_timeout_s=5) is True
    worker = build()
    assert evalgent_sdk.upload_recording(worker) is True  # by its handle
    await quick(worker)
    assert evalgent_sdk.flush(5) is True
    assert len(ingest.to(RECORDING)) == 1
    assert _leftovers(tmp_path) == []


async def test_privacy_defer_upload_with_consent_after_the_call(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, tmp_path: Path
) -> None:
    assert evalgent_sdk.init(defer_upload=True, defer_timeout_s=5, end_wait_s=0) is True
    await quick(build())
    assert ingest.to(RECORDING) == []  # waiting for consent
    assert evalgent_sdk.upload_recording(CALL_ID) is True  # by its ID
    assert evalgent_sdk.flush(5) is True
    assert len(ingest.to(RECORDING)) == 1
    assert _leftovers(tmp_path) == []


async def test_privacy_defer_upload_discarded_after_the_call(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, tmp_path: Path
) -> None:
    assert evalgent_sdk.init(defer_upload=True, defer_timeout_s=5, end_wait_s=0) is True
    await quick(build())
    assert evalgent_sdk.discard_recording(CALL_ID) is True
    assert evalgent_sdk.flush(5) is True
    assert ingest.to(RECORDING) == []
    assert _leftovers(tmp_path) == []


async def test_privacy_discard_recording_without_defer(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, tmp_path: Path
) -> None:
    assert evalgent_sdk.init() is True
    worker = build()
    assert evalgent_sdk.discard_recording(worker) is True
    assert evalgent_sdk.upload_recording(worker) is False  # a discard is final
    await quick(worker)
    evalgent_sdk.flush(5)
    assert ingest.to("/v1/calls")
    assert ingest.to(RECORDING) == []
    assert _leftovers(tmp_path) == []


async def test_privacy_abort_recording_mid_call(
    settings: None,
    ours: InMemorySpanExporter,
    ingest: Ingest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_pipecat, "_CHUNK_BYTES", 4096)  # written as the call goes
    assert evalgent_sdk.init() is True
    worker = build()
    seen: list[list[Path]] = []

    async def abort_soon() -> None:
        async with asyncio.timeout(10):
            while not _leftovers(tmp_path):  # noqa: ASYNC110 - a file, not an event
                await asyncio.sleep(0.02)
        assert evalgent_sdk.abort_recording(CALL_ID) is True  # by its ID, from the agent's loop
        assert evalgent_sdk.upload_recording(worker) is False  # an abort is final
        await asyncio.sleep(0.1)
        seen.append(_leftovers(tmp_path))

    task = asyncio.ensure_future(abort_soon())
    await quick(worker, seconds=1.5)
    await task
    evalgent_sdk.flush(5)
    assert seen == [[]]  # deleted mid-call, nothing more written
    assert ingest.to("/v1/calls")  # the call is still observed
    assert ingest.to(RECORDING) == []


def test_privacy_consent_for_an_unknown_handle(settings: None) -> None:
    assert evalgent_sdk.init() is True
    assert evalgent_sdk.upload_recording(object()) is False
    assert evalgent_sdk.discard_recording("") is False
    assert evalgent_sdk.abort_recording(None) is False


async def test_privacy_livekit_defer_upload_without_consent_discards(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, tmp_path: Path
) -> None:
    assert evalgent_sdk.init(defer_upload=True, defer_timeout_s=0.3) is True
    await run(job(), session_for(one_turn()), WeatherAgent(), caller_tone_s=0.3)
    evalgent_sdk.flush(5)
    assert ingest.to("/v1/calls")
    assert ingest.to(LK_RECORDING) == []
    assert _leftovers(tmp_path) == []


async def test_privacy_livekit_defer_upload_with_consent(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, tmp_path: Path
) -> None:
    assert evalgent_sdk.init(defer_upload=True, defer_timeout_s=5) is True
    session = session_for(one_turn())
    assert evalgent_sdk.upload_recording(ROOM_SID) is True
    await run(job(), session, WeatherAgent(), caller_tone_s=0.3)
    evalgent_sdk.flush(5)
    assert len(ingest.to(LK_RECORDING)) == 1
    assert _leftovers(tmp_path) == []


async def test_privacy_livekit_abort_recording_mid_call(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, tmp_path: Path
) -> None:
    assert evalgent_sdk.init() is True
    seen: list[list[Path]] = []

    async def script(_ctx: Any, session: Any, _room: Any) -> None:
        assert _leftovers(tmp_path)  # recording
        assert evalgent_sdk.abort_recording(session) is True  # by its handle
        await asyncio.sleep(0.3)
        seen.append(_leftovers(tmp_path))

    await phone_call(script)
    evalgent_sdk.flush(5)
    assert seen == [[]]
    assert ingest.to("/v1/calls")
    assert ingest.to(LK_RECORDING) == []

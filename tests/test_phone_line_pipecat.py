"""The phone line from Pipecat, on the suite's Pipecat (1.19)
against a fake Evalgent. The transport's own events say the caller's line connected and that
the caller left; the frames an observer sees say the agent ended the call, a fatal error, and
each keypad press (its time only, never the digit). Who ended the call goes in the call
details' ``end_reason``, and one ``evalgent.phone_line`` span goes to Evalgent only, after
Pipecat's conversation span, through the same processor. The real older Pipecats run
compat/neutral_call.py (compat/run_matrix.py)."""

from __future__ import annotations

import asyncio
import warnings
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames import frames as pipecat_frames
from pipecat.frames.frames import EndFrame, ErrorFrame, InputDTMFFrame
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.frame_processor import FrameDirection
from pipecat.workers.runner import WorkerRunner

import evalgent_sdk
from evalgent_sdk import _phone
from evalgent_sdk._tracing import EvalgentSpans
from evalgent_sdk._version import __version__
from pc_support import CALL_ID, PhoneTransport, build
from support import AGENT, Ingest, written

Drive = Callable[[PipelineWorker, PhoneTransport], Awaitable[None]]
END_TASK_FRAME: Any = vars(pipecat_frames)["EndTaskFrame"]  # EndWorkerFrame's alias from 1.4


@pytest.fixture
def on(settings: None, ours: InMemorySpanExporter) -> None:
    assert evalgent_sdk.init() is True


async def _call(
    drive: Drive,
    *,
    reports_own_close: bool = False,
    on_left: Callable[[PipelineWorker], Awaitable[None]] | None = None,
    **worker_kwargs: Any,
) -> PipelineWorker:
    """One call through a transport with its own events: started, the caller's line connected
    (the transport's event), then ``drive``; ``on_left`` is the client's own handler for the
    caller leaving."""
    io = PhoneTransport(reports_own_close=reports_own_close)
    worker = build(io=io, **worker_kwargs)
    if on_left is not None:
        handler = on_left

        async def client_disconnected(_transport: object, _client: object) -> None:
            await handler(worker)

        io.on("on_client_disconnected", client_disconnected)
    started = asyncio.Event()

    async def on_started(*_: object) -> None:
        started.set()

    untyped: Any = worker
    untyped.add_event_handler("on_pipeline_started", on_started)

    async def driving() -> None:
        await asyncio.wait_for(started.wait(), timeout=5)
        await io.fire("on_client_connected", "ws")
        await asyncio.sleep(0.1)
        await drive(worker, io)

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await asyncio.wait_for(asyncio.gather(runner.run(), driving()), timeout=30)
    return worker


async def _press(worker: PipelineWorker, *keys: KeypadEntry) -> None:
    for key in keys:
        await worker.queue_frame(InputDTMFFrame(key))
        await asyncio.sleep(0.05)


def _details(ingest: Ingest) -> dict[str, Any]:
    sent = ingest.to("/v1/calls")
    assert len(sent) == 1
    return sent[0].json()


def _line(exporter: InMemorySpanExporter) -> ReadableSpan:
    assert evalgent_sdk.flush() is True
    lines = [s for s in exporter.get_finished_spans() if s.name == _phone.SPAN]
    assert len(lines) == 1
    return lines[0]


# ----------------------------------------------------------------------------- who ended it


async def test_caller_hang_up_sends_caller_hung_up(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """The transport says the client disconnected, and the client's own handler then cancels
    the call (the common pattern): the caller hung up."""

    async def drive(worker: PipelineWorker, io: PhoneTransport) -> None:
        await _press(worker, KeypadEntry.ONE, KeypadEntry.POUND)
        await io.fire("on_client_disconnected", "ws")

    async def cancel(worker: PipelineWorker) -> None:
        await worker.cancel()

    await _call(drive, on_left=cancel)
    assert _details(ingest)["end_reason"] == "caller_hung_up"
    line = _line(ours)
    attributes = dict(line.attributes or {})
    assert attributes["evalgent.ended_by"] == "caller"
    assert attributes["evalgent.end_cause"] == "client_disconnected"
    assert attributes["evalgent.call_id"] == CALL_ID
    assert [e.name for e in line.events] == [_phone.DTMF, _phone.DTMF]
    assert line.status.status_code is StatusCode.UNSET


async def test_caller_hang_up_then_end_frame_is_still_the_caller(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """Daily's pattern: the client's handler for the caller leaving queues an EndFrame. The
    caller left first."""

    async def drive(_worker: PipelineWorker, io: PhoneTransport) -> None:
        await io.fire("on_client_disconnected", "ws")

    async def end(worker: PipelineWorker) -> None:
        await worker.queue_frame(EndFrame())

    await _call(drive, on_left=end)
    assert _details(ingest)["end_reason"] == "caller_hung_up"


async def test_agent_end_frame_sends_agent_hung_up(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """The agent's code ends the call with an EndFrame; the transport then reports the client
    disconnected, because the agent's side closed the line: still the agent's end."""

    async def drive(worker: PipelineWorker, _io: PhoneTransport) -> None:
        await worker.queue_frame(EndFrame())

    await _call(drive, reports_own_close=True)
    assert _details(ingest)["end_reason"] == "agent_hung_up"
    attributes = dict(_line(ours).attributes or {})
    assert (attributes["evalgent.ended_by"], attributes["evalgent.end_cause"]) == (
        "agent",
        "end_frame",
    )


async def test_agent_end_task_frame_sends_agent_hung_up(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """The agent asks the worker to end the call (an end_call function pushes an EndTaskFrame
    upstream)."""

    async def drive(_worker: PipelineWorker, io: PhoneTransport) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # an alias since 1.4
            frame = END_TASK_FRAME()
        await io.output().push_frame(frame, FrameDirection.UPSTREAM)

    await _call(drive)
    assert _details(ingest)["end_reason"] == "agent_hung_up"
    attributes = dict(_line(ours).attributes or {})
    assert attributes["evalgent.end_cause"] == "end_task_frame"


async def test_cancel_without_caller_left_says_nothing(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """A cancel with no caller-left signal says nothing, even when the transport then
    reports the client disconnected (its own close)."""

    async def drive(worker: PipelineWorker, _io: PhoneTransport) -> None:
        await worker.cancel()

    await _call(drive, reports_own_close=True)
    assert "end_reason" not in _details(ingest)
    line = _line(ours)
    attributes = dict(line.attributes or {})
    assert "evalgent.ended_by" not in attributes
    assert "evalgent.end_cause" not in attributes
    assert line.status.status_code is StatusCode.UNSET


async def test_fatal_error_frame_sends_error(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """A fatal ErrorFrame cancels the call: it ended on an error. The error's text is never
    sent; the transport's own close after it isn't the caller's."""

    async def drive(_worker: PipelineWorker, io: PhoneTransport) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # fatal: deprecated in 1.8
            frame = ErrorFrame(error="the caller's card 4111 was refused", fatal=True)
        await io.output().push_frame(frame, FrameDirection.UPSTREAM)

    await _call(drive, reports_own_close=True)
    details = _details(ingest)
    assert details["end_reason"] == "error"
    line = _line(ours)
    attributes = dict(line.attributes or {})
    assert (attributes["evalgent.ended_by"], attributes["evalgent.end_cause"]) == (
        "error",
        "error_frame",
    )
    assert line.status.status_code is StatusCode.ERROR
    assert not line.status.description
    assert not [said for said in written(ingest) if "4111" in said]
    assert "4111" not in str(attributes)


async def test_unusable_processor_ends_on_an_error_where_the_policy_says(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """1.8 and later: a processor that can no longer do its job, with a worker whose
    processor_unusable_policy cancels the call: it ended on an error."""

    async def drive(_worker: PipelineWorker, io: PhoneTransport) -> None:
        await io.output().push_error("down", force_treat_as_permanent=True)

    await _call(drive, processor_unusable_policy=ProcessorUnusablePolicy.CANCEL)
    assert _details(ingest)["end_reason"] == "error"
    assert dict(_line(ours).attributes or {})["evalgent.end_cause"] == "processor_unusable"


async def test_unusable_processor_under_continue_is_not_the_end(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """Under CONTINUE (the default) the call goes on: the agent's later end is who ended it."""

    async def drive(worker: PipelineWorker, io: PhoneTransport) -> None:
        await io.output().push_error("down", force_treat_as_permanent=True)
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    await _call(drive)
    assert _details(ingest)["end_reason"] == "agent_hung_up"


async def test_pipeline_failure_sends_error(
    on: None, ingest: Ingest, ours: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker's run fails: the call ended on an error, its cause the exception's type name
    (never its text); the failure goes on to Pipecat as before (its runner logs it)."""

    async def failing(self: PipelineWorker) -> None:
        await asyncio.sleep(0.3)
        raise RuntimeError("the caller's PIN 2580")

    monkeypatch.setattr(PipelineWorker, "_wait_for_pipeline_finished", failing)
    worker = build(io=PhoneTransport())
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await asyncio.wait_for(runner.run(), timeout=30)
    details = _details(ingest)
    assert details["end_reason"] == "error"
    attributes = dict(_line(ours).attributes or {})
    assert attributes["evalgent.end_cause"] == "RuntimeError"
    assert not [said for said in written(ingest) if "2580" in said]


async def test_no_transport_events_and_no_end_says_nothing(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """Unknown: the call ends with a StopFrame (neither the caller nor the agent's EndFrame):
    no end_reason, and the line's span still goes, from the line connected."""

    async def drive(worker: PipelineWorker, _io: PhoneTransport) -> None:
        from pipecat.frames.frames import StopFrame

        await worker.queue_frame(StopFrame())

    await _call(drive)
    assert "end_reason" not in _details(ingest)
    assert "evalgent.ended_by" not in dict(_line(ours).attributes or {})


# ----------------------------------------------------------------------------- what is sent


async def test_keypad_digits_never_sent(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """A press is a time only: no digit in any request, nor anywhere on the line's span."""

    async def drive(worker: PipelineWorker, _io: PhoneTransport) -> None:
        await _press(worker, KeypadEntry.POUND, KeypadEntry.STAR, KeypadEntry.POUND)
        await worker.queue_frame(EndFrame())

    await _call(drive)
    line = _line(ours)
    assert [e.name for e in line.events] == [_phone.DTMF] * 3
    for event in line.events:
        assert not event.attributes
    for said in written(ingest):
        assert "#" not in said
        assert "*" not in said
    for value in dict(line.attributes or {}).values():
        assert "#" not in str(value)
        assert "*" not in str(value)


async def test_line_span_times_and_scope(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """From the line connected (the transport's event) to the line ended (the call's end); the
    SDK's tracer scope; named like every span Evalgent gets; a trace of its own."""
    before = _phone.now_ns()

    async def drive(worker: PipelineWorker, _io: PhoneTransport) -> None:
        await _press(worker, KeypadEntry.FIVE)
        await worker.queue_frame(EndFrame())

    await _call(drive)
    after = _phone.now_ns()
    line = _line(ours)
    assert line.instrumentation_scope is not None
    assert (line.instrumentation_scope.name, line.instrumentation_scope.version) == (
        "evalgent_sdk",
        __version__,
    )
    assert line.parent is None
    assert line.start_time is not None
    assert line.end_time is not None
    assert before < line.start_time <= line.events[0].timestamp <= line.end_time < after
    attributes = dict(line.attributes or {})
    assert attributes["evalgent.agent_id"] == AGENT
    assert attributes["deployment.environment.name"] == "production"
    details = _details(ingest)
    assert details["ended_at"]  # the same end as the call's details
    ended = line.end_time / 1e9
    from datetime import datetime

    assert abs(datetime.fromisoformat(details["ended_at"]).timestamp() - ended) < 0.01


# ----------------------------------------------------------------------------- where it goes


def _order(exporter: InMemorySpanExporter) -> list[str]:
    names = [s.name for s in exporter.get_finished_spans()]
    return [n for n in names if n in ("conversation", _phone.SPAN)]


async def test_line_after_the_conversation_span_own_route(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """The client didn't turn tracing on: the line's span goes through the SDK's own provider's
    processor, handed after Pipecat's conversation span (so in its export or a later one)."""

    async def drive(worker: PipelineWorker, _io: PhoneTransport) -> None:
        await worker.queue_frame(EndFrame())

    await _call(drive)
    assert evalgent_sdk.flush() is True
    assert _order(ours) == ["conversation", _phone.SPAN]


async def test_line_after_the_conversation_span_shared_route(
    on: None, ingest: Ingest, ours: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The client turned tracing on: its exporters keep getting Pipecat's spans but never the
    line's; Evalgent gets the line's through the processor joined to the client's provider
    (the one Pipecat's spans take), after the conversation span."""
    theirs = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(theirs))
    trace.set_tracer_provider(provider)
    through: list[EvalgentSpans] = []
    send = EvalgentSpans.send

    def spy(self: EvalgentSpans, span: ReadableSpan) -> None:
        through.append(self)
        send(self, span)

    monkeypatch.setattr(EvalgentSpans, "send", spy)

    async def drive(worker: PipelineWorker, _io: PhoneTransport) -> None:
        await worker.queue_frame(EndFrame())

    await _call(drive, enable_tracing=True)
    assert evalgent_sdk.flush() is True
    assert _order(ours) == ["conversation", _phone.SPAN]
    their_names = {s.name for s in theirs.get_finished_spans()}
    assert "conversation" in their_names
    assert _phone.SPAN not in their_names
    state = evalgent_sdk._state  # pyright: ignore[reportPrivateUsage]
    assert state is not None
    joined = state.tracing.spans_for(provider, "pipecat")
    assert joined is not state.tracing.spans_for(None, "pipecat")  # not the SDK's own's
    assert through == [joined]


async def test_line_never_raises_into_the_call(
    on: None, ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure of the phone line's own stays in the SDK: the call's details still go."""

    def broken(*_: object, **__: object) -> None:
        raise RuntimeError("a bug of ours")

    monkeypatch.setattr(_phone.PhoneLine, "pressed", broken)
    monkeypatch.setattr(_phone.PhoneLine, "caller_left", broken)

    async def drive(worker: PipelineWorker, io: PhoneTransport) -> None:
        await _press(worker, KeypadEntry.ONE)
        await io.fire("on_client_disconnected", "ws")
        await worker.queue_frame(EndFrame())

    await _call(drive)
    assert _details(ingest)["end_reason"] == "agent_hung_up"

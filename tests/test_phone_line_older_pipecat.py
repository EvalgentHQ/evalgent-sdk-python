"""The phone line on older Pipecats, their shapes simulated on the suite's
Pipecat (the real versions run compat/neutral_call.py, one environment each):

- 0.0.55 to 0.0.59: the worker takes no ``observers``, so no frame is seen: the caller leaving
  comes from the transport's events, the agent's end from a transport stopping on an
  ``EndFrame``; keypad presses aren't seen.
- 0.0.55 to 0.0.66: observers are called with five arguments (a press is still seen once,
  though an observer sees each hop of a frame);
- to 0.0.6x: ``_call_event_handler`` is ``BaseTransport``'s own (``BaseObject``'s after);
- before 1.4: no ``EndWorkerFrame``: the agent's end is an ``EndTaskFrame``.
"""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from fakes import OUT_SR
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames import frames as pipecat_frames
from pipecat.frames.frames import EndFrame, InputDTMFFrame
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.runner import WorkerRunner

import evalgent_sdk
from evalgent_sdk import _phone, _pipecat, _pipecat_compat
from pc_support import PhoneTransport, example_pipeline
from support import Ingest

PIPELINE_EVENTS = (
    "on_pipeline_started",
    "on_pipeline_finished",
    "on_pipeline_ended",
    "on_pipeline_stopped",
    "on_pipeline_cancelled",
)


class OldTask(PipelineWorker):
    """0.0.55 to 0.0.59's ``PipelineTask``: no ``conversation_id``, tracing or ``observers``
    arguments, and no pipeline events."""

    def __init__(self, pipeline: Any, params: Any = None) -> None:
        super().__init__(  # pyright: ignore[reportUnknownMemberType]
            pipeline, params=params, enable_rtvi=False, cancel_on_idle_timeout=False
        )


@pytest.fixture
def old_task(monkeypatch: pytest.MonkeyPatch) -> None:
    found = _pipecat_compat.detect()
    monkeypatch.setattr(_pipecat_compat, "detect", lambda: replace(found, worker=OldTask))
    real = _pipecat._has_event  # pyright: ignore[reportPrivateUsage]

    def has_event(source: object, name: str) -> bool:
        return (
            False if isinstance(source, OldTask) and name in PIPELINE_EVENTS else real(source, name)
        )

    monkeypatch.setattr(_pipecat, "_has_event", has_event)


async def _old_call(io: PhoneTransport, drive: Any) -> None:
    worker = OldTask(example_pipeline(io=io), params=PipelineParams(audio_out_sample_rate=OUT_SR))
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    async def driving() -> None:
        await asyncio.sleep(0.5)
        await io.fire("on_client_connected", "ws")
        await worker.queue_frame(InputDTMFFrame(KeypadEntry.ONE))
        await asyncio.sleep(0.1)
        await drive(worker, io)

    await asyncio.wait_for(asyncio.gather(runner.run(), driving()), timeout=30)


def _line(exporter: InMemorySpanExporter) -> Any:
    assert evalgent_sdk.flush() is True
    (line,) = [s for s in exporter.get_finished_spans() if s.name == _phone.SPAN]
    return line


async def test_no_observers_agent_end_from_the_transport_stopping(
    old_task: None, settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    assert evalgent_sdk.init() is True

    async def drive(worker: PipelineWorker, _io: PhoneTransport) -> None:
        await worker.queue_frame(EndFrame())

    await _old_call(PhoneTransport(reports_own_close=True), drive)
    (details,) = [d.json() for d in ingest.to("/v1/calls")]
    assert details["end_reason"] == "agent_hung_up"
    line = _line(ours)
    attributes = dict(line.attributes or {})
    assert (attributes["evalgent.ended_by"], attributes["evalgent.end_cause"]) == (
        "agent",
        "end_frame",
    )
    assert attributes["evalgent.call_id"] == details["call_id"]  # named by the SDK
    assert list(line.events) == []  # no observer: no keypad press seen


async def test_no_observers_caller_hang_up_from_the_transport(
    old_task: None, settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    assert evalgent_sdk.init() is True

    async def drive(worker: PipelineWorker, io: PhoneTransport) -> None:
        await io.fire("on_client_disconnected", "ws")
        await worker.cancel()

    await _old_call(PhoneTransport(), drive)
    (details,) = [d.json() for d in ingest.to("/v1/calls")]
    assert details["end_reason"] == "caller_hung_up"


async def test_no_observers_cancel_says_nothing(
    old_task: None, settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    assert evalgent_sdk.init() is True

    async def drive(worker: PipelineWorker, _io: PhoneTransport) -> None:
        await worker.cancel()

    await _old_call(PhoneTransport(reports_own_close=True), drive)
    (details,) = [d.json() for d in ingest.to("/v1/calls")]
    assert "end_reason" not in details


async def test_five_argument_observer_sees_a_press_once() -> None:
    """Before 0.0.67 the observer gets five arguments, and every hop of a frame."""
    found = replace(_pipecat_compat.detect(), observer_style="args")
    pressed: list[object] = []

    def read_setup(*_: object) -> None:
        return None

    call: Any = SimpleNamespace(
        setup=None, read_setup=read_setup, sdk=SimpleNamespace(pipecat=found), saw=pressed.append
    )
    observer: Any = _pipecat._observer(call)  # pyright: ignore[reportPrivateUsage]
    assert len(inspect.signature(observer.on_push_frame).parameters) == 5
    frame = InputDTMFFrame(KeypadEntry.ONE)
    for _ in range(3):  # three hops
        await observer.on_push_frame(object(), object(), frame, None, 0)
    assert pressed == [frame, frame, frame]  # the call counts it once (by the frame's id)


def test_a_press_counted_once_per_frame() -> None:
    found = _pipecat_compat.detect()
    sdk: Any = SimpleNamespace(pipecat=found)
    call = _pipecat._Call.__new__(_pipecat._Call)  # pyright: ignore[reportPrivateUsage]
    call.sdk = sdk
    call.line = _phone.PhoneLine()
    call._pressed = set()  # pyright: ignore[reportPrivateUsage]
    call.unusable_ends = False
    frame = InputDTMFFrame(KeypadEntry.ONE)
    for _ in range(3):
        call.saw(frame)
    call.saw(InputDTMFFrame(KeypadEntry.TWO))
    assert len(call.line.presses) == 2


def test_end_task_frame_where_no_end_worker_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """Before 1.4 there is no ``EndWorkerFrame``: the agent's end is an ``EndTaskFrame``."""
    end_task_frame: Any = vars(pipecat_frames)["EndTaskFrame"]
    assert end_task_frame in _pipecat_compat.detect().end_task_frames
    monkeypatch.delattr(pipecat_frames, "EndWorkerFrame")
    assert _pipecat_compat.detect().end_task_frames == (end_task_frame,)


def test_transport_events_hooked_where_the_transport_has_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """To 0.0.6x ``_call_event_handler`` is ``BaseTransport``'s own: it is wrapped, and given
    back as it was."""

    class OwnEvents(BaseTransport):
        async def _call_event_handler(self, event_name: str, *args: Any, **kwargs: Any) -> None:
            return None

    original = OwnEvents.__dict__["_call_event_handler"]
    found = replace(_pipecat_compat.detect(), transport=OwnEvents)
    _pipecat._hook_transport_events(found)  # pyright: ignore[reportPrivateUsage]
    assert OwnEvents.__dict__["_call_event_handler"] is not original
    _pipecat.uninstall()
    assert OwnEvents.__dict__["_call_event_handler"] is original


def test_transport_events_hook_given_back(settings: None) -> None:
    """``BaseObject``'s (0.0.67 on), inherited: wrapped on ``BaseTransport``, then removed."""
    assert "_call_event_handler" not in vars(BaseTransport)
    assert evalgent_sdk.init() is True
    assert "_call_event_handler" in vars(BaseTransport)
    evalgent_sdk._uninstall()  # pyright: ignore[reportPrivateUsage]
    assert "_call_event_handler" not in vars(BaseTransport)

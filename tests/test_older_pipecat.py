"""The SDK on Pipecat 0.0.55 to 0.0.108. Full support from 0.0.68 (tracing,
recording, setup, details); 0.0.55 to 0.0.67 in part (no tracing there): details, recording and
setup, the call named by the SDK. What those Pipecats lack or call differently is simulated here
on the suite's Pipecat; the real versions run compat/neutral_call.py (compat/run_matrix.py).

- 0.0.55 to 0.0.67: ``PipelineTask`` takes no ``conversation_id`` nor tracing arguments (and no
  ``observers`` before 0.0.60), and has no pipeline events: the call is named by the SDK, ended
  when the task's ``run`` returns, and its setup read at its end.
- up to 0.0.7x: pipelines keep their processors in ``_processors`` only.
- before 0.0.66: the services' base classes are in ``pipecat.services.ai_services``; before
  0.0.67, services are modules (``pipecat.services.openai``), not packages.
- before 0.0.67: observers are called with five arguments, not a ``FramePushed``.
- before 0.0.85 (and with OpenAI's context up to 0.0.108): the LLM's context comes in an
  ``OpenAILLMContextFrame``.
- 0.0.68 to 0.0.8x: the call's end is ``on_pipeline_ended``, ``_stopped`` or ``_cancelled``.
"""

from __future__ import annotations

import inspect
import sys
import uuid
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from fakes import OUT_SR
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pipecat.frames.frames import LLMContextFrame
from pipecat.observers.base_observer import BaseObserver
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext

import evalgent_sdk
from evalgent_sdk import _pipecat, _pipecat_compat
from pc_support import PROMPT, build, example_pipeline, quick
from support import AGENT, CALLER_HZ, Ingest, channels, energy

ANNOUNCEMENTS = f"/v1/agents/{AGENT}/announcements"
PIPELINE_EVENTS = ("on_pipeline_started", "on_pipeline_finished")


class OldTask(PipelineWorker):
    """0.0.55 to 0.0.67's ``PipelineTask``: no ``conversation_id``, tracing or ``observers``
    arguments."""

    def __init__(self, pipeline: Any, params: Any = None) -> None:
        super().__init__(  # pyright: ignore[reportUnknownMemberType]
            pipeline, params=params, enable_rtvi=False, cancel_on_idle_timeout=False
        )


def _hiding(events: tuple[str, ...]) -> Callable[[object, str], bool]:
    """``_pipecat._has_event`` with these pipeline events missing from ``OldTask``."""
    real = _pipecat._has_event  # pyright: ignore[reportPrivateUsage]

    def has_event(source: object, name: str) -> bool:
        return False if isinstance(source, OldTask) and name in events else real(source, name)

    return has_event


@pytest.fixture
def old_task(monkeypatch: pytest.MonkeyPatch) -> None:
    """The SDK on a Pipecat whose worker class is ``OldTask``, with no pipeline events."""
    found = _pipecat_compat.detect()
    monkeypatch.setattr(_pipecat_compat, "detect", lambda: replace(found, worker=OldTask))
    hidden = (*PIPELINE_EVENTS, "on_pipeline_ended", "on_pipeline_stopped", "on_pipeline_cancelled")
    monkeypatch.setattr(_pipecat, "_has_event", _hiding(hidden))


def _old_call() -> OldTask:
    return OldTask(example_pipeline(), params=PipelineParams(audio_out_sample_rate=OUT_SR))


# ----------------------------------------------------------------------------- 0.0.55 to 0.0.67


async def test_call_named_by_the_sdk_and_ended_by_its_run(
    old_task: None, settings: None, ours: InMemorySpanExporter, ingest: Ingest, asked: None
) -> None:
    """No ``conversation_id`` to name the call, no events to say it ended: the SDK names it, and
    ends it when the task's ``run`` returns; its details, recording and setup are sent."""
    assert evalgent_sdk.init() is True
    worker = _old_call()
    call_id = getattr(worker, _pipecat.CALL).id
    uuid.UUID(call_id)  # the SDK's own
    await quick(worker, seconds=0.4)
    details = [d.json() for d in ingest.to("/v1/calls")]
    assert [d["call_id"] for d in details] == [call_id]
    assert details[0]["started_at"]
    assert details[0]["ended_at"]
    sent = ingest.to(f"/v1/calls/{call_id}/recording")
    assert len(sent) == 1
    _, data = sent[0].form()
    assert data is not None
    left, _, rate = channels(data)
    assert energy(left, CALLER_HZ, rate) > 0
    setup = ingest.to(ANNOUNCEMENTS)[0].json()["setup"]  # read at the call's end
    assert setup["prompt"] == PROMPT
    assert [t["name"] for t in setup["tools"]] == ["get_weather"]


async def test_no_tracing_arguments_where_pipecat_has_none(
    old_task: None, settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    """The SDK passes no argument the task doesn't take (it would refuse the call): no
    tracing, so no spans from that call."""
    assert evalgent_sdk.init() is True
    await quick(_old_call(), seconds=0.2)
    assert ingest.to("/v1/calls")
    assert [s.name for s in ours.get_finished_spans() if s.name == "conversation"] == []


class MidTask(OldTask):
    """0.0.68 to 0.0.8x's ``PipelineTask`` events: the call's end is ``on_pipeline_ended``,
    ``_stopped`` or ``_cancelled`` (no ``on_pipeline_finished``)."""

    def __init__(self, pipeline: Any, params: Any = None) -> None:
        super().__init__(pipeline, params)
        untyped: Any = self
        for event in OLDER_ENDS:
            untyped._register_event_handler(event)


OLDER_ENDS = ("on_pipeline_ended", "on_pipeline_stopped", "on_pipeline_cancelled")


def test_call_ended_by_the_older_end_events(
    settings: None, ours: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = _pipecat_compat.detect()
    monkeypatch.setattr(_pipecat_compat, "detect", lambda: replace(found, worker=MidTask))
    monkeypatch.setattr(_pipecat, "_has_event", _hiding(("on_pipeline_finished",)))
    assert evalgent_sdk.init() is True
    worker: Any = MidTask(example_pipeline(), params=PipelineParams(audio_out_sample_rate=OUT_SR))
    call = getattr(worker, _pipecat.CALL)
    handlers = worker._event_handlers
    for event in OLDER_ENDS:
        assert call.on_finished in handlers[event].handlers
    assert call.on_finished not in handlers["on_pipeline_finished"].handlers


# ----------------------------------------------------------------------------- what's found


def test_processors_kept_in_private_processors() -> None:
    """Up to 0.0.7x a pipeline has only ``_processors``: the SDK still finds the transports
    and the services in it."""
    leaf = object()
    inner = SimpleNamespace(_processors=[leaf])
    root = SimpleNamespace(_processors=[inner])
    found = list(_pipecat._processors(root))  # pyright: ignore[reportPrivateUsage]
    assert found == [root, inner, leaf]


def _service_in(module: str) -> object:
    made: Any = type("OpenAILLMService", (), {"__module__": module})
    return made()


VENDORS: list[tuple[str, str | None, list[str]]] = [
    ("pipecat.services.openai.llm", "openai", ["llm"]),
    ("pipecat.services.openai", "openai", []),
    ("pipecat.services.ai_services", None, []),
    ("pipecat.services.llm_service", None, []),
    ("pipecat.services.settings", None, []),
    ("my_agent.services", None, []),
]


@pytest.mark.parametrize(("module", "vendor", "path"), VENDORS)
def test_vendor_from_a_package_or_a_module(
    module: str, vendor: str | None, path: list[str]
) -> None:
    """Before 0.0.67 a vendor's services are a module (``pipecat.services.openai``)."""
    found = _pipecat._vendor(_service_in(module))  # pyright: ignore[reportPrivateUsage]
    assert found == (vendor, path)


def test_service_classes_from_ai_services_before_0_0_66(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class LLMService: ...

    class STTService: ...

    class TTSService: ...

    for name in ("llm_service", "stt_service", "tts_service"):
        monkeypatch.setitem(sys.modules, f"pipecat.services.{name}", None)
    old = SimpleNamespace(LLMService=LLMService, STTService=STTService, TTSService=TTSService)
    monkeypatch.setitem(sys.modules, "pipecat.services.ai_services", old)
    found = _pipecat_compat.detect()
    assert (found.llm, found.stt, found.tts) == ((LLMService,), (STTService,), (TTSService,))


def test_service_classes_newest_first() -> None:
    """Where both exist (0.0.66 to 0.0.108) the newest module, never the deprecated one."""
    from pipecat.services.llm_service import LLMService

    assert _pipecat_compat.detect().llm == (LLMService,)


def test_openai_llm_context_frame_where_pipecat_has_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OpenAILLMContextFrame: ...

    module = "pipecat.processors.aggregators.openai_llm_context"
    monkeypatch.setitem(
        sys.modules, module, SimpleNamespace(OpenAILLMContextFrame=OpenAILLMContextFrame)
    )
    frames = _pipecat_compat.detect().context_frames
    assert LLMContextFrame in frames
    assert OpenAILLMContextFrame in frames


def test_no_stop_frame_in_0_0_55(monkeypatch: pytest.MonkeyPatch) -> None:
    import pipecat.frames.frames as frames

    monkeypatch.delattr(frames, "StopFrame")
    assert _pipecat_compat.detect().stop_frames == ()


# ----------------------------------------------------------------------------- the observer


def test_observer_style_follows_pipecat(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _pipecat_compat.detect().observer_style == "data"

    async def old(
        self: object, src: object, dst: object, frame: object, direction: object, timestamp: int
    ) -> None: ...

    monkeypatch.setattr(BaseObserver, "on_push_frame", old)
    assert _pipecat_compat.detect().observer_style == "args"


async def test_old_style_observer_reads_the_context() -> None:
    """Pipecat calls an observer with five arguments when its ``on_push_frame`` takes more than
    one (0.0.67 to 1.x), and only so before 0.0.67: the SDK's old-style observer takes five."""
    read: list[object] = []
    found = replace(_pipecat_compat.detect(), observer_style="args")
    call: Any = SimpleNamespace(
        setup=None, read_setup=read.append, sdk=SimpleNamespace(pipecat=found)
    )
    observer: Any = _pipecat._observer(call)  # pyright: ignore[reportPrivateUsage]
    assert len(inspect.signature(observer.on_push_frame).parameters) == 5
    context = LLMContext()
    make: Any = LLMContextFrame
    await observer.on_push_frame(object(), object(), make(context=context), None, 0)
    assert read == [context]
    newer: Any = SimpleNamespace(
        setup=None,
        read_setup=read.append,
        sdk=SimpleNamespace(pipecat=replace(found, observer_style="data")),
    )
    new = _pipecat._observer(newer)  # pyright: ignore[reportPrivateUsage]
    assert len(inspect.signature(new.on_push_frame).parameters) == 1


# ----------------------------------------------------------------------------- 1.x unchanged


async def test_newer_pipecat_ends_the_call_once(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    """With ``on_pipeline_finished`` and the run's own end both there, the call ends once."""
    assert evalgent_sdk.init() is True
    await quick(build(), seconds=0.2)
    assert len(ingest.to("/v1/calls")) == 1

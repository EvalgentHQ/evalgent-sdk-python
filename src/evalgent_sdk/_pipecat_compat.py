"""What this Pipecat has: found once, when ``init()`` installs the Pipecat hook, by
feature detection (never by version number), and each choice logged once a process.

- The worker class whose calls are observed: ``PipelineWorker`` (1.3 and later), else
  ``PipelineTask`` (0.0.55 to 1.2).
- How calls are named and traced: by the client's ``conversation_id``, with Pipecat's tracing
  (0.0.68 and later); before, there is neither: the SDK names each call itself.
- How the recording starts: ``auto_start_recording`` where Pipecat's ``AudioBufferProcessor``
  takes it (1.5 and later), else ``start_recording()`` at ``StartFrame``.
- Where a service keeps its settings: ``settings`` (1.12), then ``_settings`` (an object, or a
  dict in older Pipecats), then ``model_name`` and ``_voice_id``; the LLM's
  ``system_instruction`` where a Pipecat has one.
- How observers are called: with a ``FramePushed`` (0.0.67 and later), else with five
  arguments.
- The frames and service classes the SDK looks for, where this Pipecat has them; a pipeline's
  processors (``processors``, or only ``_processors`` up to 0.0.7x).
- The phone line: a transport's events reach its handlers through its
  ``_call_event_handler`` on every Pipecat (on ``BaseTransport`` to 0.0.6x, ``BaseObject``
  after), named as below by transport and version; a keypad press is an ``InputDTMFFrame``
  everywhere (no older name from 0.0.55); the agent's own end is an ``EndFrame``, or an
  ``EndTaskFrame`` (``EndWorkerFrame`` from 1.4, whose alias it is); a fatal error is an
  ``ErrorFrame`` that says ``fatal`` (``FatalErrorFrame`` is one), or, from 1.8, one from a
  processor no longer usable when the worker's ``processor_unusable_policy`` ends the call.
  Frames are seen by an observer, so only where the worker takes ``observers`` (0.0.60 on).
  No transport says by its own event that an outgoing call was rejected, unanswered, or failed
  on its trunk or media: Daily's ``on_dialin_error`` and ``on_dialout_error`` carry
  Daily's own description, free text, so they say nothing here.

Each list of candidates runs newest first, so older generations are added to the lists without
reshaping what reads them. Every Pipecat import is made here, when asked, never at module level.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any, Final, Literal, cast

log = logging.getLogger("evalgent_sdk")

RecorderStart = Literal["auto", "at_start"]
Source = Literal["settings", "_settings", "attributes"]
ObserverStyle = Literal["data", "args"]
Where = tuple[str, str]  # (module, name)

WORKERS: Final[tuple[Where, ...]] = (
    ("pipecat.pipeline.worker", "PipelineWorker"),
    ("pipecat.pipeline.task", "PipelineTask"),
)
# The services' base classes: the first found (ai_services is deprecated where both exist).
LLM: Final[tuple[Where, ...]] = (
    ("pipecat.services.llm_service", "LLMService"),
    ("pipecat.services.ai_services", "LLMService"),  # before 0.0.66
)
STT: Final[tuple[Where, ...]] = (
    ("pipecat.services.stt_service", "STTService"),
    ("pipecat.services.ai_services", "STTService"),
)
TTS: Final[tuple[Where, ...]] = (
    ("pipecat.services.tts_service", "TTSService"),
    ("pipecat.services.ai_services", "TTSService"),
)
AI_SERVICE: Final[tuple[Where, ...]] = (
    ("pipecat.services.ai_service", "AIService"),
    ("pipecat.services.ai_services", "AIService"),
)
# Every one found: an agent built on either context sends its own frame (0.0.85 to 0.0.108).
CONTEXT_FRAMES: Final[tuple[Where, ...]] = (
    ("pipecat.frames.frames", "LLMContextFrame"),
    ("pipecat.processors.aggregators.openai_llm_context", "OpenAILLMContextFrame"),  # to 0.0.108
)
STOP_FRAMES: Final[tuple[Where, ...]] = (("pipecat.frames.frames", "StopFrame"),)
# The phone line.
TRANSPORT: Final[Where] = ("pipecat.transports.base_transport", "BaseTransport")
DTMF_FRAMES: Final[tuple[Where, ...]] = (("pipecat.frames.frames", "InputDTMFFrame"),)
END_TASK_FRAMES: Final[tuple[Where, ...]] = (
    ("pipecat.frames.frames", "EndWorkerFrame"),  # 1.4 and later (EndTaskFrame is one)
    ("pipecat.frames.frames", "EndTaskFrame"),
)
ERROR_FRAMES: Final[tuple[Where, ...]] = (("pipecat.frames.frames", "ErrorFrame"),)
# A transport's events, by name, that say the caller's line connected, or that the caller left:
# websocket and WebRTC transports' client events, Daily's and LiveKit's participant and dial-in
# or dial-out events (each transport has some of them; Daily and LiveKit send several at once).
CALLER_CONNECTED: Final = frozenset(
    {
        "on_client_connected",
        "on_first_participant_joined",
        "on_participant_joined",
        "on_participant_connected",
        "on_dialin_connected",
        "on_dialout_answered",
    }
)
CALLER_LEFT: Final = frozenset(
    {
        "on_client_disconnected",
        "on_participant_left",
        "on_participant_disconnected",
        "on_dialin_stopped",
        "on_dialout_stopped",
    }
)
# The worker's processor_unusable_policy (1.8 and later) values that end the call on an error
# from a processor no longer usable (CONTINUE, the default, doesn't).
UNUSABLE_ENDS: Final = frozenset({"END", "CANCEL"})
RECORDER: Final[Where] = ("pipecat.processors.audio.audio_buffer_processor", "AudioBufferProcessor")
OBSERVER: Final[Where] = ("pipecat.observers.base_observer", "BaseObserver")
CHILDREN: Final = ("processors", "_processors")  # a pipeline's processors, newest first
START_EVENT: Final = "on_pipeline_started"  # 0.0.68 and later
# The call's end: the first group a worker has all of (0.0.9x and later; 0.0.68 to 0.0.8x).
END_EVENTS: Final[tuple[tuple[str, ...], ...]] = (
    ("on_pipeline_finished",),
    ("on_pipeline_ended", "on_pipeline_stopped", "on_pipeline_cancelled"),
)

# A setting where a Pipecat keeps it outside a settings object, newest first.
ATTRIBUTES: Final[Mapping[str, tuple[str, ...]]] = {
    "model": ("model_name", "_model_name"),
    "voice": ("_voice_id", "_voice"),
    "language": ("_language",),
    "system_instruction": ("_system_instruction",),
}

_logged: set[tuple[str, str]] = set()  # the choices logged in this process


class Unsupported(Exception):
    """This Pipecat lacks what the SDK needs: its calls can't be observed."""


@dataclass(frozen=True)
class Pipecat:
    version: str | None
    worker: type  # the class whose calls are observed
    recorder_start: RecorderStart
    settings_from: tuple[Source, ...]  # where a service's settings are read, in order
    observer_options: Mapping[str, Any]  # for BaseObserver.__init__
    observer_style: ObserverStyle  # on_push_frame(data), or the five arguments before 0.0.67
    llm: tuple[type, ...]
    stt: tuple[type, ...]
    tts: tuple[type, ...]
    context_frames: tuple[type, ...]  # a frame that hands the LLM its context
    stop_frames: tuple[type, ...]  # also stop the recorder (EndFrame, CancelFrame: Pipecat's)
    transport: type | None = None  # BaseTransport: its events say the caller came or left
    dtmf_frames: tuple[type, ...] = ()  # a keypad press
    end_task_frames: tuple[type, ...] = ()  # the agent asking the worker to end the call
    error_frames: tuple[type, ...] = ()

    def choices(self) -> dict[str, str]:
        """What was chosen, as logged."""
        recording = {
            "auto": "started by auto_start_recording",
            "at_start": "started by start_recording() at StartFrame",
        }[self.recorder_start]
        named = {"settings": "settings", "_settings": "_settings", "attributes": "model_name"}
        sources = ", then ".join(named[source] for source in self.settings_from)
        calls = (
            "calls named by conversation_id and traced"
            if self.takes("conversation_id") and self.takes("enable_tracing")
            else "calls named by the SDK, not traced (this Pipecat has no tracing)"
        )
        phone = (
            "phone line from the transports' events and the frames seen"
            if self.takes("observers")
            else "phone line from the transports' events only (no observers in this Pipecat)"
        )
        return {
            "worker": f"calls observed on {self.worker.__name__}",
            "calls": calls,
            "recording": f"recording {recording}",
            "setup": f"services' settings read from {sources}",
            "phone": phone,
        }

    def takes(self, name: str) -> bool:
        """Whether the worker class takes this argument by name."""
        return accepts(self.worker.__init__, name)


def find(where: Where) -> Any:
    """``module.name`` where this Pipecat has it, else None (and no deprecation warning)."""
    module, name = where
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return getattr(importlib.import_module(module), name, None)
    except Exception:  # ImportError, or a module that fails as it loads
        return None


def first(candidates: tuple[Where, ...]) -> Any:
    for where in candidates:
        found = find(where)
        if found is not None:
            return found
    return None


def classes(candidates: tuple[Where, ...]) -> tuple[type, ...]:
    """Every one of these classes this Pipecat has (for ``isinstance``)."""
    found = (find(where) for where in candidates)
    return tuple(c for c in found if isinstance(c, type))


def one_class(candidates: tuple[Where, ...]) -> tuple[type, ...]:
    """The first of these classes this Pipecat has (for ``isinstance``), or none."""
    found = first(candidates)
    return (found,) if isinstance(found, type) else ()


def accepts(fn: object, name: str) -> bool:
    """Whether ``fn`` takes a parameter by this name (not merely ``**kwargs``)."""
    try:
        return name in inspect.signature(cast("Any", fn)).parameters
    except (TypeError, ValueError):
        return False


def _settings_from() -> tuple[Source, ...]:
    service = first(AI_SERVICE)
    public = service is not None and isinstance(
        inspect.getattr_static(service, "settings", None), property
    )
    return ("settings", "_settings", "attributes") if public else ("_settings", "attributes")


def _pipecat_version() -> str | None:
    try:
        return version("pipecat-ai")
    except Exception:
        return None


def detect() -> Pipecat:
    """What this Pipecat has; ``Unsupported`` when it has no worker class or no recorder."""
    worker = first(WORKERS)
    recorder = find(RECORDER)
    observer = find(OBSERVER)
    if not isinstance(worker, type) or not isinstance(recorder, type) or observer is None:
        raise Unsupported("no PipelineWorker or PipelineTask, recorder or observers")
    start: RecorderStart = (
        "auto" if accepts(recorder.__init__, "auto_start_recording") else "at_start"
    )
    options = (
        {"observe_every_push": False} if accepts(observer.__init__, "observe_every_push") else {}
    )
    style: ObserverStyle = "data" if accepts(observer.on_push_frame, "data") else "args"
    transport = find(TRANSPORT)
    return Pipecat(
        version=_pipecat_version(),
        worker=worker,
        recorder_start=start,
        settings_from=_settings_from(),
        observer_options=options,
        observer_style=style,
        llm=one_class(LLM),
        stt=one_class(STT),
        tts=one_class(TTS),
        context_frames=classes(CONTEXT_FRAMES),
        stop_frames=classes(STOP_FRAMES),
        transport=transport if isinstance(transport, type) else None,
        dtmf_frames=classes(DTMF_FRAMES),
        end_task_frames=classes(END_TASK_FRAMES),
        error_frames=classes(ERROR_FRAMES),
    )


def log_choices(pipecat: Pipecat) -> None:
    """Each choice, once a process."""
    for name, choice in pipecat.choices().items():
        if (name, choice) not in _logged:
            _logged.add((name, choice))
            log.info("evalgent: Pipecat %s: %s", pipecat.version or "(version unknown)", choice)


def ends_on_unusable(policy: object) -> bool:
    """Whether the worker's ``processor_unusable_policy`` (1.8 and later) ends the call when a
    processor can no longer do its job (``END`` or ``CANCEL``); False when none was given."""
    return getattr(policy, "name", None) in UNUSABLE_ENDS


def children(node: object) -> list[object]:
    """A pipeline's processors (``processors``, or ``_processors`` up to 0.0.7x); none for a
    processor."""
    for name in CHILDREN:
        found = _read(node, name)
        if isinstance(found, list | tuple):
            return list(cast("list[object] | tuple[object, ...]", found))
    return []


# ----------------------------------------------------------------------------- the settings


def _given(value: object) -> bool:
    """A value set: not None, not blank, not Pipecat's NOT_GIVEN."""
    if value is None or type(value).__name__ == "NotGiven":
        return False
    return not (isinstance(value, str) and not value.strip())


def _read(holder: object, name: str) -> object:
    """``holder.name`` or ``holder[name]``, None when it fails (a Pipecat's own property
    included) or warns."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if isinstance(holder, Mapping):
                return cast("Mapping[str, object]", holder).get(name)
            return cast("object", getattr(holder, name, None))
    except Exception:
        return None


def setting(service: object, name: str, order: tuple[Source, ...]) -> object:
    """A service's setting (``model``, ``voice``, ``language``, ``system_instruction``), from
    the first place in ``order`` that has it; None when none does."""
    for source in order:
        if source == "attributes":
            candidates = [_read(service, attribute) for attribute in ATTRIBUTES.get(name, ())]
        else:
            candidates = [_read(_read(service, source), name)]
        for value in candidates:
            if _given(value):
                return value
    return None

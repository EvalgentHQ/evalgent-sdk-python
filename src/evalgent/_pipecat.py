"""Pipecat: every pipeline worker that runs a call, built after ``evalgent.init()``, is
observed, on every Pipecat 1.x: what differs between versions is found at ``init()``
(``_pipecat_compat``).

Pipecat decides tracing when a worker is built and can't take a processor into a built
pipeline, so ``init()`` wraps the worker class's ``__init__`` (``PipelineWorker``, or
``PipelineTask`` before 1.3), as OpenTelemetry's instrumentations do. A worker is a call when
its pipeline has an input and an output transport; Pipecat's own LLM workers and anything built
by Pipecat's tests or evals are left alone. Each call's worker then gets:

- tracing on, named by the call's ID: the client's ``conversation_id``, else one made here,
  also put in ``additional_span_attributes`` as ``evalgent.call_id``; Pipecat's spans go to the
  client's exporters only if the client had turned tracing on itself (see ``_tracing``);
- a stereo recorder at the pipeline's end (Pipecat's ``AudioBufferProcessor``: the caller left,
  the agent right), started with the pipeline, written to a temporary file in chunks as the
  call goes, stopped on ``EndFrame``, ``CancelFrame`` and ``StopFrame``, uploaded when the call
  ends unless ``record`` says no, and deleted;
- the setup read from the first context the agent's LLM gets (the system prompt and the tools)
  and from its services (vendor, model, voice, language), announced when Evalgent asks for it (see ``_calls``);
- the call's details at its end: build, environment, times, the setup's fingerprint and who
  ended the call;
- the phone line (see ``_phone``): the caller's line connected and the caller leaving
  from the transport's own events (any ``BaseTransport`` whose input or output is in the
  pipeline: its ``_call_event_handler`` is wrapped once), the agent's side closing the line
  from the transports' ``stop`` and ``cancel``, and keypad presses, the agent's end and fatal
  errors from the frames an observer sees; sent as ``end_reason`` and one span.

Nothing here raises into the pipeline: a failure is logged and the call goes on.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import logging
import re
import uuid
import wave
from collections.abc import Awaitable, Callable, Coroutine, Generator, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Final, cast

# Only what every Pipecat the SDK supports has; the rest comes from _pipecat_compat.
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    StartFrame,
)
from pipecat.observers.base_observer import BaseObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport

from evalgent import _agent, _calls, _consent, _instructions, _phone, _pipecat_compat
from evalgent._background import Background
from evalgent._calls import Announcer
from evalgent._client import Client
from evalgent._config import Config
from evalgent._pipecat_compat import Pipecat, RecorderStart
from evalgent._setup import Role, Service, Setup, Tool
from evalgent._tracing import ROUTE, Route, Tracing

if TYPE_CHECKING:
    from pipecat.observers.base_observer import FramePushed

__all__ = ["Observed", "install", "read_setup", "uninstall"]

log = logging.getLogger("evalgent")

_CHUNK_BYTES: Final = 1024 * 1024  # the recorder hands over each side's audio every ~1 MB
_STOP_WAIT_S: Final = 5.0  # for the recorder's last chunk after the call ends
_CALL_ID: Final = re.compile(r"^[^\s/]{1,200}$")  # what ingest takes
_S2S: Final = frozenset({"realtime", "live", "gemini_live", "nova_sonic", "ultravox"})
_NOT_CALLS: Final = ("pipecat.tests", "pipecat.evals")  # Pipecat's own harnesses
_MARK: Final = "_evalgent_original"
CALL: Final = "_evalgent_call"  # an observed worker's call
ROUTE_ATTR: Final = "_evalgent_route"  # an observed worker's route
_RUN_MARK: Final = "_evalgent_original_run"
LINE: Final = "_evalgent_line"  # the call a transport's input or output processor carries
_WATCHED: Final = "_evalgent_watched"  # a transport processor whose stop and cancel are watched
_EVENTS_MARK: Final = "_evalgent_original_events"
_EVENTS: Final = "_call_event_handler"  # how a transport's events reach its handlers
# The arguments the SDK gives a call's worker, where its class takes them (0.0.68 and later;
# additional_span_attributes from 0.0.71, observers from 0.0.60).
_ARGUMENTS: Final = (
    "conversation_id",
    "enable_tracing",
    "enable_turn_tracking",
    "additional_span_attributes",
    "observers",
)
_BASE_MODULES: Final = ("_service", "_services")  # pipecat.services.llm_service, ai_services…
_NOT_VENDORS: Final = frozenset({"settings", "stt_latency"})
_wrapped: list[tuple[type, bool, bool]] = []  # each class wrapped; whether init, run were its own
_wrapped_events: list[tuple[type, bool]] = []  # the transport class; whether its events' own


# ----------------------------------------------------------------------------- the setup


def _text(value: object) -> str | None:
    return (value.strip() or None) if isinstance(value, str) else None


def _language(value: object) -> str | None:
    """BCP-47 as Pipecat holds it (its ``Language`` enum's value, or a string)."""
    if value is None or type(value).__name__ == "NotGiven":
        return None
    return _text(getattr(value, "value", value))


def _items(value: object) -> list[Any]:
    return list(cast("list[Any]", value)) if isinstance(value, list | tuple) else []


def _mapping(value: object) -> Mapping[str, Any] | None:
    return cast("Mapping[str, Any]", value) if isinstance(value, Mapping) else None


def _processors(root: object) -> Iterator[object]:
    """Every processor in a pipeline, nested pipelines included, in order."""
    stack: list[object] = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(_pipecat_compat.children(node)))


def _vendor(service: object) -> tuple[str | None, list[str]]:
    """The vendor from the module of the first Pipecat class (pipecat.services.<vendor>.…, or
    pipecat.services.<vendor> before 0.0.67) the service is, so a client's own subclass still
    says whose it is; never one of Pipecat's own base modules."""
    for cls in type(service).__mro__:
        parts = cls.__module__.split(".")
        if len(parts) >= 3 and parts[:2] == ["pipecat", "services"]:
            if parts[2].endswith(_BASE_MODULES) or parts[2] in _NOT_VENDORS:
                continue
            return parts[2], parts[3:]
    return None, []


def _role(service: object, vendor: str | None, path: list[str], pipecat: Pipecat) -> Role | None:
    if isinstance(service, pipecat.llm):
        return "s2s" if _S2S.intersection(path) or vendor in _S2S else "llm"
    if isinstance(service, pipecat.stt):
        return "stt"
    if isinstance(service, pipecat.tts):
        return "tts"
    return None


def _services(pipeline: object, pipecat: Pipecat) -> tuple[list[Service], str | None]:
    """Each AI service's role, vendor, model, voice and language; and the LLM's own system
    instruction, when it has one."""
    found: list[Service] = []
    instruction: str | None = None
    order = pipecat.settings_from
    for proc in _processors(pipeline):
        vendor, path = _vendor(proc)
        role = _role(proc, vendor, path, pipecat)
        if role is None:
            continue
        found.append(
            Service(
                role=role,
                vendor=vendor,
                model=_text(_pipecat_compat.setting(proc, "model", order)),
                voice=_text(_pipecat_compat.setting(proc, "voice", order)),
                language=_language(_pipecat_compat.setting(proc, "language", order)),
            )
        )
        if role in ("llm", "s2s") and instruction is None:
            instruction = _text(_pipecat_compat.setting(proc, "system_instruction", order))
    return found, instruction


def _tool(entry: object) -> Tool | None:
    """A Pipecat FunctionSchema, or a dict in OpenAI's shape."""
    to_dict: object = getattr(entry, "to_default_dict", None)
    data = _mapping(to_dict() if callable(to_dict) else entry)
    fn = _mapping(data.get("function", data)) if data is not None else None
    name = _text(fn.get("name")) if fn is not None else None
    if fn is None or name is None:
        return None
    params = _mapping(fn.get("parameters"))
    return Tool(name, _text(fn.get("description")), dict(params) if params else None)


def _tools(context: object) -> list[Tool]:
    """The context's tools: a ToolsSchema's standard tools, or a list in OpenAI's shape."""
    schema: object = getattr(context, "tools", None)
    entries: object = getattr(schema, "standard_tools", schema)
    return [t for t in map(_tool, _items(entries)) if t is not None]


def _system_prompt(context: object) -> str | None:
    """The context's system messages, never a turn's words."""
    get: object = getattr(context, "get_messages", None)
    if not callable(get):
        return None
    try:
        messages: object = get()
    except Exception:
        return None
    parts: list[str] = []
    for message in map(_mapping, _items(messages)):
        if message is not None and message.get("role") == "system":
            content = _text(message.get("content"))
            if content:
                parts.append(content)
    return "\n\n".join(parts) or None


def read_setup(pipeline: object, context: object | None, pipecat: Pipecat) -> Setup:
    services, instruction = _services(pipeline, pipecat)
    prompt = instruction or (_system_prompt(context) if context is not None else None)
    tools = _tools(context) if context is not None else []
    return Setup(framework="pipecat", prompt=prompt, tools=tuple(tools), services=tuple(services))


def _first_context(pipeline: object) -> object | None:
    for proc in _processors(pipeline):
        context: object = getattr(proc, "context", None)
        if context is not None and callable(getattr(context, "get_messages", None)):
            return context
    return None


# ----------------------------------------------------------------------------- one call


class _Recorder(AudioBufferProcessor):
    """Pipecat's recorder, also stopped by ``StopFrame`` and noting when its first audio
    frame arrives: the recording's own start.

    Where Pipecat can't start it with the pipeline (no ``auto_start_recording`` before 1.5),
    it is started at ``StartFrame``; where Pipecat has no recording events (before 1.5), it
    tells the call itself when it started and stopped."""

    def __init__(self, call: _Call, start: RecorderStart, **kwargs: Any) -> None:
        if start == "auto":
            kwargs["auto_start_recording"] = True
        super().__init__(**kwargs)  # pyright: ignore[reportUnknownMemberType]
        self._call = call
        self._start = start
        self._signals = not self.has_event("on_recording_stopped")  # no events: it tells

    def has_event(self, name: str) -> bool:
        return _has_event(self, name)

    def _is_recording(self) -> bool:
        return bool(getattr(self, "_recording", False))

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        was = False
        try:  # Pipecat's private state, read defensively: the frame always goes on
            was = self._is_recording()
            if (
                self._call.recording_started_at is None
                and isinstance(frame, InputAudioRawFrame | OutputAudioRawFrame)
                and was
            ):
                self._call.recording_started_at = _calls.now()
            if isinstance(frame, self._call.sdk.pipecat.stop_frames):
                await self.stop_recording()
        except Exception as exc:
            log.debug("evalgent: the recorder's own step failed (%s)", type(exc).__name__)
        await super().process_frame(frame, direction)
        try:
            await self._started_or_stopped(frame, was)
        except Exception as exc:
            log.debug("evalgent: the recorder's own step failed (%s)", type(exc).__name__)

    async def _started_or_stopped(self, frame: Frame, was: bool) -> None:
        if self._start == "at_start" and isinstance(frame, StartFrame):
            await self.start_recording()
        if not self._signals:
            return
        now = self._is_recording()
        if now and not was:
            self._call.recording_began()
        elif was and not now:
            # After the last chunk's handler, which Pipecat has just scheduled (in order).
            asyncio.get_running_loop().call_soon(self._call.recording_ended)


class _Call:
    """One worker's call: its ID, times, recording and setup. Its methods run on the agent's
    loop, but ``_send``, which runs on the SDK's."""

    def __init__(self, sdk: Observed, call_id: str, pipeline: object, agent_id: str) -> None:
        self.sdk = sdk
        self.id = call_id
        self.agent_id = agent_id  # the agent this call is for
        # Sent at all: decided once, at its start (Evalgent may pause an agent or sample calls).
        self.kept = _instructions.STORE.admit(agent_id)
        self.pipeline = pipeline
        self.recorder: _Recorder | None = None
        self.started_at: str | None = None
        self.recording_started_at: str | None = None
        self.setup: Setup | None = None
        self.path: str | None = None
        self._wav: wave.Wave_write | None = None
        self._recording = False
        self._broken = False  # a write failed: no recording for this call (never a partial one)
        self._stopped = asyncio.Event()
        self._ending = False  # the call's end has begun (it is handled once)
        self._closed = False  # no more audio is written
        self.line = _phone.PhoneLine()  # who ended the call
        self.unusable_ends = False  # the worker's policy ends the call on an unusable processor
        self._pressed: set[int] = set()  # the keypad frames seen (an observer sees each hop)
        self._line_ended_ns: int | None = None  # the line ended; its span not yet sent
        self._line_sent = False
        self._aborted = False  # abort_recording(): nothing more written, the file deleted
        self._loop: asyncio.AbstractEventLoop | None = None  # the agent's, where audio is written

    # The recorder's events (or the recorder itself, where Pipecat has no such events).
    async def on_recording_started(self, _proc: object) -> None:
        self.recording_began()

    async def on_recording_stopped(self, _proc: object) -> None:
        self.recording_ended()

    def recording_began(self) -> None:
        self._recording = True

    def recording_ended(self) -> None:
        self._stopped.set()

    @property
    def ending(self) -> bool:
        """Whether the call's end has begun (it is handled once)."""
        return self._ending

    async def on_audio_data(
        self, _proc: object, audio: bytes, sample_rate: int, channels: int
    ) -> None:
        if self._aborted:
            self._stop_writing()
            return
        if not audio or self._closed or self._broken:
            return
        try:
            if self._wav is None:
                self._loop = asyncio.get_running_loop()
                self.path = _calls.temporary(".wav")
                self._wav = wave.open(self.path, "wb")
                self._wav.setnchannels(channels)
                self._wav.setsampwidth(2)
                self._wav.setframerate(sample_rate)
            self._wav.writeframes(audio)
        except Exception as exc:
            log.warning("evalgent: the recording couldn't be written (%s)", type(exc).__name__)
            self._broken = True
            self._close()
            self._discard()

    def abort(self) -> None:
        """``abort_recording()``: no more audio is written and the file so far is deleted, on
        the agent's loop (where the recording is written), from any thread. Never raises."""
        self._aborted = True
        loop = self._loop
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if loop is None or running is loop or loop.is_closed():
            self._stop_writing()
            return
        try:
            loop.call_soon_threadsafe(self._stop_writing)
        except RuntimeError:  # its loop closed meanwhile
            self._stop_writing()

    def _stop_writing(self) -> None:
        self._closed = True
        self._broken = True
        self._close()
        self._discard()

    # The phone line.
    def saw(self, frame: object) -> None:
        """A frame the call's observer saw: a keypad press (its time only, never the digit),
        the agent's end, or a fatal error."""
        pipecat = self.sdk.pipecat
        if isinstance(frame, pipecat.dtmf_frames):
            key: object = getattr(frame, "id", None)
            mark = key if isinstance(key, int) else id(frame)
            if mark not in self._pressed and len(self._pressed) < _phone.MARKS:
                self._pressed.add(mark)
                self.line.pressed()
        elif isinstance(frame, pipecat.end_task_frames):
            self.line.agent_ended("end_task_frame")
        elif isinstance(frame, EndFrame):
            self.line.agent_ended("end_frame")
        elif isinstance(frame, pipecat.error_frames):
            unusable = getattr(getattr(frame, "processor", None), "is_usable", True) is False
            if getattr(frame, "fatal", False) is True:
                self.line.failed("error_frame")
            elif unusable and self.unusable_ends:
                self.line.failed("processor_unusable")

    def transport_event(self, name: str) -> None:
        """One of the call's transport's own events, by name."""
        if name in _pipecat_compat.CALLER_CONNECTED:
            self.line.connected()
        elif name in _pipecat_compat.CALLER_LEFT:
            self.line.caller_left(name.removeprefix("on_"))

    def closing(self, frame: object) -> None:
        """One of the call's transports is stopping (an ``EndFrame``: the agent's end) or is
        cancelled: the agent's side is closing the line."""
        self.line.closing("end_frame" if isinstance(frame, EndFrame) else None)

    def after_run(self, route: Route | None) -> None:
        """The worker's run is over, so Pipecat's conversation span has ended (its cleanup ends
        it, in every Pipecat that traces): the line's span now, through the Evalgent processor
        the worker's spans take (its route), so it is exported with them or after them."""
        if self._line_ended_ns is None or self._line_sent or not self.sdk.config.trace:
            return
        if not self.kept or _instructions.STORE.paused(self.agent_id):
            return
        self._line_sent = True
        tracing = self.sdk.tracing
        _phone.send(
            tracing,
            lambda: tracing.pipecat_spans(route),
            self.id,
            self.line,
            self._line_ended_ns,
            agent_id=self.agent_id,
        )

    # The worker's events.
    async def on_started(self, _worker: object, _frame: object) -> None:
        self.started_at = self.started_at or _calls.now()
        self.line.started()

    async def on_finished(self, _worker: object, _frame: object) -> None:
        try:
            await self._end()
        except Exception as exc:
            log.warning("evalgent: the call's end wasn't sent (%s)", type(exc).__name__)

    def read_setup(self, context: object | None = None) -> None:
        if self.setup is not None or not self.sdk.config.announce:
            return
        try:
            found = context if context is not None else _first_context(self.pipeline)
            setup = read_setup(self.pipeline, found, self.sdk.pipecat)
            self.setup = _calls.templated(setup, self.sdk.config)
            _ = self.setup.fingerprint  # its JSON must be encodable
        except Exception as exc:
            log.warning("evalgent: the agent's setup couldn't be read (%s)", type(exc).__name__)
            self.setup = None
            return
        announcement = self.sdk.announcer.at_first_call(self.setup, self.agent_id)  # a template
        self.sdk.background.submit(announcement, droppable=True)

    async def _end(self) -> None:
        if self._ending:
            return
        self._ending = True
        ended_ns = _phone.now_ns()
        ended_at = _calls.iso(ended_ns / 1e9) or _calls.now()
        if self._recording and not self._stopped.is_set():  # the recorder's last chunk
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stopped.wait(), _STOP_WAIT_S)
        self._closed = True
        self._close()
        self.read_setup()
        ended = self.line.end()  # who ended the call, once
        self._line_ended_ns = ended_ns  # its span is sent after the worker's run (after_run)
        upload = self.path is not None and await self.sdk.config.records(self.id)
        if self.path is not None and not upload:
            self._discard()
        sending = self.sdk.background.submit(self._send(ended_at, upload, ended.end_reason))
        await _calls.wait(sending, self.sdk.config.end_wait_s)

    def _close(self) -> None:
        if self._wav is not None:
            with contextlib.suppress(Exception):
                self._wav.close()
            self._wav = None

    def _discard(self) -> None:
        _calls.unlink(self.path)
        self.path = None

    async def _send(self, ended_at: str, upload: bool, end_reason: str | None = None) -> None:
        """On the SDK's loop: the call's details, its setup if Evalgent asks for it,
        then the recording (a WAV); the temporary file is deleted whatever happens."""
        try:
            recording = None
            if upload and self.path is not None:
                started = self.recording_started_at or self.started_at
                recording = _calls.Recording(self.path, "wav", started)
            await _calls.end(
                self.sdk.announcer,
                self.id,
                started_at=self.started_at,
                ended_at=ended_at,
                setup=self.setup,
                recording=recording,
                end_reason=end_reason,
                agent_id=self.agent_id,
                kept=self.kept,
            )
        except Exception as exc:
            log.warning("evalgent: the call's end wasn't sent (%s)", type(exc).__name__)
        finally:
            self._discard()
            _consent.forget(self.id)


class _CallObserver(BaseObserver):
    """Reads the setup from the first context the agent's LLM is given, and the phone line's
    frames (Pipecat hands it a ``FramePushed``, 0.0.67 and later)."""

    def __init__(self, call: _Call) -> None:
        options = call.sdk.pipecat.observer_options  # observe_every_push=False, where it exists
        super().__init__(**options)  # pyright: ignore[reportUnknownMemberType]
        self._call = call

    async def on_push_frame(self, data: FramePushed) -> None:
        self._seen(getattr(data, "frame", None))

    def _seen(self, frame: object) -> None:
        try:
            if self._call.setup is None and isinstance(
                frame, self._call.sdk.pipecat.context_frames
            ):
                self._call.read_setup(cast("Any", frame).context)
        except Exception as exc:  # never into the pipeline
            log.warning("evalgent: the agent's setup couldn't be read (%s)", type(exc).__name__)
        try:
            self._call.saw(frame)
        except Exception as exc:  # never into the pipeline
            log.debug("evalgent: a frame of the phone line wasn't read (%s)", type(exc).__name__)


class _CallObserverArgs(_CallObserver):
    """The same, called with five arguments (before 0.0.67): Pipecat calls an observer so when
    its ``on_push_frame`` takes more than one."""

    async def on_push_frame(  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]
        self, src: object, dst: object, frame: object, direction: object, timestamp: int
    ) -> None:
        self._seen(frame)


def _observer(call: _Call) -> _CallObserver:
    """The call's observer, called the way this Pipecat calls observers."""
    if call.sdk.pipecat.observer_style == "args":
        return _CallObserverArgs(call)
    return _CallObserver(call)


# ----------------------------------------------------------------------------- the workers


def _llm_workers() -> tuple[type, ...]:
    """Pipecat's own LLM workers (not calls), where this Pipecat has them."""
    try:
        from pipecat.workers.llm.llm_worker import LLMWorker
    except ImportError:
        return ()
    return (LLMWorker,)


class Observed:
    """What ``init()`` installed for Pipecat: what this Pipecat has, the settings, the client,
    the announcements and the tracing."""

    def __init__(
        self, config: Config, client: Client, background: Background, tracing: Tracing
    ) -> None:
        self.pipecat = _pipecat_compat.detect()  # Unsupported: init() says no
        _pipecat_compat.log_choices(self.pipecat)
        # The arguments the SDK gives a call's worker, where its class takes them.
        self.takes = frozenset(name for name in _ARGUMENTS if self.pipecat.takes(name))
        self.config = config
        self.client = client
        self.background = background
        self.tracing = tracing
        self.announcer = Announcer(config, client, "pipecat", self.pipecat.version)

    def wants(self, worker: object, pipeline: object, caller: str) -> bool:
        """A worker that runs a call: its pipeline has an input and an output transport;
        never one of Pipecat's LLM workers, nor one Pipecat's tests or evals build."""
        if caller.startswith(_NOT_CALLS) or isinstance(worker, _llm_workers()):
            return False
        procs = list(_processors(pipeline))
        return any(isinstance(p, BaseInputTransport) for p in procs) and any(
            isinstance(p, BaseOutputTransport) for p in procs
        )

    def observe(
        self, pipeline: object, kwargs: dict[str, Any]
    ) -> tuple[object, dict[str, Any], _Call]:
        """The pipeline and arguments a worker is built with, and its call.

        Tracing: with ``trace`` on (the default), Pipecat's tracing is turned on for the call
        unless the client turned it off itself (``enable_tracing=False``: then this call has no
        Pipecat spans, and its turn tracking is left as given too). With ``trace`` off, the
        worker's tracing arguments are left exactly as given."""
        trace = self.config.trace
        if trace:
            self.tracing.route_pipecat()
        takes = self.takes
        # The client's conversation_id, else one made here (the only one before 0.0.68).
        call_id = _text(kwargs.get("conversation_id")) or str(uuid.uuid4())
        if not _CALL_ID.match(call_id):
            log.warning(
                "evalgent: conversation_id has a space or a /, or is too long: Evalgent refuses it"
            )
        if "conversation_id" in takes:
            kwargs["conversation_id"] = call_id
        refused = kwargs.get("enable_tracing") is False  # the client's own choice, kept
        if refused and trace:
            log.info("evalgent: enable_tracing=False given: this call has no Pipecat spans")
        if trace and not refused:
            if "enable_tracing" in takes:
                kwargs["enable_tracing"] = True
            if "enable_turn_tracking" in takes and kwargs.get("enable_turn_tracking") is not False:
                kwargs["enable_turn_tracking"] = True  # Pipecat traces only with turns tracked
        if "additional_span_attributes" in takes:  # 0.0.71 and later
            names: dict[str, Any] = dict(kwargs.get("additional_span_attributes") or {})
            names["evalgent.call_id"] = call_id
            kwargs["additional_span_attributes"] = names
        # The agent it's for: agent(...) around building it, else the service's.
        call = _Call(self, call_id, pipeline, _agent.for_call(self.config, _agent.GIVEN.get()))
        call.unusable_ends = _pipecat_compat.ends_on_unusable(
            kwargs.get("processor_unusable_policy")
        )
        _consent.register(call)  # abort_recording(call_id) reaches it
        for proc in _processors(pipeline):
            if isinstance(proc, BaseInputTransport | BaseOutputTransport):
                _watch_transport(proc, call)
        built: object = pipeline
        if self.config.record is not False and call.kept:  # a call not sent isn't recorded
            start = self.pipecat.recorder_start
            recorder = _Recorder(call, start, num_channels=2, buffer_size=_CHUNK_BYTES)
            for event, handler in (
                ("on_recording_started", call.on_recording_started),
                ("on_recording_stopped", call.on_recording_stopped),
                ("on_audio_data", call.on_audio_data),
            ):
                if recorder.has_event(event):  # the events this Pipecat's recorder has
                    _on(recorder, event, handler)
            call.recorder = recorder
            built = Pipeline([pipeline, recorder])  # pyright: ignore[reportArgumentType]
        # The setup (else read at the call's end) and the phone line's frames.
        if "observers" in takes:
            observers: list[Any] = list(kwargs.get("observers") or [])
            observers.append(_observer(call))
            kwargs["observers"] = observers
        return built, kwargs, call


def _watch_transport(proc: object, call: _Call) -> None:
    """One of the call's transport processors: it carries the call (its transport's events say
    the caller came or left), and its ``stop`` and ``cancel`` say the agent's side is closing
    the line (wrapped once on the instance; a later call's worker takes it over)."""
    setattr(proc, LINE, call)
    if getattr(proc, _WATCHED, False):
        return
    for name in ("stop", "cancel"):
        original: object = getattr(proc, name, None)
        if callable(original):
            setattr(proc, name, _closing(proc, cast("Callable[..., Awaitable[Any]]", original)))
    setattr(proc, _WATCHED, True)


def _closing(
    proc: object, original: Callable[..., Awaitable[Any]]
) -> Callable[..., Coroutine[Any, Any, Any]]:
    async def closing(frame: object, *args: Any, **kwargs: Any) -> Any:
        try:
            call: object = getattr(proc, LINE, None)
            if isinstance(call, _Call):
                call.closing(frame)
        except Exception as exc:  # never into the pipeline
            log.debug("evalgent: the line's close wasn't noted (%s)", type(exc).__name__)
        return await original(frame, *args, **kwargs)

    return closing


def _transport_event(transport: object, name: str) -> None:
    """A transport's event, for the call whose pipeline holds its input or output."""
    if name not in _pipecat_compat.CALLER_CONNECTED and name not in _pipecat_compat.CALLER_LEFT:
        return
    for side in ("_input", "_output"):
        call: object = getattr(getattr(transport, side, None), LINE, None)
        if isinstance(call, _Call):
            call.transport_event(name)
            return


def _hook_transport_events(pipecat: Pipecat) -> None:
    """Every transport's events, seen before its handlers run (so before a client's handler
    ends the call), once a process: ``BaseTransport._call_event_handler`` wrapped."""
    transport = pipecat.transport
    if transport is None or _EVENTS_MARK in vars(transport):
        return
    original: Callable[..., Awaitable[Any]] | None = getattr(transport, _EVENTS, None)
    if original is None:
        return
    own = _EVENTS in vars(transport)  # else inherited (BaseObject's, 0.0.67 and later)

    @functools.wraps(original)
    async def _call_event_handler(self: Any, event_name: str, *args: Any, **kwargs: Any) -> Any:
        try:
            _transport_event(self, event_name)
        except Exception as exc:  # never into the transport
            log.debug("evalgent: a transport's event wasn't read (%s)", type(exc).__name__)
        return await original(self, event_name, *args, **kwargs)

    setattr(transport, _EVENTS_MARK, original)
    setattr(transport, _EVENTS, _call_event_handler)
    _wrapped_events.append((transport, own))


def _on(source: Any, event: str, handler: Callable[..., Awaitable[None]]) -> None:
    """Pipecat's ``add_event_handler`` (untyped there)."""
    source.add_event_handler(event, handler)


def _has_event(source: object, name: str) -> bool:
    """Whether a Pipecat object has this event (``add_event_handler`` fails or warns when it
    hasn't; 0.0.55's ``PipelineTask`` has no events at all)."""
    handlers: object = getattr(source, "_event_handlers", None)
    return isinstance(handlers, Mapping) and name in handlers


def _on_worker_events(worker: object, call: _Call) -> None:
    """The call's start and end on the worker's events, where it has them; else the worker's
    ``run`` starts and ends it (before 0.0.68)."""
    if _has_event(worker, _pipecat_compat.START_EVENT):
        _on(worker, _pipecat_compat.START_EVENT, call.on_started)
    for group in _pipecat_compat.END_EVENTS:
        if all(_has_event(worker, event) for event in group):
            for event in group:
                _on(worker, event, call.on_finished)
            return


def _caller() -> str:
    frame = inspect.currentframe()
    try:
        outer = frame.f_back.f_back if frame and frame.f_back else None
        return str(outer.f_globals.get("__name__", "")) if outer else ""
    finally:
        del frame


def install(observed: Observed) -> None:
    """Wrap the worker class's ``__init__`` and ``run`` (once) so each call's worker built after
    this is observed, and the transports' events (the phone line)."""
    _hook_transport_events(observed.pipecat)
    worker_class = observed.pipecat.worker
    if _MARK in vars(worker_class):
        return
    own = "__init__" in vars(worker_class), "run" in vars(worker_class)  # else inherited
    original: Callable[..., None] = getattr(worker_class, "__init__")  # noqa: B009
    signature = inspect.signature(original)

    @functools.wraps(original)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        call: _Call | None = None
        route: Route | None = None
        given_args, given_kwargs = args, kwargs
        try:
            given = args[0] if args else kwargs.get("pipeline")
            if given is not None and observed.wants(self, given, _caller()):
                # This worker's own arguments decide where its spans go.
                if not observed.config.trace:
                    route = None  # Pipecat's tracers as without the SDK
                elif kwargs.get("enable_tracing") is True:
                    route = "shared"
                else:
                    route = "own"
                rest = {k: v for k, v in kwargs.items() if k != "pipeline"}
                built, rest, call = observed.observe(given, rest)
                new_args = (built, *args[1:]) if args else ()
                new_kwargs = rest if args else {**rest, "pipeline": built}
                signature.bind(self, *new_args, **new_kwargs)  # this Pipecat takes them
                args, kwargs = new_args, new_kwargs
        except Exception as exc:  # never in the agent's way: the client's own arguments
            log.warning("evalgent: this call isn't observed (%s)", type(exc).__name__)
            call, route, args, kwargs = None, None, given_args, given_kwargs
        token = ROUTE.set(route)  # the tracers Pipecat takes while building (the turn tracer)
        agent = _agent.CALL.set(call.agent_id) if call is not None else None
        kept = _agent.KEPT.set(call.kept) if call is not None else None
        try:
            original(self, *args, **kwargs)
        except Exception as exc:
            if call is None:
                raise  # the client's own arguments: the client's own error
            # This Pipecat took the SDK's arguments, then failed on them: the client's own
            # arguments, unobserved, never an error in the client's code.
            log.warning("evalgent: this call isn't observed (%s)", type(exc).__name__)
            call, route = None, None
            ROUTE.reset(token)
            token = ROUTE.set(None)
            if agent is not None:
                _agent.CALL.reset(agent)
                agent = None
            if kept is not None:
                _agent.KEPT.reset(kept)
                kept = None
            original(self, *given_args, **given_kwargs)
        finally:
            ROUTE.reset(token)
            if agent is not None:
                _agent.CALL.reset(agent)
            if kept is not None:
                _agent.KEPT.reset(kept)
        if call is not None:
            try:
                setattr(self, ROUTE_ATTR, route)
                setattr(self, CALL, call)
                _on_worker_events(self, call)
            except Exception as exc:
                log.warning("evalgent: this call's end won't be sent (%s)", type(exc).__name__)

    original_run: Callable[..., Coroutine[Any, Any, Any]] = getattr(worker_class, "run")  # noqa: B009

    @functools.wraps(original_run)
    async def run(self: Any, *args: Any, **kwargs: Any) -> Any:
        """The worker's route for everything its run does, and the tasks it starts; the call's
        start and end where the worker has no events for them (before 0.0.68)."""
        token = ROUTE.set(getattr(self, ROUTE_ATTR, None))
        call: _Call | None = getattr(self, CALL, None)
        # Every span the run makes, in this task and the ones it starts, is this call's agent's.
        agent = _agent.CALL.set(call.agent_id) if call is not None else None
        kept = _agent.KEPT.set(call.kept) if call is not None else None
        if call is not None and not _has_event(self, _pipecat_compat.START_EVENT):
            call.started_at = call.started_at or _calls.now()
            call.line.started()
        try:
            return await original_run(self, *args, **kwargs)
        except Exception as exc:
            if call is not None:  # the pipeline failed: the call ended on an error
                call.line.failed(type(exc).__name__)  # its type's name only, never its text
            raise
        finally:
            ROUTE.reset(token)
            if agent is not None:
                _agent.CALL.reset(agent)
            if kept is not None:
                _agent.KEPT.reset(kept)
            if call is not None and not call.ending:  # no end event, or none came (handled once)
                await call.on_finished(self, None)
            if call is not None:
                call.after_run(getattr(self, ROUTE_ATTR, None))  # never raises

    setattr(worker_class, _MARK, original)
    setattr(worker_class, _RUN_MARK, original_run)
    setattr(worker_class, "__init__", __init__)  # noqa: B010
    setattr(worker_class, "run", run)  # noqa: B010
    _wrapped.append((worker_class, *own))


def uninstall() -> None:
    """Restore each wrapped worker class's ``__init__`` and ``run``, and the transports' events
    (tests)."""
    while _wrapped_events:
        transport, own = _wrapped_events.pop()
        saved: object = vars(transport).get(_EVENTS_MARK)
        if saved is not None:
            if own:
                setattr(transport, _EVENTS, saved)
            else:
                delattr(transport, _EVENTS)  # inherited: BaseObject's again
            delattr(transport, _EVENTS_MARK)
    while _wrapped:
        worker_class, own_init, own_run = _wrapped.pop()
        for name, mark, own in (("__init__", _MARK, own_init), ("run", _RUN_MARK, own_run)):
            original: object = vars(worker_class).get(mark)
            if original is None:
                continue
            if own:
                setattr(worker_class, name, original)
            else:
                delattr(worker_class, name)  # inherited: the parent's again
            delattr(worker_class, mark)


@contextlib.contextmanager
def as_worker(worker: object) -> Generator[None]:
    """Code run as an observed worker runs (tests, and anything wanting its route)."""
    token = ROUTE.set(getattr(worker, ROUTE_ATTR, None))
    call: _Call | None = getattr(worker, CALL, None)
    agent = _agent.CALL.set(call.agent_id if call is not None else None)
    kept = _agent.KEPT.set(call.kept if call is not None else True)
    try:
        yield
    finally:
        _agent.KEPT.reset(kept)
        _agent.CALL.reset(agent)
        ROUTE.reset(token)

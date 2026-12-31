"""LiveKit Agents: one call per job, before ``session.start()``.

    import evalgent
    from evalgent import livekit as evalgent_livekit

    evalgent.init()                         # once at start-up: the settings

    async def entrypoint(ctx: JobContext) -> None:
        session = AgentSession(...)
        evalgent_livekit.observe(ctx, session)  # before session.start()
        await session.start(agent=MyAgent(), room=ctx.room)

Each observed job then gets:

- tracing through LiveKit's own tracer: Evalgent's processor joins the provider the client gave
  ``livekit.agents.telemetry`` (else the global one, which LiveKit's tracer follows); with
  neither, LiveKit is given the SDK's own provider, with Evalgent's names as its span metadata.
  The client's exporters see what they saw before. The call is named by its room:
  the room's SID is the call's ID everywhere; on a span LiveKit didn't name itself
  (before 1.8.0, always), the SDK stamps it as ``room_id``;
- both sides recorded by LiveKit's own ``RecorderIO`` (stereo Ogg/Opus: the caller on channel
  0, left, the agent on channel 1, right, where its audio was actually played), wrapped around
  the session's audio once ``session.start()`` has set it up, independent of LiveKit Cloud's
  recording; uploaded as recorded at the job's end unless ``record`` says no, and
  deleted;
- the setup read from the agent ``session.start()`` was given (its instructions as written, its
  tools) and the services it runs (the agent's, else the session's: provider, model, and the
  voice and language where the plugin exposes them), announced when Evalgent asks for it
  (see ``_calls``);
- the call's details at the job's end (``ctx.add_shutdown_callback``), with the setup's
  fingerprint and who ended the call;
- the phone line (see ``_phone``), from LiveKit's own events: the caller (the
  first participant of LiveKit's default kinds: SIP, standard, connector) joining the room and
  leaving it (how the call ended by its disconnect reason, ``_CALLER_REASONS``), the agent's
  room disconnecting (``_ROOM_REASONS``), the room's DTMF events (a time each, never the
  digit), a SIP transfer LiveKit's API reports successful (the call ended as transferred, from
  when it was asked), the session's error close, and the agent's code closing the session
  (``aclose()`` or ``shutdown()``, but not the job's own shutdown); sent as ``end_reason`` and
  one span.

Nothing here raises into the agent: a failure is logged and the call goes on.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import logging
import os
import time
from collections.abc import Callable, Coroutine, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, Literal, cast

try:
    from livekit.agents import AgentSession, JobContext
    from livekit.agents import llm as lk_llm
    from livekit.agents import stt as lk_stt
    from livekit.agents import tts as lk_tts
except ImportError as missing:  # the client's own import: say what to install
    raise ImportError(
        'evalgent.livekit needs LiveKit Agents 1.2.3 or newer: pip install "evalgent[livekit]"'
    ) from missing
from opentelemetry import trace

if TYPE_CHECKING:
    from livekit.agents.voice.recorder_io import RecorderIO
from opentelemetry.sdk.trace import Span
from opentelemetry.trace import ProxyTracerProvider

import evalgent
from evalgent import _agent, _calls, _consent, _instructions, _phone, _tracing
from evalgent._background import Background
from evalgent._client import Client
from evalgent._config import Config
from evalgent._setup import Role, Service, Setup, Tool
from evalgent._tracing import Tracing

__all__ = ["observe"]

log = logging.getLogger("evalgent")

_CLOSE_WAIT_S: Final = 5.0  # for the recorder to finish its file
# The whole end (file, consent, sends): LiveKit kills a job's process shutdown_process_timeout
# (10 s by default) after it starts shutting down.
_END_CAP_S = 8.0
# The line's span waits for LiveKit's session span to end: within the call's end at most
# _LINE_WAIT_S (then the details go first), and is sent anyway after _SPAN_WAIT_S.
_LINE_WAIT_S: Final = 1.0
_SPAN_WAIT_S: Final = 10.0
_TRANSFER_WAIT_S: Final = 3.0  # a SIP transfer still being asked when the call ends
_POLL_S: Final = 0.02
_MARK: Final = "_evalgent_call"
_CONVERSATION: Final = "gen_ai.conversation.id"
# The phone line: how the call ended, by the caller's disconnect reason
# (rtc.DisconnectReason's names; none given is the participant leaving). Any other reason
# (a duplicate identity, the server shutting down, a migration, the signal closing, the room
# closing, an agent error, …) says nothing.
_CALLER_REASONS: Final[Mapping[str, tuple[_phone.Outcome, str]]] = {
    "CLIENT_INITIATED": ("caller", "participant_left"),
    "UNKNOWN_REASON": ("caller", "participant_left"),
    "PARTICIPANT_REMOVED": ("agent", "participant_removed"),
    "ROOM_DELETED": ("agent", "room_deleted"),
    "SIP_TRUNK_FAILURE": ("error", "sip_trunk_failure"),
    "MEDIA_FAILURE": ("error", "media_failure"),
    "CONNECTION_TIMEOUT": ("error", "connection_timeout"),
    "USER_REJECTED": ("rejected", "user_rejected"),  # an outgoing call: the callee rejected it
    "USER_UNAVAILABLE": ("no_answer", "user_unavailable"),  # … didn't answer in time
}
# The agent's own room disconnecting mid-call, by its reason (the rest say nothing).
_ROOM_REASONS: Final[Mapping[str, tuple[_phone.Outcome, str]]] = {
    "ROOM_DELETED": ("agent", "room_deleted"),
    "MEDIA_FAILURE": ("error", "media_failure"),
    "CONNECTION_TIMEOUT": ("error", "connection_timeout"),
}
_JOB: Final = ("livekit.agents.ipc",)  # the job's own shutdown closes the session from here
_TRANSFER_MARK: Final = "_evalgent_original_transfer"

_announcers: dict[int, _calls.Announcer] = {}
_lines: dict[str, set[_Call]] = {}  # the calls going on, by room name (a SIP transfer's)
_wrapped_transfer: list[tuple[type, bool]] = []


# ----------------------------------------------------------------------------- tracing


@functools.lru_cache(maxsize=4)
def _takes_required(get_job_context: Callable[..., object]) -> bool:
    """Whether LiveKit's get_job_context takes ``required`` (1.5.3 and later)."""
    try:
        return "required" in inspect.signature(get_job_context).parameters
    except (TypeError, ValueError):
        return False


def _job_context() -> object | None:
    """The current job's context, or None: before 1.5.3 get_job_context takes no ``required``
    and raises RuntimeError outside a job."""
    from livekit.agents import get_job_context

    if _takes_required(get_job_context):
        return get_job_context(required=False)
    try:
        return get_job_context()
    except RuntimeError:
        return None


def _stamp_room(span: Span) -> None:
    """LiveKit names a span's call itself (1.8.5+: ``gen_ai.conversation.id``; with metadata,
    ``room_id``); where it didn't, the room's SID as ``room_id``. It runs inside
    LiveKit's span start, so it never raises: a span it can't stamp goes on unstamped."""
    try:
        attributes = span.attributes or {}
        if _CONVERSATION in attributes or "room_id" in attributes:
            return
        ctx = _job_context()
        sid = _text(getattr(getattr(getattr(ctx, "job", None), "room", None), "sid", None))
        if sid:
            span.set_attribute("room_id", sid)
    except Exception as exc:
        log.debug("evalgent: a span's room couldn't be stamped (%s)", type(exc).__name__)


def _livekit_names_rooms() -> bool:
    """Whether LiveKit names each span's call itself on a provider it was given with
    metadata (1.8.0 and later: the job's room on every span)."""
    try:
        from livekit.agents.telemetry import traces
    except ImportError:
        return False
    return hasattr(traces, "_job_stamp_attributes")


def _join_tracing(tracing: Tracing) -> object:
    """Evalgent's processor on LiveKit's provider: the one the client gave LiveKit, else the
    global one (LiveKit's tracer follows it), where the SDK can reach it; a provider it can't
    reach is left alone. Only when neither LiveKit nor the global one has a provider is
    LiveKit given the SDK's own (once). The provider LiveKit's spans take, returned."""
    from livekit.agents.telemetry import set_tracer_provider, traces

    current: object = getattr(traces.tracer, "_tracer_provider", None)
    if current is None or isinstance(current, ProxyTracerProvider):
        current = trace.get_tracer_provider()  # LiveKit's tracer follows the global one
    if not (_tracing.unset(current) and _tracing.unset(trace.get_tracer_provider())):
        tracing.join_reachable(current, _tracing.LIVEKIT, _tracing.is_livekit, _stamp_room)
        return current
    own = tracing.own()
    if not tracing.first(own, _tracing.LIVEKIT):
        return own
    if not _livekit_names_rooms():  # before 1.8.0: the SDK names each span's call
        tracing.stamp(own, _tracing.is_livekit, _stamp_room)
    # Not the agent: LiveKit stamps these after the SDK's processor, and each call's own agent
    # is stamped by that processor.
    names = {
        k: v for k, v in _tracing.attributes(tracing.config).items() if k != "evalgent.agent_id"
    }
    try:  # LiveKit then also stamps the room and job on every span (1.8.0+)
        set_tracer_provider(own, metadata=dict(names))
    except TypeError:
        set_tracer_provider(own)
    return own


# ----------------------------------------------------------------------------- the setup


def _text(value: object) -> str | None:
    return (value.strip() or None) if isinstance(value, str) else None


def _given(value: object) -> object | None:
    return None if value is None or type(value).__name__ == "NotGiven" else value


def _known(value: object) -> str | None:
    text = _text(value)
    return None if text is None or text.lower() == "unknown" else text


def _vendor(service: object) -> str | None:
    provider = _known(getattr(service, "provider", None))
    if provider:
        return provider.lower()
    for cls in type(service).__mro__:  # livekit.plugins.<vendor>.…
        parts = cls.__module__.split(".")
        if len(parts) > 2 and parts[:2] == ["livekit", "plugins"]:
            return parts[2]
    return None


def _option(service: object, *names: str) -> str | None:
    """A plugin's option (``_opts.<name>``), where it exposes one as text."""
    opts: object = getattr(service, "_opts", None)
    for name in names:
        value: object = getattr(opts, name, None)
        value = getattr(value, "id", value) if not isinstance(value, str) else value
        if text := _known(value):
            return text
    return None


def _service(role: Role, service: object) -> Service:
    return Service(
        role=role,
        vendor=_vendor(service),
        model=_known(getattr(service, "model", None)),
        voice=_option(service, "voice", "voice_id") if role == "tts" else None,
        language=_option(service, "language") if role in ("stt", "tts") else None,
    )


def _services(agent: object, session: object) -> list[Service]:
    found: list[Service] = []
    for name in ("stt", "llm", "tts"):
        service: object = _given(getattr(agent, name, None)) or _given(getattr(session, name, None))
        role: Role | None = (
            "s2s" if isinstance(service, lk_llm.RealtimeModel)
            else "llm" if isinstance(service, lk_llm.LLM)
            else "stt" if isinstance(service, lk_stt.STT)
            else "tts" if isinstance(service, lk_tts.TTS)
            else None
        )  # fmt: skip
        if role is not None:
            found.append(_service(role, cast(object, service)))
    return found


def _mapping(value: object) -> Mapping[str, Any] | None:
    return cast("Mapping[str, Any]", value) if isinstance(value, Mapping) else None


def _llm_class(name: str) -> type | None:
    """One of LiveKit's tool classes, where this LiveKit has it (a class from 1.3.11, a
    runtime-checkable Protocol before; Toolset only from 1.3.11)."""
    found: object = getattr(lk_llm, name, None)
    return found if isinstance(found, type) else None


def _flatten(tools: Sequence[object]) -> Iterator[object]:
    toolset = _llm_class("Toolset")
    for tool in tools:
        if toolset is not None and isinstance(tool, toolset):
            yield from _flatten(list(cast("Any", tool).tools))
        else:
            yield tool


def _raw_schema(tool: object) -> Mapping[str, Any] | None:
    """A raw tool's schema: its ``info`` (1.3.11 and later), else LiveKit's marks on the
    function, read by ``get_raw_function_info`` (before 1.3.11)."""
    info: object = getattr(tool, "info", None)
    if info is None:
        from livekit.agents.llm import tool_context

        read: object = getattr(tool_context, "get_raw_function_info", None)
        info = cast("Callable[[object], object]", read)(tool) if callable(read) else None
    return _mapping(getattr(info, "raw_schema", None))


def _tool_kind(tool: object) -> Literal["function", "raw"] | None:
    """A function tool or a raw one: by class from 1.3.11; before, LiveKit's own
    ``is_function_tool`` / ``is_raw_function_tool`` (its Protocols' marks are name-mangled,
    so isinstance can't tell)."""
    function_tool, raw_tool = _llm_class("FunctionTool"), _llm_class("RawFunctionTool")
    if function_tool is not None and isinstance(tool, function_tool):
        return "function"
    if raw_tool is not None and isinstance(tool, raw_tool):
        return "raw"
    from livekit.agents.llm import tool_context

    for kind, name in (("function", "is_function_tool"), ("raw", "is_raw_function_tool")):
        test: object = getattr(tool_context, name, None)
        if callable(test) and cast("Callable[[object], object]", test)(tool):
            return cast("Literal['function', 'raw']", kind)
    return None


def _tool(tool: object) -> Tool | None:
    from livekit.agents.llm import utils

    lk_utils: Any = utils  # partly untyped
    schema: Mapping[str, Any] | None = None
    kind = _tool_kind(tool)
    if kind == "function":
        schema = _mapping(lk_utils.build_legacy_openai_schema(tool, internally_tagged=True))
    elif kind == "raw":
        schema = _raw_schema(tool)
    name = _text(schema.get("name")) if schema else None
    if schema is None or name is None:
        return None  # a provider's own tool (search, code) has no schema of ours
    params = _mapping(schema.get("parameters"))
    return Tool(name, _text(schema.get("description")), dict(params) if params else None)


def _prompt(agent: object) -> str | None:
    """The instructions as written: a template's placeholders stay."""
    instructions: object = getattr(agent, "instructions", None)
    render: object = getattr(instructions, "render", None)
    if callable(render):
        return _text(render(modality="audio"))  # the voice variant, nothing filled in
    return _text(instructions)


def read_setup(agent: object, session: object) -> Setup:
    tools_attr: object = getattr(agent, "tools", None)
    entries = list(cast("list[object]", tools_attr)) if isinstance(tools_attr, list) else []
    tools = [t for t in map(_tool, _flatten(entries)) if t is not None]
    return Setup(
        framework="livekit",
        prompt=_prompt(agent),
        tools=tuple(tools),
        services=tuple(_services(agent, session)),
    )


def _livekit_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("livekit-agents")
    except Exception:
        return None


# ----------------------------------------------------------------------------- one call


class _Call:
    """One job's call. Its methods run on the job's loop, but ``_send``, on the SDK's."""

    def __init__(
        self,
        config: Config,
        background: Background,
        tracing: Tracing,
        announcer: _calls.Announcer,
        ctx: object,
        session: AgentSession[Any],
    ) -> None:
        self.config = config
        self.background = background
        self.tracing = tracing
        self.announcer = announcer
        self.ctx = ctx
        self.session = session
        self.agent_id = config.agent_id  # the agent this call is for, set by observe()
        self.kept = True  # sent at all: decided by observe(), at its start
        self.started_at: str | None = None
        self.ended_at: str | None = None
        self.setup: Setup | None = None
        self.recorder: RecorderIO | None = None
        self.ogg: str | None = None
        self._recorder_started: float | None = None  # when the SDK started its recorder
        self._finishing: asyncio.Future[None] | None = None
        self._ended = False
        self._record_tried = False
        self.line = _phone.PhoneLine()  # who ended the call
        self.ended_ns: int | None = None
        self._caller: str | None = None  # the caller's identity in the room
        self.spans_provider: object = None  # the provider LiveKit's spans take
        self._line_sent: asyncio.Future[None] | None = None
        self._transfers_asked = 0  # SIP transfers asked of LiveKit, not yet answered
        self._no_transfer_asked = asyncio.Event()
        self._no_transfer_asked.set()
        self._aborted = False  # abort_recording(): the recorder closed, its file deleted
        self._loop: asyncio.AbstractEventLoop | None = None  # the job's, where it records

    @property
    def id(self) -> str | None:
        """The room's SID: LiveKit's name for the call."""
        job: object = getattr(self.ctx, "job", None)
        return _text(getattr(getattr(job, "room", None), "sid", None))

    @property
    def room_name(self) -> str | None:
        room: object = getattr(self.ctx, "room", None)
        job_room: object = getattr(getattr(self.ctx, "job", None), "room", None)
        return _text(getattr(room, "name", None)) or _text(getattr(job_room, "name", None))

    # The phone line: the room's events; each never raises.
    def find_caller(self) -> None:
        """The caller already in the room (it joined before the agent): its join time where
        LiveKit gives one, else now."""
        if self._caller is not None:
            return
        room: object = getattr(self.ctx, "room", None)
        found: object = getattr(room, "remote_participants", None)
        if not isinstance(found, Mapping):
            return
        for participant in cast("Mapping[str, object]", found).values():
            if _caller_kind(participant):
                self._caller = _text(getattr(participant, "identity", None))
                self.line.connected(_joined_ns(participant))
                return

    def on_participant_connected(self, participant: object) -> None:
        if self._caller is None and _caller_kind(participant):
            self._caller = _text(getattr(participant, "identity", None))
            self.line.connected()

    def on_participant_disconnected(self, participant: object) -> None:
        identity = _text(getattr(participant, "identity", None))
        if self._caller is None and _caller_kind(participant):
            self._caller = identity  # one that joined before the SDK looked
        if identity is None or identity != self._caller:
            return
        found = _CALLER_REASONS.get(_reason(getattr(participant, "disconnect_reason", None)) or "")
        if found is not None:
            self.line.ended_as(*found)

    def on_dtmf(self, _event: object) -> None:
        self.line.pressed()  # its time only: the event's digit is never read

    def on_room_disconnected(self, *args: object) -> None:
        """The agent's room disconnected: deleted (it removed the caller too), its connection
        failed or timed out, or else (nothing said)."""
        found = _ROOM_REASONS.get((_reason(args[0]) if args else None) or "")
        if found is not None:
            self.line.ended_as(*found)

    def agent_closes(self, by: str) -> None:
        """The session's ``aclose()`` or ``shutdown()`` was called from module ``by``: the
        agent's code (its own, or a LiveKit tool it runs, such as ``EndCallTool``), unless it
        is the job's own shutdown (1.3 and later), which says nothing of who ended the call."""
        if not by.startswith(_JOB):
            self.line.agent_ended("session_closed")

    def transfer_asked(self) -> None:
        """A SIP transfer of this call's room is being asked of LiveKit."""
        self._transfers_asked += 1
        self._no_transfer_asked.clear()

    def transfer_answered(self, asked_ns: int, succeeded: bool) -> None:
        """LiveKit answered it: a transfer that succeeded ends the call as transferred, from
        when it was asked."""
        self._transfers_asked = max(0, self._transfers_asked - 1)
        if not self._transfers_asked:
            self._no_transfer_asked.set()
        if succeeded:
            self.line.transferred(asked_ns=asked_ns)

    async def transfers_answered(self, timeout_s: float) -> None:
        """A transfer still being asked when the call ends (LiveKit can take the SIP caller out
        of the room before its API answers): waited for, at most ``timeout_s``."""
        if self._transfers_asked:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._no_transfer_asked.wait(), timeout_s)

    async def started(self, agent: object) -> None:
        """After ``session.start()``: the setup, the recorder around the session's audio, and
        the caller if it was in the room before the agent (the room is connected now)."""
        try:
            self.find_caller()
        except Exception as exc:
            log.debug("evalgent: the room's caller wasn't found (%s)", type(exc).__name__)
        if self.config.announce:
            try:
                self.setup = _calls.templated(read_setup(agent, self.session), self.config)
                _ = self.setup.fingerprint  # its JSON must be encodable
            except Exception as exc:
                log.warning("evalgent: the agent's setup couldn't be read (%s)", type(exc).__name__)
                self.setup = None
            else:
                announcement = self.announcer.at_first_call(self.setup, self.agent_id)
                self.background.submit(announcement, droppable=True)
        await self.record()  # if it couldn't be wrapped inside start() (another LiveKit)

    async def record(self) -> None:
        """The recorder around the session's audio, once: inside ``session.start()``, just
        before the agent's activity starts, so a greeting in ``on_enter`` is recorded from its
        first frame."""
        if self.config.record is False or self._record_tried or self._aborted or not self.kept:
            return
        session = self.session
        if session.input.audio is None or session.output.audio is None:
            return  # no audio yet (or a text-only session)
        self._record_tried = True
        try:
            self.ogg = _calls.temporary(".ogg")
            # Not part of LiveKit's documented surface: imported here, its failure stays here.
            from livekit.agents.voice.recorder_io import RecorderIO

            recorder = RecorderIO(agent_session=session)  # its own rate (48 kHz Opus)
            session.input.audio = recorder.record_input(session.input.audio)
            session.output.audio = recorder.record_output(session.output.audio)
            await recorder.start(output_path=self.ogg)
            self._recorder_started = time.time()
            self.recorder = recorder
            self._loop = asyncio.get_running_loop()
            _consent.register(self)  # abort_recording(room SID) reaches it
        except Exception as exc:
            log.warning("evalgent: this call isn't recorded (%s)", type(exc).__name__)
            _calls.unlink(self.ogg)
            self.ogg = None

    def abort(self) -> None:
        """``abort_recording()``: the recorder closed (the session's audio goes on, unrecorded)
        and its file deleted, on the job's loop, from any thread. Never raises."""
        self._aborted = True
        loop = self._loop
        if loop is None or loop.is_closed():
            return  # not recording yet: record() won't start
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        try:
            if running is loop:
                _keep_until_done(asyncio.ensure_future(self._abort_now()))
            else:
                asyncio.run_coroutine_threadsafe(self._abort_now(), loop)
        except RuntimeError as exc:  # its loop closed meanwhile
            log.debug("evalgent: the recording couldn't be aborted (%s)", type(exc).__name__)

    async def _abort_now(self) -> None:
        recorder, self.recorder = self.recorder, None
        if recorder is not None:
            try:
                await asyncio.wait_for(recorder.aclose(), _CLOSE_WAIT_S)
            except Exception as exc:
                log.debug("evalgent: the recorder didn't close (%s)", type(exc).__name__)
        _calls.unlink(self.ogg)
        self.ogg = None

    def on_close(self, event: object) -> None:
        """The session closed: the call's end starts now, before the job shuts down (LiveKit
        kills the job's process ``shutdown_process_timeout`` after that). Closed on
        an error, the call ended on it (from the error's own time)."""
        try:
            self._closed_by(event)
        except Exception as exc:
            log.debug("evalgent: the session's close wasn't read (%s)", type(exc).__name__)
        if self.ended_ns is None:
            self.ended_ns = _phone.now_ns()
            self.ended_at = self.ended_at or _calls.iso(self.ended_ns / 1e9)
        if self._finishing is None:
            self._finishing = asyncio.ensure_future(self._finish())

    def _closed_by(self, event: object) -> None:
        if event is None:  # the job's end, the session still open: nothing said
            return
        reason: object = getattr(event, "reason", None)
        reason = getattr(reason, "value", reason)  # CloseReason, a str enum
        if reason == "error":
            error: object = getattr(event, "error", None)
            code = _phone.cause(getattr(error, "type", None))  # llm_error, stt_error, …
            code = code or (type(error).__name__ if error is not None else "session_error")
            at: object = getattr(error, "timestamp", None)
            self.line.failed(code, int(at * 1e9) if isinstance(at, int | float) and at else None)
        elif reason == "task_completed":
            self.line.agent_ended("task_completed")

    async def _finish(self) -> None:
        """The recorder's file finished, consent asked, the sends started: all within
        ``_END_CAP_S``; what is still being sent then carries on in the background."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _END_CAP_S

        def left() -> float:
            return max(0.0, deadline - loop.time())

        try:
            if self.recorder is not None:
                try:
                    await asyncio.wait_for(self.recorder.aclose(), min(_CLOSE_WAIT_S, left()))
                except Exception as exc:
                    log.warning("evalgent: the recording wasn't finished (%s)", type(exc).__name__)
                    _calls.unlink(self.ogg)
                    self.ogg = None
            call_id = self.id
            if call_id is None:
                log.warning("evalgent: the job's room has no SID; the call's end isn't sent")
                _calls.unlink(self.ogg)
                self.ogg = None
                return
            upload = False
            if self.ogg is not None:
                try:
                    upload = await asyncio.wait_for(self.config.records(call_id), left())
                except TimeoutError:
                    log.warning("evalgent: record() didn't answer in time; not uploaded")
            if not upload:
                _calls.unlink(self.ogg)
                self.ogg = None
            await self.transfers_answered(min(_TRANSFER_WAIT_S, left()))
            ended = self.line.end()  # how the call ended, once
            line = self._send_line(call_id)  # before the flush that follows the details
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(line), min(_LINE_WAIT_S, left()))
            sending = self._send(call_id, self.ended_at or _calls.now(), ended.end_reason)
            future = self.background.submit(sending)
            await _calls.wait(future, min(self.config.end_wait_s, left()))
        except Exception as exc:
            log.warning("evalgent: the call's end wasn't sent (%s)", type(exc).__name__)
        finally:
            _unlisted(self)

    def _send_line(self, call_id: str) -> asyncio.Future[None]:
        """The line's span, once LiveKit's session span (the call's span) has ended, through
        the Evalgent processor LiveKit's spans take: exported with it or after it. LiveKit ends
        that span before the session's ``close`` event up to 1.8.0, after it (once the room's
        audio is closed) from 1.8.5; ``_session_span`` is None from then, in every version. A
        session whose span outlives ``_SPAN_WAIT_S`` is sent anyway. Once."""
        if self._line_sent is None:
            self._line_sent = asyncio.ensure_future(self._line_after_session(call_id))
            _keep.add(self._line_sent)
            self._line_sent.add_done_callback(_keep.discard)
        return self._line_sent

    async def _line_after_session(self, call_id: str) -> None:
        if not self.config.trace:  # no spans at all
            return
        if not self.kept or _instructions.STORE.paused(self.agent_id):
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _SPAN_WAIT_S
        while getattr(self.session, "_session_span", None) is not None:
            if loop.time() >= deadline:
                break
            await asyncio.sleep(_POLL_S)
        tracing = self.tracing
        _phone.send(
            tracing,
            lambda: tracing.spans_for(self.spans_provider, _tracing.LIVEKIT),
            call_id,
            self.line,
            self.ended_ns or _phone.now_ns(),
            agent_id=self.agent_id,
        )

    async def on_shutdown(self, _reason: str = "") -> None:
        """The job's end: the call's end if the session hasn't closed yet, waited for within
        ``_END_CAP_S`` in all."""
        if self._ended:
            return
        self._ended = True
        self.on_close(None)
        if self._finishing is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(self._finishing), _END_CAP_S)

    def _recording(self) -> _calls.Recording | None:
        """The recorder's file as recorded (Ogg/Opus, stereo), if it holds anything."""
        if self.ogg is None or not os.path.exists(self.ogg) or os.path.getsize(self.ogg) == 0:
            return None
        started: object = None
        with contextlib.suppress(Exception):  # no recording_started_at before 1.3
            started = getattr(self.recorder, "recording_started_at", None)
        if not isinstance(started, int | float):
            started = self._recorder_started  # the SDK's own: when it started the recorder
        return _calls.Recording(self.ogg, "ogg", _calls.iso(started))

    async def _send(self, call_id: str, ended_at: str, end_reason: str | None = None) -> None:
        """On the SDK's loop: the call's details, its setup if Evalgent asks for it,
        then the recording, then the call's spans (its phone line's too); the temporary file is
        deleted whatever happens."""
        try:
            await _calls.end(
                self.announcer,
                call_id,
                started_at=self.started_at,
                ended_at=ended_at,
                setup=self.setup,
                recording=self._recording(),
                end_reason=end_reason,
                agent_id=self.agent_id,
                kept=self.kept,
            )
            await asyncio.to_thread(self.tracing.flush, 5.0)  # ended with the session
        except Exception as exc:
            log.warning("evalgent: the call's end wasn't sent (%s)", type(exc).__name__)
        finally:
            _calls.unlink(self.ogg)
            self.ogg = None
            _consent.forget(call_id)


# ----------------------------------------------------------------------------- the phone line


@functools.lru_cache(maxsize=1)
def _caller_kinds() -> tuple[object, ...]:
    """The participant kinds LiveKit's session talks to by default (SIP and standard, and
    connector from 1.5): the caller is one of them, never another agent or an egress."""
    try:
        from livekit.agents.job import DEFAULT_PARTICIPANT_KINDS
    except ImportError:
        return ()
    return tuple(cast("list[object]", DEFAULT_PARTICIPANT_KINDS))


def _caller_kind(participant: object) -> bool:
    kinds = _caller_kinds()
    return not kinds or getattr(participant, "kind", None) in kinds


def _joined_ns(participant: object) -> int | None:
    """When the participant joined the room, where this LiveKit says (``joined_at``)."""
    joined: object = getattr(participant, "joined_at", None)
    stamp: object = getattr(joined, "timestamp", None)
    if callable(stamp):
        value: object = stamp()
        if isinstance(value, int | float) and value > 0:
            return int(value * 1e9)
    return None


def _reason(value: object) -> str | None:
    """An ``rtc.DisconnectReason`` by its name; ``UNKNOWN_REASON`` when none is given (an older
    LiveKit, or the server didn't say); None for a value this LiveKit can't name."""
    if value is None:
        return "UNKNOWN_REASON"
    from livekit import rtc

    try:
        return str(rtc.DisconnectReason.Name(cast("Any", value)))
    except Exception:
        return None


def _quietly(handler: Callable[..., None]) -> Callable[..., None]:
    """A room event's handler that never raises into the room."""

    @functools.wraps(handler)
    def quiet(*args: object) -> None:
        try:
            handler(*args)
        except Exception as exc:
            log.debug("evalgent: a room event wasn't read (%s)", type(exc).__name__)

    return quiet


def _watch_room(ctx: object, call: _Call) -> None:
    """The room's own events, for the phone line (where the job's room has them)."""
    room: object = getattr(ctx, "room", None)
    on: object = getattr(room, "on", None)
    if not callable(on):
        return
    for event, handler in (
        ("participant_connected", call.on_participant_connected),
        ("participant_disconnected", call.on_participant_disconnected),
        ("sip_dtmf_received", call.on_dtmf),
        ("disconnected", call.on_room_disconnected),
    ):
        on(event, _quietly(handler))
    call.find_caller()


def _closes(call: _Call, close: Callable[..., Any]) -> Callable[..., Any]:
    """The session's ``aclose`` or ``shutdown``, noting who called it, then itself (its
    coroutine, for ``aclose``, returned to be awaited as before)."""

    @functools.wraps(close)
    def closes(*args: Any, **kwargs: Any) -> Any:
        try:
            frame = inspect.currentframe()
            caller = frame.f_back if frame is not None else None
            by = str(caller.f_globals.get("__name__", "")) if caller is not None else ""
            del frame, caller
            call.agent_closes(by)
        except Exception as exc:  # never in the agent's way
            log.debug("evalgent: the session's close wasn't noted (%s)", type(exc).__name__)
        return close(*args, **kwargs)

    return closes


def _watch_closing(session: object, call: _Call) -> None:
    for name in ("aclose", "shutdown"):  # shutdown() from 1.3
        close: object = getattr(session, name, None)
        if callable(close):
            setattr(session, name, _closes(call, cast("Callable[..., Any]", close)))


def _listed(call: _Call) -> None:
    name = call.room_name
    if name is not None:
        _lines.setdefault(name, set()).add(call)


def _unlisted(call: _Call) -> None:
    name = call.room_name
    if name is not None and name in _lines:
        _lines[name].discard(call)
        if not _lines[name]:
            del _lines[name]


def _transfer_succeeded(response: object) -> bool:
    """LiveKit's answer to a SIP transfer: successful, where it says (its ``status``, newer
    LiveKit APIs: "a status other than successful means the transfer did not complete");
    an answer without a status is a transfer done (an error was raised otherwise)."""
    status: object = getattr(response, "status", None)
    if status is None:
        return True
    try:
        from livekit.protocol import sip

        return str(sip.SIPTransferStatus.Name(cast("Any", status))) == "STS_TRANSFER_SUCCESSFUL"
    except Exception:
        return False


def _asking(request: object) -> list[_Call]:
    """The calls going on in the room a SIP transfer is asked for, told so."""
    room = _text(getattr(request, "room_name", None))
    calls = list(_lines.get(room, ())) if room is not None else []
    for call in calls:
        call.transfer_asked()
    return calls


def _answered(calls: list[_Call], asked_ns: int, response: object, raised: bool) -> None:
    succeeded = not raised and _transfer_succeeded(response)
    for call in calls:
        call.transfer_answered(asked_ns, succeeded)


def _hook_transfers() -> None:
    """The SIP transfers this process asks LiveKit for (``ctx.transfer_sip_participant()`` or
    the API's own ``transfer_sip_participant``), for the room's call: from when each was asked,
    once LiveKit answers it succeeded; once a process."""
    try:
        from livekit.api.sip_service import SipService
    except ImportError:
        return
    if _TRANSFER_MARK in vars(SipService):
        return
    original: Callable[..., Coroutine[Any, Any, Any]] | None = getattr(
        SipService, "transfer_sip_participant", None
    )
    if original is None:
        return
    own = "transfer_sip_participant" in vars(SipService)

    @functools.wraps(original)
    async def transfer_sip_participant(self: Any, *args: Any, **kwargs: Any) -> Any:
        asked_ns = _phone.now_ns()
        calls: list[_Call] = []
        try:
            calls = _asking(args[0] if args else kwargs.get("transfer"))
        except Exception as exc:  # never in the agent's way
            log.debug("evalgent: a transfer wasn't noted (%s)", type(exc).__name__)
        response: Any = None
        raised = True
        try:
            response = await original(self, *args, **kwargs)
            raised = False
            return response
        finally:  # answered, failed, or cancelled: the call's end no longer waits for it
            try:
                _answered(calls, asked_ns, response, raised)
            except Exception as exc:
                log.debug("evalgent: a transfer wasn't noted (%s)", type(exc).__name__)

    setattr(SipService, _TRANSFER_MARK, original)
    setattr(SipService, "transfer_sip_participant", transfer_sip_participant)  # noqa: B010
    _wrapped_transfer.append((SipService, own))


def uninstall() -> None:
    """Undo the transfer hook (tests); calls going on are forgotten."""
    while _wrapped_transfer:
        service, own = _wrapped_transfer.pop()
        original: object = vars(service).get(_TRANSFER_MARK)
        if original is not None:
            if own:
                setattr(service, "transfer_sip_participant", original)  # noqa: B010
            else:
                delattr(service, "transfer_sip_participant")
            delattr(service, _TRANSFER_MARK)
    _lines.clear()


# ----------------------------------------------------------------------------- observe


def _announcer(config: Config) -> _calls.Announcer:
    found = _announcers.get(id(config))
    if found is None or found.config is not config:
        found = _calls.Announcer(config, Client(config), "livekit", _livekit_version())
        _announcers.clear()
        _announcers[id(config)] = found
    return found


def _wrap_start(session: AgentSession[Any], call: _Call) -> None:
    untyped: Any = session  # its start() is generic over the session's user data
    start: Callable[..., Coroutine[Any, Any, Any]] = untyped.start

    async def observed_start(*args: Any, **kwargs: Any) -> Any:
        call.started_at = call.started_at or _calls.now()
        call.line.started()
        result = await start(*args, **kwargs)
        try:
            agent = args[0] if args else kwargs.get("agent")
            await call.started(agent)
        except Exception as exc:  # never in the agent's way
            log.warning("evalgent: this call isn't fully observed (%s)", type(exc).__name__)
        return result

    setattr(session, "start", observed_start)  # noqa: B010 - this session only

    # Inside start(), LiveKit sets the session's audio up (RoomIO), then starts the agent's
    # activity (on_enter): the recorder goes in between. start() runs
    # _update_activity_task from 1.7.0 and _update_activity directly before: both are
    # hooked (the recorder is put in once).
    for name in ("_update_activity_task", "_update_activity"):
        activity: object = getattr(untyped, name, None)
        if callable(activity):
            setattr(session, name, _recording_first(call, cast("Any", activity)))


def _recording_first(
    call: _Call, update: Callable[..., Coroutine[Any, Any, Any]]
) -> Callable[..., Coroutine[Any, Any, Any]]:
    async def observed_update(*args: Any, **kwargs: Any) -> Any:
        try:
            await call.record()
        except Exception as exc:  # never in the agent's way
            log.warning("evalgent: this call isn't recorded (%s)", type(exc).__name__)
        return await update(*args, **kwargs)

    return observed_update


def _phone_line(ctx: object, session: object, call: _Call) -> None:
    """The phone line's sources: the room's events, the session's close by the agent's
    code, and the SIP transfers; a failure leaves the rest of the call observed."""
    try:
        _watch_room(ctx, call)
        _watch_closing(session, call)
        _hook_transfers()
        _listed(call)
    except Exception as exc:
        log.warning("evalgent: this call's phone line isn't observed (%s)", type(exc).__name__)


_keep: set[asyncio.Future[None]] = set()


def _keep_until_done(future: asyncio.Future[None]) -> None:
    _keep.add(future)
    future.add_done_callback(_keep.discard)


def observe(ctx: JobContext | Any, session: AgentSession[Any], agent_id: str | None = None) -> bool:
    """Observe this job's call; True when on. Call it once per job, before
    ``session.start()``, after ``evalgent.init()``; a second call for the same session does
    nothing. Never raises.

    ``agent_id`` is the agent this call is for, your own ID for it: else the one given
    with ``evalgent.agent(...)`` around this call, else ``EVALGENT_AGENT_ID``, else the
    name LiveKit dispatched the job to, else the program's name."""
    try:
        state = evalgent._state  # pyright: ignore[reportPrivateUsage]
        if state is None and evalgent._disabled:  # pyright: ignore[reportPrivateUsage]
            return False  # EVALGENT_ENABLED=false: said once, at init()
        if state is None:
            log.warning("evalgent: observe() before a successful init(); this call isn't observed")
            return False
        if getattr(session, _MARK, None) is not None:
            return True
        config = state.config
        spans_provider = _join_tracing(state.tracing) if config.trace else None
        call = _Call(config, state.background, state.tracing, _announcer(config), ctx, session)
        call.spans_provider = spans_provider
        given = _agent.checked(agent_id) if agent_id is not None else _agent.GIVEN.get()
        dispatched: object = getattr(getattr(ctx, "job", None), "agent_name", None)
        call.agent_id = _agent.for_call(config, given, dispatched)
        # Sent at all: decided once, now (Evalgent may pause an agent or sample calls).
        call.kept = _instructions.STORE.admit(call.agent_id)
        # The rest of this job runs here, and its tasks start from here: its spans are the
        # call's agent's (no reset: the job's context ends with the job).
        _agent.CALL.set(call.agent_id)
        _agent.KEPT.set(call.kept)
        setattr(session, _MARK, call)
        untyped: Any = session
        untyped.on("close", call.on_close)

        async def shutdown(reason: str) -> None:
            await call.on_shutdown(reason)

        ctx.add_shutdown_callback(shutdown)
        _phone_line(ctx, session, call)
        if getattr(session, "_started", False):  # observe() after start(): best effort
            call.started_at = _calls.now()
            call.line.started()
            agent: object = getattr(session, "current_agent", None)
            pending = asyncio.ensure_future(call.started(agent))
            _keep.add(pending)
            pending.add_done_callback(_keep.discard)
        else:
            _wrap_start(session, call)
        return True
    except Exception as exc:
        log.warning("evalgent: this call isn't observed (%s)", type(exc).__name__)
        return False

"""The phone line from LiveKit Agents, on the suite's LiveKit
(1.8.6, this repo's fakes) against a fake Evalgent. LiveKit's own events: the caller joining
the room and leaving it (by its disconnect reason), the room's DTMF events (a time each, never
the digit), a SIP transfer LiveKit's API says succeeded, the session's error close, and the
agent's code closing the session. Who ended the call goes in ``end_reason``; one
``evalgent.phone_line`` span goes to Evalgent only, after LiveKit's session span, through the
same processor. The real older LiveKits run compat/neutral_livekit.py (compat/run_matrix.py)."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
from types import SimpleNamespace
from typing import Any

import pytest
from livekit import rtc
from livekit.agents.voice.events import CloseReason
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import evalgent_sdk
from evalgent_sdk import _phone
from evalgent_sdk import livekit as evalgent_livekit
from evalgent_sdk._tracing import EvalgentSpans
from lk_support import (
    CALLER,
    ROOM_SID,
    FakeRoom,
    WeatherAgent,
    caller,
    job,
    one_turn,
    session_for,
    transfer_answer,
    transfers,
)
from lk_support import closed_on as _closed_on
from lk_support import phone_call as _call
from support import AGENT, Ingest, written


@pytest.fixture
def on(settings: None, ours: InMemorySpanExporter) -> None:
    assert evalgent_sdk.init() is True


def _details(ingest: Ingest) -> dict[str, Any]:
    sent = ingest.to("/v1/calls")
    assert len(sent) == 1
    return sent[0].json()


def _line(exporter: InMemorySpanExporter) -> ReadableSpan:
    assert evalgent_sdk.flush() is True
    lines = [s for s in exporter.get_finished_spans() if s.name == _phone.SPAN]
    assert len(lines) == 1
    return lines[0]


def _ended(exporter: InMemorySpanExporter) -> tuple[object, object]:
    attributes = dict(_line(exporter).attributes or {})
    return attributes.get("evalgent.ended_by"), attributes.get("evalgent.end_cause")


# ----------------------------------------------------------------------------- who ended it


async def test_caller_hang_up_sends_caller_hung_up(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """The caller joins, presses two keys, hangs up (its own disconnect); LiveKit's RoomIO then
    closes the session."""

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        for digit in ("1", "#"):
            room.emit("sip_dtmf_received", rtc.SipDTMF(code=1, digit=digit))
            await asyncio.sleep(0.02)
        room.emit("participant_disconnected", caller(rtc.DisconnectReason.CLIENT_INITIATED))
        await _closed_on(session, CloseReason.PARTICIPANT_DISCONNECTED)

    await _call(script)
    assert _details(ingest)["end_reason"] == "caller_hung_up"
    line = _line(ours)
    attributes = dict(line.attributes or {})
    assert (attributes["evalgent.ended_by"], attributes["evalgent.end_cause"]) == (
        "caller",
        "participant_left",
    )
    assert attributes["evalgent.call_id"] == ROOM_SID
    assert attributes["evalgent.agent_id"] == AGENT
    assert [e.name for e in line.events] == [_phone.DTMF, _phone.DTMF]
    assert line.status.status_code is StatusCode.UNSET


async def test_agent_closes_the_session_sends_agent_hung_up(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """The agent's code closes the session; the caller leaving after that is its consequence."""

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        await session.aclose()
        room.emit("participant_disconnected", caller(rtc.DisconnectReason.CLIENT_INITIATED))

    await _call(script)
    assert _details(ingest)["end_reason"] == "agent_hung_up"
    assert _ended(ours) == ("agent", "session_closed")


async def test_agent_shutdown_sends_agent_hung_up(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """``session.shutdown()``, as LiveKit's own EndCallTool calls it for the agent."""

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        session.shutdown()
        await session._closing_task

    await _call(script)
    assert _details(ingest)["end_reason"] == "agent_hung_up"


@pytest.mark.parametrize(
    ("reason", "cause"),
    [
        (rtc.DisconnectReason.PARTICIPANT_REMOVED, "participant_removed"),
        (rtc.DisconnectReason.ROOM_DELETED, "room_deleted"),
    ],
)
async def test_agent_removes_the_caller_sends_agent_hung_up(
    on: None, ingest: Ingest, ours: InMemorySpanExporter, reason: int, cause: str
) -> None:
    """The caller removed from the room, or the room deleted (LiveKit's documented hang-up):
    the agent's side ended the call."""

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        room.emit("participant_disconnected", caller(reason))
        await _closed_on(session, CloseReason.PARTICIPANT_DISCONNECTED)

    await _call(script)
    assert _details(ingest)["end_reason"] == "agent_hung_up"
    assert _ended(ours) == ("agent", cause)


async def test_room_deleted_under_the_agent_sends_agent_hung_up(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """The agent's own room disconnects because it was deleted (it removed the caller too)."""

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        room.emit("disconnected", rtc.DisconnectReason.ROOM_DELETED)
        await _closed_on(session, CloseReason.JOB_SHUTDOWN)

    await _call(script)
    assert _ended(ours) == ("agent", "room_deleted")


async def test_error_close_sends_error(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """The session closed on an unrecoverable error: the call ended on it (LiveKit's own short
    code for it, never the error's text)."""
    from livekit.agents import llm

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        error = llm.LLMError(
            timestamp=_phone.now_ns() / 1e9,
            label="fake",
            error=RuntimeError("the caller's PIN 2580"),
            recoverable=False,
        )
        await _closed_on(session, CloseReason.ERROR, error)
        room.emit("participant_disconnected", caller(rtc.DisconnectReason.CLIENT_INITIATED))

    await _call(script)
    assert _details(ingest)["end_reason"] == "error"
    line = _line(ours)
    attributes = dict(line.attributes or {})
    assert (attributes["evalgent.ended_by"], attributes["evalgent.end_cause"]) == (
        "error",
        "llm_error",
    )
    assert line.status.status_code is StatusCode.ERROR
    assert not [said for said in written(ingest) if "2580" in said]


async def test_job_shutdown_says_nothing(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """The job's own shutdown closes the session (LiveKit 1.3 and later, from its job process):
    nobody is known to have ended the call."""
    namespace: dict[str, Any] = {"__name__": "livekit.agents.ipc.job_proc_lazy_main"}
    exec("async def shut(session):\n    await session.aclose()\n", namespace)  # noqa: S102

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        await namespace["shut"](session)

    await _call(script)
    assert "end_reason" not in _details(ingest)
    assert _ended(ours) == (None, None)


async def test_another_agent_leaving_is_not_the_caller(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """Only the caller (LiveKit's default participant kinds) counts: an agent participant
    (an avatar, say) leaving says nothing."""
    agent_kind = rtc.ParticipantKind.PARTICIPANT_KIND_AGENT

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller(kind=agent_kind, identity="avatar"))
        room.emit("participant_connected", caller())
        left = caller(rtc.DisconnectReason.CLIENT_INITIATED, kind=agent_kind, identity="avatar")
        room.emit("participant_disconnected", left)
        await _closed_on(session, CloseReason.JOB_SHUTDOWN)

    await _call(script)
    assert "end_reason" not in _details(ingest)


# ----------------------------------------------------------------------------- the line


async def test_caller_already_in_the_room_connected_at_its_join(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """The caller joined before the agent: the line connected when it joined (LiveKit's
    ``joined_at``), before the session started."""
    joined = datetime.datetime.now(datetime.UTC) - datetime.timedelta(seconds=3)
    room = FakeRoom()
    room.remote_participants[CALLER] = caller(joined_at=joined)

    async def script(_ctx: Any, session: Any, _room: FakeRoom) -> None:
        await session.aclose()

    await _call(script, room=room)
    line = _line(ours)
    assert line.start_time is not None
    assert abs(line.start_time / 1e9 - joined.timestamp()) < 0.001


async def test_transfer_sends_a_transferred_event(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """A SIP transfer the agent asks LiveKit for (``ctx.api.sip`` or the job's helper), once
    LiveKit's API says it succeeded; a failed one sends nothing."""
    statuses = ["STS_TRANSFER_FAILED", "STS_TRANSFER_SUCCESSFUL"]

    async def answer() -> Any:
        return transfer_answer(statuses.pop(0))

    transfer = transfers(answer)

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        for _ in range(2):
            await transfer(room.name)
        room.emit("participant_disconnected", caller(rtc.DisconnectReason.CLIENT_INITIATED))
        await _closed_on(session, CloseReason.PARTICIPANT_DISCONNECTED)

    await _call(script)
    line = _line(ours)
    assert [e.name for e in line.events] == [_phone.TRANSFERRED]
    assert not line.events[0].attributes
    assert not [said for said in written(ingest) if "15550199" in said]


async def test_keypad_digits_never_sent(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        for digit in ("#", "*", "#"):
            room.emit("sip_dtmf_received", rtc.SipDTMF(code=11, digit=digit))
        await session.aclose()

    await _call(script)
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


# ----------------------------------------------------------------------------- where it goes


def _order(exporter: InMemorySpanExporter) -> list[str]:
    names = [s.name for s in exporter.get_finished_spans()]
    return [n for n in names if n in ("agent_session", _phone.SPAN)]


@pytest.mark.parametrize("record", [True, False], ids=["recorded", "not_recorded"])
async def test_line_after_the_session_span(
    settings: None, ingest: Ingest, ours: InMemorySpanExporter, record: bool
) -> None:
    """LiveKit 1.8.5 and later end the session span after the session's close event, once the
    room's audio is closed (RoomIO's ``aclose()``, here a slow stand-in): the line's span
    still goes after it, through the same processor (the SDK's own provider's, given to
    LiveKit), so in its export or a later one; with no recording to finish first too (the
    call's end then reaches the line at once)."""
    assert evalgent_sdk.init(record=record) is True

    async def slow_close() -> None:
        await asyncio.sleep(0.3)

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        session._room_io = SimpleNamespace(
            aclose=slow_close, linked_participant=None, subscribed_fut=None
        )
        await session.aclose()

    await _call(script)
    assert evalgent_sdk.flush() is True
    assert _order(ours) == ["agent_session", _phone.SPAN]


async def test_line_reaches_evalgent_not_the_clients_exporters(
    on: None, ingest: Ingest, ours: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The client gave LiveKit its own provider: its exporters keep getting LiveKit's spans,
    never the line's; Evalgent gets the line's through the processor joined to that provider
    (the one LiveKit's spans take), after the session span."""
    from livekit.agents.telemetry import set_tracer_provider

    theirs = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(theirs))
    set_tracer_provider(provider)
    through: list[EvalgentSpans] = []
    send = EvalgentSpans.send

    def spy(self: EvalgentSpans, span: ReadableSpan) -> None:
        through.append(self)
        send(self, span)

    monkeypatch.setattr(EvalgentSpans, "send", spy)

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        await session.aclose()

    await _call(script)
    assert evalgent_sdk.flush() is True
    assert _order(ours) == ["agent_session", _phone.SPAN]
    their_names = {s.name for s in theirs.get_finished_spans()}
    assert "agent_session" in their_names
    assert _phone.SPAN not in their_names
    state = evalgent_sdk._state  # pyright: ignore[reportPrivateUsage]
    assert state is not None
    joined = state.tracing.spans_for(provider, "livekit-agents")
    assert joined is not state.tracing.spans_for(None, "livekit-agents")  # not the SDK's own's
    assert through == [joined]


async def test_room_without_events_still_ends_the_line(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """A job whose room has no events the SDK can join (a stand-in): the line is the session's,
    from its start, and the agent's close still says who ended it."""
    ctx = job()  # its room: no ``on``
    session: Any = session_for(one_turn())
    evalgent_livekit.observe(ctx, session)
    await session.start(WeatherAgent())
    with contextlib.suppress(Exception):
        await asyncio.wait_for(session.stt.fake_user_speeches_done, timeout=10)
    await session.aclose()
    await ctx.shutdown_now("job ended")
    assert _details(ingest)["end_reason"] == "agent_hung_up"
    assert _line(ours).start_time is not None

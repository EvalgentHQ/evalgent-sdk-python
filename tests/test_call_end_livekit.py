"""How a LiveKit call ended, on the suite's LiveKit (1.9.7):

- a SIP transfer LiveKit says succeeded ends it as ``transferred`` (the agent's), counted from
  when it was asked: the caller's line leaving the room while it goes through, or after it,
  isn't a hang-up; a call that ends while a transfer is still being asked waits briefly for it;
- the caller's other disconnect reasons, by LiveKit's name for them: a SIP trunk or media
  failure or a connection timeout is ``error``; an outgoing call rejected is ``rejected``, one
  unavailable ``no_answer`` (nobody ended those); the rest say nothing.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from livekit import rtc
from livekit.agents.voice.events import CloseReason
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import evalgent_sdk
from evalgent_sdk import _phone
from lk_support import FakeRoom, caller, closed_on, phone_call, transfer_answer, transfers
from support import Ingest

LEFT = rtc.DisconnectReason.CLIENT_INITIATED


@pytest.fixture
def on(settings: None, ours: InMemorySpanExporter) -> None:
    assert evalgent_sdk.init() is True


def _details(ingest: Ingest) -> dict[str, Any]:
    (sent,) = ingest.to("/v1/calls")
    return sent.json()


def _line(exporter: InMemorySpanExporter) -> ReadableSpan:
    assert evalgent_sdk.flush() is True
    (line,) = [s for s in exporter.get_finished_spans() if s.name == _phone.SPAN]
    return line


def _ended(line: ReadableSpan) -> tuple[object, object]:
    attributes = dict(line.attributes or {})
    return attributes.get("evalgent.ended_by"), attributes.get("evalgent.end_cause")


# ----------------------------------------------------------------------------- transfers


async def test_transfer_then_caller_leaves_is_transferred(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    async def answer() -> Any:
        return transfer_answer("STS_TRANSFER_SUCCESSFUL")

    transfer = transfers(answer)

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        await transfer(room.name)
        room.emit("participant_disconnected", caller(LEFT))  # the line handed on
        await closed_on(session, CloseReason.PARTICIPANT_DISCONNECTED)

    await phone_call(script)
    assert _details(ingest)["end_reason"] == "transferred"
    line = _line(ours)
    assert _ended(line) == ("agent", "transferred")
    assert [e.name for e in line.events] == [_phone.TRANSFERRED]
    assert line.status.status_code is StatusCode.UNSET


async def test_caller_leaving_while_the_transfer_goes_through_is_transferred(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """LiveKit takes the SIP caller out of the room as the transfer completes, before its API
    answers: still a transfer, not a hang-up."""
    asked = asyncio.Event()
    left = asyncio.Event()

    async def answer() -> Any:
        asked.set()
        await left.wait()
        return transfer_answer("STS_TRANSFER_SUCCESSFUL")

    transfer = transfers(answer)

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        going = asyncio.ensure_future(transfer(room.name))
        await asyncio.wait_for(asyncio.shield(asked.wait()), 5)
        room.emit("participant_disconnected", caller(LEFT))
        left.set()
        await going
        await closed_on(session, CloseReason.PARTICIPANT_DISCONNECTED)

    await phone_call(script)
    assert _details(ingest)["end_reason"] == "transferred"


async def test_call_ending_during_the_transfer_waits_for_it(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """The caller leaves and LiveKit closes the session while the transfer is still being
    asked; LiveKit then says it succeeded: the call's end waited for it."""

    async def answer() -> Any:
        await asyncio.sleep(0.5)
        return transfer_answer("STS_TRANSFER_SUCCESSFUL")

    transfer = transfers(answer)

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        going = asyncio.ensure_future(transfer(room.name))
        await asyncio.sleep(0.05)
        room.emit("participant_disconnected", caller(LEFT))
        await closed_on(session, CloseReason.PARTICIPANT_DISCONNECTED)
        await going

    await phone_call(script)
    assert _details(ingest)["end_reason"] == "transferred"


async def test_failed_transfer_then_caller_leaves_is_a_hang_up(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    async def answer() -> Any:
        return transfer_answer("STS_TRANSFER_FAILED")

    transfer = transfers(answer)

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        await transfer(room.name)
        room.emit("participant_disconnected", caller(LEFT))
        await closed_on(session, CloseReason.PARTICIPANT_DISCONNECTED)

    await phone_call(script)
    assert _details(ingest)["end_reason"] == "caller_hung_up"
    assert [e.name for e in _line(ours).events] == []


async def test_transfer_refused_by_an_error_is_no_transfer(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    """LiveKit's API raises when the transfer fails (older APIs say so only that way): the
    agent's code gets its error as before, and no transfer is counted."""

    async def answer() -> Any:
        raise RuntimeError("transfer refused")

    transfer = transfers(answer)

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        with pytest.raises(RuntimeError):
            await transfer(room.name)
        room.emit("participant_disconnected", caller(LEFT))
        await closed_on(session, CloseReason.PARTICIPANT_DISCONNECTED)

    await phone_call(script)
    assert _details(ingest)["end_reason"] == "caller_hung_up"


# ----------------------------------------------------------------------------- LiveKit's reasons


@pytest.mark.parametrize(
    ("reason", "end_reason", "ended_by", "cause"),
    [
        ("SIP_TRUNK_FAILURE", "error", "error", "sip_trunk_failure"),
        ("MEDIA_FAILURE", "error", "error", "media_failure"),
        ("CONNECTION_TIMEOUT", "error", "error", "connection_timeout"),
        ("USER_REJECTED", "rejected", None, "user_rejected"),
        ("USER_UNAVAILABLE", "no_answer", None, "user_unavailable"),
    ],
)
async def test_callers_disconnect_reason_says_how_it_ended(
    on: None,
    ingest: Ingest,
    ours: InMemorySpanExporter,
    reason: str,
    end_reason: str,
    ended_by: str | None,
    cause: str,
) -> None:
    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        room.emit("participant_disconnected", caller(rtc.DisconnectReason.Value(reason)))
        await closed_on(session, CloseReason.PARTICIPANT_DISCONNECTED)

    await phone_call(script)
    assert _details(ingest)["end_reason"] == end_reason
    line = _line(ours)
    assert _ended(line) == (ended_by, cause)
    error = StatusCode.ERROR if ended_by == "error" else StatusCode.UNSET
    assert line.status.status_code is error


@pytest.mark.parametrize(
    "reason",
    [
        "DUPLICATE_IDENTITY",
        "SERVER_SHUTDOWN",
        "STATE_MISMATCH",
        "JOIN_FAILURE",
        "MIGRATION",
        "SIGNAL_CLOSE",
        "ROOM_CLOSED",
        "AGENT_ERROR",
    ],
)
async def test_other_disconnect_reasons_say_nothing(
    on: None, ingest: Ingest, ours: InMemorySpanExporter, reason: str
) -> None:
    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        room.emit("participant_disconnected", caller(rtc.DisconnectReason.Value(reason)))
        await closed_on(session, CloseReason.JOB_SHUTDOWN)

    await phone_call(script)
    assert "end_reason" not in _details(ingest)
    assert _ended(_line(ours)) == (None, None)


@pytest.mark.parametrize(
    ("reason", "ended"),
    [
        ("CONNECTION_TIMEOUT", ("error", "connection_timeout")),
        ("MEDIA_FAILURE", ("error", "media_failure")),
        ("ROOM_DELETED", ("agent", "room_deleted")),
        ("SIGNAL_CLOSE", (None, None)),
    ],
)
async def test_agents_room_disconnecting_says_how_it_ended(
    on: None, ingest: Ingest, ours: InMemorySpanExporter, reason: str, ended: tuple[object, object]
) -> None:
    """The agent's own room disconnects mid-call: a failure or timeout is an error; deleted is
    the agent's end (as before); the rest say nothing."""

    async def script(_ctx: Any, session: Any, room: FakeRoom) -> None:
        room.emit("participant_connected", caller())
        room.emit("disconnected", rtc.DisconnectReason.Value(reason))
        await closed_on(session, CloseReason.JOB_SHUTDOWN)

    await phone_call(script)
    assert _ended(_line(ours)) == ended

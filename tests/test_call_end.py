"""How a call ended, beyond who hung up (framework-neutral): a
transfer that succeeded ends it as ``transferred`` (the agent's; the caller leaving after it
isn't a hang-up), an outgoing call rejected is ``rejected`` and one unreachable ``no_answer``
(nobody ended those: no ``ended_by``, the reason as the cause)."""

from __future__ import annotations

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import evalgent_sdk
from evalgent_sdk import _phone, _tracing
from evalgent_sdk._phone import PhoneLine


def test_transfer_then_caller_leaves_is_transferred() -> None:
    line = PhoneLine()
    line.transferred(300, asked_ns=100)  # asked at 100, LiveKit said it succeeded at 300
    line.caller_left("participant_left", 200)  # the caller's line left the room meanwhile
    ended = line.end()
    assert (ended.by, ended.cause, ended.end_reason) == ("agent", "transferred", "transferred")
    assert line.transfers == [300]  # the mark: when it succeeded


def test_caller_left_before_the_transfer_was_asked_is_a_hang_up() -> None:
    line = PhoneLine()
    line.caller_left("participant_left", 50)
    line.transferred(300, asked_ns=100)
    assert line.end().end_reason == "caller_hung_up"


def test_rejected_says_no_one_ended_it() -> None:
    line = PhoneLine()
    line.ended_as("rejected", "user_rejected", 100)
    ended = line.end()
    assert (ended.by, ended.cause, ended.end_reason) == (None, "user_rejected", "rejected")


def test_unreachable_is_no_answer() -> None:
    line = PhoneLine()
    line.ended_as("no_answer", "user_unavailable", 100)
    ended = line.end()
    assert (ended.by, ended.cause, ended.end_reason) == (None, "user_unavailable", "no_answer")


def test_a_failure_is_an_error() -> None:
    line = PhoneLine()
    line.ended_as("error", "sip_trunk_failure", 100)
    ended = line.end()
    assert (ended.by, ended.cause, ended.end_reason) == ("error", "sip_trunk_failure", "error")


def test_span_for_a_rejected_call(settings: None, ours: InMemorySpanExporter) -> None:
    """No ``evalgent.ended_by`` (nobody ended it), the reason as the cause, not an error."""
    assert evalgent_sdk.init() is True
    state = evalgent_sdk._state  # pyright: ignore[reportPrivateUsage]
    assert state is not None
    tracing = state.tracing
    line = PhoneLine()
    line.started(1_000)
    line.ended_as("rejected", "user_rejected", 2_000)
    _phone.send(tracing, lambda: tracing.spans_for(None, _tracing.LIVEKIT), "c1", line, 3_000)
    assert evalgent_sdk.flush() is True
    (span,) = ours.get_finished_spans()
    attributes = dict(span.attributes or {})
    assert "evalgent.ended_by" not in attributes
    assert attributes["evalgent.end_cause"] == "user_rejected"
    assert span.status.status_code is StatusCode.UNSET

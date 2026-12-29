"""Who ended the call, by the contract's rules, framework-neutral:
the first of the caller leaving, the agent's end and a fatal error; a caller-left the line
reports after the agent's side began closing it isn't the caller's; nothing said otherwise.
And what the span carries: short codes only, never text from the call."""

from __future__ import annotations

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import evalgent_sdk
from evalgent_sdk import _phone, _tracing
from evalgent_sdk._phone import PhoneLine


def test_caller_first_is_the_caller() -> None:
    line = PhoneLine()
    line.caller_left("client_disconnected", 100)
    line.agent_ended("end_frame", 200)  # the client's own handler, after
    ended = line.end()
    assert (ended.by, ended.cause, ended.end_reason) == (
        "caller",
        "client_disconnected",
        "caller_hung_up",
    )


def test_agent_first_is_the_agent() -> None:
    line = PhoneLine()
    line.agent_ended("end_task_frame", 100)
    line.caller_left("client_disconnected", 200)
    assert (line.end().by, line.end().end_reason) == ("agent", "agent_hung_up")


def test_error_first_is_the_error() -> None:
    """A fatal error, then the line's teardown: the call ended on the error."""
    line = PhoneLine()
    line.failed("error_frame", 100)
    line.agent_ended("end_frame", 200)  # Pipecat 1.8's END policy ends it with an EndFrame
    line.caller_left("participant_left", 300)
    assert (line.end().by, line.end().end_reason) == ("error", "error")


def test_caller_left_after_the_agents_close_is_not_the_callers() -> None:
    """The agent's side began closing the line (a cancel): the disconnect the transport
    reports after that is the close's own."""
    line = PhoneLine()
    line.closing(None, 100)
    line.caller_left("client_disconnected", 150)
    ended = line.end()
    assert (ended.by, ended.cause, ended.end_reason) == (None, None, None)


def test_cancel_without_caller_left_says_nothing() -> None:
    line = PhoneLine()
    line.closing(None, 100)
    assert line.end().by is None


def test_an_agents_close_alone_is_the_agents_end() -> None:
    """Where no frame was seen (a Pipecat without observers), a transport stopped on an
    EndFrame is the agent's end."""
    line = PhoneLine()
    line.closing("end_frame", 100)
    assert (line.end().by, line.end().cause) == ("agent", "end_frame")


def test_decided_once() -> None:
    line = PhoneLine()
    line.agent_ended("end_frame", 100)
    assert line.end().by == "agent"
    line.caller_left("client_disconnected", 50)  # late, but earlier in time: too late
    line.failed("error_frame", 10)
    line.pressed(20)
    assert line.end().by == "agent"
    assert line.presses == []


def test_end_cause_is_a_short_code_only() -> None:
    assert _phone.cause("client_disconnected") == "client_disconnected"
    assert _phone.cause("RuntimeError") == "RuntimeError"
    assert _phone.cause("x" * 61) is None
    assert _phone.cause("the caller said 4111") is None
    assert _phone.cause("") is None
    assert _phone.cause(None) is None
    line = PhoneLine()
    line.failed("card 4111 refused", 100)
    assert (line.end().by, line.end().cause) == ("error", None)


def test_presses_kept_up_to_a_bound() -> None:
    line = PhoneLine()
    for at in range(_phone.MARKS + 50):
        line.pressed(at + 1)
    assert len(line.presses) == _phone.MARKS


def test_no_span_for_a_call_that_never_started(settings: None, ours: InMemorySpanExporter) -> None:
    assert evalgent_sdk.init() is True
    state = evalgent_sdk._state  # pyright: ignore[reportPrivateUsage]
    assert state is not None
    tracing = state.tracing
    _phone.send(tracing, lambda: tracing.spans_for(None, _tracing.PIPECAT), "c1", PhoneLine(), 10)
    assert evalgent_sdk.flush() is True
    assert ours.get_finished_spans() == ()


def test_span_marks_within_the_line(settings: None, ours: InMemorySpanExporter) -> None:
    """Events in time order, inside the span's times; no attributes on them."""
    assert evalgent_sdk.init() is True
    state = evalgent_sdk._state  # pyright: ignore[reportPrivateUsage]
    assert state is not None
    tracing = state.tracing
    line = PhoneLine()
    line.connected(1_000)
    line.transferred(3_000)
    line.pressed(2_000)
    line.pressed(500)  # before the line connected: at its start
    _phone.send(tracing, lambda: tracing.spans_for(None, _tracing.LIVEKIT), "c1", line, 4_000)
    assert evalgent_sdk.flush() is True
    (span,) = ours.get_finished_spans()
    assert (span.start_time, span.end_time) == (1_000, 4_000)
    assert [(e.name, e.timestamp) for e in span.events] == [
        (_phone.DTMF, 1_000),
        (_phone.DTMF, 2_000),
        (_phone.TRANSFERRED, 3_000),
    ]
    assert all(not e.attributes for e in span.events)
    assert dict(span.attributes or {}) == {
        "evalgent.agent_id": "pipecat-example",
        "deployment.environment.name": "production",
        "evalgent.call_id": "c1",
        "evalgent.ended_by": "agent",  # the transfer ended the call
        "evalgent.end_cause": "transferred",
    }

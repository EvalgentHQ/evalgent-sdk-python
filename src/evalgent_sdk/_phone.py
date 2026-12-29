"""The phone line, per observed call: when the caller's line
connected, each keypad press (its time only: never the digit, a PIN or a card number is
personal data), a transfer (LiveKit), and who ended the call. It is sent as the call details'
``end_reason`` and as one ``evalgent.phone_line`` span, to Evalgent only. The span is handed
over only once the framework's own call span has ended, to the same Evalgent processor: it is
exported with that span or after it, never before (Evalgent knows the call's framework from
the framework's spans; a span of the line it got first would lose its events).

**How the call ended** is the first of these to happen, decided when the call ends;
each gives the details' ``end_reason`` and the span's ``evalgent.ended_by``:

- ``caller`` (``caller_hung_up``): the transport reported the caller left, before the agent's
  side began closing the line (a disconnect a transport reports after the agent's side closed
  the line is that close's, not the caller's);
- ``agent`` (``agent_hung_up``): the agent ended it (Pipecat: an ``EndFrame`` or
  ``EndTaskFrame``; LiveKit: the agent's code closed the session or removed the caller);
- ``transferred`` (``transferred``, by the agent): a transfer that succeeded, from when it was
  asked (the caller's line leaving the agent's room after that isn't a hang-up; LiveKit);
- ``error`` (``error``): a fatal error, or the line failing (LiveKit: a SIP trunk or media
  failure, a connection timeout);
- ``rejected`` and ``no_answer``: an outgoing call the callee rejected, or one unreachable
  (LiveKit); nobody ended these, so no ``evalgent.ended_by``, the reason as the cause.

Otherwise nothing is said: no guessing. A cancel with no caller-left signal says nothing.
What each framework reads for these is in ``_pipecat`` and ``livekit``; nothing here raises.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, Literal

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import Status, StatusCode

from evalgent_sdk._tracing import EvalgentSpans, Tracing
from evalgent_sdk._version import __version__

__all__ = ["DTMF", "SCOPE", "SPAN", "TRANSFERRED", "Ended", "PhoneLine", "cause", "now_ns", "send"]

log = logging.getLogger("evalgent_sdk")

EndedBy = Literal["caller", "agent", "error"]
Outcome = Literal["caller", "agent", "transferred", "error", "rejected", "no_answer"]

SPAN: Final = "evalgent.phone_line"
SCOPE: Final = "evalgent_sdk"  # the tracer's name; its version is the SDK's
DTMF: Final = "evalgent.dtmf"  # a keypad press: a time, no attributes
TRANSFERRED: Final = "evalgent.transferred"  # LiveKit only
# Each outcome: who ended the call (the span's evalgent.ended_by), and the details' end_reason
# (testing's labels read them as user_hangup, agent_hangup, error, transferred, rejected and
# no_answer).
OUTCOMES: Final[Mapping[Outcome, tuple[EndedBy | None, str]]] = {
    "caller": ("caller", "caller_hung_up"),
    "agent": ("agent", "agent_hung_up"),
    "transferred": ("agent", "transferred"),
    "error": ("error", "error"),
    "rejected": (None, "rejected"),
    "no_answer": (None, "no_answer"),
}
MARKS: Final = 1000  # keypad presses (and transfers) kept per call; the rest are dropped
_RANK: Final[Mapping[Outcome, int]] = {  # a tie (never, in practice): in the contract's order
    "caller": 0,
    "agent": 1,
    "transferred": 1,
    "error": 2,
    "rejected": 3,
    "no_answer": 3,
}
_CAUSE: Final = re.compile(r"^[A-Za-z][A-Za-z0-9_.]{0,59}$")  # a short code, never call text


def now_ns() -> int:
    return time.time_ns()


def cause(value: object) -> str | None:
    """A short code (a frame's, an event's, or an exception's type name), at most 60
    characters; anything else is dropped."""
    return value if isinstance(value, str) and _CAUSE.match(value) else None


@dataclass(frozen=True)
class Ended:
    """How the call ended: who ended it (None when nobody did, or nobody is known), the short
    code for how, and the call details' ``end_reason`` (None, left out, when nothing is known)."""

    by: EndedBy | None
    cause: str | None
    end_reason: str | None

    @classmethod
    def of(cls, outcome: Outcome | None, how: str | None) -> Ended:
        if outcome is None:
            return cls(None, None, None)
        by, end_reason = OUTCOMES[outcome]
        return cls(by, cause(how), end_reason)


class PhoneLine:
    """One call's line: its times, and the signals of who ended it, decided once at the end.
    Its methods are called on the agent's loop (or from a transport's event); none raises."""

    def __init__(self) -> None:
        self.connected_ns: int | None = None  # the caller's line connected
        self.started_ns: int | None = None  # the call started (the line's start, else)
        self.presses: list[int] = []
        self.transfers: list[int] = []
        self._closing_ns: int | None = None  # the agent's side began closing the line
        self._closing_cause: str | None = None  # ... the agent's own end, where it is one
        self._first: tuple[int, int, Outcome, str] | None = None
        self._ended: Ended | None = None

    @property
    def ended(self) -> Ended | None:
        return self._ended

    # The line's times.
    def connected(self, at_ns: int | None = None) -> None:
        if self._ended is None and self.connected_ns is None:
            self.connected_ns = at_ns or now_ns()

    def started(self, at_ns: int | None = None) -> None:
        if self.started_ns is None:
            self.started_ns = at_ns or now_ns()

    def pressed(self, at_ns: int | None = None) -> None:
        """A keypad press: its time only."""
        if self._ended is None and len(self.presses) < MARKS:
            self.presses.append(at_ns or now_ns())

    def transferred(self, at_ns: int | None = None, *, asked_ns: int | None = None) -> None:
        """A transfer that succeeded (``at_ns``, its mark), asked at ``asked_ns``: the call
        ended as transferred from then."""
        at = at_ns or now_ns()
        if self._ended is None and len(self.transfers) < MARKS:
            self.transfers.append(at)
        self._signal("transferred", "transferred", asked_ns or at)

    def ended_as(self, outcome: Outcome, how: str, at_ns: int | None = None) -> None:
        """An outcome a framework's own event says outright (LiveKit's disconnect reasons)."""
        if outcome == "caller":
            self.caller_left(how, at_ns)
        else:
            self._signal(outcome, how, at_ns or now_ns())

    # Who ended it.
    def caller_left(self, how: str, at_ns: int | None = None) -> None:
        """The transport reported the caller left. After the agent's side began closing the
        line, it is that close's doing, not the caller's: not counted."""
        at = at_ns or now_ns()
        if self._closing_ns is not None and at >= self._closing_ns:
            return
        self._signal("caller", how, at)

    def agent_ended(self, how: str, at_ns: int | None = None) -> None:
        self._signal("agent", how, at_ns or now_ns())

    def failed(self, how: str, at_ns: int | None = None) -> None:
        """A fatal error ended the call (``how``: a short code, or the exception's type name)."""
        self._signal("error", how, at_ns or now_ns())

    def closing(self, agents: str | None = None, at_ns: int | None = None) -> None:
        """The agent's side began closing the line (Pipecat: a transport stopping or
        cancelled). ``agents``: the agent's own end's code, when this close is one (an
        ``EndFrame``); it says who ended the call when nothing else did."""
        if self._closing_ns is None:
            self._closing_ns = at_ns or now_ns()
            self._closing_cause = agents

    def _signal(self, outcome: Outcome, how: str, at: int) -> None:
        if self._ended is not None:
            return
        found = (at, _RANK[outcome], outcome, how)
        if self._first is None or found[:2] < self._first[:2]:
            self._first = found

    def end(self) -> Ended:
        """How the call ended, decided now and kept (later signals change nothing)."""
        if self._ended is None:
            if self._first is not None:
                self._ended = Ended.of(self._first[2], self._first[3])
            elif self._closing_cause is not None:
                self._ended = Ended.of("agent", self._closing_cause)
            else:
                self._ended = Ended.of(None, None)
        return self._ended


def send(
    tracing: Tracing,
    spans: Callable[[], EvalgentSpans],
    call_id: str,
    line: PhoneLine,
    ended_ns: int,
    agent_id: str | None = None,
) -> None:
    """The call's ``evalgent.phone_line`` span, from the line connected (else the call's start)
    to the line's end (``ended_ns``), in a trace of its own: made where nothing sees it, then
    handed to ``spans()``, the Evalgent processor the call's framework spans take, so it is
    exported with them or after them, never before (never to the client's exporters). The
    framework calls this once its own call span has ended. Nothing when the call never started.
    Never raises."""
    try:
        ended = line.end()
        start = line.connected_ns or line.started_ns
        if start is None:
            return
        end = max(start, ended_ns)
        processor = spans()
        attributes: dict[str, str] = {**processor.names, "evalgent.call_id": call_id}
        if agent_id:  # the call's own agent, over the service's
            attributes["evalgent.agent_id"] = agent_id
        if ended.by is not None:
            attributes["evalgent.ended_by"] = ended.by
        if ended.cause is not None:
            attributes["evalgent.end_cause"] = ended.cause
        tracer = tracing.quiet().get_tracer(SCOPE, __version__)
        span = tracer.start_span(SPAN, context=Context(), attributes=attributes, start_time=start)
        marks = sorted(
            [(at, DTMF) for at in line.presses] + [(at, TRANSFERRED) for at in line.transfers]
        )
        for at, name in marks:
            span.add_event(name, timestamp=min(max(at, start), end))  # no attributes, ever
        if ended.by == "error":
            span.set_status(Status(StatusCode.ERROR))  # no description: never the error's text
        span.end(end_time=end)
        if isinstance(span, ReadableSpan):
            processor.send(span)
    except Exception as exc:
        log.warning("evalgent: the phone line wasn't sent (%s)", type(exc).__name__)

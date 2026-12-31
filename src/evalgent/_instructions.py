"""Evalgent's instructions: how Evalgent adjusts what the SDK sends without a new release.

Any reply the SDK reads from Evalgent's ingest may carry one ``instructions`` object; the SDK
also asks for it once at start-up (``fetch``). The catalogue is fixed and small:

- ``announce_setup`` (an agent's, on a call's reply only): send that call's setup once;
- ``pause_agent`` (seconds): send none of that agent's call data for that long;
- ``send_content`` (false): no content for that agent, as with ``capture_content=False``;
- ``sample_rate`` (0 to 1): send that share of calls, whole calls only;
- ``retry_after`` (seconds, the process's): the SDK's own sends wait that long;
- ``notice`` (a code, the process's): one line of the SDK's own, logged once a process.

Each can only make the SDK send less, or ask for what the client's settings already allow:
the client's own settings win whenever they are stricter. Every value is checked here: a wrong
type, a value out of range, an unknown key or code, any text where a number or a switch belongs
is ignored. Nothing in a reply changes where the SDK sends data, and only replies from the
configured ingest address over HTTPS are read. What is held lives in memory only, for a bounded
time. Only instruction names and counts are logged, never values.
"""

from __future__ import annotations

import asyncio
import logging
import math
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, cast
from urllib.parse import urlsplit

import httpx

from evalgent._config import Config, is_agent_id
from evalgent._version import __version__

__all__ = [
    "BODY_MAX",
    "FETCH_PATH",
    "FETCH_TIMEOUT_S",
    "KEY",
    "NOTICES",
    "PAUSE_MAX_S",
    "RETRY_AFTER_MAX_S",
    "STORE",
    "TTL_DEFAULT_S",
    "TTL_MAX_S",
    "TTL_MIN_S",
    "Block",
    "Instructions",
    "fetch",
    "parse",
    "trusted",
]

log = logging.getLogger("evalgent")

KEY: Final = "instructions"
VERSION: Final = 1
TTL_DEFAULT_S: Final = 300.0
TTL_MIN_S: Final = 60.0
TTL_MAX_S: Final = 3600.0
PAUSE_MAX_S: Final = 3600.0
RETRY_AFTER_MAX_S: Final = 3600.0
BODY_MAX: Final = 64 * 1024  # a larger reply isn't read for instructions
AGENTS_HELD: Final = 1000  # agents whose instructions are held (the oldest forgotten)
FETCH_PATH: Final = "/v1/sdk/instructions"
FETCH_TIMEOUT_S: Final = 5.0
_FETCH_AGENTS_MAX: Final = 100

# The notices: a code in the reply, the SDK's own sentence in the log.
_UPGRADE: Final = "Upgrade with pip install -U evalgent."
NOTICES: Final[Mapping[str, str]] = {
    "update_available": f"A newer Evalgent SDK is available. {_UPGRADE}",
    "unsupported_version": (
        "This Evalgent SDK version is no longer supported, so Evalgent may stop taking its "
        f"data. {_UPGRADE}"
    ),
}

_clock = time.monotonic  # a test's own
_sleep = asyncio.sleep  # a test's own


def _random() -> float:
    """A number in [0, 1), for sampling whole calls."""
    return secrets.randbits(53) / float(1 << 53)


# ----------------------------------------------------------------------------- checking


def _number(value: object, low: float, high: float) -> float | None:
    """A JSON number within [low, high]; None for anything else (a bool, a string, NaN...)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    if not math.isfinite(number) or not low <= number <= high:
        return None
    return number


def _switch(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


@dataclass(frozen=True)
class Block:
    """One scope's instructions, checked: an agent's, or the process's. None is default."""

    announce_setup: bool = False
    pause_s: float | None = None
    send_content: bool | None = None
    sample_rate: float | None = None
    retry_after_s: float | None = None
    notice: str | None = None

    @property
    def names(self) -> list[str]:
        """The instructions it holds, by name (for the log: never their values)."""
        out: list[str] = []
        if self.announce_setup:
            out.append("announce_setup")
        for name, value in (
            ("pause_agent", self.pause_s),
            ("send_content", self.send_content),
            ("sample_rate", self.sample_rate),
            ("retry_after", self.retry_after_s),
            ("notice", self.notice),
        ):
            if value is not None:
                out.append(name)
        return out


def _block(raw: object, *, process: bool) -> Block | None:
    """A block as sent, checked field by field: a field that fails is left out on its own.
    None when it isn't an object at all."""
    if not isinstance(raw, Mapping):
        return None
    given = cast("Mapping[object, object]", raw)
    notice = given.get("notice") if process else None
    return Block(
        announce_setup=(not process) and given.get("announce_setup") is True,
        pause_s=_number(given.get("pause_agent"), 0.0, PAUSE_MAX_S),
        send_content=_switch(given.get("send_content")),
        sample_rate=_number(given.get("sample_rate"), 0.0, 1.0),
        retry_after_s=_number(given.get("retry_after"), 0.0, RETRY_AFTER_MAX_S)
        if process
        else None,
        notice=notice if isinstance(notice, str) and notice in NOTICES else None,
    )


@dataclass(frozen=True)
class Parsed:
    """An ``instructions`` object, checked: how long it holds, the process's block (None when
    absent) and each asked-about agent's (absent agents left out)."""

    ttl_s: float
    process: Block | None
    agents: Mapping[str, Block]


def parse(body: object, agents: Sequence[str]) -> Parsed | None:
    """The ``instructions`` in a reply's JSON body, for the agents the request was about; None
    when there is none or it isn't one (not an object, no ``v: 1``)."""
    if not isinstance(body, Mapping):
        return None
    raw: object = cast("Mapping[object, object]", body).get(KEY)
    if not isinstance(raw, Mapping):
        return None
    found = cast("Mapping[object, object]", raw)
    version = found.get("v")
    if isinstance(version, bool) or version != VERSION:
        return None
    ttl: object = found.get("ttl_s")
    ttl_s = TTL_DEFAULT_S
    if not isinstance(ttl, bool) and isinstance(ttl, int | float) and math.isfinite(ttl):
        ttl_s = min(max(float(ttl), TTL_MIN_S), TTL_MAX_S)
    process = _block(found.get("process"), process=True) if "process" in found else None
    by_agent: dict[str, Block] = {}
    entries: object = found.get("agents")
    if isinstance(entries, Mapping):
        table = cast("Mapping[object, object]", entries)
        for agent in agents:
            if agent in table:  # only the agents asked about: never another's
                block = _block(table[agent], process=False)
                if block is not None:
                    by_agent[agent] = block
    return Parsed(ttl_s, process, by_agent)


def trusted(response: httpx.Response, config: Config) -> bool:
    """A reply from the configured ingest address, over HTTPS (httpx verifies TLS)."""
    try:
        url = response.request.url
        given = urlsplit(config.ingest_url)
    except (RuntimeError, ValueError):
        return False
    if url.scheme != "https" or given.scheme != "https":
        return False
    return (url.host or "").lower() == (given.hostname or "").lower() and (url.port or 443) == (
        given.port or 443
    )


def _body(response: httpx.Response) -> object:
    if len(response.content) > BODY_MAX:
        return None
    try:
        return response.json()
    except ValueError:
        return None


# ----------------------------------------------------------------------------- holding


@dataclass(frozen=True)
class _Held:
    """A scope's instructions as held: the switches until ``until``, the pause until
    ``paused_until`` (clock times)."""

    send_content: bool | None
    sample_rate: float | None
    until: float
    paused_until: float


class Instructions:
    """What Evalgent asked of this process, held in memory. Thread-safe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: _Held | None = None
        self._agents: OrderedDict[str, _Held] = OrderedDict()
        self._retry_until = 0.0
        self._noticed: set[str] = set()

    def reset(self) -> None:
        """Forget everything (a new ``init()``, tests)."""
        with self._lock:
            self._process = None
            self._agents.clear()
            self._retry_until = 0.0
            self._noticed.clear()

    # Taking them in.
    def heard(self, response: httpx.Response, config: Config, agents: Sequence[str]) -> set[str]:
        """A reply from ingest about ``agents``: its instructions taken in when it is trusted;
        the agents it asks to announce their setup. Never raises."""
        try:
            if not trusted(response, config):
                return set()
            parsed = parse(_body(response), agents)
            return self.take(parsed) if parsed is not None else set()
        except Exception as exc:
            log.debug("evalgent: Evalgent's instructions weren't read (%s)", type(exc).__name__)
            return set()

    def take(self, parsed: Parsed) -> set[str]:
        """Checked instructions taken in: each block given replaces its scope's; the agents
        asked to announce their setup are returned (it is up to the caller to honour it)."""
        now = _clock()
        names: list[str] = []
        notices: list[str] = []
        with self._lock:
            if parsed.process is not None:
                block = parsed.process
                names += block.names
                self._process = self._held(block, now, parsed.ttl_s)
                self._retry_until = now + (block.retry_after_s or 0.0)
                if block.notice is not None and block.notice not in self._noticed:
                    self._noticed.add(block.notice)
                    notices.append(block.notice)
            for agent, block in parsed.agents.items():
                names += block.names
                self._agents.pop(agent, None)
                self._agents[agent] = self._held(block, now, parsed.ttl_s)
                while len(self._agents) > AGENTS_HELD:
                    self._agents.popitem(last=False)
        if names:
            counted = sorted(set(names))
            log.debug(
                "evalgent: Evalgent's instructions taken (%d): %s", len(names), ", ".join(counted)
            )
        for code in notices:
            log.warning("evalgent: %s", NOTICES[code])
        return {agent for agent, block in parsed.agents.items() if block.announce_setup}

    @staticmethod
    def _held(block: Block, now: float, ttl_s: float) -> _Held:
        return _Held(
            send_content=block.send_content,
            sample_rate=block.sample_rate,
            until=now + ttl_s,
            paused_until=now + block.pause_s if block.pause_s else 0.0,
        )

    def _scopes(self, agent: str | None) -> list[_Held]:
        held = [self._process] if self._process is not None else []
        if agent is not None and (own := self._agents.get(agent)) is not None:
            held.append(own)
        return held

    # What they say now.
    def paused(self, agent: str | None) -> bool:
        """Whether this agent's call data is paused now (its own pause, or the process's)."""
        now = _clock()
        with self._lock:
            return any(h.paused_until > now for h in self._scopes(agent))

    def content_allowed(self, agent: str | None) -> bool:
        """Whether Evalgent lets this agent's content through (the client's own setting is
        checked where content is stripped; this can only say less)."""
        now = _clock()
        with self._lock:
            return not any(h.send_content is False and h.until > now for h in self._scopes(agent))

    def restricts_content(self) -> bool:
        """Whether any content is held back now (a quick check before looking per span)."""
        now = _clock()
        with self._lock:
            scopes = [self._process] if self._process is not None else []
            scopes += list(self._agents.values())
            return any(h.send_content is False and h.until > now for h in scopes)

    def restricts_spans(self) -> bool:
        """Whether any agent is paused now (a quick check before looking per span)."""
        now = _clock()
        with self._lock:
            scopes = [self._process] if self._process is not None else []
            scopes += list(self._agents.values())
            return any(h.paused_until > now for h in scopes)

    def sample_rate(self, agent: str | None) -> float:
        """The share of this agent's calls to send: the lowest Evalgent asked, never above the
        client's own (all of them)."""
        now = _clock()
        rate = 1.0
        with self._lock:
            for held in self._scopes(agent):
                if held.sample_rate is not None and held.until > now:
                    rate = min(rate, held.sample_rate)
        return rate

    def admit(self, agent: str | None) -> bool:
        """At a call's start: whether this call is sent at all (not paused, and sampled in).
        Decided once per call, so a call is sent whole or not at all."""
        if self.paused(agent):
            return False
        rate = self.sample_rate(agent)
        return rate >= 1.0 or _random() < rate

    def retry_wait(self) -> float:
        """Seconds the SDK's own sends still wait (``retry_after``)."""
        with self._lock:
            return max(0.0, self._retry_until - _clock())


STORE: Final = Instructions()


async def wait_to_send() -> None:
    """Before one of the SDK's own sends: wait out a ``retry_after`` (bounded)."""
    wait = STORE.retry_wait()
    if wait > 0:
        log.debug("evalgent: Evalgent asked to wait before sending (retry_after)")
        await _sleep(min(wait, RETRY_AFTER_MAX_S))


# ----------------------------------------------------------------------------- at start-up


def fetch_payload(framework: str | None, agents: Sequence[str]) -> dict[str, Any]:
    """The start-up fetch's body: the SDK's version, its framework, the agents it knows. No
    content."""
    out: dict[str, Any] = {"sdk_version": __version__[:40]}
    if framework:
        out["framework"] = framework
    known = [a for a in dict.fromkeys(agents) if is_agent_id(a)][:_FETCH_AGENTS_MAX]
    out["agent_ids"] = known
    return out


async def fetch(config: Config, framework: str | None, agents: Sequence[str]) -> bool:
    """The start-up fetch, on the SDK's loop: one try, ``FETCH_TIMEOUT_S``; its instructions
    taken in, whatever the status. True when it got an answer with instructions. A failure
    leaves the defaults and is logged at debug only. Never raises."""
    payload = fetch_payload(framework, agents)
    try:
        async with httpx.AsyncClient(
            base_url=config.ingest_url,
            headers={
                "authorization": f"Bearer {config.api_key}",
                "user-agent": f"evalgent/{__version__}",
            },
            timeout=FETCH_TIMEOUT_S,
        ) as http:
            # The whole request within the timeout, however slowly an answer trickles in.
            response = await asyncio.wait_for(http.post(FETCH_PATH, json=payload), FETCH_TIMEOUT_S)
    except Exception as exc:
        log.debug("evalgent: Evalgent's instructions weren't fetched (%s)", type(exc).__name__)
        return False
    try:
        if not trusted(response, config):
            log.debug("evalgent: not an HTTPS ingest address; no instructions taken")
            return False
        parsed = parse(_body(response), payload["agent_ids"])
        if parsed is None:
            log.debug(
                "evalgent: no instructions from Evalgent at start-up (HTTP %d)",
                response.status_code,
            )
            return False
        # At start-up there is no call, so no setup to announce: announce_setup is for a call's
        # own reply only.
        STORE.take(parsed)
        return True
    except Exception as exc:
        log.debug("evalgent: Evalgent's instructions weren't read (%s)", type(exc).__name__)
        return False

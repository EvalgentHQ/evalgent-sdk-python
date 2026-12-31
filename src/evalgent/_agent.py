"""The agent each call is for: the client types its agents' IDs in Evalgent, and
each call says which one it is, so one service can run many agents.

A call's agent is the first of:

1. the ID given with ``evalgent.agent(...)`` around building the call's Pipecat worker, or
   to LiveKit's ``observe(..., agent_id=...)``;
2. the service's own ID: ``EVALGENT_AGENT_ID`` or ``init(agent_id=...)``;
3. LiveKit's own name for the agent the job was dispatched to, when it has one;
4. the service's or program's name (``OTEL_SERVICE_NAME``, else the program's), which Evalgent
   keeps only for an agent typed with that ID: the SDK says so once a process.

A malformed ID is as if none was given (logged once a process, never its value). Nothing here
raises into the agent.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Generator
from contextvars import ContextVar
from typing import Final

from evalgent._config import Config, is_agent_id

__all__ = ["CALL", "KEPT", "agent", "checked", "for_call", "reset"]

log = logging.getLogger("evalgent")

# The ID given with agent(...), while its block runs (checked: None when malformed).
GIVEN: ContextVar[str | None] = ContextVar("evalgent_agent_given", default=None)
# The agent of the call running here, while it runs: the agent its spans are stamped with.
CALL: ContextVar[str | None] = ContextVar("evalgent_call_agent", default=None)
# Whether the call running here is sent (False: Evalgent paused its agent, or sampled it out,
# when it started): its spans go nowhere.
KEPT: ContextVar[bool] = ContextVar("evalgent_call_kept", default=True)

_FALLBACK_WARNING: Final = (
    "evalgent: this call has no agent ID, so it's sent as %r, the %s's name. Evalgent keeps it "
    "only for an agent added with that ID: pass your agent's ID with evalgent.agent(...) "
    "or EVALGENT_AGENT_ID"
)
_MALFORMED_WARNING: Final = (
    "evalgent: the agent ID given isn't one (up to 128 letters, digits, '.', '_' or '-', "
    "starting with a letter or digit); calls take the next agent ID instead"
)
_lock = threading.Lock()
_said: set[str] = set()


def _once(key: str, message: str, *args: object) -> None:
    with _lock:
        if key in _said:
            return
        _said.add(key)
    log.warning(message, *args)


def reset() -> None:
    """Forget what was said, so a new ``init()`` says it again (tests)."""
    with _lock:
        _said.clear()


def checked(value: object) -> str | None:
    """``value`` as an agent ID, or None when it isn't one (said once)."""
    if value is None:
        return None
    if isinstance(value, str) and is_agent_id(value.strip()):
        return value.strip()
    _once("malformed", _MALFORMED_WARNING)
    return None


@contextlib.contextmanager
def agent(agent_id: str) -> Generator[None]:
    """The agent the calls built in this block are for (Pipecat: around building each call's
    worker; LiveKit: around ``observe()``). Never raises; a malformed ID is as if none was
    given."""
    token = GIVEN.set(checked(agent_id))
    try:
        yield
    finally:
        GIVEN.reset(token)


def for_call(config: Config, given: str | None = None, livekit_name: object = None) -> str:
    """The agent a call is for: ``given`` (already checked), else the service's own ID, else
    LiveKit's name for the agent, else the service's or program's name (said once)."""
    if given:
        return given
    if config.agent_id_source == "explicit":
        return config.agent_id
    if isinstance(livekit_name, str) and is_agent_id(livekit_name.strip()):
        return livekit_name.strip()
    kind = "service" if config.agent_id_source == "service" else "program"
    _once("fallback", _FALLBACK_WARNING, config.agent_id, kind)
    return config.agent_id

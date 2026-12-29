"""Per-call recording consent: ``upload_recording(call)``, ``discard_recording(call)`` and
``abort_recording(call)``.

A call is named by its ID (Pipecat: the worker's ``conversation_id``, or the one the SDK made;
LiveKit: the room's SID, as ``record()`` is given it), or by its handle: the Pipecat
``PipelineWorker`` or the LiveKit ``AgentSession`` the SDK observes. Decisions are thread-safe
and may come at any time during the call or, with ``defer_upload``, after its end within
``defer_timeout_s``. A discard (or an abort) is final: a later upload doesn't undo it.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import weakref
from collections import OrderedDict
from typing import Final, Literal, Protocol

from evalgent_sdk._config import Config

__all__ = ["Decision", "abort", "allows", "call_id", "decide", "forget", "register", "reset"]

log = logging.getLogger("evalgent_sdk")

Decision = Literal["upload", "discard", "abort"]
HANDLE: Final = "_evalgent_call"  # where a worker or session keeps its call (both frameworks)
_REMEMBERED: Final = 10_000  # decisions kept (the oldest forgotten)
_POLL_S: Final = 0.05


class Abortable(Protocol):
    @property
    def id(self) -> str | None: ...

    def abort(self) -> None: ...


_lock = threading.Lock()
_decisions: OrderedDict[str, Decision] = OrderedDict()
_calls: weakref.WeakValueDictionary[str, Abortable] = weakref.WeakValueDictionary()


def _call(handle: object) -> Abortable | None:
    found: object = getattr(handle, HANDLE, None)
    return found if found is not None and callable(getattr(found, "abort", None)) else None  # pyright: ignore[reportReturnType]


def call_id(handle: object) -> str | None:
    """The call's ID: given as text, or read from a worker's or session's call."""
    if isinstance(handle, str):
        return handle.strip() or None
    found = _call(handle)
    ident = found.id if found is not None else None
    return ident if isinstance(ident, str) and ident else None


def register(call: Abortable) -> None:
    """A live call, so ``abort_recording(call_id)`` can reach it by its ID."""
    ident = call.id
    if ident:
        with _lock:
            _calls[ident] = call


def decide(handle: object, decision: Decision) -> bool:
    """Record a decision; False when the call can't be named, or an upload comes after a
    discard (which stands)."""
    ident = call_id(handle)
    if ident is None:
        log.warning("evalgent: %s_recording(): not a call the SDK observes", decision)
        return False
    with _lock:
        before = _decisions.get(ident)
        if decision == "upload" and before in ("discard", "abort"):
            log.warning("evalgent: upload_recording() after its recording was discarded: ignored")
            return False
        if before == "abort" and decision == "discard":
            return True
        _decisions[ident] = decision
        _decisions.move_to_end(ident)
        while len(_decisions) > _REMEMBERED:
            _decisions.popitem(last=False)
        live = _calls.get(ident)
    if decision == "abort":
        found = _call(handle) if not isinstance(handle, str) else live
        if found is not None:
            found.abort()
    return True


def abort(handle: object) -> bool:
    return decide(handle, "abort")


def _decision(ident: str) -> Decision | None:
    with _lock:
        return _decisions.get(ident)


async def allows(ident: str, config: Config) -> bool:
    """Whether a call's recording may be uploaded now: never after a discard or an abort;
    with ``defer_upload``, only once ``upload_recording()`` has said so, waited for at most
    ``defer_timeout_s`` (no answer is no)."""
    decided = _decision(ident)
    if decided in ("discard", "abort"):
        return False
    if not config.defer_upload or decided == "upload":
        return True
    loop = asyncio.get_running_loop()
    deadline = loop.time() + config.defer_timeout_s
    while loop.time() < deadline:
        await asyncio.sleep(_POLL_S)
        decided = _decision(ident)
        if decided is not None:
            return decided == "upload"
    log.info(
        "evalgent: no upload_recording() within %.0f s of the call's end; its recording is "
        "discarded",
        config.defer_timeout_s,
    )
    return False


def forget(ident: str | None) -> None:
    """The call is over and its recording sent or deleted."""
    if ident is None:
        return
    with _lock:
        _decisions.pop(ident, None)
        _calls.pop(ident, None)


def reset() -> None:
    """Forget every decision (tests)."""
    with _lock:
        _decisions.clear()
        _calls.clear()

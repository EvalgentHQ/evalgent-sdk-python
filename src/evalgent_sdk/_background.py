"""The SDK's own thread and event loop, for everything it sends to Evalgent.

Sends never compete with the agent's event loop, outlive the call that started them (an
``asyncio.run()`` ending doesn't cancel them), and ``flush()`` can wait for them from any code.
At most ``MAX_PENDING`` sends wait at once; past that the oldest is dropped, with a log.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import threading
from collections.abc import Coroutine
from typing import Any, TypeVar

__all__ = ["MAX_PENDING", "Background"]

log = logging.getLogger("evalgent_sdk")

T = TypeVar("T")
MAX_PENDING = 64


class Background:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._pid = 0
        self._pending: dict[concurrent.futures.Future[Any], bool] = {}  # oldest first: droppable

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        """The SDK's loop, started on first use (again in a forked child, which has no thread)."""
        with self._lock:
            alive = self._thread is not None and self._thread.is_alive()
            if self._loop is None or self._pid != os.getpid() or not alive:
                loop = asyncio.new_event_loop()
                thread = threading.Thread(
                    target=self._run, args=(loop,), name="evalgent-sdk", daemon=True
                )
                thread.start()
                self._loop, self._thread, self._pid = loop, thread, os.getpid()
                self._pending = {}
            return self._loop

    @staticmethod
    def _run(loop: asyncio.AbstractEventLoop) -> None:
        asyncio.set_event_loop(loop)
        loop.run_forever()

    def submit(
        self, coro: Coroutine[Any, Any, T], *, droppable: bool = False, tracked: bool = True
    ) -> concurrent.futures.Future[T]:
        """Run ``coro`` on the SDK's loop. Past ``MAX_PENDING`` waiting, the oldest
        ``droppable`` send (an announcement, sent again when next asked for) is dropped first,
        else the oldest. An untracked one (the start-up signal, tried for minutes)
        is neither counted nor waited for by ``wait()``."""
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        if not tracked:
            future.add_done_callback(self._done)
            return future
        dropped: concurrent.futures.Future[Any] | None = None
        with self._lock:
            self._pending[future] = droppable
            if len(self._pending) > MAX_PENDING:
                dropped = next(
                    (f for f, can in self._pending.items() if can), next(iter(self._pending))
                )
                del self._pending[dropped]
        future.add_done_callback(self._done)
        if dropped is not None:
            log.warning("evalgent: too many sends waiting; the oldest is dropped")
            dropped.cancel()
        return future

    def _done(self, future: concurrent.futures.Future[Any]) -> None:
        with self._lock:
            self._pending.pop(future, None)
        if not future.cancelled() and (exc := future.exception()) is not None:
            log.warning("evalgent: a send failed (%s)", type(exc).__name__)

    def wait(self, timeout_s: float) -> bool:
        """Wait for what has been submitted; True when all of it finished in time."""
        with self._lock:
            pending = list(self._pending)
        if not pending:
            return True
        _, not_done = concurrent.futures.wait(pending, timeout=timeout_s)
        return not not_done

    def stop(self, timeout_s: float = 2.0) -> None:
        with self._lock:
            loop, thread, self._loop, self._thread = self._loop, self._thread, None, None
        if loop is None or thread is None or not thread.is_alive():
            return
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout_s)
        if not thread.is_alive():
            loop.close()

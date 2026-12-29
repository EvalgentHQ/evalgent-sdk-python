"""Flush() and the exit flush keep their time budgets, even when Evalgent is
unreachable, and say False when spans couldn't be sent."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

import evalgent_sdk
from evalgent_sdk import _config, _tracing
from evalgent_sdk._background import Background
from evalgent_sdk._pipecat import as_worker
from pc_support import build
from support import AGENT, KEY


def _state() -> Any:
    return evalgent_sdk._state  # pyright: ignore[reportPrivateUsage]


def _span(name: str = "llm") -> None:
    """A span of Pipecat's, made as the first call's worker runs."""
    with as_worker(_state().worker):
        trace.get_tracer("pipecat").start_span(name).end()


@pytest.fixture
def unreachable(settings: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVALGENT_INGEST_URL", "http://127.0.0.1:9")  # nothing listens there
    assert evalgent_sdk.init() is True
    _state().worker = build()  # the first call's worker: Evalgent's processor in place


def test_flush_keeps_its_timeout_when_evalgent_is_unreachable(unreachable: None) -> None:
    _span()
    began = time.monotonic()
    assert evalgent_sdk.flush(1.0) is False  # not sent
    assert time.monotonic() - began < 2.0


class _Failing(SpanExporter):
    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        return None


def test_flush_false_when_an_export_failed(settings: None, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(_config: _config.Config) -> SpanExporter:
        return _Failing()

    monkeypatch.setattr(_tracing, "_exporter", failing)
    assert evalgent_sdk.init() is True
    _state().worker = build()
    _span()
    assert evalgent_sdk.flush() is False
    assert evalgent_sdk.flush() is True  # nothing failed since


def test_exit_flush_within_its_budget(unreachable: None) -> None:
    """About 5 s in all, with spans that can't be sent and a send that never ends."""

    async def forever() -> None:
        await asyncio.sleep(3600)

    _span()
    _state().background.submit(forever())
    began = time.monotonic()
    evalgent_sdk._at_exit()  # pyright: ignore[reportPrivateUsage]
    assert time.monotonic() - began < 6.5


def test_own_provider_shut_down_by_the_exit_flush(settings: None) -> None:
    """The SDK's own provider isn't left to OpenTelemetry's own exit handler (30 s per
    processor): the exit flush shuts it down within its budget."""
    assert evalgent_sdk.init() is True
    build()
    own: Any = _state().tracing.own()
    assert getattr(own, "_atexit_handler", None) is None
    shut: list[bool] = []
    original = own.shutdown

    def shutdown() -> None:
        shut.append(True)
        original()

    own.shutdown = shutdown
    evalgent_sdk._at_exit()  # pyright: ignore[reportPrivateUsage]
    assert shut == [True]


@pytest.mark.parametrize("raised", [RuntimeError, KeyboardInterrupt])
def test_exit_flush_survives_a_failing_stop(settings: None, raised: type[BaseException]) -> None:
    """An exception or a second Ctrl-C while stopping can't escape the exit hook."""
    calls: list[str] = []

    def interrupted(_self: Background, timeout_s: float = 2.0) -> None:
        calls.append("stop")
        raise raised

    assert evalgent_sdk.init() is True
    original = Background.stop
    Background.stop = interrupted  # type: ignore[method-assign]
    try:
        evalgent_sdk._at_exit()  # pyright: ignore[reportPrivateUsage]
    except BaseException as exc:
        pytest.fail(f"the exit hook let {exc!r} out")
    finally:
        Background.stop = original  # type: ignore[method-assign]
    assert calls == ["stop"]


def test_thread_pool_exit_hook_runs_after_ours(tmp_path: Path) -> None:
    """Concurrent.futures.thread registers its exit hook when imported; imported
    after ours, it would run first (reversed order) and stop the executor the sends need."""
    script = tmp_path / "probe.py"
    script.write_text(
        "import sys, threading\n"
        "sys.modules['pipecat'] = None  # no framework importing it for us\n"
        "seen = []\n"
        "register = threading._register_atexit\n"
        "def recording(hook, *a, **k):\n"
        "    seen.append((getattr(hook, '__module__', ''), 'concurrent.futures.thread' in sys.modules))\n"
        "    return register(hook, *a, **k)\n"
        "threading._register_atexit = recording\n"
        "import evalgent_sdk\n"
        f"evalgent_sdk.init(api_key={KEY!r}, agent_id={AGENT!r}, ingest_url='http://localhost:9')\n"
        "print([present for module, present in seen if module == 'evalgent_sdk'])\n",
        encoding="utf-8",
    )
    done = subprocess.run(  # noqa: S603 - this interpreter, this test's own script
        [sys.executable, str(script)], capture_output=True, text=True, timeout=120, check=False
    )
    assert done.stdout.strip() == "[True]", done.stderr[-2000:]

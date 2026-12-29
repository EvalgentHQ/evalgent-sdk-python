"""How a call ended, on Pipecat: no Pipecat transport says by its own event that an outgoing call was
rejected, unanswered, or failed on its trunk or media. Daily's ``on_dialin_error`` and
``on_dialout_error`` carry Daily's own description (free text, which the SDK never reads), so
they don't say which: nothing is said for them (no guessing)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pipecat.workers.runner import WorkerRunner

import evalgent_sdk
from pc_support import PhoneTransport, build
from support import Ingest


@pytest.mark.parametrize("event", ["on_dialout_error", "on_dialin_error"])
async def test_a_dial_error_event_says_nothing(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, event: str
) -> None:
    assert evalgent_sdk.init() is True
    io = PhoneTransport(events=(event,))
    worker = build(io=io)
    started = asyncio.Event()

    async def on_started(*_: object) -> None:
        started.set()

    untyped: Any = worker
    untyped.add_event_handler("on_pipeline_started", on_started)

    async def drive() -> None:
        await asyncio.wait_for(started.wait(), timeout=5)
        await io.fire(event, {"errorMsg": "busy"})
        await worker.cancel()  # the client's own handler, say

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await asyncio.wait_for(asyncio.gather(runner.run(), drive()), timeout=30)
    (details,) = [d.json() for d in ingest.to("/v1/calls")]
    assert "end_reason" not in details

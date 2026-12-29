"""The agent's ID per call, on Pipecat. ``evalgent_sdk.agent(...)`` around building
a call's worker names that call's agent: its spans, details, recording, phone line and setup all
carry it, and two agents in one process are kept apart. Without one, the agent is the service's
(``EVALGENT_AGENT_ID``), else the program's name, which only an agent typed with that ID keeps:
the SDK says so once."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import evalgent_sdk
from pc_support import build, quick
from support import AGENT, INGEST, KEY, Ingest

NO_ID = "has no agent ID"


@pytest.fixture
def on(settings: None, ours: InMemorySpanExporter) -> None:
    assert evalgent_sdk.init() is True


@pytest.fixture
def program_named(ours: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch) -> None:
    """No agent ID for the service: the SDK names it after the program."""
    monkeypatch.setenv("EVALGENT_OBS_API_KEY", KEY)
    monkeypatch.setenv("EVALGENT_INGEST_URL", INGEST)
    assert evalgent_sdk.init() is True


def _agents_by_call(spans: Sequence[ReadableSpan]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for span in spans:
        attributes = span.attributes or {}
        call = attributes.get("evalgent.call_id")
        if isinstance(call, str):
            out.setdefault(call, set()).add(str(attributes.get("evalgent.agent_id")))
    return out


def _details(ingest: Ingest) -> dict[str, str]:
    """Each call's agent, from its details."""
    return {d.json()["call_id"]: d.json()["agent_id"] for d in ingest.to("/v1/calls")}


async def test_per_call_id_on_every_span_and_call(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    with evalgent_sdk.agent("ag_123"):
        worker = build(conversation_id="call-a")
    await quick(worker)
    assert evalgent_sdk.flush() is True

    assert _details(ingest) == {"call-a": "ag_123"}  # the per-call ID wins over the service's
    recording = ingest.to("/v1/calls/call-a/recording")[0].parts()[0]
    assert recording["agent_id"] == "ag_123"
    spans = ours.get_finished_spans()
    assert _agents_by_call(spans) == {"call-a": {"ag_123"}}
    lines = [s for s in spans if s.name == "evalgent.phone_line"]
    assert lines
    assert all((s.attributes or {}).get("evalgent.agent_id") == "ag_123" for s in lines)


async def test_two_agents_in_one_process_kept_apart(
    on: None, asked: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    with evalgent_sdk.agent("ag_a"):
        first = build(conversation_id="call-a")
    with evalgent_sdk.agent("ag_b"):
        second = build(conversation_id="call-b")
    await quick(first)
    await quick(second)
    assert evalgent_sdk.flush() is True

    assert _details(ingest) == {"call-a": "ag_a", "call-b": "ag_b"}
    assert _agents_by_call(ours.get_finished_spans()) == {"call-a": {"ag_a"}, "call-b": {"ag_b"}}
    # The setup counts per agent: the same setup is each agent's own.
    announced = sorted(p for p in ingest.paths() if p.endswith("/announcements"))
    assert announced == ["POST /v1/agents/ag_a/announcements", "POST /v1/agents/ag_b/announcements"]


async def test_falls_back_in_order(on: None, ingest: Ingest, ours: InMemorySpanExporter) -> None:
    with evalgent_sdk.agent("ag_a"):
        named = build(conversation_id="call-a")
    unnamed = build(conversation_id="call-b")  # after the block: never the block's agent
    await quick(named)
    await quick(unnamed)
    assert evalgent_sdk.flush() is True

    assert _details(ingest) == {"call-a": "ag_a", "call-b": AGENT}  # EVALGENT_AGENT_ID's


async def test_no_agent_id_warns_once(
    program_named: None, ingest: Ingest, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="evalgent_sdk")
    for call in ("call-a", "call-b"):
        await quick(build(conversation_id=call))
    assert evalgent_sdk.flush() is True

    warned = [r for r in caplog.records if NO_ID in r.getMessage()]
    assert len(warned) == 1  # once a process, not once a call
    program = evalgent_sdk._state.config.agent_id  # pyright: ignore[reportPrivateUsage, reportOptionalMemberAccess]
    assert program in warned[0].getMessage()
    assert set(_details(ingest).values()) == {program}


async def test_an_agent_id_given_never_warns(
    program_named: None, ingest: Ingest, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="evalgent_sdk")
    with evalgent_sdk.agent("ag_123"):
        worker = build(conversation_id="call-a")
    await quick(worker)
    assert evalgent_sdk.flush() is True

    assert not [r for r in caplog.records if NO_ID in r.getMessage()]
    assert _details(ingest) == {"call-a": "ag_123"}


@pytest.mark.parametrize("given", ["has space", "a/b", "", "-leading", "x" * 129, 42])
async def test_malformed_per_call_id_is_missing(
    on: None, ingest: Ingest, given: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="evalgent_sdk")
    with evalgent_sdk.agent(given):  # never raises into the agent
        worker = build(conversation_id="call-a")
    await quick(worker)
    assert evalgent_sdk.flush() is True

    assert _details(ingest) == {"call-a": AGENT}  # as if none was given: the service's
    assert any("agent ID" in r.getMessage() for r in caplog.records)


async def test_agent_before_init_does_nothing(
    settings: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    with evalgent_sdk.agent("ag_123"):  # no init() yet: harmless
        pass
    assert evalgent_sdk.init() is True
    with evalgent_sdk.agent("ag_123"):
        worker = build(conversation_id="call-a")
    await quick(worker)
    assert evalgent_sdk.flush() is True
    assert _details(ingest) == {"call-a": "ag_123"}

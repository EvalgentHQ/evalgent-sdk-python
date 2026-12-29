"""The agent's ID per call, on LiveKit Agents. ``observe(ctx, session,
agent_id=...)`` (or ``evalgent_sdk.agent(...)`` around it) names the job's agent: its spans,
details, recording and setup carry it. Without one, the service's own ID wins, then the name
LiveKit dispatched the job to, then the program's name."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import evalgent_sdk
from evalgent_sdk import livekit as evalgent_livekit
from lk_support import ROOM_SID, acme_agent, job, one_turn, run, session_for
from support import AGENT, INGEST, KEY, Ingest

DISPATCHED = "evalgent-example"  # the agent name lk_support's job was dispatched to


@pytest.fixture
def on(settings: None, ours: InMemorySpanExporter) -> None:
    assert evalgent_sdk.init() is True


@pytest.fixture
def program_named(ours: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch) -> None:
    """No agent ID for the service."""
    monkeypatch.setenv("EVALGENT_OBS_API_KEY", KEY)
    monkeypatch.setenv("EVALGENT_INGEST_URL", INGEST)
    assert evalgent_sdk.init() is True


def _agents(spans: Sequence[ReadableSpan]) -> set[str]:
    return {str((s.attributes or {}).get("evalgent.agent_id")) for s in spans}


def _agent_of_call(ingest: Ingest) -> str:
    [details] = ingest.to("/v1/calls")
    return str(details.json()["agent_id"])


async def _call(agent_id: str | None = None) -> None:
    actions = one_turn()
    ctx, session = job(), session_for(actions)
    assert evalgent_livekit.observe(ctx, session, agent_id=agent_id) is True
    await run(ctx, session, acme_agent(actions), observe=False, caller_tone_s=0.3)
    assert evalgent_sdk.flush() is True


async def test_livekit_observe_takes_the_agent_id(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    await _call("ag_lk")

    assert _agent_of_call(ingest) == "ag_lk"  # over the service's own
    recording = ingest.to(f"/v1/calls/{ROOM_SID}/recording")[0].parts()[0]
    assert recording["agent_id"] == "ag_lk"
    spans = ours.get_finished_spans()
    assert spans
    assert _agents(spans) == {"ag_lk"}


async def test_livekit_agent_block_around_observe(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    with evalgent_sdk.agent("ag_block"):
        actions = one_turn()
        ctx, session = job(), session_for(actions)
        assert evalgent_livekit.observe(ctx, session) is True
    await run(ctx, session, acme_agent(actions), observe=False, caller_tone_s=0.3)
    assert evalgent_sdk.flush() is True

    assert _agent_of_call(ingest) == "ag_block"
    assert _agents(ours.get_finished_spans()) == {"ag_block"}


async def test_livekit_service_id_wins_over_the_dispatched_name(on: None, ingest: Ingest) -> None:
    await _call()
    assert _agent_of_call(ingest) == AGENT  # EVALGENT_AGENT_ID, not the dispatched name


async def test_livekit_dispatched_name_when_no_id(
    program_named: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    await _call()
    assert _agent_of_call(ingest) == DISPATCHED
    assert _agents(ours.get_finished_spans()) == {DISPATCHED}

"""The SDK on every LiveKit Agents 1.8.x (step A), then 1.2.3 to 1.7. The
generation-neutral LiveKit call (compat/neutral_livekit.py) runs here on the suite's LiveKit, and
on each version in compat/run_matrix.py's LIVEKIT list; the SDK's room stamp on LiveKit's spans
never raises into the agent, whatever LiveKit's job context does; and what LiveKit 1.2.3 to 1.7
lack or do differently is simulated on the suite's LiveKit:

- before 1.8.0 LiveKit names no span's call itself: the SDK stamps the room's SID as room_id
  on its own provider's LiveKit spans too (it did only on the client's);
- before 1.5.3 get_job_context takes no `required` and raises outside a job;
- 1.2.0 to 1.6.x: start() runs _update_activity directly, not _update_activity_task;
- 1.2.2 to 1.2.18: RecorderIO has no recording_started_at;
- before 1.3.11: no Toolset, and tools are Protocols (no .info).
"""

from __future__ import annotations

import asyncio
import json
import operator
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import evalgent_sdk
from evalgent_sdk import livekit as evalgent_livekit
from lk_support import ROOM_SID, WeatherAgent, job, one_turn, run, session_for
from support import AGENT_HZ, CALLER_HZ, Ingest, energy, ogg_channels, tone

COMPAT = Path(__file__).resolve().parent / "compat"
RECORDING = f"/v1/calls/{ROOM_SID}/recording"


@pytest.fixture
def on(settings: None, ours: InMemorySpanExporter) -> None:
    assert evalgent_sdk.init() is True


@pytest.fixture
def agent_tone(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake TTS speaks a tone (it speaks silence), so the agent's channel can be found."""
    from livekit.agents.tts.tts import AudioEmitter

    push = AudioEmitter.push
    sent = [0]

    def push_tone(self: AudioEmitter, data: bytes) -> None:
        samples = len(data) // 2
        push(self, tone(AGENT_HZ, 24000, samples, sent[0]))
        sent[0] += samples

    monkeypatch.setattr(AudioEmitter, "push", push_tone)


def _no_job() -> None:
    """No job current for LiveKit (it names nothing itself): the SDK's stamp runs."""
    from livekit.agents.job import _JobContextVar  # pyright: ignore[reportPrivateUsage]

    untyped: Any = _JobContextVar
    untyped.set(None)


# ----------------------------------------------------------------------------- step A


def test_neutral_livekit_call_on_this_livekit() -> None:
    """The generation-neutral call (three calls, Evalgent captured) on the suite's LiveKit."""
    done = subprocess.run(  # noqa: S603 - this interpreter, this test's own code
        [sys.executable, str(COMPAT / "neutral_livekit.py"), "3"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    lines = done.stdout.strip().splitlines()
    assert lines, done.stderr[-3000:]
    summary = json.loads(lines[-1])
    assert summary["problems"] == []
    assert done.returncode == 0


@pytest.mark.parametrize(
    "failure",
    [
        TypeError("get_job_context() got an unexpected keyword argument 'required'"),  # < 1.5.3
        RuntimeError("no job context found"),  # the old way, outside a job
        AttributeError("get_job_context"),  # a LiveKit that renamed it (2.x)
    ],
    ids=["required", "no-job", "renamed"],
)
async def test_room_stamp_never_raises_into_livekit(
    settings: None,
    ours: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
) -> None:
    """The client's own provider (the SDK joins it and stamps each span's room): LiveKit's job
    context failing however it may, LiveKit's span still starts and ends, unstamped."""
    trace.set_tracer_provider(TracerProvider())  # the client's own tracing
    assert evalgent_sdk.init() is True
    assert evalgent_livekit.observe(job(), session_for(one_turn())) is True
    import livekit.agents as agents
    from livekit.agents.telemetry import tracer

    def broken(*_args: object, **_kwargs: object) -> object:
        raise failure

    monkeypatch.setattr(agents, "get_job_context", broken)
    _no_job()
    with tracer.start_as_current_span("probe_span"):
        pass
    assert evalgent_sdk.flush(5) is True
    probe = [s for s in ours.get_finished_spans() if s.name == "probe_span"]
    assert len(probe) == 1
    assert dict(probe[0].attributes or {}).get("room_id") != ROOM_SID


# ----------------------------------------------------------------------------- older LiveKit Agents


@pytest.fixture
def rooms_unnamed_by_livekit(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiveKit before 1.8.0: it names no span's call itself (no room_id stamp, no
    gen_ai.conversation.id)."""
    from livekit.agents.telemetry import gen_ai, traces

    monkeypatch.setattr(traces, "_job_stamp_attributes", lambda: None)
    monkeypatch.setattr(gen_ai, "_conversation_id", lambda: None)
    monkeypatch.setattr(evalgent_livekit, "_livekit_names_rooms", lambda: False)


async def test_sdk_stamps_the_room_before_1_8(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, rooms_unnamed_by_livekit: None
) -> None:
    """No provider of the client's (the SDK gives LiveKit its own): before 1.8.0 LiveKit
    doesn't name its spans' call, so the SDK stamps each with the room's SID as room_id."""
    assert evalgent_sdk.init() is True
    await run(job(), session_for(one_turn()), WeatherAgent(), drain_s=0.3)
    assert evalgent_sdk.flush(5) is True
    scoped = [s for s in ours.get_finished_spans() if s.instrumentation_scope is not None]
    livekit_spans = [s for s in scoped if s.instrumentation_scope.name == "livekit-agents"]  # pyright: ignore[reportOptionalMemberAccess]
    assert livekit_spans
    assert {str(dict(s.attributes or {}).get("room_id")) for s in livekit_spans} == {ROOM_SID}


async def test_old_job_context_called_the_old_way(
    settings: None, ours: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before 1.5.3 get_job_context takes no `required` (and raises outside a job): the SDK
    calls it the old way, and its room is stamped."""
    trace.set_tracer_provider(TracerProvider())  # the client's own: the SDK stamps rooms
    assert evalgent_sdk.init() is True
    assert evalgent_livekit.observe(job(), session_for(one_turn())) is True
    import livekit.agents as agents
    from livekit.agents.telemetry import tracer

    calls: list[dict[str, object]] = []

    def get_job_context() -> object:  # 1.5.2's shape: no `required`
        calls.append({})
        return SimpleNamespace(job=SimpleNamespace(room=SimpleNamespace(sid="RM_old0001")))

    monkeypatch.setattr(agents, "get_job_context", get_job_context)
    _no_job()
    with tracer.start_as_current_span("probe_span"):
        pass
    assert evalgent_sdk.flush(5) is True
    probe = [s for s in ours.get_finished_spans() if s.name == "probe_span"]
    assert dict(probe[0].attributes or {}).get("room_id") == "RM_old0001"
    assert calls


async def test_old_job_context_outside_a_job(
    settings: None, ours: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The old way outside a job: its RuntimeError is no job, quietly (no warning each span)."""
    trace.set_tracer_provider(TracerProvider())
    assert evalgent_sdk.init() is True
    assert evalgent_livekit.observe(job(), session_for(one_turn())) is True
    import livekit.agents as agents
    from livekit.agents.telemetry import tracer

    def get_job_context() -> object:
        raise RuntimeError("no job context found, are you running this code inside a job?")

    monkeypatch.setattr(agents, "get_job_context", get_job_context)
    _no_job()
    with tracer.start_as_current_span("probe_span"):
        pass
    assert evalgent_sdk.flush(5) is True
    assert [s.name for s in ours.get_finished_spans() if s.name == "probe_span"] == ["probe_span"]


async def test_recording_without_recording_started_at(
    on: None, ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1.2.2 to 1.2.18's RecorderIO has no recording_started_at: the call's details and its
    recording are still sent, the recording's start the SDK's own (when it started it)."""
    from livekit.agents.voice.recorder_io import RecorderIO

    monkeypatch.delattr(RecorderIO, "recording_started_at")
    await run(job(), session_for(one_turn()), WeatherAgent(), caller_tone_s=0.5, drain_s=0.3)
    details = ingest.to("/v1/calls")
    assert [d.json()["call_id"] for d in details] == [ROOM_SID]
    sent = ingest.to(RECORDING)
    assert len(sent) == 1
    fields, data = sent[0].form()
    assert data
    started = datetime.fromisoformat(fields["recording_started_at"])
    assert started >= datetime.fromisoformat(details[0].json()["started_at"])


class _Greeter(WeatherAgent):
    async def on_enter(self) -> None:
        untyped: Any = operator.attrgetter("session")(self)  # LiveKit's, partly typed
        untyped.say("Welcome to Acme.")


async def test_greeting_recorded_where_start_skips_the_activity_task(
    on: None, ingest: Ingest, agent_tone: None
) -> None:
    """1.2.0 to 1.6.x: start() runs _update_activity directly, not _update_activity_task: the
    SDK's recorder goes in there too, so a greeting in on_enter is recorded from its start."""
    from lkfakes.fake_session import FakeActions

    actions = FakeActions()
    actions.add_tts(2.0, input="Welcome to Acme.", ttfb=0.05, duration=0.1)
    ctx = job()
    session = session_for(actions)
    untyped: Any = session
    original = untyped._update_activity_task  # LiveKit's own, before observe() wraps it
    evalgent_livekit.observe(ctx, session)
    untyped._update_activity_task = original  # as if start() never called it (before 1.7)
    fake_input: Any = untyped.input.audio
    await untyped.start(_Greeter())
    fake_input.push(0.1)
    await asyncio.sleep(1.5)
    await session.aclose()
    await ctx.shutdown_now("job ended")
    _, data = ingest.to(RECORDING)[0].form()
    assert data is not None
    _, right, rate = ogg_channels(data)
    greeting, noise = energy(right, AGENT_HZ, rate), energy(right, CALLER_HZ, rate)
    assert greeting > 10 * noise, "the greeting is missing from the agent channel"


async def test_tools_read_without_toolsets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Before 1.3.11 LiveKit has no Toolset: the agent's tools are still read."""
    from livekit.agents import llm as lk_llm

    monkeypatch.delattr(lk_llm, "Toolset")
    setup = evalgent_livekit.read_setup(WeatherAgent(), session_for(one_turn()))
    assert [t.name for t in setup.tools] == ["get_weather"]


async def test_function_tools_found_the_protocol_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Before 1.3.11 a function tool is a Protocol whose mark is name-mangled (isinstance never
    matches): LiveKit's own is_function_tool tells."""
    from livekit.agents import llm as lk_llm
    from livekit.agents.llm import tool_context

    class OldFunctionTool:  # stands for 1.2's FunctionTool Protocol: nothing is an instance
        pass

    monkeypatch.setattr(lk_llm, "FunctionTool", OldFunctionTool)
    monkeypatch.setattr(lk_llm, "RawFunctionTool", OldFunctionTool)

    def every_tool_is_one(_tool: object) -> bool:
        return True

    monkeypatch.setattr(tool_context, "is_function_tool", every_tool_is_one, raising=False)
    setup = evalgent_livekit.read_setup(WeatherAgent(), session_for(one_turn()))
    assert [t.name for t in setup.tools] == ["get_weather"]


def test_raw_tools_read_the_protocol_way(monkeypatch: pytest.MonkeyPatch) -> None:
    """Before 1.3.11 a raw tool is a function LiveKit marks (a Protocol, no .info): its
    schema comes from get_raw_function_info."""
    from livekit.agents import llm as lk_llm
    from livekit.agents.llm import tool_context

    class OldRawTool:  # stands for 1.2's RawFunctionTool Protocol
        pass

    schema = {"name": "lookup", "description": "Look a thing up", "parameters": {"type": "object"}}

    def info(_tool: object) -> object:
        return SimpleNamespace(raw_schema=schema)

    monkeypatch.setattr(lk_llm, "RawFunctionTool", OldRawTool)
    monkeypatch.setattr(tool_context, "get_raw_function_info", info, raising=False)
    found = evalgent_livekit._tool(OldRawTool())  # pyright: ignore[reportPrivateUsage]
    assert found is not None
    assert (found.name, found.description) == ("lookup", "Look a thing up")

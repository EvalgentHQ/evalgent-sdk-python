"""The example agents (examples/pipecat-agent, examples/livekit-agent) on the SDK:
each offline.py's lines at start-up observe its call end to end (against the fake Evalgent
here; the integrator runs them against a local one)."""

from __future__ import annotations

import importlib.util
import py_compile
import sys
from pathlib import Path
from types import ModuleType

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import evalgent
from support import AGENT, REPO, Ingest

PIPECAT = REPO / "examples" / "pipecat-agent"
LIVEKIT = REPO / "examples" / "livekit-agent"


def _load(folder: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"example_{folder.name}_{name}", folder / f"{name}.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("folder", [PIPECAT, LIVEKIT], ids=["pipecat", "livekit"])
def test_example_agent_compiles(folder: Path) -> None:
    """agent.py needs the real providers' plugins to import; it must compile."""
    py_compile.compile(str(folder / "agent.py"), doraise=True)
    assert not (folder / "evalgent_setup.py").exists()  # the hand-wired snippet is gone


@pytest.mark.e2e
@pytest.mark.slow
async def test_example_livekit_offline_run_observed(
    settings: None, asked: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    sys.modules.pop("lkfakes", None)
    offline = _load(LIVEKIT, "offline")  # its evalgent.init() runs at import
    await offline.main()
    assert evalgent.flush() is True
    room = offline.ROOM_SID
    assert ingest.paths() == [
        "POST /v1/calls",
        f"POST /v1/agents/{AGENT}/announcements",  # asked for in the reply
        f"POST /v1/calls/{room}/recording",
    ]
    assert ingest.to(f"/v1/calls/{room}/recording")[0].parts()[3] == "audio/ogg"  # as recorded
    setup = ingest.to(f"/v1/agents/{AGENT}/announcements")[0].json()["setup"]
    assert setup["framework"] == "livekit"
    assert setup["prompt"] == "You are a helpful weather assistant."
    assert ingest.to("/v1/calls")[0].json()["call_id"] == room
    assert ours.get_finished_spans()


@pytest.mark.e2e
@pytest.mark.slow
async def test_example_offline_run_observed(
    settings: None, asked: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    offline = _load(PIPECAT, "offline")  # its evalgent.init() runs at import
    assert await offline.main() == [offline.CALL_ID]
    assert evalgent.flush() is True

    call_id = offline.CALL_ID
    assert ingest.paths() == [
        "POST /v1/calls",
        f"POST /v1/agents/{AGENT}/announcements",  # asked for in the reply
        f"POST /v1/calls/{call_id}/recording",
    ]
    assert ingest.to(f"/v1/calls/{call_id}/recording")[0].parts()[3] == "audio/wav"
    setup = ingest.to(f"/v1/agents/{AGENT}/announcements")[0].json()["setup"]
    assert setup["prompt"] == "You are a helpful voice assistant."
    assert [t["name"] for t in setup["tools"]] == ["get_weather"]
    assert ingest.to("/v1/calls")[0].json()["call_id"] == call_id
    conversation = next(s for s in ours.get_finished_spans() if s.name == "conversation")
    assert dict(conversation.attributes or {})["evalgent.call_id"] == call_id

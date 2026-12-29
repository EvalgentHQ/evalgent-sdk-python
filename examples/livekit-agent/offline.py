"""The same agent with Evalgent's SDK, run offline: no keys, no network but Evalgent.

LiveKit's own test fakes (lkfakes/, copied from livekit/agents tests at livekit-agents@1.8.6)
stand in for VAD, STT, LLM, TTS and audio, and a stand-in job context gives the call a room and
runs the job's shutdown callbacks, as a real job does. The SDK sends the spans, the call's
details and both sides' recording (Ogg/Opus, as recorded) to EVALGENT_INGEST_URL, and the
agent's setup when Evalgent asks for it, after it has counted 3 calls running it:
``python offline.py 3`` runs three calls (three rooms), one after another.

    EVALGENT_OBS_API_KEY=evg_... EVALGENT_INGEST_URL=http://ingest.localhost:8090 \\
    python offline.py [calls]

EVALGENT_INGEST_URL points the run at a local Evalgent (else the key's region's); the agent is
named after the program (``offline``) unless EVALGENT_AGENT_ID names it (``livekit-example``,
say); EVALGENT_BUILD is optional.

Prints each room's ID: Evalgent names the call by it.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from livekit.agents import Agent, RunContext, function_tool
from livekit.agents.llm import FunctionToolCall
from lkfakes.fake_session import FakeActions, create_session, run_session

import evalgent_sdk
from evalgent_sdk import livekit as evalgent_livekit

# Evalgent: once at start-up.
evalgent_sdk.init()

ROOM_SID = "RM_example0001"


class WeatherAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You are a helpful weather assistant.")

    @function_tool
    async def get_weather(self, context: RunContext, location: str) -> str:
        """Look up the weather for a city."""
        return "sunny"


class TurnDetector:
    """A turn detector that always says the caller is done (so eou_detection runs)."""

    model = "fake-eou-model"
    provider = "fake-eou-provider"

    async def unlikely_threshold(self, language: object) -> float:
        return 0.15

    async def supports_language(self, language: object) -> bool:
        return True

    async def predict_end_of_turn(
        self,
        chat_ctx: object,
        *,
        timeout: object = None,  # noqa: ASYNC109 - LiveKit's turn-detector signature
    ) -> float:
        await asyncio.sleep(0.02)
        return 0.93


def _job_context(room_sid: str) -> Any:
    """What a real job gives LiveKit and the SDK: the room, and the shutdown callbacks
    (``shutdown()`` runs them); the shape of LiveKit's own tests."""
    from livekit.agents.job import _JobContextVar

    callbacks: list[Callable[[str], Awaitable[None]]] = []
    ctx: Any = SimpleNamespace(
        job=SimpleNamespace(
            id="AJ_example0001",
            room=SimpleNamespace(sid=room_sid, name="example-room"),
            enable_recording=False,
            enable_redaction=False,
            agent_name="evalgent-example",
            dispatch_id="AD_example0001",
            state=SimpleNamespace(agent_id="AG_example0001"),
        ),
        _telemetry_state=None,
        _redaction_enabled=False,
        _primary_agent_session=None,
        _info=SimpleNamespace(worker_id="AW_example0001"),
        _pending_tasks=[],
    )

    def add_shutdown_callback(callback: Any) -> None:
        if callback.__code__.co_argcount >= 1:
            callbacks.append(callback)
        else:

            async def wrapper(_reason: str) -> None:
                await callback()

            callbacks.append(wrapper)

    async def shutdown(reason: str = "") -> None:
        for callback in callbacks:
            await callback(reason)

    ctx.init_recording = lambda options, **kwargs: None
    ctx._init_recording = ctx.init_recording  # its name from LiveKit Agents 1.9
    ctx.add_shutdown_callback = add_shutdown_callback
    ctx.room = ctx.job.room
    ctx.simulation_context = lambda: None
    ctx.is_fake_job = lambda: True
    ctx.shutdown = shutdown
    _JobContextVar.set(ctx)
    return ctx


def _actions() -> FakeActions:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.0, "What's the weather in Tokyo?", stt_delay=0.2)
    actions.add_llm(
        content="Let me check.",
        tool_calls=[
            FunctionToolCall(
                name="get_weather", arguments='{"location": "Tokyo"}', call_id="call_1"
            )
        ],
        ttft=0.1,
        duration=0.3,
    )
    actions.add_tts(1.0, ttfb=0.1, duration=0.2)
    actions.add_llm(content="It is sunny in Tokyo.", input="sunny", ttft=0.1, duration=0.2)
    actions.add_tts(1.5, ttfb=0.1, duration=0.2)
    actions.add_user_speech(6.0, 7.0, "Thanks a lot", stt_delay=0.2)
    actions.add_llm(content="You're welcome!", ttft=0.1, duration=0.2)
    actions.add_tts(1.0, ttfb=0.1, duration=0.2)
    return actions


async def one_call(room_sid: str) -> None:
    ctx = _job_context(room_sid)
    session = create_session(
        _actions(), speed_factor=2.0, turn_handling={"turn_detection": TurnDetector()}
    )
    evalgent_livekit.observe(ctx, session)  # Evalgent: before session.start()
    await asyncio.wait_for(run_session(session, WeatherAgent(), drain_delay=2.0), timeout=120)
    await ctx.shutdown("job ended")  # as LiveKit does when the job ends


async def main(calls: int = 1) -> list[str]:
    """``calls`` calls one after another, each its own job (room); their rooms' IDs."""
    rooms = [ROOM_SID if i == 0 else f"{ROOM_SID}-{i + 1}" for i in range(calls)]
    for room in rooms:
        await asyncio.create_task(one_call(room))  # its own context: its own job
        print(room)
    return rooms


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 1))
    evalgent_sdk.flush()  # what is still on its way

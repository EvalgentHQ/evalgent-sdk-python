"""A LiveKit voice agent observed by Evalgent's SDK: the shape a customer's agent has.

Run it like any LiveKit agent (`python agent.py dev`) with LiveKit, Deepgram, OpenAI and Cartesia
keys set, and EVALGENT_OBS_API_KEY (EVALGENT_AGENT_ID or OTEL_SERVICE_NAME to name the agent, else
it is named after the program, ``agent``; EVALGENT_BUILD optional); this needs real providers
and isn't run in CI. For a run with no keys, see offline.py.
"""

from __future__ import annotations

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    RunContext,
    WorkerOptions,
    cli,
    function_tool,
)
from livekit.plugins import cartesia, deepgram, openai, silero

import evalgent_sdk
from evalgent_sdk import livekit as evalgent_livekit

# Evalgent: once at start-up (each job process imports this module).
evalgent_sdk.init()


class WeatherAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You are a helpful weather assistant.")

    @function_tool
    async def get_weather(self, context: RunContext, location: str) -> str:
        """Look up the weather for a city."""
        return "sunny"


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()
    session = AgentSession(
        vad=silero.VAD.load(),
        stt=deepgram.STT(),
        llm=openai.LLM(model="gpt-4o-mini"),
        tts=cartesia.TTS(),
    )
    evalgent_livekit.observe(ctx, session)  # Evalgent: before session.start()
    await session.start(agent=WeatherAgent(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))

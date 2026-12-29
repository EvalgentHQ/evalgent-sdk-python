"""The same agent with Evalgent's SDK, run offline: no keys, no network but Evalgent.

Pipecat's real OpenAI services run with in-process fake clients (fakes.py), and a driver plays
two caller turns (a question that needs a tool call, then thanks). The SDK sends the spans, the
call's details and its stereo recording to EVALGENT_INGEST_URL, and the agent's setup when
Evalgent asks for it, after it has counted 3 calls running it: ``python offline.py 3``
runs three calls, one after another.

    EVALGENT_OBS_API_KEY=evg_... EVALGENT_INGEST_URL=http://ingest.localhost:8090 \\
    python offline.py [calls]

EVALGENT_INGEST_URL points the run at a local Evalgent (else the key's region's); the agent is
named after the program (``offline``) unless EVALGENT_AGENT_ID names it (``pipecat-example``,
say); EVALGENT_BUILD is optional.

Prints each call's ID: Evalgent names the call by it.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fakes import (
    IN_SR,
    OUT_SR,
    FakeInputTransport,
    FakeLLMClient,
    FakeOutputTransport,
    FakeSTTClient,
    FakeTTSClient,
    speak,
)
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import EndFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.transports.base_transport import TransportParams
from pipecat.turns.user_start import TranscriptionUserTurnStartStrategy, VADUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

import evalgent_sdk

# Evalgent: once at start-up, before any pipeline worker is built.
evalgent_sdk.init()

CALL_ID = "conv-example-0001"
NO_KEY = "not-a-real-key"
REPLIES: list[dict[str, Any]] = [
    {"type": "tool", "id": "call_1", "name": "get_weather", "arguments": {"city": "Paris"}, "usage": (120, 18)},
    {"type": "text", "text": "It is sunny in Paris and twenty two degrees.", "usage": (160, 12)},
    {"type": "text", "text": "You're welcome. Goodbye!", "usage": (190, 7)},
]  # fmt: skip


async def get_weather(params: FunctionCallParams) -> None:
    await asyncio.sleep(0.1)
    await params.result_callback({"conditions": "sunny", "temperature_c": 22})


def build_worker(call_id: str = CALL_ID) -> PipelineWorker:
    stt = OpenAISTTService(api_key=NO_KEY)
    script = ["What's the weather in Paris?", "Thanks, that's all."]
    stt._client = FakeSTTClient(script)  # pyright: ignore[reportAttributeAccessIssue]
    llm = OpenAILLMService(
        api_key=NO_KEY,
        settings=OpenAILLMService.Settings(
            model="gpt-4o-mini", system_instruction="You are a helpful voice assistant."
        ),
    )
    llm._client = FakeLLMClient(REPLIES)  # pyright: ignore[reportAttributeAccessIssue]
    llm.register_function("get_weather", get_weather)
    tts = OpenAITTSService(api_key=NO_KEY)
    tts._client = FakeTTSClient()  # pyright: ignore[reportAttributeAccessIssue]
    tools = ToolsSchema(
        standard_tools=[
            FunctionSchema(
                name="get_weather",
                description="Get the current weather for a city",
                properties={"city": {"type": "string"}},
                required=["city"],
            )
        ]
    )
    turns = UserTurnStrategies(
        start=[VADUserTurnStartStrategy(), TranscriptionUserTurnStartStrategy()],
        stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.3)],
    )
    aggregators = LLMContextAggregatorPair(
        LLMContext(messages=[], tools=tools),
        user_params=LLMUserAggregatorParams(user_turn_strategies=turns),
    )
    caller = FakeInputTransport(TransportParams(audio_in_enabled=True, audio_in_sample_rate=IN_SR))
    output = FakeOutputTransport(
        TransportParams(audio_out_enabled=True, audio_out_sample_rate=OUT_SR)
    )
    return PipelineWorker(
        Pipeline([caller, stt, aggregators.user(), llm, tts, output, aggregators.assistant()]),
        params=PipelineParams(
            enable_metrics=True, enable_usage_metrics=True, audio_out_sample_rate=OUT_SR
        ),
        enable_rtvi=False,
        cancel_on_idle_timeout=False,
        conversation_id=call_id,  # Evalgent names the call by it
    )


async def main(calls: int = 1) -> list[str]:
    """``calls`` calls one after another; their IDs (the first is CALL_ID)."""
    ids = [CALL_ID if i == 0 else f"{CALL_ID}-{i + 1}" for i in range(calls)]
    for call_id in ids:
        await one_call(call_id)
        print(call_id)
    return ids


async def one_call(call_id: str) -> None:
    worker = build_worker(call_id)
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def _started(*_: object) -> None:
        started.set()

    async def drive() -> None:
        await asyncio.wait_for(started.wait(), timeout=5)
        await asyncio.sleep(0.3)
        await speak(worker, 1.0)  # turn 1: a question, a tool call, the answer
        await asyncio.sleep(5.0)
        await speak(worker, 0.6)  # turn 2: thanks
        await asyncio.sleep(6.0)  # the reply, and the turn tracker's end timeout
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), drive())


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 1))
    evalgent_sdk.flush()  # what is still on its way (the last spans)

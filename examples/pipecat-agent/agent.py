"""A Pipecat voice agent observed by Evalgent's SDK (real providers; needs their API keys).

    EVALGENT_OBS_API_KEY=evg_... OPENAI_API_KEY=... python agent.py

Only the key is needed: the agent is named after the program (``agent``) unless
EVALGENT_AGENT_ID (or OTEL_SERVICE_NAME) names it; EVALGENT_BUILD is optional.

Pipecat's development runner serves a WebRTC page; each session is one call, named by its ID.
offline.py runs the same pipeline with in-process fakes instead.
"""

from __future__ import annotations

import os
import uuid

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

import evalgent_sdk

# Evalgent: once at start-up, before any pipeline worker is built. Each worker then gets
# tracing named by its call, a recording of both sides, and the setup announced.
evalgent_sdk.init()

INSTRUCTIONS = "You are a helpful voice assistant. Keep answers short."

TRANSPORTS = {"webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True)}


async def run_call(transport: BaseTransport, call_id: str) -> None:
    key = os.environ["OPENAI_API_KEY"]
    stt = OpenAISTTService(api_key=key)
    llm = OpenAILLMService(
        api_key=key, settings=OpenAILLMService.Settings(system_instruction=INSTRUCTIONS)
    )
    tts = OpenAITTSService(api_key=key)
    context = LLMContext(messages=[])
    aggregators = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
    )
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            aggregators.user(),
            llm,
            tts,
            transport.output(),
            aggregators.assistant(),
        ]
    )
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        conversation_id=call_id,  # Evalgent names the call by it
    )
    runner = WorkerRunner()
    await runner.add_workers(worker)
    await runner.run()


async def bot(runner_args: RunnerArguments) -> None:
    transport = await create_transport(runner_args, TRANSPORTS)
    await run_call(transport, runner_args.session_id or str(uuid.uuid4()))


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()

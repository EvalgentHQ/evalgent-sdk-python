"""Pipecat test support: the example agent (examples/pipecat-agent) with Pipecat's real OpenAI
services on the example's in-process fakes, and calls driven end to end."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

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
from pipecat.frames.frames import CancelFrame, EndFrame, InputAudioRawFrame, StopFrame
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
from pipecat.services.openai.tts import OpenAITTSService  # pyright: ignore[reportDeprecated]
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.turns.user_start import TranscriptionUserTurnStartStrategy, VADUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from support import CALLER_HZ, tone

NO_KEY = "not-a-real-key"
CALL_ID = "conv-example-0001"
PROMPT = "You are a helpful voice assistant."
REPLIES: list[dict[str, Any]] = [
    {"type": "tool", "id": "call_1", "name": "get_weather", "arguments": {"city": "Paris"}, "usage": (120, 18)},
    {"type": "text", "text": "It is sunny in Paris.", "usage": (160, 12)},
    {"type": "text", "text": "Goodbye!", "usage": (190, 7)},
]  # fmt: skip
WEATHER: dict[str, Any] = {
    "name": "get_weather",
    "description": "Get the current weather for a city",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}


async def _get_weather(params: FunctionCallParams) -> None:
    await asyncio.sleep(0.05)
    await params.result_callback({"conditions": "sunny", "temperature_c": 22})


def transports(
    reporting: PhoneTransport | None = None,
) -> tuple[FakeInputTransport, FakeOutputTransport]:
    params = TransportParams(audio_in_enabled=True, audio_in_sample_rate=IN_SR)
    caller = FakeInputTransport(params) if reporting is None else _ReportingInput(params, reporting)
    output = FakeOutputTransport(
        TransportParams(audio_out_enabled=True, audio_out_sample_rate=OUT_SR)
    )
    return caller, output


class PhoneTransport(BaseTransport):
    """A transport as Pipecat's are: its input and output processors (the example's
    fakes), and its own events, fired by name through ``_call_event_handler`` as a websocket
    transport fires them. ``reports_own_close``: the input also reports the client
    disconnected when the agent's side stops or cancels it (as FastAPI's websocket transport
    did before 1.0)."""

    def __init__(self, *, reports_own_close: bool = False, events: tuple[str, ...] = ()) -> None:
        super().__init__()
        caller, output = transports(reporting=self if reports_own_close else None)
        self._input = caller
        self._output = output
        for event in ("on_client_connected", "on_client_disconnected", *events):
            self._register_event_handler(event)

    def input(self) -> FakeInputTransport:
        return self._input

    def output(self) -> FakeOutputTransport:
        return self._output

    async def fire(self, event: str, *args: object) -> None:
        untyped: Any = self  # Pipecat's events: untyped there
        await untyped._call_event_handler(event, *args)

    def on(self, event: str, handler: Callable[..., Awaitable[None]]) -> None:
        untyped: Any = self
        untyped.add_event_handler(event, handler)


class _ReportingInput(FakeInputTransport):
    """The input transport that reports the client disconnected when it is stopped or
    cancelled (the agent's side closing the line)."""

    def __init__(self, params: TransportParams, parent: PhoneTransport) -> None:
        super().__init__(params)  # pyright: ignore[reportUnknownMemberType]
        self._parent = parent

    async def stop(self, frame: EndFrame) -> None:
        await super().stop(frame)
        await self._parent.fire("on_client_disconnected", "ws")

    async def cancel(self, frame: CancelFrame) -> None:
        await super().cancel(frame)
        await self._parent.fire("on_client_disconnected", "ws")


def example_pipeline(
    *,
    prompt: str = PROMPT,
    in_context: bool = False,
    replies: list[dict[str, Any]] | None = None,
    model: str = "gpt-4o-mini",
    io: PhoneTransport | None = None,
) -> Pipeline:
    """The example agent's pipeline; the prompt in the LLM's settings or in the context."""
    stt = OpenAISTTService(api_key=NO_KEY)
    stt._client = FakeSTTClient(["What's the weather in Paris?", "Thanks."])  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]
    if in_context:
        settings = OpenAILLMService.Settings(model=model)
    else:
        settings = OpenAILLMService.Settings(model=model, system_instruction=prompt)
    llm = OpenAILLMService(api_key=NO_KEY, settings=settings)
    llm._client = FakeLLMClient(list(replies or REPLIES))  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]
    llm.register_function("get_weather", _get_weather)  # pyright: ignore[reportUnknownMemberType]
    # Deprecated since Pipecat 1.18, kept: the example's fakes stand in for its client.
    tts = OpenAITTSService(api_key=NO_KEY)  # pyright: ignore[reportDeprecated]
    tts._client = FakeTTSClient()  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]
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
    messages: list[Any] = [{"role": "system", "content": prompt}] if in_context else []
    turns = UserTurnStrategies(
        start=[VADUserTurnStartStrategy(), TranscriptionUserTurnStartStrategy()],
        stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.3)],
    )
    aggregators = LLMContextAggregatorPair(
        LLMContext(messages=messages, tools=tools),
        user_params=LLMUserAggregatorParams(user_turn_strategies=turns),
    )
    caller, output = (io.input(), io.output()) if io is not None else transports()
    return Pipeline([caller, stt, aggregators.user(), llm, tts, output, aggregators.assistant()])


def build(
    *,
    prompt: str = PROMPT,
    in_context: bool = False,
    conversation_id: str | None = CALL_ID,
    attributes: dict[str, Any] | None = None,
    client_traces: bool = False,
    replies: list[dict[str, Any]] | None = None,
    model: str = "gpt-4o-mini",
    io: PhoneTransport | None = None,
    **worker_kwargs: Any,
) -> PipelineWorker:
    """The example agent; the prompt in the LLM's settings or in the context;
    ``client_traces`` as a client that turned Pipecat's tracing on itself; ``io`` the
    transport whose processors it runs; ``worker_kwargs`` more of the worker's arguments."""
    pipeline = example_pipeline(
        prompt=prompt, in_context=in_context, replies=replies, model=model, io=io
    )
    kwargs: dict[str, Any] = {
        **worker_kwargs,
        "params": PipelineParams(
            enable_metrics=True, enable_usage_metrics=True, audio_out_sample_rate=OUT_SR
        ),
        "enable_rtvi": False,
        "cancel_on_idle_timeout": False,
    }
    if conversation_id is not None:
        kwargs["conversation_id"] = conversation_id
    if attributes is not None:
        kwargs["additional_span_attributes"] = attributes
    if client_traces:
        kwargs["enable_tracing"] = True
    return PipelineWorker(pipeline, **kwargs)


async def _run(worker: PipelineWorker, drive: Callable[[], Awaitable[None]]) -> None:
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await asyncio.wait_for(asyncio.gather(runner.run(), drive()), timeout=60)


def _started(worker: PipelineWorker) -> asyncio.Event:
    started = asyncio.Event()

    async def on_started(*_: object) -> None:
        started.set()

    untyped: Any = worker
    untyped.add_event_handler("on_pipeline_started", on_started)
    return started


async def two_turns(worker: PipelineWorker) -> None:
    """offline.py's call: a question that needs a tool call, then thanks."""
    started = _started(worker)

    async def drive() -> None:
        await asyncio.wait_for(started.wait(), timeout=5)
        await asyncio.sleep(0.2)
        await speak(worker, 0.6)  # turn 1: a question, a tool call, the answer
        await asyncio.sleep(3.0)
        await speak(worker, 0.4)  # turn 2: thanks
        await asyncio.sleep(2.0)
        await worker.queue_frame(EndFrame())

    await _run(worker, drive)


async def one_turn(worker: PipelineWorker) -> None:
    """One question and the agent's spoken answer (the second reply: no tool call)."""
    started = _started(worker)

    async def drive() -> None:
        await asyncio.wait_for(started.wait(), timeout=5)
        await asyncio.sleep(0.2)
        await speak(worker, 0.5)
        await asyncio.sleep(2.5)
        await worker.queue_frame(EndFrame())

    await _run(worker, drive)


async def quick(
    worker: PipelineWorker,
    *,
    seconds: float = 0.3,
    delay_s: float = 0.0,
    stop: bool = False,
) -> None:
    """A call with no turn: after ``delay_s``, the caller's tone for ``seconds`` (found in the
    recording's left channel), then the end (``StopFrame`` when ``stop``)."""
    started = _started(worker)

    async def drive() -> None:
        await asyncio.wait_for(started.wait(), timeout=5)
        await asyncio.sleep(delay_s)
        step = int(IN_SR * 0.02)
        for i in range(int(seconds / 0.02)):
            audio = tone(CALLER_HZ, IN_SR, step, i * step)
            await worker.queue_frame(
                InputAudioRawFrame(audio=audio, sample_rate=IN_SR, num_channels=1)
            )
            await asyncio.sleep(0.02)
        await worker.queue_frame(StopFrame() if stop else EndFrame())

    await _run(worker, drive)

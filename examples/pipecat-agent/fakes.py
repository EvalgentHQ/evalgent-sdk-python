"""In-process stand-ins for the OpenAI clients and the audio transport (no network, no keys).

Pipecat's real OpenAI STT, LLM and TTS services run unchanged; only their clients are replaced.
The input transport takes the caller's audio the driver queues on the worker, as a real one
takes it from the network; the output transport "plays" audio in real time and drops it;
speak() plays the input transport and VAD for one caller utterance.
"""

from __future__ import annotations

import asyncio
import json
import time
import types
from collections.abc import AsyncIterator
from typing import Any

from pipecat.frames.frames import (
    InputAudioRawFrame,
    OutputAudioRawFrame,
    StartFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.worker import PipelineWorker
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport

IN_SR = 16000
OUT_SR = 24000


class FakeSTTClient:
    """For OpenAISTTService (``audio.transcriptions.create``): the next line of a script."""

    def __init__(self, script: list[str]) -> None:
        self._script = list(script)

        async def create(**_: Any) -> Any:
            from openai.types.audio import Transcription

            await asyncio.sleep(0.15)  # provider latency
            return Transcription(text=self._script.pop(0) if self._script else "")

        self.audio = types.SimpleNamespace(transcriptions=types.SimpleNamespace(create=create))


class FakeLLMClient:
    """For OpenAILLMService (``chat.completions.create``, streaming): scripted replies, a tool
    call or text, with usage."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self._replies = list(replies)

        async def create(**params: Any) -> AsyncIterator[Any]:
            await asyncio.sleep(0.2)  # time to first token
            return self._stream(params.get("model", "gpt-4o-mini"), self._replies.pop(0))

        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))

    async def close(self) -> None:  # Pipecat 1.19 closes the service's client at cleanup
        return None

    async def _stream(self, model: str, reply: dict[str, Any]) -> AsyncIterator[Any]:
        from openai.types.chat import ChatCompletionChunk

        def chunk(choices: list[dict[str, Any]], **extra: Any) -> ChatCompletionChunk:
            return ChatCompletionChunk.model_validate(
                {
                    "id": "chatcmpl-fake",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model + "-2024-07-18",
                    "choices": choices,
                    **extra,
                }
            )

        if reply["type"] == "tool":
            call = {"index": 0, "id": reply["id"], "type": "function"}
            name = {"name": reply["name"], "arguments": ""}
            yield chunk([{"index": 0, "delta": {"role": "assistant", "tool_calls": [{**call, "function": name}]}, "finish_reason": None}])  # fmt: skip
            arguments = {"arguments": json.dumps(reply["arguments"])}
            yield chunk([{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": arguments}]}, "finish_reason": None}])  # fmt: skip
            finish = "tool_calls"
        else:
            for word in reply["text"].split(" "):
                await asyncio.sleep(0.02)
                yield chunk([{"index": 0, "delta": {"content": word + " "}, "finish_reason": None}])
            finish = "stop"
        yield chunk([{"index": 0, "delta": {}, "finish_reason": finish}])
        prompt, completion = reply["usage"]
        usage = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": 0},
        }
        yield chunk([], usage=usage)


class _Speech:
    def __init__(self, text: str) -> None:
        self.status_code = 200
        self._bytes = int(min(3.0, 0.06 * len(text)) * OUT_SR) * 2

    async def iter_bytes(self, chunk_size: int) -> AsyncIterator[bytes]:
        await asyncio.sleep(0.12)  # time to first audio byte
        sent = 0
        while sent < self._bytes:
            n = min(chunk_size, self._bytes - sent)
            sent += n
            yield bytes(n)
            await asyncio.sleep(0.005)

    async def __aenter__(self) -> _Speech:
        return self

    async def __aexit__(self, *_: object) -> bool:
        return False


class FakeTTSClient:
    """For OpenAITTSService (``audio.speech.with_streaming_response.create``): silence."""

    def __init__(self) -> None:
        def create(**params: Any) -> _Speech:
            return _Speech(params["input"])

        streaming = types.SimpleNamespace(create=create)
        self.audio = types.SimpleNamespace(
            speech=types.SimpleNamespace(with_streaming_response=streaming)
        )


class FakeInputTransport(BaseInputTransport):
    """The caller's side: audio queued on the worker comes in through it, as through a real
    transport (create it with ``audio_in_enabled=True``)."""

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        await self.set_transport_ready(frame)


class FakeOutputTransport(BaseOutputTransport):
    """Plays audio in real time and drops it."""

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        await asyncio.sleep(len(frame.audio) / (frame.sample_rate * 2 * frame.num_channels))
        return True


async def speak(worker: PipelineWorker, seconds: float, *, vad: float = 0.2) -> None:
    """One caller utterance: VAD start, ``seconds`` of audio, VAD stop."""
    await worker.queue_frame(VADUserStartedSpeakingFrame(start_secs=vad, timestamp=time.time()))
    chunk = bytes(int(IN_SR * 0.02) * 2)
    for _ in range(int(seconds / 0.02)):
        frame = InputAudioRawFrame(audio=chunk, sample_rate=IN_SR, num_channels=1)
        await worker.queue_frame(frame)
        await asyncio.sleep(0.02)
    await asyncio.sleep(vad)
    await worker.queue_frame(VADUserStoppedSpeakingFrame(stop_secs=vad, timestamp=time.time()))

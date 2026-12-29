"""A generation-neutral Pipecat call for the Evalgent SDK: it finds what it needs in
Pipecat by feature detection only, so the same check runs in one environment per Pipecat version
(``run_matrix.py``, 0.0.55 to 1.19) and in the main suite (test_pipecat_compat.py).

Pipecat's real OpenAI services sit in the pipeline (never called: no keys, no network), between
an input and an output transport, with the context aggregators (the universal ones where Pipecat
has them, else OpenAI's) and a bot that answers a cue with a constant level. What the SDK sends
is captured in process (no Evalgent); Evalgent's reply asks for the agent's setup at the third
call.

    python neutral_call.py [calls]     # exits 0 when every check passes; prints one JSON line

Checks: each call observed; its details (call ID, setup ID, client); its recording, a stereo WAV
with the caller on the left and the agent on the right; with 3 calls or more, one announcement,
right after the third call's details, carrying the prompt, the tools and each service's model;
Pipecat's conversation spans named with the agent and the call. Where the worker takes no
``conversation_id`` (before 0.0.68) the SDK names the calls and there is no tracing: the spans
aren't checked.

The phone line: the transports have a parent transport with its own events (the
caller's line connected; the client disconnected, also reported when the agent's side stops
the line, as FastAPI's websocket transport did before 1.0), and one key is pressed per call.
Call 0 ends with the caller leaving (then the client's EndFrame), call 1 with the agent's
EndFrame, call 2 with the bot's EndTaskFrame. Checks: each call's ``end_reason`` (the caller's,
then the agent's twice); one ``evalgent.phone_line`` span per call (the SDK's scope, who ended
it and how, a keypad event without attributes where the worker takes observers, none where it
doesn't, 0.0.55 to 0.0.59), handed to Evalgent after the call's conversation span where
Pipecat traces; never the key pressed.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import io
import json
import struct
import sys
import warnings
import wave
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

import httpx
from loguru import logger
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pipecat.frames.frames import DataFrame, EndFrame, InputAudioRawFrame, TTSAudioRawFrame

import evalgent_sdk
from evalgent_sdk import _client, _tracing

logger.remove()  # Pipecat's own log: its warnings only
logger.add(sys.stderr, level="WARNING")

AGENT_ID = "neutral-agent"
PROMPT = "You are a helpful voice assistant."
KEY = "evg_us_ing_" + "a" * 16 + "_" + "b" * 32  # a made-up ingest key: nothing is sent
SR = 16000
CALLER, AGENT = 1000, 2000  # each side's constant level, found again in the recording
FRAME_S = 0.02
FRAMES = 25

SPANS = InMemorySpanExporter()
SENT: list[dict[str, Any]] = []
BUILT: dict[str, bool] = {}  # the services this Pipecat has (no OpenAI STT in 0.0.55)
ASKS: list[bool] = [False, False, True]  # Evalgent asks for the setup at the third call


def _exporter(_config: object) -> InMemorySpanExporter:
    return SPANS


async def _send(_self: object, _what: str, path: str, **kw: Any) -> httpx.Response:
    """Evalgent, captured: each request kept, each answered as ingest answers."""
    row: dict[str, Any] = {"path": path}
    if kw.get("body") is not None:
        row["body"] = dict(kw["body"])
    if kw.get("file"):
        with open(kw["file"], "rb") as f:  # noqa: ASYNC230 - a test's capture
            row["file"] = f.read()
        row["form"] = dict(kw.get("form") or {})
    SENT.append(row)
    reply: dict[str, Any] = {"status": "received"}
    if path == "/v1/calls":
        asked = ASKS.pop(0) if ASKS else False
        reply = {"call_id": row["body"]["call_id"], "status": "receiving", "announce_setup": asked}
    request = httpx.Request("POST", "http://localhost" + path)
    return httpx.Response(202, json=reply, request=request)


setattr(_tracing, "_exporter", _exporter)  # noqa: B010 - Evalgent's exporter, in memory
setattr(_client.Client, "_send", _send)  # noqa: B010 - Evalgent, captured


def has(module: str, name: str) -> Any:
    """``module.name`` where this Pipecat has it, else None."""
    try:
        return getattr(importlib.import_module(module), name)
    except Exception:
        return None


def accepts(fn: object, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters  # pyright: ignore[reportArgumentType]
    except (TypeError, ValueError):
        return False


def level(value: int, seconds: float) -> bytes:
    return struct.pack("<h", value) * int(SR * seconds)


@dataclass
class Speak(DataFrame):
    """The bot's cue: it passes every service untouched."""


@dataclass
class EndCue(DataFrame):
    """The bot's cue to end the call itself (an EndTaskFrame upstream, as an end_call function
    does)."""


ENDINGS = ("caller", "end_frame", "end_task_frame")  # how call i ends: ENDINGS[i % 3]
PRESSED = "#"  # the key pressed in each call: never in what is sent


def service(kind: str, cls: str, settings: dict[str, Any]) -> tuple[Any, bool]:
    """One of Pipecat's OpenAI services (None where this Pipecat hasn't it), made the way this
    Pipecat takes its settings; and whether its settings took the system instruction."""
    made: Any = has(f"pipecat.services.openai.{kind}", cls) or has("pipecat.services.openai", cls)
    if made is None:
        return None, False
    settings_cls: Any = getattr(made, "Settings", None)
    plain = {k: v for k, v in settings.items() if k != "system_instruction"}
    if settings_cls is not None:
        try:
            return made(api_key="not-a-real-key", settings=settings_cls(**settings)), True
        except TypeError:  # settings without system_instruction (0.0.104)
            return made(api_key="not-a-real-key", settings=settings_cls(**plain)), False
    return made(api_key="not-a-real-key", **plain), False


def accepting(worker: Any) -> dict[str, bool]:
    names = ("conversation_id", "enable_tracing", "observers")
    return {name: accepts(worker.__init__, name) for name in names}


def context_pair(llm: Any, prompt_in_settings: bool) -> Any:
    """The context aggregators: Pipecat's universal ones where it has them, else OpenAI's."""
    schema: Any = has("pipecat.adapters.schemas.function_schema", "FunctionSchema")
    tools_schema: Any = has("pipecat.adapters.schemas.tools_schema", "ToolsSchema")
    parameters = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }
    weather = {"name": "get_weather", "description": "Get the current weather for a city"}
    tools: Any = [{"type": "function", "function": {**weather, "parameters": parameters}}]
    if schema is not None and tools_schema is not None:
        function = schema(**weather, properties=parameters["properties"], required=["city"])
        tools = tools_schema(standard_tools=[function])
    messages: list[Any] = [] if prompt_in_settings else [{"role": "system", "content": PROMPT}]
    universal: Any = has("pipecat.processors.aggregators.llm_context", "LLMContext")
    pair: Any = has(
        "pipecat.processors.aggregators.llm_response_universal", "LLMContextAggregatorPair"
    )
    if universal is not None and pair is not None:
        return pair(universal(messages=messages, tools=tools))
    openai_context: Any = has(
        "pipecat.processors.aggregators.openai_llm_context", "OpenAILLMContext"
    )
    return llm.create_context_aggregator(openai_context(messages=messages, tools=tools))


def build(call_id: str) -> tuple[Any, Any]:
    """The call's worker, and its transport (the parent of its input and output, with events)."""
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
    from pipecat.transports.base_input import BaseInputTransport
    from pipecat.transports.base_output import BaseOutputTransport
    from pipecat.transports.base_transport import BaseTransport, TransportParams

    worker: Any = has("pipecat.pipeline.worker", "PipelineWorker") or has(
        "pipecat.pipeline.task", "PipelineTask"
    )
    params: Any = has("pipecat.pipeline.worker", "PipelineParams") or has(
        "pipecat.pipeline.task", "PipelineParams"
    )
    fields: Any = getattr(TransportParams, "model_fields", None) or {}

    def transport(**wanted: Any) -> Any:
        return TransportParams(**{k: v for k, v in wanted.items() if k in fields})

    class FakeInput(BaseInputTransport):
        phone: Any = None

        async def start(self, frame: Any) -> None:
            await super().start(frame)
            ready: Any = getattr(self, "set_transport_ready", None)
            if ready is not None:
                await ready(frame)

        async def stop(self, frame: Any) -> None:  # the agent's side closing the line
            await super().stop(frame)
            await self.phone.fire("on_client_disconnected")  # as FastAPI's did before 1.0

    class FakeOutput(BaseOutputTransport):
        async def start(self, frame: Any) -> None:
            await super().start(frame)
            ready: Any = getattr(self, "set_transport_ready", None)
            if ready is not None:
                await ready(frame)

        async def write_audio_frame(self, frame: Any) -> bool:
            await asyncio.sleep(len(frame.audio) / (frame.sample_rate * 2 * frame.num_channels))
            return True

        async def write_raw_audio_frames(self, frames: bytes, *_: Any) -> None:
            await asyncio.sleep(len(frames) / (SR * 2))

    class FakeBot(FrameProcessor):
        async def process_frame(self, frame: Any, direction: Any) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, Speak):
                speech: Any = TTSAudioRawFrame
                for _ in range(FRAMES):
                    await self.push_frame(
                        speech(audio=level(AGENT, FRAME_S), sample_rate=SR, num_channels=1)
                    )
                return
            if isinstance(frame, EndCue):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # an alias of EndWorkerFrame from 1.4
                    end: Any = has("pipecat.frames.frames", "EndTaskFrame")()
                await self.push_frame(end, FrameDirection.UPSTREAM)
                return
            await self.push_frame(frame, direction)

    class Phone(BaseTransport):
        """The transport the input and output are a part of, with its own events."""

        def __init__(self, given: Any, out: Any) -> None:
            super().__init__()
            self._input = given
            self._output = out
            for event in ("on_client_connected", "on_client_disconnected"):
                self._register_event_handler(event)

        def input(self) -> Any:
            return self._input

        def output(self) -> Any:
            return self._output

        async def fire(self, event: str) -> None:
            untyped: Any = self  # Pipecat's events: untyped there
            await untyped._call_event_handler(event, "ws")

    llm_settings = {"model": "gpt-4o-mini", "system_instruction": PROMPT}
    stt, _ = service("stt", "OpenAISTTService", {})  # none in 0.0.55
    llm, prompt_in_settings = service("llm", "OpenAILLMService", llm_settings)
    tts, _ = service("tts", "OpenAITTSService", {"voice": "alloy"})
    BUILT.update({"stt": stt is not None, "llm": True, "tts": True})
    pair = context_pair(llm, prompt_in_settings)
    given = FakeInput(transport(audio_in_enabled=True, audio_in_sample_rate=SR))
    out = FakeOutput(transport(audio_out_enabled=True, audio_out_sample_rate=SR))
    phone = Phone(given, out)
    given.phone = phone
    processors: list[Any] = [
        given,
        *([stt] if stt is not None else []),
        pair.user(),
        llm,
        tts,
        FakeBot(),
        out,
        pair.assistant(),
    ]
    pipeline = Pipeline(processors)
    kwargs: dict[str, Any] = {}
    if accepting(worker)["conversation_id"]:
        kwargs["conversation_id"] = call_id
    for name, value in (("enable_rtvi", False), ("cancel_on_idle_timeout", False)):
        if accepts(worker.__init__, name):
            kwargs[name] = value
    if params is not None:
        kwargs["params"] = params(audio_in_sample_rate=SR, audio_out_sample_rate=SR)
    return worker(pipeline, **kwargs), phone


def keypad(key: str) -> Any:
    """A keypad press, as this Pipecat makes one (``KeypadEntry`` moved in 1.0)."""
    entry: Any = has("pipecat.audio.dtmf.types", "KeypadEntry") or has(
        "pipecat.frames.frames", "KeypadEntry"
    )
    frame: Any = has("pipecat.frames.frames", "InputDTMFFrame")
    return frame(entry(key))


async def one_call(call_id: str, ending: str) -> tuple[bool, dict[str, bool]]:
    """One call: the caller's line connects, a key is pressed, the caller speaks, the bot
    answers, the call ends as ``ending`` says. Whether it was observed, and what its worker
    takes."""
    worker, phone = build(call_id)
    observed = getattr(worker, "_evalgent_call", None) is not None
    heard: Any = InputAudioRawFrame

    async def caller(value: int, frames: int) -> None:
        for _ in range(frames):
            frame = heard(audio=level(value, FRAME_S), sample_rate=SR, num_channels=1)
            await worker.queue_frame(frame)
            await asyncio.sleep(FRAME_S)

    async def drive() -> None:
        await asyncio.sleep(0.5)
        await phone.fire("on_client_connected")
        await worker.queue_frame(keypad(PRESSED))
        await caller(CALLER, FRAMES)
        await worker.queue_frame(Speak())
        # The line stays open, as a transport streams it: the caller's silence while the bot
        # speaks (Pipecat's recorder before 0.0.60 keeps no more of a side than of the other).
        await caller(0, int(1.5 / FRAME_S))
        if ending == "caller":  # the caller leaves; the client's own handler then ends it
            await phone.fire("on_client_disconnected")
            await worker.queue_frame(EndFrame())
        elif ending == "end_task_frame":
            await worker.queue_frame(EndCue())
        else:
            await worker.queue_frame(EndFrame())

    workers: Any = has("pipecat.workers.runner", "WorkerRunner")  # 1.4 and later
    pipelines: Any = has("pipecat.pipeline.runner", "PipelineRunner")
    running: Any
    if workers is not None:
        runner: Any = workers(handle_sigint=False)
        await runner.add_workers(worker)
        running = runner.run()
    else:
        runner = pipelines(handle_sigint=False)
        running = runner.run(worker)

    async def both() -> None:
        await asyncio.gather(running, drive())

    await asyncio.wait_for(both(), 60)
    return observed, accepting(worker)


def channels(wav: bytes) -> tuple[int, list[int], list[int]]:
    with wave.open(io.BytesIO(wav)) as w:
        n, frames = w.getnchannels(), w.readframes(w.getnframes())
    samples = list(struct.unpack(f"<{len(frames) // 2}h", frames))
    return n, samples[0::n], (samples[1::n] if n > 1 else [])


def _recordings(ids: list[str]) -> list[str]:
    problems: list[str] = []
    for call_id in ids:
        sent = [s for s in SENT if s["path"] == f"/v1/calls/{call_id}/recording"]
        if len(sent) != 1:
            problems.append(f"{call_id}: {len(sent)} recordings")
            continue
        n, left, right = channels(sent[0]["file"])
        if n != 2 or CALLER not in left or AGENT not in right or AGENT in left:
            problems.append(f"{call_id}: the recording isn't the caller left, the agent right")
        if sent[0]["form"].get("channel_map") != '{"0": "caller", "1": "agent"}':
            problems.append(f"{call_id}: channel_map {sent[0]['form'].get('channel_map')}")
    return problems


def _announcement(ids: list[str]) -> list[str]:
    announced = [s for s in SENT if s["path"] == f"/v1/agents/{AGENT_ID}/announcements"]
    if len(announced) != 1:
        return [f"{len(announced)} announcements"]
    problems: list[str] = []
    at = SENT.index(announced[0])
    if SENT[at - 1].get("body", {}).get("call_id") != ids[2]:
        problems.append("the announcement didn't follow the third call's details")
    setup = announced[0]["body"]["setup"]
    if setup.get("prompt") != PROMPT:
        problems.append("the setup's prompt wasn't read")
    if [t.get("name") for t in setup.get("tools", [])] != ["get_weather"]:
        problems.append(f"the setup's tools: {[t.get('name') for t in setup.get('tools', [])]}")
    services = {s.get("role"): s for s in setup.get("services", [])}
    wanted = {"llm": ("model", "gpt-4o-mini"), "tts": ("voice", "alloy")}
    for role, (field, value) in wanted.items():
        if services.get(role, {}).get(field) != value:
            problems.append(f"the {role} service's {field}: {services.get(role)}")
    for role in (role for role, built in BUILT.items() if built):
        found = services.get(role, {})
        if found.get("vendor") != "openai" or not found.get("model"):
            problems.append(f"the {role} service: {found}")
    return problems


STARTED_FIELDS = {
    "framework",
    "framework_version",
    "sdk_version",
    "runtime",
    "environment",
    "build",
    "agent_id_source",  # labels, not content
    "agent_name",
}


def started_problems(agent_id: str, framework: str, words: list[str]) -> list[str]:
    """The start-up signal: sent once, before the calls, with which SDK runs where
    and nothing said (none of ``words``)."""
    state: Any = getattr(evalgent_sdk, "_state", None)
    future: Any = getattr(state, "started", None)
    if future is not None:
        future.result(10)
    sent = [s for s in SENT if s["path"] == f"/v1/agents/{agent_id}/started"]
    if len(sent) != 1:
        return [f"{len(sent)} start-up signals"]
    body = sent[0]["body"]
    problems: list[str] = []
    if SENT.index(sent[0]) != 0:
        problems.append("the start-up signal wasn't the first send")
    if not set(body) <= STARTED_FIELDS or body.get("framework") != framework:
        problems.append(f"the start-up signal: {sorted(body)}, {body.get('framework')}")
    if any(word in str(body) for word in words):
        problems.append("the start-up signal carries content")
    return problems


def _phone_line(ids: list[str], details: list[dict[str, Any]], takes: dict[str, bool]) -> list[str]:
    """Who ended each call, its line's span, and never the key pressed."""
    problems: list[str] = []
    observers = takes["observers"]  # 0.0.60 and later: the frames are seen
    wanted = {"caller": "caller_hung_up", "end_frame": "agent_hung_up"}
    wanted["end_task_frame"] = "agent_hung_up"
    for i, body in enumerate(details):
        ending = ENDINGS[i % len(ENDINGS)]
        if body.get("end_reason") != wanted[ending]:
            problems.append(f"{body.get('call_id')}: end_reason {body.get('end_reason')}")
    spans = list(SPANS.get_finished_spans())
    lines = {
        str(dict(s.attributes or {}).get("evalgent.call_id")): s
        for s in spans
        if s.name == "evalgent.phone_line"
    }
    if sorted(lines) != sorted(ids) or len(lines) != len(
        [s for s in spans if s.name == "evalgent.phone_line"]
    ):
        return [*problems, f"phone line spans: {sorted(lines)}"]
    causes = {
        "caller": {"client_disconnected"},
        "end_frame": {"end_frame"},
        "end_task_frame": {"end_task_frame"} if observers else {"end_frame"},
    }
    for i, call_id in enumerate(ids):
        line = lines[call_id]
        attrs = dict(line.attributes or {})
        ending = ENDINGS[i % len(ENDINGS)]
        by = "caller" if ending == "caller" else "agent"
        scope = line.instrumentation_scope.name if line.instrumentation_scope else None
        if scope != "evalgent_sdk" or attrs.get("evalgent.agent_id") != AGENT_ID:
            problems.append(f"{call_id}: the line's scope or names: {scope}")
        if (
            attrs.get("evalgent.ended_by") != by
            or attrs.get("evalgent.end_cause") not in causes[ending]
        ):
            problems.append(
                f"{call_id}: ended {attrs.get('evalgent.ended_by')} {attrs.get('evalgent.end_cause')}"
            )
        presses = [e for e in line.events if e.name == "evalgent.dtmf"]
        if len(presses) != (1 if observers else 0) or any(e.attributes for e in presses):
            problems.append(f"{call_id}: {len(presses)} keypad events")
        if takes["enable_tracing"]:  # the line after its call's conversation span
            order = [
                s.name
                for s in spans
                if s.name in ("conversation", "evalgent.phone_line")
                and call_id
                in (
                    str(dict(s.attributes or {}).get("conversation.id")),
                    str(dict(s.attributes or {}).get("evalgent.call_id")),
                )
            ]
            if order != ["conversation", "evalgent.phone_line"]:
                problems.append(f"{call_id}: spans in the order {order}")
    for row in SENT:  # never the key pressed (a recording's audio aside)
        if PRESSED in json.dumps(row.get("body")) or PRESSED in json.dumps(row.get("form")):
            problems.append(f"the key pressed is in {row['path']}")
    return problems


def check(calls: int, observed: list[bool], takes: dict[str, bool]) -> list[str]:
    problems: list[str] = []
    details = [s["body"] for s in SENT if s["path"] == "/v1/calls"]
    sent_ids = [str(d.get("call_id")) for d in details]
    ids = [f"neutral-{i}" for i in range(calls)]
    if not takes["conversation_id"]:  # before 0.0.68: the SDK names each call
        ids = sent_ids if len(set(sent_ids)) == calls else ids
    if not all(observed):
        problems.append(f"calls observed: {observed}")
    if sent_ids != ids:
        problems.append(f"call details: {sent_ids}")
    for body in details:
        if not body.get("setup_id") or body.get("client", {}).get("framework") != "pipecat":
            problems.append(f"{body.get('call_id')}: details without a setup ID or the client")
    problems += _recordings(ids)
    if calls >= 3:
        problems += _announcement(ids)
    problems += _phone_line(ids, details, takes)
    if not takes["enable_tracing"]:  # no tracing in this Pipecat (before 0.0.68)
        return problems
    conversations = {
        str(attrs.get("conversation.id"))
        for span in SPANS.get_finished_spans()
        if span.name == "conversation"
        and (attrs := dict(span.attributes or {})).get("evalgent.agent_id") == AGENT_ID
    }
    if conversations != set(ids):
        problems.append(f"conversation spans: {sorted(conversations)}")
    return problems


def main() -> int:
    calls = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    takes: dict[str, bool] = {}
    if evalgent_sdk.init(api_key=KEY, agent_id=AGENT_ID, ingest_url="http://localhost:9"):
        results = [
            asyncio.run(one_call(f"neutral-{i}", ENDINGS[i % len(ENDINGS)])) for i in range(calls)
        ]
        evalgent_sdk.flush(10)
        takes = results[0][1]
        problems = check(calls, [seen for seen, _ in results], takes)
        problems += started_problems(AGENT_ID, "pipecat", ["helpful", "weather"])
    else:
        problems = ["init() returned False"]
    summary = {
        "pipecat": version("pipecat-ai"),
        "calls": calls,
        "traced": takes.get("enable_tracing"),
        "named_by": "conversation_id" if takes.get("conversation_id") else "the SDK",
        "sent": [s["path"] for s in SENT],
        "problems": problems,
    }
    print(json.dumps(summary))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

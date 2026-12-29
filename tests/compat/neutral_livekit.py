"""A generation-neutral LiveKit Agents call for the Evalgent SDK: the same check runs in
one environment per LiveKit version (``run_matrix.py --framework livekit``) and in the main
suite (test_older_livekit.py).

LiveKit's own test fakes (examples/livekit-agent/lkfakes, from livekit-agents 1.8.6) stand in
for VAD, STT, LLM, TTS and audio; a stand-in job context gives each call a room and runs the
job's shutdown callbacks, as a real job does. The caller plays a tone the whole call (as a
transport streams the line), and the fake TTS speaks another, so each side can be found in the
recording. What the SDK sends is captured in process (no Evalgent); Evalgent's reply asks for
the agent's setup at the third call.

    python neutral_livekit.py [calls]     # exits 0 when every check passes; one JSON line

Checks: each call observed; its details (the room's SID, setup ID, client); its recording, a
stereo Ogg/Opus, the caller on the left and the agent on the right; with 3 calls or more, one
announcement, right after the third call's details, carrying the prompt, the tools and the
services; LiveKit's spans named with the agent and each call's room.

The phone line: each job's room is LiveKit's own event emitter; a SIP caller joins it
and presses a key. Call 0 ends with the caller hanging up (then the session closes), call 1
with the agent's code closing the session (the caller leaves after), call 2 with a SIP transfer
LiveKit's API says succeeded, then the caller's line leaving the room (``transferred``, not a
hang-up). Checks: each call's ``end_reason``; one
``evalgent.phone_line`` span per call (the SDK's scope, who ended it and how, a keypad event and,
for call 2, a transfer event, without attributes), handed to Evalgent after the call's
``agent_session`` span; never the key pressed.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import io
import json
import math
import sys
import time
from collections.abc import Awaitable, Callable, Generator
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "examples" / "livekit-agent"))  # lkfakes

from livekit.agents import Agent, RunContext, function_tool  # noqa: E402

import evalgent_sdk  # noqa: E402
from evalgent_sdk import _client, _tracing  # noqa: E402

AGENT_ID = "neutral-livekit"
INSTRUCTIONS = "You are a helpful weather assistant."
KEY = "evg_us_ing_" + "a" * 16 + "_" + "b" * 32  # a made-up ingest key: nothing is sent
CALLER_HZ, AGENT_HZ = 440, 880
SPEED = 2.0

SPANS = InMemorySpanExporter()
SENT: list[dict[str, Any]] = []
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


def tone(hz: int, rate: int, samples: int, start: int) -> bytes:
    out = bytearray()
    for n in range(start, start + samples):
        out += int(8000 * math.sin(2 * math.pi * hz * n / rate)).to_bytes(2, "little", signed=True)
    return bytes(out)


def _agent_speaks_a_tone() -> None:
    """The fake TTS speaks silence: make it speak AGENT_HZ, where LiveKit has an AudioEmitter."""
    from livekit.agents import tts

    emitter: Any = getattr(tts, "AudioEmitter", None)
    if emitter is None:
        return
    push = emitter.push
    sent = [0]

    def push_tone(self: Any, data: bytes) -> None:
        samples = len(data) // 2
        push(self, tone(AGENT_HZ, 24000, samples, sent[0]))
        sent[0] += samples

    emitter.push = push_tone


def job(sid: str) -> Any:
    """What a real job gives LiveKit and the SDK: the room, and the shutdown callbacks (run by
    ``shutdown_now()``); the shape LiveKit's own tests use."""
    from livekit.agents.job import _JobContextVar  # pyright: ignore[reportPrivateUsage]

    callbacks: list[Callable[[str], Awaitable[None]]] = []
    ctx: Any = SimpleNamespace(
        job=SimpleNamespace(
            id=f"AJ_{sid}",
            room=SimpleNamespace(sid=sid, name=f"room-{sid}"),
            enable_recording=False,
            enable_redaction=False,
            agent_name="evalgent-neutral",
            dispatch_id=f"AD_{sid}",
            state=SimpleNamespace(agent_id="AG_neutral"),
        ),
        _telemetry_state=None,
        _redaction_enabled=False,
        _primary_agent_session=None,
        _info=SimpleNamespace(worker_id="AW_neutral"),
        _pending_tasks=[],
    )

    def add_shutdown_callback(callback: Any) -> None:  # as JobContext does
        wanted = 2 if inspect.ismethod(callback) else 1
        if callback.__code__.co_argcount >= wanted:
            callbacks.append(callback)
            return

        async def wrapper(_reason: str) -> None:
            await callback()

        callbacks.append(wrapper)

    async def shutdown(reason: str = "") -> None:
        for callback in callbacks:
            await callback(reason)

    def init_recording(_options: object, **_kwargs: object) -> None:
        return None

    ctx.init_recording = init_recording
    ctx._init_recording = init_recording  # its name from 1.9
    ctx.add_shutdown_callback = add_shutdown_callback
    ctx.room = ctx.job.room
    ctx.simulation_context = lambda: None
    ctx.is_fake_job = lambda: True
    ctx.shutdown_now = shutdown
    _JobContextVar.set(ctx)
    return ctx


class WeatherAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=INSTRUCTIONS)  # pyright: ignore[reportUnknownMemberType]

    @function_tool
    async def get_weather(self, context: RunContext[Any], location: str) -> str:
        """Look up the weather for a city."""
        return "sunny"


FAKES: tuple[tuple[str, str], ...] = (  # newest first: the first that imports
    ("1.8.6", "lkfakes.fake_session"),  # 1.5 and later
    ("1.3.11", "lkfakes.v1_3.fake_session"),  # 1.3 and 1.4 (AudioOutputCapabilities)
    ("1.2.3", "lkfakes.v1_2.session"),
)


def fakes() -> tuple[str, Any, Any]:
    """LiveKit's own test fakes for this LiveKit, from the newest release whose fakes import
    (examples/livekit-agent/PROVENANCE.md)."""
    import importlib

    for name, module in FAKES:
        try:
            found: Any = importlib.import_module(module)
        except ImportError:
            continue
        return name, found.FakeActions, found.create_session
    raise ImportError("no LiveKit test fakes for this LiveKit")


def build() -> tuple[Any, Any]:
    """The session (the fakes as its services) and the agent."""
    from livekit.agents.llm import FunctionToolCall

    _, FakeActions, create_session = fakes()
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.0, "What's the weather in Tokyo?", stt_delay=0.2)
    call = FunctionToolCall(name="get_weather", arguments='{"location": "Tokyo"}', call_id="c1")
    actions.add_llm(content="Let me check.", tool_calls=[call], ttft=0.1, duration=0.3)
    actions.add_tts(1.0, ttfb=0.1, duration=0.2)
    actions.add_llm(content="It is sunny in Tokyo.", input="sunny", ttft=0.1, duration=0.2)
    actions.add_tts(1.5, ttfb=0.1, duration=0.2)
    session: Any = create_session(actions, speed_factor=SPEED)  # pyright: ignore[reportUnknownVariableType]
    return session, WeatherAgent()


ENDINGS = ("caller", "agent", "transfer")  # how call i ends: ENDINGS[i % 3]
PRESSED = "#"  # the key pressed in each call: never in what is sent
CALLER_ID = "sip_+15550100"


def room(sid: str) -> Any:
    """The job's room as the SDK sees it: LiveKit's own event emitter, its SID and name."""
    from livekit import rtc

    emitter: Any = rtc.EventEmitter
    made: Any = emitter()
    made.sid = sid
    made.name = f"room-{sid}"
    made.remote_participants = {}
    return made


def sip_caller(reason: Any = None) -> Any:
    from livekit import rtc

    kind = rtc.ParticipantKind.PARTICIPANT_KIND_SIP
    return SimpleNamespace(
        identity=CALLER_ID, kind=kind, disconnect_reason=reason, attributes={}, joined_at=None
    )


class _NoAuth(dict[str, str]):
    """No headers, taken as they are or awaited (``_auth_header`` is async from livekit-api 2)."""

    def __await__(self) -> Generator[None, None, dict[str, str]]:
        yield from ()
        return self


def _no_auth(*_: object, **__: object) -> _NoAuth:
    return _NoAuth()


async def transfer(room_name: str) -> None:
    """A SIP transfer the agent asks LiveKit's API for, answered as succeeded (its API faked
    under the call, never reached)."""
    from livekit import api
    from livekit.api.sip_service import SipService

    async def request(*_: object, **__: object) -> Any:
        made: Any = getattr(api, "TransferSIPParticipantResponse", None)
        if made is None:  # an older API: no status, an error when it fails
            return SimpleNamespace()
        from livekit.protocol import sip

        return made(status=sip.SIPTransferStatus.STS_TRANSFER_SUCCESSFUL)

    service: Any = SimpleNamespace(_client=SimpleNamespace(request=request), _auth_header=_no_auth)
    asked = api.TransferSIPParticipantRequest(
        room_name=room_name, participant_identity=CALLER_ID, transfer_to="tel:+15550199"
    )
    await SipService.transfer_sip_participant(service, asked)


async def one_call(sid: str, ending: str) -> bool:
    """One call (its own job): the SIP caller joins and presses a key, the caller's tone and the
    fake turns, the call ended as ``ending`` says, the job's end. Whether it was observed."""
    from livekit import rtc

    from evalgent_sdk import livekit as evalgent_livekit

    ctx = job(sid)
    ctx.room = room(sid)
    session, agent = build()
    observed = evalgent_livekit.observe(ctx, session)
    fake_input: Any = session.input.audio
    stt: Any = session.stt
    await session.start(agent)
    ctx.room.emit("participant_connected", sip_caller())
    ctx.room.emit("sip_dtmf_received", rtc.SipDTMF(code=11, digit=PRESSED))
    rate, step, sent = 16000, 320, 0
    started = time.monotonic()
    while not stt.fake_user_speeches_done.done() or sent < 4.0 * rate:
        data = tone(CALLER_HZ, rate, step, sent)
        fake_input.push(
            rtc.AudioFrame(data=data, sample_rate=rate, num_channels=1, samples_per_channel=step)
        )
        sent += step
        await asyncio.sleep(max(0.0, started + sent / rate - time.monotonic()))
        if sent > 30 * rate:
            break
    with contextlib.suppress(RuntimeError):
        await session.drain()
    reasons: Any = rtc.DisconnectReason
    if ending == "caller":  # the caller hangs up, then the session is closed
        ctx.room.emit("participant_disconnected", sip_caller(reasons.CLIENT_INITIATED))
        await session.aclose()
    elif ending == "transfer":  # transferred, then the caller's line leaves the room
        await transfer(ctx.room.name)
        ctx.room.emit("participant_disconnected", sip_caller(reasons.CLIENT_INITIATED))
        await session.aclose()
    else:  # the agent's code closes the session; the caller leaves after
        await session.aclose()
        ctx.room.emit("participant_disconnected", sip_caller(reasons.CLIENT_INITIATED))
    await ctx.shutdown_now("job ended")
    return observed


def ogg_channels(data: bytes) -> tuple[int, Any, Any, int]:
    import av

    left: list[Any] = []
    right: list[Any] = []
    rate = 0
    opened: Any = av.open(io.BytesIO(data))
    with opened as container:
        count = int(container.streams.audio[0].codec_context.channels)
        for frame in container.decode(audio=0):
            samples: Any = frame.to_ndarray()
            left.append(samples[0])
            right.append(samples[-1])
            rate = int(frame.sample_rate)
    numpy: Any = np
    return count, numpy.concatenate(left), numpy.concatenate(right), rate


def energy(samples: Any, hz: int, rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(np.asarray(samples, dtype=np.float64)))
    freqs = np.fft.rfftfreq(len(samples), 1 / rate)
    return float(spectrum[(freqs > hz - 20) & (freqs < hz + 20)].sum())


def _recordings(ids: list[str]) -> list[str]:
    problems: list[str] = []
    for sid in ids:
        sent = [s for s in SENT if s["path"] == f"/v1/calls/{sid}/recording"]
        if len(sent) != 1:
            problems.append(f"{sid}: {len(sent)} recordings")
            continue
        if sent[0]["form"].get("format") != "ogg":
            problems.append(f"{sid}: format {sent[0]['form'].get('format')}")
        count, left, right, rate = ogg_channels(sent[0]["file"])
        if count != 2:
            problems.append(f"{sid}: {count} channels")
            continue
        caller = energy(left, CALLER_HZ, rate) > 10 * energy(left, AGENT_HZ, rate)
        agent = energy(right, AGENT_HZ, rate) > 10 * energy(right, CALLER_HZ, rate)
        if not (caller and agent):
            problems.append(f"{sid}: the recording isn't the caller left, the agent right")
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
    if setup.get("prompt") != INSTRUCTIONS:
        problems.append("the setup's prompt wasn't read")
    if [t.get("name") for t in setup.get("tools", [])] != ["get_weather"]:
        problems.append(f"the setup's tools: {[t.get('name') for t in setup.get('tools', [])]}")
    roles = sorted(s.get("role") for s in setup.get("services", []))
    if roles != ["llm", "stt", "tts"]:
        problems.append(f"the setup's services: {roles}")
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


def _phone_line(ids: list[str]) -> list[str]:
    """Who ended each call, its line's span, and never the key pressed."""
    problems: list[str] = []
    wanted = {
        "caller": ("caller_hung_up", "caller", "participant_left"),
        "agent": ("agent_hung_up", "agent", "session_closed"),
        "transfer": ("transferred", "agent", "transferred"),
    }
    details = {d["call_id"]: d for d in (s["body"] for s in SENT if s["path"] == "/v1/calls")}
    spans = list(SPANS.get_finished_spans())
    lines = [s for s in spans if s.name == "evalgent.phone_line"]
    by_call = {str(dict(s.attributes or {}).get("evalgent.call_id")): s for s in lines}
    if len(lines) != len(ids) or sorted(by_call) != sorted(ids):
        return [f"phone line spans: {sorted(by_call)}"]
    for i, sid in enumerate(ids):
        ending = ENDINGS[i % len(ENDINGS)]
        reason, by, cause = wanted[ending]
        if details.get(sid, {}).get("end_reason") != reason:
            problems.append(f"{sid}: end_reason {details.get(sid, {}).get('end_reason')}")
        line = by_call[sid]
        attrs = dict(line.attributes or {})
        scope = line.instrumentation_scope.name if line.instrumentation_scope else None
        if scope != "evalgent_sdk" or attrs.get("evalgent.agent_id") != AGENT_ID:
            problems.append(f"{sid}: the line's scope or names: {scope}")
        if (attrs.get("evalgent.ended_by"), attrs.get("evalgent.end_cause")) != (by, cause):
            problems.append(
                f"{sid}: ended {attrs.get('evalgent.ended_by')} {attrs.get('evalgent.end_cause')}"
            )
        marks = [e.name for e in line.events]
        expected = ["evalgent.dtmf"] + (["evalgent.transferred"] if ending == "transfer" else [])
        if marks != expected or any(e.attributes for e in line.events):
            problems.append(f"{sid}: the line's events {marks}")
        order = [  # the line after its call's session span
            s.name
            for s in spans
            if (s.name == "agent_session" and sid in _rooms_of(s))
            or (s.name == "evalgent.phone_line" and s is line)
        ]
        if order != ["agent_session", "evalgent.phone_line"]:
            problems.append(f"{sid}: spans in the order {order}")
    for row in SENT:  # never the key pressed (a recording's audio aside)
        if PRESSED in json.dumps(row.get("body")) or PRESSED in json.dumps(row.get("form")):
            problems.append(f"the key pressed is in {row['path']}")
    return problems


def _rooms_of(span: Any) -> set[str]:
    attrs = dict(span.attributes or {})
    return {str(attrs.get(name)) for name in ("gen_ai.conversation.id", "room_id") if name in attrs}


def check(ids: list[str], observed: list[bool]) -> list[str]:
    problems: list[str] = []
    if not all(observed):
        problems.append(f"calls observed: {observed}")
    details = [s["body"] for s in SENT if s["path"] == "/v1/calls"]
    if [d.get("call_id") for d in details] != ids:
        problems.append(f"call details: {[d.get('call_id') for d in details]}")
    for body in details:
        if not body.get("setup_id") or body.get("client", {}).get("framework") != "livekit":
            problems.append(f"{body.get('call_id')}: details without a setup ID or the client")
    problems += _recordings(ids)
    if len(ids) >= 3:
        problems += _announcement(ids)
    problems += _phone_line(ids)
    rooms: set[str] = set()
    for span in SPANS.get_finished_spans():
        attrs = dict(span.attributes or {})
        if attrs.get("evalgent.agent_id") != AGENT_ID:
            problems.append(f"a span without the agent: {span.name}")
            break
        room = attrs.get("gen_ai.conversation.id") or attrs.get("room_id")
        if room is not None:
            rooms.add(str(room))
    if rooms != set(ids):
        problems.append(f"the spans' rooms: {sorted(rooms)}")
    return problems


def main() -> int:
    calls = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    ids = [f"RM_neutral{i:04d}" for i in range(calls)]
    _agent_speaks_a_tone()
    if evalgent_sdk.init(api_key=KEY, agent_id=AGENT_ID, ingest_url="http://localhost:9"):

        async def calls_in_turn() -> list[bool]:
            # Each call in its own task: its own context, its own job (as LiveKit runs jobs).
            return [
                await asyncio.create_task(one_call(sid, ENDINGS[i % len(ENDINGS)]))
                for i, sid in enumerate(ids)
            ]

        observed = asyncio.run(calls_in_turn())
        evalgent_sdk.flush(10)
        problems = check(ids, observed)
        problems += started_problems(AGENT_ID, "livekit", ["helpful", "weather", "Tokyo"])
    else:
        problems = ["init() returned False"]
    summary = {
        "livekit": version("livekit-agents"),
        "fakes": fakes()[0],
        "calls": calls,
        "sent": [s["path"] for s in SENT],
        "problems": problems,
    }
    print(json.dumps(summary))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

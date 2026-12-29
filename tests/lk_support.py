"""LiveKit test support: this repo's LiveKit fakes (examples/livekit-agent/lkfakes, from
livekit-agents 1.8.6), a stand-in job context with a room and shutdown callbacks, the example
agent, and a call driven end to end."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import sys
import time
from collections.abc import Awaitable, Callable, Generator
from types import SimpleNamespace
from typing import Any

from support import CALLER_HZ, REPO, tone

sys.path.insert(0, str(REPO / "examples" / "livekit-agent"))  # lkfakes

from livekit import rtc
from livekit.agents import Agent, AgentSession, RunContext, function_tool
from livekit.agents.llm import FunctionToolCall
from lkfakes.fake_io import FakeAudioInput
from lkfakes.fake_llm import FakeLLM
from lkfakes.fake_session import FakeActions, create_session  # pyright: ignore[reportUnknownVariableType]
from lkfakes.fake_stt import FakeSTT
from lkfakes.fake_tts import FakeTTS

ROOM_SID = "RM_example0001"
INSTRUCTIONS = "You are a helpful weather assistant."
SPEED = 2.0


class WeatherAgent(Agent):
    def __init__(self, instructions: Any = INSTRUCTIONS, **services: Any) -> None:
        super().__init__(instructions=instructions, **services)  # pyright: ignore[reportUnknownMemberType]

    @function_tool
    async def get_weather(self, context: RunContext[Any], location: str) -> str:
        """Look up the weather for a city."""
        return "sunny"


class AcmeLLM(FakeLLM):
    """The fake LLM with a plugin's model and provider."""

    @property
    def model(self) -> str:
        return "gpt-4.1-mini"

    @property
    def provider(self) -> str:
        return "openai"


class AcmeSTT(FakeSTT):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._opts = SimpleNamespace(language="en-US")

    @property
    def model(self) -> str:
        return "nova-3"

    @property
    def provider(self) -> str:
        return "Deepgram"


class AcmeTTS(FakeTTS):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._opts = SimpleNamespace(voice=SimpleNamespace(id="voice-123"), language="en")

    @property
    def model(self) -> str:
        return "sonic-2"

    @property
    def provider(self) -> str:
        return "cartesia"


def job(sid: str = ROOM_SID) -> Any:
    """What a real job gives LiveKit and the SDK: the room, and shutdown callbacks (run by
    ``shutdown_now()``); the shape LiveKit's own tests use. Current in the calling test's task
    (each test runs in its own context)."""
    from livekit.agents.job import _JobContextVar  # pyright: ignore[reportPrivateUsage]

    callbacks: list[Callable[[str], Awaitable[None]]] = []
    ctx: Any = SimpleNamespace(
        job=SimpleNamespace(
            id="AJ_example0001",
            room=SimpleNamespace(sid=sid, name="example-room"),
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

    def init_recording(_options: object, **_kwargs: object) -> None:
        return None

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

    ctx.init_recording = init_recording
    ctx._init_recording = init_recording  # its name from 1.9
    ctx.add_shutdown_callback = add_shutdown_callback
    ctx.room = ctx.job.room
    ctx.simulation_context = lambda: None
    ctx.is_fake_job = lambda: True
    ctx.shutdown_now = shutdown
    _JobContextVar.set(ctx)
    return ctx


def two_turns() -> FakeActions:
    """offline.py's call: a question that needs a tool call, then thanks."""
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.0, "What's the weather in Tokyo?", stt_delay=0.2)
    actions.add_llm(
        content="Let me check.",
        tool_calls=[
            FunctionToolCall(name="get_weather", arguments='{"location": "Tokyo"}', call_id="c1")
        ],
        ttft=0.1,
        duration=0.3,
    )
    actions.add_tts(1.0, ttfb=0.1, duration=0.2)
    actions.add_llm(content="It is sunny in Tokyo.", input="sunny", ttft=0.1, duration=0.2)
    actions.add_tts(1.5, ttfb=0.1, duration=0.2)
    actions.add_user_speech(5.0, 6.0, "Thanks a lot", stt_delay=0.2)
    actions.add_llm(content="You're welcome!", ttft=0.1, duration=0.2)
    actions.add_tts(1.0, ttfb=0.1, duration=0.2)
    return actions


def one_turn() -> FakeActions:
    actions = FakeActions()
    actions.add_user_speech(0.3, 1.0, "Hello", stt_delay=0.1)
    actions.add_llm(content="Hi there.", ttft=0.05, duration=0.1)
    actions.add_tts(0.6, ttfb=0.05, duration=0.1)
    return actions


# ----------------------------------------------------------------------------- the phone line


CALLER = "sip_+15550100"
Script = Callable[[Any, Any, "FakeRoom"], Awaitable[None]]


class FakeRoom(rtc.EventEmitter[Any]):
    """The job's room as the SDK sees it: LiveKit's own event emitter, its name and
    SID, and the participants already in it."""

    def __init__(self) -> None:
        super().__init__()
        self.sid = ROOM_SID
        self.name = "example-room"
        self.remote_participants: dict[str, Any] = {}


def caller(
    reason: int | None = None,
    *,
    kind: int = rtc.ParticipantKind.PARTICIPANT_KIND_SIP,
    identity: str = CALLER,
    joined_at: Any = None,
) -> Any:
    """A participant as LiveKit gives one: a SIP caller by default, its disconnect reason."""
    return SimpleNamespace(
        identity=identity, kind=kind, disconnect_reason=reason, attributes={}, joined_at=joined_at
    )


async def phone_call(script: Script, *, room: FakeRoom | None = None) -> None:
    """One job with a room: observed, the session started (the fake turn played), then
    ``script(ctx, session, room)``, then the job's end."""
    from evalgent_sdk import livekit as evalgent_livekit

    ctx = job()
    room = room or FakeRoom()
    ctx.room = room
    session: Any = session_for(one_turn())
    evalgent_livekit.observe(ctx, session)
    fake_input = session.input.audio  # before the SDK's recorder wraps it
    await session.start(WeatherAgent())
    fake_input.push(0.1)
    await asyncio.wait_for(session.stt.fake_user_speeches_done, timeout=10)
    await asyncio.sleep(0.3)
    await script(ctx, session, room)
    await ctx.shutdown_now("job ended")


async def closed_on(session: Any, reason: Any, error: Any = None) -> None:
    """The session closed as LiveKit closes it itself (RoomIO, an error)."""
    session._close_soon(reason=reason, error=error)
    task: Any = session._closing_task
    await task


class _NoAuth(dict[str, str]):
    """No headers, taken as they are or awaited (``_auth_header`` is async from livekit-api 2)."""

    def __await__(self) -> Generator[None, None, dict[str, str]]:
        yield from ()
        return self


def _no_auth(*_: object, **__: object) -> _NoAuth:
    return _NoAuth()


def transfers(answer: Callable[[], Awaitable[Any]]) -> Callable[[str], Awaitable[Any]]:
    """A SIP transfer through LiveKit's own API code (``SipService.transfer_sip_participant``),
    its request to LiveKit answered by ``answer``."""

    async def request(*_: object, **__: object) -> Any:
        return await answer()

    service: Any = SimpleNamespace(_client=SimpleNamespace(request=request), _auth_header=_no_auth)

    async def transfer(room_name: str) -> Any:
        from livekit import api
        from livekit.api.sip_service import SipService

        asked = api.TransferSIPParticipantRequest(
            room_name=room_name, participant_identity=CALLER, transfer_to="tel:+15550199"
        )
        return await SipService.transfer_sip_participant(service, asked)

    return transfer


def transfer_answer(status_name: str) -> Any:
    """LiveKit's answer to a transfer, with this status (``STS_TRANSFER_SUCCESSFUL``, …)."""
    from livekit import api

    return api.TransferSIPParticipantResponse(status=status_name)  # the enum, by its name


def session_for(actions: FakeActions) -> AgentSession[Any]:
    made: Any = create_session(actions, speed_factor=SPEED)  # pyright: ignore[reportUnknownVariableType]
    return made


def acme_agent(actions: FakeActions, instructions: Any = INSTRUCTIONS) -> WeatherAgent:
    """The agent with its own services: the fakes, named as real plugins are."""
    return WeatherAgent(
        instructions,
        llm=AcmeLLM(fake_responses=actions.get_llm_responses(speed_factor=SPEED)),
        stt=AcmeSTT(fake_user_speeches=actions.get_user_speeches(speed_factor=SPEED)),
        tts=AcmeTTS(fake_responses=actions.get_tts_responses(speed_factor=SPEED)),
    )


async def run(
    ctx: Any,
    session: AgentSession[Any],
    agent: Agent,
    *,
    observe: bool = True,
    caller_tone_s: float = 0.0,
    drain_s: float = 1.0,
) -> None:
    """Start the session (observed), play the caller's tone, wait for the fake turns, close the
    session, then end the job (its shutdown callbacks)."""
    from evalgent_sdk import livekit as evalgent_livekit

    if observe:
        evalgent_livekit.observe(ctx, session)
    fake_input: Any = session.input.audio
    assert isinstance(fake_input, FakeAudioInput)
    untyped: Any = session
    untyped_agent: Any = agent
    own: object = untyped_agent.stt
    stt: object = own if isinstance(own, FakeSTT) else untyped.stt
    await untyped.start(agent)
    fake_input.push(0.1)
    rate, step, sent = 16000, 320, 0
    started = time.monotonic()
    while sent < caller_tone_s * rate:
        data = tone(CALLER_HZ, rate, step, sent)
        frame = rtc.AudioFrame(
            data=data, sample_rate=rate, num_channels=1, samples_per_channel=step
        )
        fake_input.push(frame)
        sent += step
        await asyncio.sleep(max(0.0, started + sent / rate - time.monotonic()))
    if isinstance(stt, FakeSTT):
        await stt.fake_user_speeches_done
    await asyncio.sleep(drain_s)
    with contextlib.suppress(RuntimeError):
        await session.drain()
    await session.aclose()
    await ctx.shutdown_now("job ended")

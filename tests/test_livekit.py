"""The SDK on LiveKit Agents 1.9.7 (this repo's LiveKit fakes) against a fake Evalgent:
tracing through LiveKit's provider and named, the client's exporters seeing what they saw
before, the call named by its room, the setup announced when due, the call's details
then both sides recorded, and nothing ever raised into the agent."""

from __future__ import annotations

import asyncio
import logging
import operator
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import ProxyTracerProvider

import evalgent_sdk
from evalgent_sdk import _client, _config
from evalgent_sdk import livekit as evalgent_livekit
from evalgent_sdk._setup import fingerprint
from lk_support import (
    INSTRUCTIONS,
    ROOM_SID,
    WeatherAgent,
    acme_agent,
    job,
    one_turn,
    run,
    session_for,
    two_turns,
)
from support import (
    AGENT,
    AGENT_HZ,
    CALLER_HZ,
    KEY,
    Ingest,
    OpaqueProvider,
    WrappingProvider,
    energy,
    ogg_channels,
    tone,
)

ANNOUNCEMENTS = f"/v1/agents/{AGENT}/announcements"
RECORDING = f"/v1/calls/{ROOM_SID}/recording"
PHONE_LINE = "evalgent.phone_line"


@pytest.fixture
def on(settings: None, ours: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVALGENT_BUILD", "v14")
    assert evalgent_sdk.init() is True


@pytest.fixture
def agent_tone(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake TTS speaks a tone (it speaks silence), so the agent's channel can be found."""
    from livekit.agents.tts.tts import AudioEmitter

    push = AudioEmitter.push
    sent = [0]

    def push_tone(self: AudioEmitter, data: bytes) -> None:
        samples = len(data) // 2
        push(self, tone(AGENT_HZ, 24000, samples, sent[0]))
        sent[0] += samples

    monkeypatch.setattr(AudioEmitter, "push", push_tone)


def _leftovers(tmp_path: Path) -> list[Path]:
    return sorted(tmp_path.glob("evalgent-*"))


def _livekits(exporter: InMemorySpanExporter) -> list[ReadableSpan]:
    """LiveKit's spans: all but the SDK's own phone line, which goes to Evalgent only."""
    return [s for s in exporter.get_finished_spans() if s.name != PHONE_LINE]


def _lines(exporter: InMemorySpanExporter) -> list[ReadableSpan]:
    return [s for s in exporter.get_finished_spans() if s.name == PHONE_LINE]


async def _one_call(agent: Any = None, *, sid: str = ROOM_SID, **kwargs: Any) -> None:
    actions = one_turn()
    await run(job(sid), session_for(actions), agent or WeatherAgent(), **kwargs)


async def test_two_turn_call_traced_announced_and_uploaded(
    on: None, asked: None, ingest: Ingest, ours: InMemorySpanExporter, tmp_path: Path
) -> None:
    actions = two_turns()
    await run(job(), session_for(actions), acme_agent(actions), drain_s=1.0)

    # In order: the call's details, the setup Evalgent asked for, then the recording.
    assert ingest.paths() == ["POST /v1/calls", f"POST {ANNOUNCEMENTS}", f"POST {RECORDING}"]
    for sent in ingest.sent:
        assert sent.headers["authorization"] == f"Bearer {KEY}"

    announcement = ingest.to(ANNOUNCEMENTS)[0].json()
    setup = announcement["setup"]
    assert setup["framework"] == "livekit"
    assert setup["prompt"] == INSTRUCTIONS
    assert [t["name"] for t in setup["tools"]] == ["get_weather"]
    assert setup["tools"][0]["description"] == "Look up the weather for a city."
    assert "location" in setup["tools"][0]["parameters"]["properties"]
    assert setup["services"] == [  # the agent's own services, read as plugins expose them
        {"role": "llm", "vendor": "openai", "model": "gpt-4.1-mini"},
        {"role": "stt", "vendor": "deepgram", "model": "nova-3", "language": "en-US"},
        {"role": "tts", "vendor": "cartesia", "model": "sonic-2", "voice": "voice-123", "language": "en"},
    ]  # fmt: skip
    assert announcement["setup_id"] == fingerprint(setup)
    assert announcement["framework_version"] == "1.9.7"
    assert (announcement["build"], announcement["environment"]) == ("v14", "production")

    details = ingest.to("/v1/calls")[0].json()
    assert details["call_id"] == ROOM_SID  # LiveKit names the call by its room
    assert (details["agent_id"], details["agent_version"]) == (AGENT, "v14")
    assert details["environment"] == "production"
    assert details["setup_id"] == announcement["setup_id"]
    started = datetime.fromisoformat(details["started_at"])
    ended = datetime.fromisoformat(details["ended_at"])
    assert 2 < (ended - started).total_seconds() < 30

    fields, data, filename, content_type = ingest.to(RECORDING)[0].parts()
    assert fields["channel_map"] == '{"0": "caller", "1": "agent"}'
    assert fields["agent_id"] == AGENT
    assert fields["format"] == "ogg"  # as recorded
    assert (filename, content_type) == ("call.ogg", "audio/ogg")
    assert datetime.fromisoformat(fields["recording_started_at"]) >= started
    assert data is not None
    assert data[:4] == b"OggS"
    left, _, rate = ogg_channels(data)  # stereo Opus
    assert rate == 48000
    assert len(left) / rate > 2
    assert _leftovers(tmp_path) == []  # the recorder's file is deleted

    spans = _livekits(ours)  # flushed at the job's end
    assert spans
    assert len(_lines(ours)) == 1  # and the SDK's own phone line
    for span in spans:
        assert span.instrumentation_scope is not None
        assert span.instrumentation_scope.name == "livekit-agents"
        attributes = dict(span.attributes or {})
        assert attributes["evalgent.agent_id"] == AGENT
        assert attributes["evalgent.agent_version"] == "v14"
        assert attributes["deployment.environment.name"] == "production"
    named = [dict(s.attributes or {}) for s in spans]
    assert any(a.get("gen_ai.conversation.id") == ROOM_SID for a in named)
    assert any(a.get("room_id") == ROOM_SID for a in named)  # LiveKit's metadata stamping
    assert isinstance(trace.get_tracer_provider(), ProxyTracerProvider)  # the client's: unset


async def test_both_sides_recorded_caller_left_agent_right(
    on: None, ingest: Ingest, agent_tone: None
) -> None:
    """The agent's speech is on the right channel and isn't silent."""
    await _one_call(caller_tone_s=1.0, drain_s=1.5)
    _, data = ingest.to(RECORDING)[0].form()
    assert data is not None
    left, right, rate = ogg_channels(data)
    assert right.any()
    assert energy(left, CALLER_HZ, rate) > 10 * energy(left, AGENT_HZ, rate)
    assert energy(right, AGENT_HZ, rate) > 10 * energy(right, CALLER_HZ, rate)


class _Greeter(WeatherAgent):
    async def on_enter(self) -> None:
        untyped: Any = operator.attrgetter("session")(self)  # LiveKit's, partly typed
        untyped.say("Welcome to Acme.")


async def test_greeting_in_on_enter_recorded(on: None, ingest: Ingest, agent_tone: None) -> None:
    """A greeting said in on_enter (inside session.start()) is in the recording
    from its first frame."""
    from lkfakes.fake_session import FakeActions

    actions = FakeActions()
    actions.add_tts(2.0, input="Welcome to Acme.", ttfb=0.05, duration=0.1)
    ctx = job()
    session = session_for(actions)
    evalgent_livekit.observe(ctx, session)
    untyped: Any = session
    fake_input: Any = untyped.input.audio
    await untyped.start(_Greeter())
    fake_input.push(0.1)
    await asyncio.sleep(1.5)
    await session.aclose()
    await ctx.shutdown_now("job ended")
    _, data = ingest.to(RECORDING)[0].form()
    assert data is not None
    _, right, rate = ogg_channels(data)
    greeting, noise = energy(right, AGENT_HZ, rate), energy(right, CALLER_HZ, rate)
    assert greeting > 10 * noise, "the greeting is missing from the agent channel"


async def test_call_end_starts_when_the_session_closes(on: None, ingest: Ingest) -> None:
    """The sends start at the session's close, before the job shuts down (LiveKit
    kills a job's process shutdown_process_timeout after that)."""
    actions = one_turn()
    ctx = job()
    session = session_for(actions)
    evalgent_livekit.observe(ctx, session)
    untyped: Any = session
    fake_input: Any = untyped.input.audio
    await untyped.start(WeatherAgent())
    fake_input.push(0.1)
    await asyncio.sleep(1.0)
    await session.aclose()
    for _ in range(50):  # up to 5 s, with no shutdown yet
        if ingest.to("/v1/calls"):
            break
        await asyncio.sleep(0.1)
    assert ingest.to("/v1/calls"), "the call's end waited for the job's shutdown"
    await ctx.shutdown_now("job ended")
    assert ingest.paths().count("POST /v1/calls") == 1


async def test_call_end_capped(
    settings: None,
    ours: InMemorySpanExporter,
    ingest: Ingest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole end (the recorder's file, consent, the sends) takes at most
    _END_CAP_S (8 s; 2 here), whatever record() and Evalgent do."""

    async def silent(_call_id: str) -> bool:
        await asyncio.sleep(60)
        return True

    monkeypatch.setattr(evalgent_livekit, "_END_CAP_S", 2.0, raising=False)
    assert evalgent_sdk.init(record=silent, end_wait_s=60) is True
    ingest.delay_s = 30
    actions = one_turn()
    ctx = job()
    session = session_for(actions)
    evalgent_livekit.observe(ctx, session)
    untyped: Any = session
    await untyped.start(WeatherAgent())
    await asyncio.sleep(0.5)
    await session.aclose()
    began = time.monotonic()
    await ctx.shutdown_now("job ended")
    assert time.monotonic() - began < 3.0


async def test_call_details_say_which_sdk_sent_them(on: None, ingest: Ingest) -> None:
    """Every call's details carry the SDK's details (`client`), and no content."""
    import platform

    await _one_call(drain_s=0.2)
    sent = ingest.to("/v1/calls")[0]
    assert sent.json()["client"] == {
        "framework": "livekit",
        "framework_version": "1.9.7",
        "sdk_version": evalgent_sdk.__version__,
        "runtime": f"python {platform.python_version()}",
    }
    assert INSTRUCTIONS not in sent.body.decode()


async def test_session_services_read_when_the_agent_has_none(
    on: None, asked: None, ingest: Ingest
) -> None:
    await _one_call()
    setup = ingest.to(ANNOUNCEMENTS)[0].json()["setup"]
    assert setup["services"] == [{"role": "llm"}, {"role": "stt"}, {"role": "tts"}]  # the fakes


async def test_prompt_is_the_template(on: None, asked: None, ingest: Ingest) -> None:
    from livekit.agents.llm.chat_context import Instructions

    await _one_call(WeatherAgent(Instructions("Greet {name} by name.", audio="Keep it short.")))
    setup = ingest.to(ANNOUNCEMENTS)[0].json()["setup"]
    assert setup["prompt"] == "Greet {name} by name.\n\nKeep it short."  # nothing filled in


async def test_setup_announced_when_evalgent_asks(on: None, ingest: Ingest) -> None:
    """False, false, true over three jobs (each its own process in production): one
    announcement, after the third call's details and before its recording."""
    ingest.asks = [False, False, True]
    for i in range(3):
        await _one_call(WeatherAgent("Setup A."), sid=f"RM_a{i}", drain_s=0.2)
    assert [s.json()["setup"]["prompt"] for s in ingest.to(ANNOUNCEMENTS)] == ["Setup A."]
    at = ingest.paths().index(f"POST {ANNOUNCEMENTS}")
    assert ingest.sent[at - 1].json()["call_id"] == "RM_a2"
    assert ingest.sent[at + 1].path == "/v1/calls/RM_a2/recording"
    assert [s.json()["call_id"] for s in ingest.to("/v1/calls")] == ["RM_a0", "RM_a1", "RM_a2"]


async def test_reply_without_the_question_announces_nothing(on: None, ingest: Ingest) -> None:
    ingest.asks = None
    await _one_call(drain_s=0.2)
    assert ingest.to(ANNOUNCEMENTS) == []
    assert ingest.to(RECORDING)


async def test_prompt_template_announced_at_the_first_call(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    assert evalgent_sdk.init(prompt_template="Greet {name}.") is True
    await _one_call(WeatherAgent("Greet Asha."))
    assert ingest.paths()[:2] == [f"POST {ANNOUNCEMENTS}", "POST /v1/calls"]
    announcement = ingest.to(ANNOUNCEMENTS)[0]
    assert announcement.json()["setup"]["prompt"] == "Greet {name}."
    assert "Asha" not in announcement.body.decode()


async def test_clients_livekit_provider_kept(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    from livekit.agents.telemetry import set_tracer_provider, traces

    theirs = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(theirs))
    set_tracer_provider(provider, metadata={"acme.tenant": "t-42"})  # the client's own setup
    assert evalgent_sdk.init() is True
    await _one_call()
    tracer: Any = traces.tracer
    assert tracer._tracer_provider is provider  # still the client's
    their_names = {s.name for s in theirs.get_finished_spans()}
    our_names = {s.name for s in _livekits(ours)}
    assert our_names
    assert our_names <= their_names  # the client still gets every span of LiveKit's
    assert PHONE_LINE not in their_names  # the SDK's own, to Evalgent only
    for span in theirs.get_finished_spans():
        assert dict(span.attributes or {})["acme.tenant"] == "t-42"
    for span in ours.get_finished_spans():
        assert dict(span.attributes or {})["evalgent.agent_id"] == AGENT


async def test_clients_global_provider_kept(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    """LiveKit's tracer follows the global provider: the client keeps getting its spans."""
    theirs = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(theirs))
    trace.set_tracer_provider(provider)
    assert evalgent_sdk.init() is True
    await _one_call()
    assert trace.get_tracer_provider() is provider
    our_names = {s.name for s in _livekits(ours)}
    assert our_names
    assert our_names <= {s.name for s in theirs.get_finished_spans()}
    assert PHONE_LINE not in {s.name for s in theirs.get_finished_spans()}
    for span in _livekits(ours):
        attributes = dict(span.attributes or {})
        assert ROOM_SID in (attributes.get("gen_ai.conversation.id"), attributes.get("room_id"))


@pytest.mark.parametrize("wrapper", [WrappingProvider, OpaqueProvider], ids=["logfire", "ddtrace"])
async def test_a_non_sdk_global_provider_keeps_its_spans(
    settings: None,
    ours: InMemorySpanExporter,
    ingest: Ingest,
    caplog: pytest.LogCaptureFixture,
    wrapper: type[WrappingProvider] | type[OpaqueProvider],
) -> None:
    """High 1: LiveKit's spans still reach a client provider that isn't the SDK's class;
    Evalgent joins one it can reach inside, else says once it gets none."""
    from livekit.agents.telemetry import traces

    theirs = InMemorySpanExporter()
    inner = TracerProvider()
    inner.add_span_processor(SimpleSpanProcessor(theirs))
    trace.set_tracer_provider(wrapper(inner))
    assert evalgent_sdk.init() is True
    with caplog.at_level(logging.WARNING, logger="evalgent_sdk"):
        await _one_call(drain_s=0.2)
        await _one_call(sid="RM_second", drain_s=0.2)
    tracer: Any = traces.tracer
    assert tracer._tracer_provider is not evalgent_sdk._state.tracing._own  # pyright: ignore[reportPrivateUsage, reportOptionalMemberAccess]
    their_names = {s.name for s in theirs.get_finished_spans()}
    assert their_names  # the client's spans are still the client's
    assert PHONE_LINE not in their_names
    assert len(_lines(ours)) == 2  # the SDK's own phone lines go either way
    if wrapper is WrappingProvider:
        assert {s.name for s in _livekits(ours)} <= their_names
        assert _livekits(ours)
    else:
        assert _livekits(ours) == []
        assert caplog.text.count("no traces") == 1


async def test_record_false_records_nothing(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, tmp_path: Path
) -> None:
    assert evalgent_sdk.init(record=False) is True
    await _one_call()
    assert ingest.paths() == ["POST /v1/calls"]
    assert _leftovers(tmp_path) == []


async def test_record_function_saying_no_uploads_nothing(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, tmp_path: Path
) -> None:
    asked: list[str] = []

    async def consented(call_id: str) -> bool:
        asked.append(call_id)
        return False

    assert evalgent_sdk.init(record=consented) is True
    await _one_call()
    assert asked == [ROOM_SID]  # asked at the job's end, with the call's ID
    assert ingest.to(RECORDING) == []
    assert _leftovers(tmp_path) == []


async def test_record_function_not_answering_uploads_nothing(
    settings: None,
    ours: InMemorySpanExporter,
    ingest: Ingest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def silent(_call_id: str) -> bool:
        await asyncio.sleep(60)
        return True

    monkeypatch.setattr(_config, "RECORD_TIMEOUT_S", 0.1)
    assert evalgent_sdk.init(record=silent) is True
    await _one_call()
    assert ingest.to(RECORDING) == []
    assert _leftovers(tmp_path) == []


async def test_large_recording_through_an_upload_link(
    on: None, ingest: Ingest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(_client, "_MULTIPART_MAX", 1000)
    await _one_call()
    assert ingest.paths() == [
        "POST /v1/calls",
        "POST /v1/uploads",
        "PUT /bucket/abc",
        f"POST {RECORDING}",
    ]
    put = ingest.to("/bucket/abc", method="PUT")[0]
    assert "authorization" not in put.headers
    assert put.headers["content-type"] == "audio/ogg"
    assert put.body[:4] == b"OggS"
    assert ingest.to("/v1/uploads")[0].json()["content_type"] == "audio/ogg"
    attach = ingest.to(RECORDING)[0].json()
    assert (attach["format"], attach["channel_map"]) == ("ogg", {"0": "caller", "1": "agent"})
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("status", [503, 429])
async def test_evalgent_failing_never_breaks_the_call(
    on: None, ingest: Ingest, tmp_path: Path, caplog: pytest.LogCaptureFixture, status: int
) -> None:
    ingest.status = {"/": status}
    with caplog.at_level(logging.WARNING, logger="evalgent_sdk"):
        await _one_call()  # completes; nothing raised
    evalgent_sdk.flush()
    assert ingest.paths().count("POST /v1/calls") == 3
    assert ingest.paths().count(f"POST {RECORDING}") == 3
    assert _leftovers(tmp_path) == []
    assert KEY not in caplog.text
    assert INSTRUCTIONS not in caplog.text


async def test_evalgent_unreachable_never_breaks_the_call(
    settings: None, ours: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("EVALGENT_INGEST_URL", "http://127.0.0.1:9")
    assert evalgent_sdk.init() is True
    await _one_call()
    assert evalgent_sdk.flush(5) is True
    assert _leftovers(tmp_path) == []


async def test_job_end_waits_briefly_then_sends_carry_on(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    """The job's end waits end_wait_s, then the sends carry on; flush() waits for them."""
    assert evalgent_sdk.init(end_wait_s=0.01) is True
    ingest.delay_s = 0.6
    await _one_call()
    assert len(ingest.sent) < 2
    assert evalgent_sdk.flush() is True
    assert ingest.paths() == ["POST /v1/calls", f"POST {RECORDING}"]


async def test_observe_before_init_leaves_the_call_alone(
    settings: None, ingest: Ingest, caplog: pytest.LogCaptureFixture
) -> None:
    actions = one_turn()
    ctx = job()
    session = session_for(actions)
    with caplog.at_level(logging.WARNING, logger="evalgent_sdk"):
        assert evalgent_livekit.observe(ctx, session) is False
    await run(ctx, session, WeatherAgent(), observe=False)  # the call runs as before
    assert ingest.sent == []
    assert "init()" in caplog.text


async def test_observe_twice_is_once(on: None, ingest: Ingest) -> None:
    actions = one_turn()
    ctx = job()
    session = session_for(actions)
    assert evalgent_livekit.observe(ctx, session) is True
    assert evalgent_livekit.observe(ctx, session) is True
    await run(ctx, session, WeatherAgent(), observe=False)
    assert ingest.paths().count("POST /v1/calls") == 1


async def test_room_without_a_sid_sends_no_call(
    on: None, ingest: Ingest, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="evalgent_sdk"):
        await _one_call(sid="")
    assert ingest.to("/v1/calls") == []
    assert _leftovers(tmp_path) == []
    assert "SID" in caplog.text


def test_without_livekit_the_import_says_what_to_install() -> None:
    """The [livekit] extra missing: importing evalgent_sdk.livekit says what to install."""
    code = (
        "import sys\n"
        "sys.modules['livekit'] = None  # as if LiveKit Agents weren't installed\n"
        "try:\n"
        "    import evalgent_sdk.livekit\n"
        "except ImportError as exc:\n"
        "    print(exc)\n"
    )
    done = subprocess.run(  # noqa: S603 - this interpreter, this test's own code
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert 'pip install "evalgent-sdk[livekit]"' in done.stdout

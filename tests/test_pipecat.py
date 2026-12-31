"""The SDK on a real Pipecat 1.19 pipeline (the example agent's services on in-process
fakes) against a fake Evalgent: only calls observed, tracing on and named, the setup announced
when due, the call's details then its stereo recording, and nothing ever raised into
the pipeline."""

from __future__ import annotations

import asyncio
import io
import logging
import time
import wave
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import evalgent
from evalgent import _calls, _client, _config, _pipecat
from evalgent._setup import Service, Setup, fingerprint
from pc_support import CALL_ID, PROMPT, WEATHER, build, one_turn, quick, transports, two_turns
from support import AGENT, AGENT_HZ, CALLER_HZ, KEY, Ingest, channels, energy, tone

ANNOUNCEMENTS = f"/v1/agents/{AGENT}/announcements"
RECORDING = f"/v1/calls/{CALL_ID}/recording"
SERVICES = [
    {"role": "llm", "vendor": "openai", "model": "gpt-4o-mini"},
    {"role": "stt", "vendor": "openai", "model": "gpt-transcribe", "language": "en"},
    {"role": "tts", "vendor": "openai", "model": "gpt-4o-mini-tts", "voice": "alloy"},
]


def _setup(prompt: str = PROMPT) -> dict[str, Any]:
    return {"framework": "pipecat", "prompt": prompt, "tools": [WEATHER], "services": SERVICES}


def _wav(data: bytes) -> wave.Wave_read:
    return wave.open(io.BytesIO(data), "rb")


def _leftovers(tmp_path: Path) -> list[Path]:
    return sorted(tmp_path.glob("evalgent-*"))


def _call(worker: Any) -> Any:
    return getattr(worker, _pipecat.CALL, None)


@pytest.fixture
def on(settings: None, ours: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVALGENT_BUILD", "v14")
    assert evalgent.init() is True


@pytest.fixture
def agent_tone(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake TTS speaks a tone (it speaks silence), so the agent's channel can be found."""
    import fakes
    from fakes import OUT_SR

    async def iter_bytes(self: Any, chunk_size: int) -> AsyncIterator[bytes]:
        await asyncio.sleep(0.12)
        sent, total = 0, self._bytes
        while (n := min(chunk_size, total - sent) // 2 * 2) > 0:
            yield tone(AGENT_HZ, OUT_SR, n // 2, sent // 2)
            sent += n
            await asyncio.sleep(0.005)

    monkeypatch.setattr(fakes._Speech, "iter_bytes", iter_bytes)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.slow
async def test_two_turn_call_traced_announced_and_uploaded(
    on: None, asked: None, ingest: Ingest, ours: InMemorySpanExporter, tmp_path: Path
) -> None:
    worker = build(attributes={"acme.tenant": "t-42"})
    assert worker.turn_trace_observer is not None  # tracing on, though the client didn't ask

    await two_turns(worker)

    # In order: the call's details, the setup Evalgent asked for, then the recording.
    assert ingest.paths() == ["POST /v1/calls", f"POST {ANNOUNCEMENTS}", f"POST {RECORDING}"]
    for sent in ingest.sent:
        assert sent.headers["authorization"] == f"Bearer {KEY}"
        assert sent.headers["idempotency-key"]

    announcement = ingest.to(ANNOUNCEMENTS)[0].json()
    assert announcement["setup"] == _setup()  # the LLM's system instruction, the tools, services
    assert announcement["setup_id"] == fingerprint(announcement["setup"])
    assert announcement["build"] == "v14"
    assert announcement["environment"] == "production"
    assert announcement["framework_version"] == "1.19.0"
    assert announcement["sdk_version"] == evalgent.__version__
    assert announcement["runtime"].startswith("python 3.")

    details = ingest.to("/v1/calls")[0].json()
    assert {k: details[k] for k in ("call_id", "agent_id", "agent_version", "environment")} == {
        "call_id": CALL_ID,  # the client's conversation ID
        "agent_id": AGENT,
        "agent_version": "v14",
        "environment": "production",
    }
    assert details["setup_id"] == announcement["setup_id"]
    started = datetime.fromisoformat(details["started_at"])
    ended = datetime.fromisoformat(details["ended_at"])
    assert started.tzinfo is not None
    assert 4 < (ended - started).total_seconds() < 30

    fields, data = ingest.to(RECORDING)[0].form()
    assert fields["channel_map"] == '{"0": "caller", "1": "agent"}'
    assert fields["agent_id"] == AGENT
    assert datetime.fromisoformat(fields["recording_started_at"]) >= started
    assert data is not None
    with _wav(data) as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (2, 2, 24000)
        seconds = audio.getnframes() / audio.getframerate()
    assert 3 < seconds < 30
    assert _leftovers(tmp_path) == []  # the temporary WAV is deleted

    # Spans: named by the call, the client's attribute kept, the agent and build on each.
    evalgent.flush()
    spans = ours.get_finished_spans()
    conversation = next(s for s in spans if s.name == "conversation")
    attributes = dict(conversation.attributes or {})
    assert attributes["conversation.id"] == CALL_ID
    assert attributes["evalgent.call_id"] == CALL_ID
    assert attributes["acme.tenant"] == "t-42"
    assert {"turn", "llm", "tts", "stt"} <= {s.name for s in spans}
    for span in spans:
        assert span.instrumentation_scope is not None
        # Pipecat's, and the SDK's own phone line
        if span.name != "evalgent.phone_line":
            assert span.instrumentation_scope.name.startswith("pipecat")
        assert (span.attributes or {})["evalgent.agent_id"] == AGENT
        assert (span.attributes or {})["evalgent.agent_version"] == "v14"
        assert (span.attributes or {})["deployment.environment.name"] == "production"


async def test_recording_caller_left(on: None, ingest: Ingest, tmp_path: Path) -> None:
    await quick(build(), seconds=0.6)
    fields, data = ingest.to(RECORDING)[0].form()
    assert data is not None
    left, right, rate = channels(data)
    assert energy(left, CALLER_HZ, rate) > 0  # the caller's audio
    assert not right.any()  # the agent said nothing
    assert fields["channel_map"] == '{"0": "caller", "1": "agent"}'
    assert _leftovers(tmp_path) == []


@pytest.mark.slow
async def test_recording_agent_right_and_not_silent(
    on: None, ingest: Ingest, agent_tone: None
) -> None:
    """The agent's speech lands on the right channel, not the left."""
    await one_turn(build())
    _, data = ingest.to(RECORDING)[0].form()
    assert data is not None
    left, right, rate = channels(data)
    assert right.any()
    assert energy(right, AGENT_HZ, rate) > 100 * max(energy(left, AGENT_HZ, rate), 1.0)


async def test_recording_starts_at_its_first_audio(on: None, ingest: Ingest) -> None:
    """The recording's start is its first audio frame, not the call's start."""
    await quick(build(), seconds=0.3, delay_s=1.0)
    started = datetime.fromisoformat(ingest.to("/v1/calls")[0].json()["started_at"])
    fields, _ = ingest.to(RECORDING)[0].form()
    recording = datetime.fromisoformat(fields["recording_started_at"])
    assert 0.8 < (recording - started).total_seconds() < 3


@pytest.mark.serial
async def test_stop_frame_ends_the_call_and_its_recording(on: None, ingest: Ingest) -> None:
    """StopFrame stops the recorder too, with its last chunk, and no wait for it."""
    began = time.monotonic()
    await quick(build(), seconds=0.4, stop=True)
    assert time.monotonic() - began < 4  # no 5 s wait for a recorder that never stopped
    _, data = ingest.to(RECORDING)[0].form()
    assert data is not None
    left, _, rate = channels(data)
    assert energy(left, CALLER_HZ, rate) > 0


async def test_call_details_say_which_sdk_sent_them(on: None, ingest: Ingest) -> None:
    """Every call's details carry the SDK's details (`client`), as the announcement does, and
    no content: the server records the agent's SDK from them."""
    import platform

    await quick(build(), seconds=0.1)
    sent = ingest.to("/v1/calls")[0]
    assert sent.json()["client"] == {
        "framework": "pipecat",
        "framework_version": "1.19.0",
        "sdk_version": evalgent.__version__,
        "runtime": f"python {platform.python_version()}",
    }
    assert PROMPT not in sent.body.decode()  # no content, the prompt included


async def test_call_id_made_when_the_client_gives_none(
    on: None, ingest: Ingest, ours: InMemorySpanExporter
) -> None:
    await quick(build(conversation_id=None))
    call_id = ingest.to("/v1/calls")[0].json()["call_id"]
    assert len(call_id) == 36  # a UUID
    assert ingest.to(f"/v1/calls/{call_id}/recording")
    evalgent.flush()
    conversation = next(s for s in ours.get_finished_spans() if s.name == "conversation")
    assert dict(conversation.attributes or {})["conversation.id"] == call_id
    assert dict(conversation.attributes or {})["evalgent.call_id"] == call_id


async def test_prompt_from_the_contexts_system_messages(
    on: None, asked: None, ingest: Ingest
) -> None:
    """No system instruction on the LLM, no turn: read from the context when the call ends."""
    await quick(build(prompt="You book appointments.", in_context=True))
    announcement = ingest.to(ANNOUNCEMENTS)[0].json()
    assert announcement["setup"] == _setup("You book appointments.")
    assert ingest.to("/v1/calls")[0].json()["setup_id"] == announcement["setup_id"]


@pytest.mark.slow
async def test_setup_announced_when_evalgent_asks(on: None, ingest: Ingest) -> None:
    """Evalgent counts the calls; its reply says false, false, then true (the third
    call): exactly one announcement, after that call's details and before its recording. Each
    call's details carry the setup's fingerprint from the first."""
    ingest.asks = [False, False, True]
    for i in range(3):
        await quick(build(conversation_id=f"call-{i}"), seconds=0.1)
    assert ingest.paths().count(f"POST {ANNOUNCEMENTS}") == 1
    at = ingest.paths().index(f"POST {ANNOUNCEMENTS}")
    assert ingest.sent[at - 1].json()["call_id"] == "call-2"  # the third call's details
    assert ingest.sent[at + 1].path == "/v1/calls/call-2/recording"
    setup_ids = {s.json()["setup_id"] for s in ingest.to("/v1/calls")}
    assert setup_ids == {ingest.to(ANNOUNCEMENTS)[0].json()["setup_id"]}


@pytest.mark.slow
async def test_setup_announced_whenever_asked_once_a_process(on: None, ingest: Ingest) -> None:
    """Evalgent counts only the calls it has processed, so the question can come later
    than the third call, and again: the setup is sent at the first true, once."""
    ingest.asks = [False, False, False, True, True]
    for i in range(5):
        await quick(build(conversation_id=f"call-{i}"), seconds=0.1)
    assert len(ingest.to(ANNOUNCEMENTS)) == 1
    at = ingest.paths().index(f"POST {ANNOUNCEMENTS}")
    assert ingest.sent[at - 1].json()["call_id"] == "call-3"


@pytest.mark.slow
async def test_reply_without_the_question_announces_nothing(on: None, ingest: Ingest) -> None:
    """A reply without announce_setup (an older Evalgent) asks for nothing."""
    ingest.asks = None
    for i in range(3):
        await quick(build(conversation_id=f"call-{i}"), seconds=0.1)
    assert ingest.to(ANNOUNCEMENTS) == []


async def test_details_not_taken_announce_nothing(on: None, ingest: Ingest) -> None:
    """Details refused or not delivered: no reply, no announcement."""
    ingest.asks = True
    ingest.once = {"/v1/calls": 400}
    await quick(build(), seconds=0.1)
    assert ingest.to(ANNOUNCEMENTS) == []
    assert ingest.to(RECORDING)  # the recording still goes


@pytest.mark.slow
async def test_prompt_template_announced_at_the_first_call(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    """With prompt_template, the template is the prompt sent, at once (before the first
    call's details), once a process; Evalgent's question isn't needed."""
    assert evalgent.init(prompt_template="Greet {name} by name.") is True
    for name in ("Asha", "Ben"):
        await quick(build(prompt=f"Greet {name} by name.", conversation_id=name), seconds=0.1)
    assert ingest.paths()[:2] == [f"POST {ANNOUNCEMENTS}", "POST /v1/calls"]
    assert len(ingest.to(ANNOUNCEMENTS)) == 1
    announcement = ingest.to(ANNOUNCEMENTS)[0].json()
    assert announcement["setup"] == _setup("Greet {name} by name.")
    assert "Asha" not in ingest.to(ANNOUNCEMENTS)[0].body.decode()
    assert {s.json()["setup_id"] for s in ingest.to("/v1/calls")} == {announcement["setup_id"]}


async def test_setups_sent_remembered_are_capped(
    monkeypatch: pytest.MonkeyPatch, ingest: Ingest
) -> None:
    """At most REMEMBERED setups sent are remembered per process, the oldest dropped; each by
    its agent and fingerprint."""
    monkeypatch.setattr(_calls, "REMEMBERED", 2)
    config = _config.Config(api_key=KEY, agent_id=AGENT, ingest_url="http://localhost")
    announcer = _calls.Announcer(config, _client.Client(config), "pipecat", None)
    setups = [Setup("pipecat", services=(Service("llm", model=m),)) for m in "abc"]
    for setup in setups:
        await announcer.asked(setup, {"announce_setup": True})
    await announcer.asked(setups[2], {"announce_setup": True})  # remembered: not again
    remembered: Any = announcer._announced  # pyright: ignore[reportPrivateUsage]
    assert list(remembered) == [(AGENT, s.fingerprint) for s in setups[1:]]
    await announcer.asked(setups[0], {"announce_setup": True})  # forgotten: sent again
    assert len(ingest.to(f"/v1/agents/{AGENT}/announcements")) == 4


async def test_failed_announcement_tried_again_by_the_next_call(
    on: None, asked: None, ingest: Ingest
) -> None:
    ingest.status = {ANNOUNCEMENTS: 400}
    await quick(build(), seconds=0.1)
    ingest.status = {}
    await quick(build(), seconds=0.1)
    assert len(ingest.to(ANNOUNCEMENTS)) == 2


async def test_announce_false_reads_no_setup(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, asked: None
) -> None:
    assert evalgent.init(announce=False) is True
    await quick(build())
    assert ingest.to(ANNOUNCEMENTS) == []
    assert "setup_id" not in ingest.to("/v1/calls")[0].json()


async def test_record_false_uploads_nothing(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, tmp_path: Path
) -> None:
    assert evalgent.init(record=False) is True
    await quick(build())
    assert ingest.paths() == ["POST /v1/calls"]
    assert _leftovers(tmp_path) == []


async def test_record_function_saying_no_uploads_nothing(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, tmp_path: Path
) -> None:
    asked: list[str] = []

    def consented(call_id: str) -> bool:
        asked.append(call_id)
        return False

    assert evalgent.init(record=consented) is True
    await quick(build())
    assert asked == [CALL_ID]  # asked when the call ended
    assert ingest.to(RECORDING) == []
    assert ingest.to("/v1/calls")
    assert _leftovers(tmp_path) == []  # recorded, never sent, deleted


async def test_record_function_not_answering_uploads_nothing(
    settings: None,
    ours: InMemorySpanExporter,
    ingest: Ingest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An async consent function has RECORD_TIMEOUT_S to answer; silence is no."""

    async def silent(_call_id: str) -> bool:
        await asyncio.sleep(60)
        return True

    monkeypatch.setattr(_config, "RECORD_TIMEOUT_S", 0.1)
    assert evalgent.init(record=silent) is True
    await quick(build())
    assert ingest.to(RECORDING) == []
    assert ingest.to("/v1/calls")
    assert _leftovers(tmp_path) == []


async def test_record_function_failing_uploads_nothing(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, tmp_path: Path
) -> None:
    def broken(_call_id: str) -> bool:
        raise RuntimeError("the client's bug")

    assert evalgent.init(record=broken) is True
    await quick(build())
    assert ingest.to(RECORDING) == []
    assert _leftovers(tmp_path) == []


async def test_large_recording_through_an_upload_link(
    on: None, ingest: Ingest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(_client, "_MULTIPART_MAX", 1000)
    await quick(build(), seconds=0.4)
    assert ingest.paths() == [
        "POST /v1/calls",
        "POST /v1/uploads",
        "PUT /bucket/abc",
        f"POST {RECORDING}",
    ]
    link = ingest.to("/v1/uploads")[0]
    put = ingest.to("/bucket/abc", method="PUT")[0]
    assert link.json()["content_type"] == "audio/wav"
    assert link.json()["size_bytes"] == len(put.body) > 1000
    assert "authorization" not in put.headers  # Evalgent's key never goes to storage
    assert put.headers["content-type"] == "audio/wav"
    assert put.headers["content-length"] == str(len(put.body))
    with _wav(put.body) as audio:
        assert audio.getnchannels() == 2
    attach = ingest.to(RECORDING)[0].json()
    assert attach["upload_id"] == "0192f0e0-0000-7000-8000-000000000001"
    assert attach["channel_map"] == {"0": "caller", "1": "agent"}
    assert attach["agent_id"] == AGENT
    assert _leftovers(tmp_path) == []


async def test_multipart_too_large_falls_back_to_an_upload_link(on: None, ingest: Ingest) -> None:
    ingest.once = {RECORDING: 413}  # this org's multipart limit is lower
    await quick(build(), seconds=0.2)
    assert ingest.paths()[1:] == [
        f"POST {RECORDING}",
        "POST /v1/uploads",
        "PUT /bucket/abc",
        f"POST {RECORDING}",
    ]


async def test_plain_http_upload_link_is_refused(
    on: None, ingest: Ingest, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An upload link that isn't https (and isn't this machine) gets no recording: the audio
    never leaves unencrypted, whatever the server says."""
    monkeypatch.setattr(_client, "_MULTIPART_MAX", 1000)
    ingest.upload_url = "http://storage.test/bucket/abc?sig=1"
    with caplog.at_level(logging.WARNING, logger="evalgent"):
        await quick(build(), seconds=0.4)
    assert ingest.paths() == ["POST /v1/calls", "POST /v1/uploads"]
    assert "isn't https" in caplog.text


@pytest.mark.parametrize(
    ("url", "ok"),
    [
        ("https://storage.example.com/b/k?sig=1", True),
        ("HTTPS://storage.example.com/b/k", True),
        ("http://localhost:9000/b/k", True),
        ("http://127.0.0.1:9000/b/k", True),
        ("http://[::1]:9000/b/k", True),
        ("http://storage.example.com/b/k", False),
        ("http://localhost.evil.example/b/k", False),
        ("ftp://storage.example.com/b/k", False),
        ("file:///etc/passwd", False),
        ("https:///no-host", False),
        ("//storage.example.com/b/k", False),
        ("http://[::1/b/k", False),
        ("", False),
    ],
)
def test_upload_link_must_be_https(url: str, ok: bool) -> None:
    assert _client._upload_url_ok(url) is ok  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("status", [503, 429])
async def test_evalgent_failing_never_breaks_the_call(
    on: None,
    asked: None,
    ingest: Ingest,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    status: int,
) -> None:
    ingest.status = {"/": status}
    with caplog.at_level(logging.WARNING, logger="evalgent"):
        await quick(build())  # completes; nothing raised
    evalgent.flush()
    assert ingest.paths().count("POST /v1/calls") == 3  # tried three times
    assert ingest.to(ANNOUNCEMENTS) == []  # no reply: nothing asked for
    assert ingest.paths().count(f"POST {RECORDING}") == 3
    assert _leftovers(tmp_path) == []
    assert KEY not in caplog.text
    assert "You are a helpful" not in caplog.text  # no content in logs


async def test_evalgent_unreachable_never_breaks_the_call(
    settings: None, ours: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("EVALGENT_INGEST_URL", "http://127.0.0.1:9")  # nothing listens there
    assert evalgent.init() is True
    await quick(build())
    assert evalgent.flush(5) is True
    assert _leftovers(tmp_path) == []


async def test_call_end_waits_briefly_then_sends_carry_on(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    """The call's end waits end_wait_s for its sends, then they carry on; flush() waits."""
    assert evalgent.init(end_wait_s=0.01) is True
    ingest.delay_s = 0.6
    await quick(build(), seconds=0.1)
    assert len(ingest.sent) < 2
    assert evalgent.flush() is True
    assert ingest.paths() == ["POST /v1/calls", f"POST {RECORDING}"]


async def test_disk_full_means_no_recording_not_a_broken_call(
    on: None, ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(*_: object, **__: object) -> tuple[int, str]:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("tempfile.mkstemp", full)
    await quick(build())
    assert ingest.paths() == ["POST /v1/calls"]


@pytest.mark.slow
async def test_observer_failure_never_breaks_the_call(
    on: None, ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error reading the setup stays in the SDK."""

    def broken(*_: object) -> None:
        raise RuntimeError("a bug of ours")

    monkeypatch.setattr(_pipecat._Call, "read_setup", broken)  # pyright: ignore[reportPrivateUsage]
    await two_turns(build())  # completes; nothing raised


async def test_call_ended_once(on: None, ingest: Ingest) -> None:
    """A second end (EndFrame then CancelFrame, say) sends nothing more."""
    worker = build()
    await quick(worker, seconds=0.1)
    call = _call(worker)
    await asyncio.gather(call.on_finished(worker, None), call.on_finished(worker, None))
    evalgent.flush()
    assert ingest.paths().count("POST /v1/calls") == 1


def test_arguments_this_pipecat_refuses_fall_back_to_the_clients(
    on: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An older Pipecat without one of the arguments the SDK sets: the client's own."""
    observe = _pipecat.Observed.observe

    def newer(self: Any, pipeline: object, kwargs: dict[str, Any]) -> Any:
        built, kwargs, call = observe(self, pipeline, kwargs)
        return built, {**kwargs, "a_newer_argument": True}, call

    monkeypatch.setattr(_pipecat.Observed, "observe", newer)
    with caplog.at_level(logging.WARNING, logger="evalgent"):
        worker = build()
    assert _call(worker) is None  # built as the client asked, not observed
    assert worker.turn_trace_observer is None
    assert "isn't observed" in caplog.text


def test_arguments_this_pipecat_fails_on_fall_back_to_the_clients(
    on: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Arguments this Pipecat accepts but then fails on: the worker is built from
    the client's own arguments, never an error in the client's code."""
    observe = _pipecat.Observed.observe

    def failing(self: Any, pipeline: object, kwargs: dict[str, Any]) -> Any:
        built, kwargs, call = observe(self, pipeline, kwargs)
        return built, {**kwargs, "observers": 42}, call  # binds, then Pipecat fails on it

    monkeypatch.setattr(_pipecat.Observed, "observe", failing)
    with caplog.at_level(logging.WARNING, logger="evalgent"):
        worker = build()
    assert _call(worker) is None  # built as the client asked, not observed
    assert worker.turn_trace_observer is None
    assert "isn't observed" in caplog.text


def test_only_workers_with_both_transports_are_calls(on: None) -> None:
    """No input transport (a pipeline fed some other way, a sidecar): not a call."""
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineWorker
    from pipecat.processors.frame_processor import FrameProcessor

    caller, output = transports()
    assert _call(PipelineWorker(Pipeline([FrameProcessor(), output]))) is None
    assert _call(PipelineWorker(Pipeline([FrameProcessor()]))) is None
    assert _call(PipelineWorker(Pipeline([caller, FrameProcessor(), output]))) is not None


def test_pipecats_llm_workers_are_not_calls(on: None) -> None:
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.services.openai.llm import OpenAILLMService
    from pipecat.workers.llm.llm_worker import LLMWorker

    llm = OpenAILLMService(api_key="not-a-real-key")
    caller, output = transports()
    worker = LLMWorker("helper", llm=llm, pipeline=Pipeline([caller, llm, output]))
    assert _call(worker) is None


def test_workers_built_by_pipecats_tests_are_not_calls(on: None) -> None:
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineWorker
    from pipecat.processors.frame_processor import FrameProcessor

    caller, output = transports()
    scope: dict[str, Any] = {
        "__name__": "pipecat.tests.utils",
        "PipelineWorker": PipelineWorker,
        "pipeline": Pipeline([caller, FrameProcessor(), output]),
    }
    exec("worker = PipelineWorker(pipeline)", scope)  # noqa: S102 - a module of Pipecat's tests
    assert _call(scope["worker"]) is None

"""The SDK on every Pipecat 1.x. What differs between versions is found once, at
``init()``, by feature detection, and each choice is logged once: the worker class
(``PipelineWorker`` from 1.3, ``PipelineTask`` before), how the recording starts
(``auto_start_recording`` from 1.5, else ``start_recording()`` at ``StartFrame``) and where a
service keeps its settings (``settings`` in 1.12, ``_settings`` before, then ``model_name`` and
``_voice_id``). Here the older shapes are simulated on the suite's Pipecat; the real versions
run compat/neutral_call.py, one environment each (compat/run_matrix.py)."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.services.ai_service import AIService

import evalgent
from evalgent import _pipecat, _pipecat_compat
from pc_support import CALL_ID, PROMPT, build, quick, transports
from support import AGENT, CALLER_HZ, Ingest, channels, energy

COMPAT = Path(__file__).resolve().parent / "compat"
RECORDING = f"/v1/calls/{CALL_ID}/recording"
ANNOUNCEMENTS = f"/v1/agents/{AGENT}/announcements"
EVENTS = ("on_recording_started", "on_recording_stopped")


@pytest.fixture
def recorder_before_1_5(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pipecat's recorder as in 1.0 to 1.4: no ``auto_start_recording`` (an unknown keyword is
    taken and ignored) and no recording events."""
    original: Any = getattr(AudioBufferProcessor, "__init__")  # noqa: B009 - untyped there

    def __init__(
        self: Any,
        *,
        sample_rate: int | None = None,
        num_channels: int = 1,
        buffer_size: int = 0,
        enable_turn_audio: bool = False,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("auto_start_recording", None)
        original(
            self,
            sample_rate=sample_rate,
            num_channels=num_channels,
            buffer_size=buffer_size,
            enable_turn_audio=enable_turn_audio,
            **kwargs,
        )
        for event in EVENTS:
            self._event_handlers.pop(event, None)

    monkeypatch.setattr(AudioBufferProcessor, "__init__", __init__)


@pytest.fixture
def settings_before_1_12(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pipecat's services as in 1.0 to 1.11: their settings only in ``_settings``."""
    monkeypatch.delattr(AIService, "settings")


@pytest.fixture
def choices_unlogged() -> Iterator[None]:
    """The choices logged so far in this process, forgotten for one test."""
    logged = _pipecat_compat._logged  # pyright: ignore[reportPrivateUsage]
    saved = set(logged)
    logged.clear()
    yield
    logged.clear()
    logged.update(saved)


# ----------------------------------------------------------------------------- the call


@pytest.mark.e2e
@pytest.mark.slow
def test_compat_neutral_call_on_this_pipecat() -> None:
    """The generation-neutral call (three calls, Evalgent captured) on the suite's Pipecat."""
    done = subprocess.run(  # noqa: S603 - this interpreter, this test's own code
        [sys.executable, str(COMPAT / "neutral_call.py"), "3"],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    lines = done.stdout.strip().splitlines()
    assert lines, done.stderr[-3000:]
    summary = json.loads(lines[-1])
    assert summary["problems"] == []
    assert done.returncode == 0


def test_compat_imports_on_a_pipecat_without_pipeline_worker() -> None:
    """1.0 to 1.2 have no ``pipecat.pipeline.worker``: the SDK's Pipecat module still imports
    (nothing it needs from a newer Pipecat is imported at module level)."""
    code = (
        "import sys\n"
        "sys.modules['pipecat.pipeline.worker'] = None\n"
        "sys.modules['pipecat.workers.runner'] = None\n"
        "from evalgent import _pipecat\n"
    )
    done = subprocess.run(  # noqa: S603 - this interpreter, this test's own code
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0, done.stderr[-3000:]


# ----------------------------------------------------------------------------- the worker


def test_compat_worker_class_is_pipeline_worker_where_pipecat_has_it() -> None:
    from pipecat.pipeline.worker import PipelineWorker

    assert _pipecat_compat.detect().worker is PipelineWorker


def test_compat_worker_class_is_pipeline_task_before_1_3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class PipelineTask:
        def __init__(self, *_: object, **__: object) -> None: ...

    monkeypatch.setitem(sys.modules, "pipecat.pipeline.worker", None)
    monkeypatch.setitem(
        sys.modules, "pipecat.pipeline.task", SimpleNamespace(PipelineTask=PipelineTask)
    )
    assert _pipecat_compat.detect().worker is PipelineTask


def test_compat_without_a_worker_class_init_says_no(
    settings: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "pipecat.pipeline.worker", None)
    monkeypatch.setitem(sys.modules, "pipecat.pipeline.task", None)
    with pytest.raises(_pipecat_compat.Unsupported):
        _pipecat_compat.detect()
    with caplog.at_level(logging.WARNING, logger="evalgent"):
        assert evalgent.init() is False
    assert "Pipecat" in caplog.text


def test_compat_pipeline_task_workers_are_observed(
    settings: None, ours: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before 1.3 the class the SDK wraps is PipelineTask: its calls are observed, and
    ``uninstall`` puts it back."""
    from pipecat.pipeline.worker import PipelineWorker

    class PipelineTask(PipelineWorker):
        """Stands for 1.0's PipelineTask (a class of its own there)."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)  # pyright: ignore[reportUnknownMemberType]

    found = _pipecat_compat.detect()
    monkeypatch.setattr(_pipecat_compat, "detect", lambda: replace(found, worker=PipelineTask))
    assert evalgent.init() is True
    assert "_evalgent_original" in vars(PipelineTask)
    assert "_evalgent_original" not in vars(PipelineWorker)
    caller, output = transports()
    worker = PipelineTask(Pipeline([caller, output]), conversation_id="old-call")
    assert getattr(worker, _pipecat.CALL).id == "old-call"
    evalgent._uninstall()  # pyright: ignore[reportPrivateUsage]
    assert "_evalgent_original" not in vars(PipelineTask)


# ----------------------------------------------------------------------------- the recording


def test_compat_recording_auto_started_where_pipecat_can() -> None:
    assert _pipecat_compat.detect().recorder_start == "auto"


def test_compat_recording_started_at_start_frame_before_1_5(
    recorder_before_1_5: None,
) -> None:
    assert _pipecat_compat.detect().recorder_start == "at_start"


@pytest.mark.serial
async def test_compat_call_recorded_before_1_5(
    recorder_before_1_5: None, settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    """1.3 and 1.4 never recorded: the SDK starts the recorder at StartFrame, and knows it has
    stopped without the events 1.5 added (no 5 s wait at the call's end)."""
    assert evalgent.init() is True
    began = time.monotonic()
    await quick(build(), seconds=0.6)
    assert time.monotonic() - began < 4
    sent = ingest.to(RECORDING)
    assert len(sent) == 1
    _, data = sent[0].form()
    assert data is not None
    left, right, rate = channels(data)
    assert energy(left, CALLER_HZ, rate) > 0
    assert not right.any()


@pytest.mark.serial
async def test_compat_stop_frame_before_1_5(
    recorder_before_1_5: None, settings: None, ours: InMemorySpanExporter, ingest: Ingest
) -> None:
    """StopFrame stops the recorder the SDK started, with its last chunk, and no wait."""
    assert evalgent.init() is True
    began = time.monotonic()
    await quick(build(), seconds=0.4, stop=True)
    assert time.monotonic() - began < 4
    _, data = ingest.to(RECORDING)[0].form()
    assert data is not None
    left, _, rate = channels(data)
    assert energy(left, CALLER_HZ, rate) > 0


# ----------------------------------------------------------------------------- the setup


def test_compat_settings_read_from_settings_first_in_1_12() -> None:
    assert _pipecat_compat.detect().settings_from[0] == "settings"


async def test_compat_services_read_from_private_settings_before_1_12(
    settings_before_1_12: None,
    settings: None,
    ours: InMemorySpanExporter,
    ingest: Ingest,
    asked: None,
) -> None:
    assert _pipecat_compat.detect().settings_from[0] == "_settings"
    assert evalgent.init() is True
    await quick(build(), seconds=0.1)
    setup = ingest.to(ANNOUNCEMENTS)[0].json()["setup"]
    assert setup["prompt"] == PROMPT  # the LLM's system_instruction, in its _settings
    services = setup["services"]
    models = {s["role"]: (s.get("model"), s.get("voice"), s.get("language")) for s in services}
    assert models == {
        "llm": ("gpt-4o-mini", None, None),
        "stt": ("gpt-transcribe", None, "en"),
        "tts": ("gpt-4o-mini-tts", "alloy", None),
    }


class NotGiven:
    """Like Pipecat's NOT_GIVEN: a field not set."""


class _Broken:
    @property
    def model(self) -> str:
        raise RuntimeError("a property that fails")


ORDER = ("settings", "_settings", "attributes")


@pytest.mark.parametrize(
    ("service", "wanted"),
    [
        (SimpleNamespace(settings=SimpleNamespace(model="a"), _settings=SimpleNamespace(model="b")), "a"),
        (SimpleNamespace(settings=SimpleNamespace(model=NotGiven()), _settings=SimpleNamespace(model="b")), "b"),
        (SimpleNamespace(_settings=SimpleNamespace(model="b"), model_name="c"), "b"),
        (SimpleNamespace(_settings={"model": "d"}, model_name="c"), "d"),
        (SimpleNamespace(_settings={}, model_name="c"), "c"),
        (SimpleNamespace(_model_name="e"), "e"),
        (SimpleNamespace(settings=_Broken(), _settings={"model": ""}, model_name="c"), "c"),
        (SimpleNamespace(), None),
    ],
    ids=["settings", "not-given", "_settings", "_settings-dict", "model_name", "_model_name", "broken", "none"],
)  # fmt: skip
def test_compat_model_read_through_the_chain(service: object, wanted: str | None) -> None:
    assert _pipecat_compat.setting(service, "model", ORDER) == wanted


def test_compat_voice_and_instruction_read_where_present() -> None:
    old = SimpleNamespace(_settings={"model": "m"}, _voice_id="v", model_name="m")
    assert _pipecat_compat.setting(old, "voice", ORDER) == "v"
    assert _pipecat_compat.setting(old, "system_instruction", ORDER) is None
    new = SimpleNamespace(_settings=SimpleNamespace(system_instruction="s", voice="w"))
    assert _pipecat_compat.setting(new, "system_instruction", ORDER) == "s"
    assert _pipecat_compat.setting(new, "voice", ORDER) == "w"


def test_compat_order_skips_what_wasnt_chosen() -> None:
    service = SimpleNamespace(
        settings=SimpleNamespace(model="a"), _settings=SimpleNamespace(model="b")
    )
    assert _pipecat_compat.setting(service, "model", ("_settings", "attributes")) == "b"


# ----------------------------------------------------------------------------- the log


def test_compat_each_choice_logged_once(
    settings: None,
    ours: InMemorySpanExporter,
    caplog: pytest.LogCaptureFixture,
    choices_unlogged: None,
) -> None:
    with caplog.at_level(logging.INFO, logger="evalgent"):
        assert evalgent.init() is True
        evalgent._uninstall()  # pyright: ignore[reportPrivateUsage]
        assert evalgent.init() is True
    chosen = [r.getMessage() for r in caplog.records if "evalgent: Pipecat" in r.getMessage()]
    # The worker, how calls are named, the recording, the settings, the phone line.
    assert len(chosen) == 5
    text = "\n".join(chosen)
    assert "PipelineWorker" in text
    assert "calls named by conversation_id and traced" in text
    assert "auto_start_recording" in text
    assert "settings" in text
    assert "phone line from the transports' events and the frames seen" in text

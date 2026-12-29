"""What the SDK reads of the frameworks' internals can't break a call, and the
versions it accepts are the ones it is tested with."""

from __future__ import annotations

import logging
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from packaging.version import Version
from pipecat.frames.frames import InputAudioRawFrame
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.processors.frame_processor import FrameDirection

import evalgent_sdk
from compat.run_matrix import LIVEKIT, PIPECAT
from evalgent_sdk import _pipecat
from lk_support import ROOM_SID, WeatherAgent, job, one_turn, run, session_for
from pc_support import build
from support import Ingest

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


async def test_recorder_always_passes_the_frame_on(
    settings: None, ours: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pipecat's recorder's private state (``_recording``) unreadable, as in a Pipecat that
    renamed it: the frame still goes on to Pipecat's own recorder."""
    assert evalgent_sdk.init() is True
    worker = build()
    recorder: Any = getattr(worker, _pipecat.CALL).recorder
    passed: list[object] = []

    async def parent(_self: object, frame: object, _direction: object) -> None:
        passed.append(frame)

    def unreadable(_self: object) -> bool:
        raise AttributeError("_recording")

    monkeypatch.setattr(AudioBufferProcessor, "process_frame", parent)
    monkeypatch.setattr(_pipecat._Recorder, "_recording", property(unreadable), raising=False)  # pyright: ignore[reportPrivateUsage]
    make: Any = InputAudioRawFrame  # Pipecat's, partly typed
    frame = make(audio=b"\x00\x00" * 320, sample_rate=16000, num_channels=1)
    await recorder.process_frame(frame, FrameDirection.DOWNSTREAM)
    assert passed == [frame]


def test_livekit_recorder_imported_when_used() -> None:
    """RecorderIO (not part of LiveKit's documented surface) is imported where it is used."""
    from evalgent_sdk import livekit as evalgent_livekit

    assert not hasattr(evalgent_livekit, "RecorderIO")


async def test_livekit_without_its_recorder_the_call_goes_on(
    settings: None,
    ours: InMemorySpanExporter,
    ingest: Ingest,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A LiveKit whose RecorderIO can't be made: the call is observed, just not recorded."""
    from livekit.agents.voice import recorder_io

    class Broken:
        def __init__(self, **_: object) -> None:
            raise TypeError("another LiveKit's RecorderIO")

    monkeypatch.setattr(recorder_io, "RecorderIO", Broken)
    assert evalgent_sdk.init() is True
    with caplog.at_level(logging.WARNING, logger="evalgent_sdk"):
        await run(job(), session_for(one_turn()), WeatherAgent(), drain_s=0.2)
    assert ingest.to("/v1/calls")
    assert ingest.to(f"/v1/calls/{ROOM_SID}/recording") == []
    assert "isn't recorded" in caplog.text


def _floor(requirement: str) -> str:
    found = re.search(r">=\s*([0-9][0-9.]*)", requirement)
    assert found is not None, requirement
    return found.group(1)


def _pin(dev: list[str], name: str) -> str:
    for requirement in dev:
        if re.match(rf"{re.escape(name)}(\[[^\]]*\])?==", requirement):
            return requirement.split("==", 1)[1]
    raise AssertionError(f"no dev pin for {name}")


def test_framework_floors_are_the_tested_versions() -> None:
    """The extras accept no framework older than one the tests run: each floor is
    the oldest version compat/run_matrix.py runs; Pipecat's dev pin is its
    newest, LiveKit's one of its versions."""
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    extras = project["project"]["optional-dependencies"]
    dev = project["dependency-groups"]["dev"]
    tested = sorted(map(Version, PIPECAT))
    assert Version(_floor(extras["pipecat"][0])) == tested[0]
    assert Version(_pin(dev, "pipecat-ai")) == tested[-1]
    livekit = sorted(map(Version, LIVEKIT))
    assert Version(_floor(extras["livekit"][0])) == livekit[0]
    assert Version(_pin(dev, "livekit-agents")) in livekit

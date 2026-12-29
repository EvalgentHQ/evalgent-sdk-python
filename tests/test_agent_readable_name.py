"""An optional readable name for the agent, EVALGENT_AGENT_NAME or init(agent_name=…),
sent in the start-up signal only (never with a call). Trimmed; 1 to 100 characters, no control
characters; a malformed one is dropped with one debug log, never raised."""

from __future__ import annotations

import logging
from typing import Any

import pytest

import evalgent_sdk
from evalgent_sdk import _calls
from evalgent_sdk._config import load
from support import AGENT, Ingest

STARTED = f"/v1/agents/{AGENT}/started"


def _signal() -> None:
    state: Any = evalgent_sdk._state  # pyright: ignore[reportPrivateUsage]
    assert state is not None
    assert state.started is not None
    state.started.result(5.0)


@pytest.mark.parametrize(
    ("given", "kept"),
    [
        ("Front desk (EU)", "Front desk (EU)"),
        ("  Booking bot  ", "Booking bot"),
        ("Réservations 24/7", "Réservations 24/7"),
        ("n" * 100, "n" * 100),
    ],
)
def test_a_readable_name_is_kept(
    settings: None, monkeypatch: pytest.MonkeyPatch, given: str, kept: str
) -> None:
    monkeypatch.setenv("EVALGENT_AGENT_NAME", given)
    assert load().agent_name == kept
    monkeypatch.delenv("EVALGENT_AGENT_NAME")
    assert load(agent_name=given).agent_name == kept


@pytest.mark.parametrize("given", ["n" * 101, "Bell\x07", "two\nlines", "nul\x00", "del\x7f"])
def test_a_malformed_name_is_dropped_never_raised(
    settings: None, caplog: pytest.LogCaptureFixture, given: str
) -> None:
    with caplog.at_level(logging.DEBUG, logger="evalgent_sdk"):
        config = load(agent_name=given)
    assert config.agent_name is None
    assert config.agent_id == AGENT  # everything else as before
    said = [r for r in caplog.records if "EVALGENT_AGENT_NAME" in r.getMessage()]
    assert len(said) == 1
    assert said[0].levelno == logging.DEBUG
    assert given not in said[0].getMessage()  # the value isn't logged


def test_a_malformed_name_from_the_environment_too(
    settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALGENT_AGENT_NAME", "n" * 101)
    assert load().agent_name is None
    monkeypatch.setenv("EVALGENT_AGENT_NAME", "   ")  # blank: no name, nothing to say
    assert load().agent_name is None


def test_a_name_that_isnt_text_is_dropped(settings: None) -> None:
    assert load(agent_name=7).agent_name is None  # type: ignore[arg-type]


def test_the_name_is_sent_at_start_up_only(
    settings: None, started: None, ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALGENT_AGENT_NAME", " Front desk ")
    assert evalgent_sdk.init() is True
    _signal()
    assert ingest.to(STARTED)[0].json()["agent_name"] == "Front desk"
    config = load()
    details = _calls.details(config, "c-1", started_at=None, ended_at="2026-10-18T10:00:00Z",
                             setup=None, sdk={"framework": "pipecat"})  # fmt: skip
    assert "agent_name" not in details
    assert "Front desk" not in repr(details)


def test_no_name_none_sent(settings: None, started: None, ingest: Ingest) -> None:
    assert evalgent_sdk.init(agent_name="n" * 101) is True  # dropped, init() goes on
    _signal()
    assert "agent_name" not in ingest.to(STARTED)[0].json()

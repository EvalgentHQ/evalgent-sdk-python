"""Where the agent's ID came from, sent with the start-up signal as agent_id_source:
``explicit`` (EVALGENT_AGENT_ID or agent_id=), ``service`` (OTEL_SERVICE_NAME) or ``program``
(the program's name), so Evalgent can warn when a found agent's ID is just a program's name."""

from __future__ import annotations

import sys
from typing import Any

import pytest

import evalgent_sdk
from evalgent_sdk._config import load
from support import AGENT, INGEST, KEY, Ingest


def _signal() -> None:
    state: Any = evalgent_sdk._state  # pyright: ignore[reportPrivateUsage]
    assert state is not None
    assert state.started is not None
    state.started.result(5.0)


def test_an_id_given_is_explicit(settings: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_SERVICE_NAME", "other-name")
    assert load().agent_id_source == "explicit"  # EVALGENT_AGENT_ID
    monkeypatch.delenv("EVALGENT_AGENT_ID")
    assert load(agent_id="front-desk").agent_id_source == "explicit"


def test_an_id_from_the_service_name(settings: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVALGENT_AGENT_ID")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "Booking Agent")
    config = load()
    assert (config.agent_id, config.agent_id_source) == ("booking-agent", "service")


def test_an_id_from_the_program(settings: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVALGENT_AGENT_ID")
    monkeypatch.setattr(sys, "argv", ["/srv/app/bot.py"])
    config = load()
    assert (config.agent_id, config.agent_id_source) == ("bot", "program")


def test_the_source_is_sent_at_start_up(settings: None, started: None, ingest: Ingest) -> None:
    assert evalgent_sdk.init() is True
    _signal()
    [sent] = ingest.to(f"/v1/agents/{AGENT}/started")
    assert sent.json()["agent_id_source"] == "explicit"


def test_a_program_named_agent_says_so(
    started: None, ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALGENT_OBS_API_KEY", KEY)
    monkeypatch.setenv("EVALGENT_INGEST_URL", INGEST)
    monkeypatch.setattr(sys, "argv", ["/srv/app/bot.py"])
    assert evalgent_sdk.init() is True
    _signal()
    [sent] = ingest.to("/v1/agents/bot/started")
    assert sent.json()["agent_id_source"] == "program"

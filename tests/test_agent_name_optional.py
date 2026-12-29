"""The agent's name is optional. EVALGENT_AGENT_ID or agent_id=
when given (as given: a malformed one is refused); else OTEL_SERVICE_NAME; else the program's
name (the basename of sys.argv[0] without .py, the package's for python -m), reduced to
[a-z0-9-]{2,64} ("agent" if nothing is left)."""

from __future__ import annotations

import sys

import pytest

from evalgent_sdk import _config
from evalgent_sdk._config import ConfigError, load
from support import AGENT


@pytest.mark.parametrize(
    ("given", "name"),
    [
        ("booking-agent", "booking-agent"),
        ("Booking Agent", "booking-agent"),
        ("booking_agent", "booking-agent"),
        ("ÜberAgent", "uberagent"),
        ("--weird__name--", "weird-name"),
        ("x", "agent"),
        ("", "agent"),
        ("!!!", "agent"),
        ("a" * 100, "a" * 64),
        ("a" * 63 + "-b", "a" * 63),
    ],
)
def test_agent_name_reduced(given: str, name: str) -> None:
    assert _config.agent_id_from_name(given) == name


@pytest.mark.parametrize(
    ("argv0", "name"),
    [
        ("agent.py", "agent"),
        ("/srv/app/booking_agent.py", "booking-agent"),
        ("/usr/local/bin/My Voice Bot", "my-voice-bot"),
        ("/srv/app/booking/__main__.py", "booking"),  # python -m booking
        ("-c", "agent"),  # python -c
        ("", "agent"),  # an interactive session
    ],
)
def test_agent_name_from_the_program(
    settings: None, monkeypatch: pytest.MonkeyPatch, argv0: str, name: str
) -> None:
    monkeypatch.delenv("EVALGENT_AGENT_ID")
    monkeypatch.setattr(sys, "argv", [argv0])
    assert load().agent_id == name


def test_agent_name_from_otel_service_name(settings: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVALGENT_AGENT_ID")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "Booking Agent")
    monkeypatch.setattr(sys, "argv", ["/srv/app/other.py"])
    assert load().agent_id == "booking-agent"


def test_agent_name_given_wins(settings: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_SERVICE_NAME", "booking-agent")
    assert load().agent_id == AGENT  # EVALGENT_AGENT_ID
    assert load(agent_id="front-desk").agent_id == "front-desk"


def test_agent_name_given_but_malformed_refused(
    settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A name given is used as given: a malformed one is still refused, not reduced."""
    monkeypatch.setenv("EVALGENT_AGENT_ID", "Admissions Bot")
    with pytest.raises(ConfigError):
        load()


@pytest.mark.parametrize(
    "given",
    ["AG-1029", "1029384", "agent_01JX.prod", "0b6f2c1e-8d1a-4c4b-9f7e-3a2d1c0b9e8f", "a" * 128],
)
def test_the_clients_own_id_is_used_as_given(
    settings: None, monkeypatch: pytest.MonkeyPatch, given: str
) -> None:
    """The agent ID is the client's own key, kept as given (case too)."""
    monkeypatch.setenv("EVALGENT_AGENT_ID", given)
    assert load().agent_id == given
    assert load(agent_id=given).agent_id == given


@pytest.mark.parametrize("given", ["-x", ".x", "a" * 129, "a b", "a/b", "agé"])
def test_a_malformed_id_is_refused(
    settings: None, monkeypatch: pytest.MonkeyPatch, given: str
) -> None:
    monkeypatch.setenv("EVALGENT_AGENT_ID", given)
    with pytest.raises(ConfigError):
        load()


def test_the_fallbacks_are_reduced_as_before(
    settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a given ID takes the wider format; a name taken from OTEL_SERVICE_NAME or the
    program is still reduced to lower case and dashes."""
    monkeypatch.delenv("EVALGENT_AGENT_ID")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "Booking_Agent.v2")
    assert load().agent_id == "booking-agent-v2"

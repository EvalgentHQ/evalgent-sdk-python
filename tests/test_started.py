"""The start-up signal and the optional agent name.

init() sends POST /v1/agents/{agent}/started once a process, in the background, with which SDK
runs where (framework and its version, SDK version, runtime, environment, build; no content);
retried with backoff for a few minutes, then dropped; never blocking, never raising. The
reply's status is logged at debug only. The agent's name: EVALGENT_AGENT_ID or agent_id= when
given, else OTEL_SERVICE_NAME, else the program's name, reduced to [a-z0-9-]{2,64}.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pytest_httpx import HTTPXMock

import evalgent
from evalgent import _calls, _config
from support import AGENT, KEY, Ingest

STARTED = f"/v1/agents/{AGENT}/started"
FIELDS = {
    "framework", "framework_version", "sdk_version", "runtime", "environment", "build",
    "agent_id_source",  # a label, not content
}  # fmt: skip


def _signal(timeout_s: float = 5.0) -> Any:
    """init()'s start-up signal, waited for (it never blocks init())."""
    state: Any = evalgent._state  # pyright: ignore[reportPrivateUsage]
    assert state is not None
    assert state.started is not None
    state.started.result(timeout_s)
    return state


# ----------------------------------------------------------------------------- the signal


def test_started_sent_once_with_which_sdk_runs_where(
    settings: None, started: None, ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALGENT_BUILD", "v14")
    assert evalgent.init() is True
    _signal()
    assert evalgent.init() is True  # a second init() sends nothing more
    sent = ingest.to(STARTED)
    assert len(sent) == 1
    assert sent[0].headers["authorization"] == f"Bearer {KEY}"
    body = sent[0].json()
    assert set(body) == FIELDS
    assert body["framework"] == "pipecat"  # this suite's agent imported Pipecat
    assert body["environment"] == "production"
    assert body["build"] == "v14"
    assert body["runtime"].startswith("python 3.")
    assert body["sdk_version"] == evalgent.__version__


def test_started_without_a_build_leaves_it_out(
    settings: None, started: None, ingest: Ingest
) -> None:
    assert evalgent.init() is True
    _signal()
    assert "build" not in ingest.to(STARTED)[0].json()


def test_started_carries_no_content(settings: None, started: None, ingest: Ingest) -> None:
    """No prompt, template, tool or anything said: the same few labels as the call details'
    client, and the environment and build."""
    secret_prompt = "You are Acme's agent; the caller is Jane Doe"
    assert evalgent.init(prompt_template=secret_prompt) is True
    _signal()
    raw = ingest.to(STARTED)[0].body.decode()
    assert "Jane" not in raw
    assert "Acme" not in raw
    assert set(ingest.to(STARTED)[0].json()) <= FIELDS


@pytest.mark.serial
def test_started_never_blocks_or_raises_when_ingest_is_down(
    settings: None, started: None, httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ingest unreachable: init() returns at once; the signal is tried again with backoff, then
    dropped, and nothing raises or logs above debug about it."""
    tries: list[float] = []

    def down(request: httpx.Request) -> httpx.Response:
        tries.append(time.monotonic())
        raise httpx.ConnectError("down", request=request)

    httpx_mock.add_callback(down, is_reusable=True, is_optional=True)
    monkeypatch.setattr(_calls, "STARTED_FIRST_WAIT_S", 0.05)
    monkeypatch.setattr(_calls, "STARTED_FOR_S", 0.5)
    began = time.monotonic()
    assert evalgent.init() is True
    assert time.monotonic() - began < 1.0
    _signal(10)  # dropped in the end, without an exception
    assert len(tries) > 3  # each round's own tries, then rounds with backoff


def test_started_down_logs_nothing_above_debug(
    settings: None,
    started: None,
    httpx_mock: HTTPXMock,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    httpx_mock.add_callback(down, is_reusable=True, is_optional=True)
    monkeypatch.setattr(_calls, "STARTED_FIRST_WAIT_S", 0.01)
    monkeypatch.setattr(_calls, "STARTED_FOR_S", 0.05)
    with caplog.at_level(logging.INFO, logger="evalgent"):
        assert evalgent.init() is True
        _signal(10)
    assert "start-up" not in caplog.text


@pytest.mark.serial
def test_started_not_waited_for_by_flush(
    settings: None, started: None, httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """flush() (and the exit's) waits for calls, not for a signal still being tried."""

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    httpx_mock.add_callback(down, is_reusable=True, is_optional=True)
    monkeypatch.setattr(_calls, "STARTED_FIRST_WAIT_S", 5.0)
    assert evalgent.init() is True
    began = time.monotonic()
    assert evalgent.flush(2) is True
    assert time.monotonic() - began < 1.0


@pytest.mark.parametrize("status", ["not_onboarded", "archived", "received"])
def test_started_reply_logged_at_debug_only(
    settings: None,
    started: None,
    ingest: Ingest,
    caplog: pytest.LogCaptureFixture,
    status: str,
) -> None:
    ingest.started = status
    with caplog.at_level(logging.DEBUG, logger="evalgent"):
        assert evalgent.init() is True
        _signal()
    about = [r for r in caplog.records if "start-up" in r.getMessage()]
    assert about
    assert all(r.levelno == logging.DEBUG for r in about)
    assert any(status in r.getMessage() for r in about)


def test_started_refused_key_said_once(
    settings: None,
    started: None,
    ingest: Ingest,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A key Evalgent refuses (401): said once as a warning, not tried again."""
    monkeypatch.setattr(_calls, "STARTED_FIRST_WAIT_S", 0.01)
    ingest.once[STARTED] = 401
    with caplog.at_level(logging.WARNING, logger="evalgent"):
        assert evalgent.init() is True
        _signal()
    assert len(ingest.to(STARTED)) == 1
    assert "start-up signal" in caplog.text
    assert KEY not in caplog.text


def test_started_wrong_kind_of_key_said_plainly(
    settings: None,
    started: None,
    ingest: Ingest,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A key Evalgent won't take for sending calls (403): the warning says to use an SDK key.
    The key's text no longer says its kind, so this is where a wrong kind shows."""
    monkeypatch.setattr(_calls, "STARTED_FIRST_WAIT_S", 0.01)
    ingest.once[STARTED] = 403
    with caplog.at_level(logging.WARNING, logger="evalgent"):
        assert evalgent.init() is True
        _signal()
    assert "SDK key" in caplog.text
    assert "Settings \u203a API keys" in caplog.text
    assert KEY not in caplog.text


def test_framework_from_what_the_agent_imported() -> None:
    """The framework the agent imported, else the one installed; none: no signal."""
    imported = {"livekit.agents": object()}

    def installed(name: str) -> object | None:
        return object() if name in ("pipecat", "livekit.agents") else None

    framework = evalgent._framework  # pyright: ignore[reportPrivateUsage]
    assert framework(imported, installed) == "livekit"
    assert framework({"pipecat": object()}, installed) == "pipecat"
    assert framework({}, installed) == "pipecat"
    assert framework({}, lambda name: object() if name == "livekit.agents" else None) == "livekit"
    assert framework({}, lambda _name: None) is None


def test_no_framework_no_signal(
    settings: None, started: None, ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    def nothing_here(*_args: object) -> None:
        return None

    monkeypatch.setattr(evalgent, "_framework", nothing_here)
    assert evalgent.init() is True
    state: Any = evalgent._state  # pyright: ignore[reportPrivateUsage]
    assert state.started is None
    assert ingest.to(STARTED) == []


def test_start_up_needs_only_the_key(
    started: None, ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The start-up line with only the key (the default address, the program's name): the signal
    names the agent by the program."""
    monkeypatch.setenv("EVALGENT_OBS_API_KEY", KEY)
    monkeypatch.setattr(sys, "argv", ["/srv/app/booking_agent.py"])
    monkeypatch.setitem(_config.INGEST_URLS, "us", "http://ingest.localhost")
    assert evalgent.init() is True
    _signal()
    assert len(ingest.to("/v1/agents/booking-agent/started")) == 1


async def test_started_on_the_sdks_own_loop(settings: None, started: None, ingest: Ingest) -> None:
    """init() called inside the agent's own event loop doesn't wait on it."""
    assert evalgent.init() is True
    await asyncio.sleep(0)
    state = SimpleNamespace(started=evalgent._state.started)  # pyright: ignore[reportOptionalMemberAccess, reportPrivateUsage]
    await asyncio.wrap_future(state.started)
    assert len(ingest.to(STARTED)) == 1

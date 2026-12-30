"""``python -m evalgent verify``: each check passes or fails with a fix, the key is never
printed, at most one request is made (the start-up signal, never retried), and the exit code
is 0 only when every check passes."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pytest_httpx import HTTPXMock

import evalgent
from evalgent import __main__ as cli
from evalgent import _verify
from support import AGENT, KEY

REMOTE = "https://ingest.example.com"
STARTED = f"{REMOTE}/v1/agents/{AGENT}/started"
OLD_KEY = "evg_us_mgt_" + "a" * 16 + "_" + "b" * 32


def _env(**extra: str) -> dict[str, str]:
    env = {"EVALGENT_OBS_API_KEY": KEY, "EVALGENT_AGENT_ID": AGENT, "EVALGENT_INGEST_URL": REMOTE}
    env.update(extra)
    return {k: v for k, v in env.items() if v}


def _pipecat(distribution: str) -> str | None:
    return "1.12.0" if distribution == "pipecat-ai" else None


def _run(env: dict[str, str], **kwargs: Any) -> _verify.VerifyResult:
    kwargs.setdefault("installed", _pipecat)
    return _verify.verify(environ=env, program=lambda: "bot", **kwargs)


def _check(result: _verify.VerifyResult, name: str) -> _verify.Check:
    return next(c for c in result.checks if c.name == name)


def _no_key_anywhere(result: _verify.VerifyResult) -> None:
    text = result.report() + result.to_json()
    assert KEY not in text
    assert KEY[3:19] not in text  # not even the public part


def test_success(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url=STARTED, method="POST", status_code=202, json={"status": "received"}
    )
    result = _run(_env())
    assert result.ok
    assert [c.status for c in result.checks] == ["pass"] * 6
    assert result.agent_status == "received"
    assert result.agent_id == AGENT
    assert result.agent_id_source == "explicit"
    assert _check(result, "key").message.startswith("ev_…")
    _no_key_anywhere(result)
    [request] = httpx_mock.get_requests()
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert request.headers["user-agent"].endswith("(verify)")
    body = json.loads(request.content)
    assert body["framework"] == "pipecat"
    assert body["framework_version"] == "1.12.0"
    assert body["agent_id_source"] == "explicit"
    assert set(body) <= {
        "framework", "framework_version", "sdk_version", "runtime", "environment", "build",
        "agent_id_source", "agent_name",
    }  # fmt: skip


def test_package_exports_verify() -> None:
    assert evalgent.verify is _verify.verify
    assert evalgent.VerifyResult is _verify.VerifyResult


def test_missing_key_makes_no_request(httpx_mock: HTTPXMock) -> None:
    result = _run(_env(EVALGENT_OBS_API_KEY=""))
    assert not result.ok
    key = _check(result, "key")
    assert key.status == "fail"
    assert key.fix is not None
    assert "EVALGENT_OBS_API_KEY" in key.fix
    assert _check(result, "connection").status == "skip"
    assert httpx_mock.get_requests() == []


def test_testing_key_set_instead() -> None:
    result = _run(_env(EVALGENT_OBS_API_KEY="", EVALGENT_API_KEY=KEY))
    assert "Testing" in _check(result, "key").message
    _no_key_anywhere(result)


def test_malformed_key() -> None:
    bad = "sk-" + "x" * 40
    result = _run(_env(EVALGENT_OBS_API_KEY=bad))
    assert _check(result, "key").status == "fail"
    assert bad not in result.report() + result.to_json()


def test_old_key_refused(httpx_mock: HTTPXMock) -> None:
    """An old evg_ key: the SDK-key message, and nothing sent."""
    result = _run(_env(EVALGENT_OBS_API_KEY=OLD_KEY))
    key = _check(result, "key")
    assert key.status == "fail"
    assert key.message == (
        "EVALGENT_OBS_API_KEY isn't an Evalgent SDK key (they start with ev_). Create one in "
        "Settings \u203a API keys, and upgrade the evalgent package if you have an older key."
    )
    assert OLD_KEY not in result.report() + result.to_json()
    assert _check(result, "connection").status == "skip"
    assert httpx_mock.get_requests() == []


@pytest.mark.parametrize(
    ("status", "code", "said"),
    [
        (403, "insufficient_scope", "isn't an SDK key"),
        (403, "wrong_key_type", "isn't an SDK key"),
        (403, "forbidden", "SDK key"),
        (401, "invalid_api_key", "copy it again"),
        (401, "api_key_invalid", "copy it again"),
        (401, "HTTP 401", "copy it again"),
    ],
)
def test_wrong_kind_of_key_from_evalgents_answer(
    httpx_mock: HTTPXMock, status: int, code: str, said: str
) -> None:
    """The key's text no longer says its kind: Evalgent's 401/403 does, said plainly."""
    body = {"error": {"code": code, "message": "no"}} if not code.startswith("HTTP") else {}
    httpx_mock.add_response(status_code=status, json=body)
    result = _run(_env())
    connection = _check(result, "connection")
    assert connection.status == "fail"
    assert connection.fix is not None
    assert said in connection.fix
    assert "Settings \u203a API keys" in connection.fix
    _no_key_anywhere(result)


def test_default_address(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url=f"https://ingest.evalgent.com/v1/agents/{AGENT}/started",
        status_code=202,
        json={"status": "received"},
    )
    result = _run(_env(EVALGENT_INGEST_URL=""))
    assert result.ok
    assert result.ingest_url == "https://ingest.evalgent.com"
    assert "default" in _check(result, "address").message


def test_http_to_remote_host_fails(httpx_mock: HTTPXMock) -> None:
    result = _run(_env(EVALGENT_INGEST_URL="http://ingest.example.com"))
    address = _check(result, "address")
    assert address.status == "fail"
    assert "https" in address.message
    assert not result.ok
    assert httpx_mock.get_requests() == []


def test_http_to_localhost_passes(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(status_code=202, json={"status": "received"})
    result = _run(_env(EVALGENT_INGEST_URL="http://localhost:8080"))
    assert _check(result, "address").status == "pass"
    assert result.ok


def test_unreachable(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_exception(httpx.ConnectError("refused"))
    result = _run(_env())
    assert not result.ok
    assert _check(result, "connection").status == "fail"
    assert "couldn't reach" in _check(result, "connection").message
    assert _check(result, "agent_id").status == "skip"
    assert len(httpx_mock.get_requests()) == 1  # never retried


def test_timeout(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_exception(httpx.ReadTimeout("slow"))
    result = _run(_env())
    assert "in time" in _check(result, "connection").message
    assert len(httpx_mock.get_requests()) == 1


def test_timeouts_are_short() -> None:
    timeout = _verify._TIMEOUT  # pyright: ignore[reportPrivateUsage]
    phases = (timeout.connect, timeout.read, timeout.write)
    assert timeout.connect == 5.0
    assert all(p is not None and p <= 15.0 for p in phases)


@pytest.mark.parametrize("code", ["invalid_api_key", "api_key_revoked", "region_mismatch"])
def test_key_refused(httpx_mock: HTTPXMock, code: str) -> None:
    status = 403 if code == "region_mismatch" else 401
    httpx_mock.add_response(status_code=status, json={"error": {"code": code, "message": "no"}})
    result = _run(_env())
    connection = _check(result, "connection")
    assert connection.status == "fail"
    assert code in connection.message
    assert connection.fix
    assert _check(result, "agent_id").status == "skip"
    assert not result.ok
    _no_key_anywhere(result)


def test_unknown_agent(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(status_code=202, json={"status": "not_onboarded"})
    result = _run(_env())
    assert _check(result, "connection").status == "pass"
    agent = _check(result, "agent_id")
    assert agent.status == "fail"
    assert agent.fix is not None
    assert "add the agent with this ID in Evalgent" in agent.fix
    assert result.agent_status == "not_onboarded"
    assert not result.ok


def test_archived_agent(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(status_code=202, json={"status": "archived"})
    result = _run(_env())
    assert "archived" in _check(result, "agent_id").message
    assert not result.ok


def test_key_tied_to_another_agent(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        status_code=403, json={"error": {"code": "agent_not_allowed", "message": "no"}}
    )
    result = _run(_env())
    assert _check(result, "connection").status == "pass"
    assert "another agent" in _check(result, "agent_id").message
    assert not result.ok


def test_server_error_not_retried(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(status_code=503)
    result = _run(_env())
    assert _check(result, "connection").status == "fail"
    assert "503" in _check(result, "connection").message
    assert len(httpx_mock.get_requests()) == 1


def test_no_agent_id_fails_loudly(httpx_mock: HTTPXMock) -> None:
    result = _run(_env(EVALGENT_AGENT_ID=""))
    agent = _check(result, "agent_id")
    assert agent.status == "fail"
    assert "'bot'" in agent.message  # the program's name it would use
    assert agent.fix is not None
    assert "EVALGENT_AGENT_ID" in agent.fix
    assert result.agent_id_source == "program"
    assert not result.ok
    assert httpx_mock.get_requests() == []  # no sighting under the program's name


def test_agent_id_from_service_name(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url=f"{REMOTE}/v1/agents/front-desk/started",
        status_code=202,
        json={"status": "received"},
    )
    result = _run(_env(EVALGENT_AGENT_ID="", OTEL_SERVICE_NAME="Front Desk"))
    assert result.ok
    assert result.agent_id == "front-desk"
    assert "OTEL_SERVICE_NAME" in _check(result, "agent_id").message


def test_malformed_agent_id() -> None:
    result = _run(_env(EVALGENT_AGENT_ID="has spaces"))
    assert _check(result, "agent_id").status == "fail"


def test_agent_id_argument_wins(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url=f"{REMOTE}/v1/agents/other/started", status_code=202, json={"status": "received"}
    )
    assert _run(_env(), agent_id="other").ok


@pytest.mark.parametrize(
    ("installed", "status", "framework"),
    [
        ({"pipecat-ai": "1.12.0"}, "pass", "pipecat"),
        ({"pipecat-ai": "0.0.60"}, "pass", "pipecat"),  # in part
        ({"pipecat-ai": "0.0.40"}, "fail", "pipecat"),
        ({"livekit-agents": "1.8.6"}, "pass", "livekit"),
        ({"livekit-agents": "1.1.0"}, "fail", "livekit"),
        ({"livekit-agents": "2.0.0"}, "fail", "livekit"),
        ({}, "fail", None),
    ],
)
def test_framework(
    httpx_mock: HTTPXMock, installed: dict[str, str], status: str, framework: str | None
) -> None:
    httpx_mock.add_response(status_code=202, json={"status": "received"}, is_optional=True)
    result = _run(_env(), installed=installed.get)
    check = _check(result, "framework")
    assert check.status == status
    assert result.framework == framework
    assert result.ok is (status == "pass")
    if installed.get("pipecat-ai") == "0.0.60":
        assert "in part" in check.message


def test_version_parse() -> None:
    parse = _verify._parse  # pyright: ignore[reportPrivateUsage]
    assert parse("1.8.6") == (1, 8, 6)
    assert parse("0.0.68.dev1") == (0, 0, 68)
    assert parse("1.0rc1") == (1, 0)


def test_json_shape(
    httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, value in _env().items():
        monkeypatch.setenv(name, value)
    # The dev environment's own Pipecat and LiveKit Agents are found.
    httpx_mock.add_response(status_code=202, json={"status": "not_onboarded"})
    assert cli.main(["verify", "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {
        "ok", "checks", "sdk_version", "agent_id", "agent_id_source", "ingest_url", "framework",
        "framework_version", "agent_status",
    }  # fmt: skip
    assert out["ok"] is False
    assert [c["name"] for c in out["checks"]] == [
        "switches", "key", "address", "connection", "agent_id", "framework",
    ]  # fmt: skip
    for check in out["checks"]:
        assert set(check) == {"name", "status", "message", "fix"}
        assert check["status"] in {"pass", "fail", "skip"}
    assert out["agent_status"] == "not_onboarded"
    assert KEY not in json.dumps(out)


def test_cli_text_and_exit_code(
    httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, value in _env().items():
        monkeypatch.setenv(name, value)
    httpx_mock.add_response(status_code=202, json={"status": "received"})
    assert cli.main(["verify"]) == 0
    out = capsys.readouterr().out
    assert "All checks passed." in out
    assert out.count("[ok]") == 6
    assert KEY not in out


def test_cli_fails_without_settings(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["verify"]) == 1
    out = capsys.readouterr().out
    assert "[FAIL] key" in out
    assert "fix:" in out


def test_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> Any:
        raise RuntimeError("unexpected")

    monkeypatch.setattr(_verify, "_connection", boom)
    result = _run(_env())
    assert _check(result, "connection").status == "fail"
    assert not result.ok


# The SDK's switches: switched off, verify says so (a fail with a fix) and sends nothing.


def test_switched_off_fails_and_sends_nothing(httpx_mock: HTTPXMock) -> None:
    result = _run(_env(EVALGENT_ENABLED="false"))
    assert not result.ok
    switches = _check(result, "switches")
    assert switches.status == "fail"
    assert "switched off" in switches.message
    assert switches.fix is not None
    assert "EVALGENT_ENABLED" in switches.fix
    assert _check(result, "connection").status == "skip"
    assert _check(result, "key").status == "pass"  # the rest is still checked
    assert httpx_mock.get_requests() == []
    assert "fix:" in result.report()


@pytest.mark.parametrize(
    "extra",
    [
        {"EVALGENT_ENABLED": "maybe"},
        {"EVALGENT_CAPTURE_CONTENT": "sometimes"},
        {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "x"},
        {"EVALGENT_TRACE": "2"},
        {"EVALGENT_DEFER_UPLOAD": "later"},
        {"EVALGENT_DEFER_TIMEOUT_S": "soon"},
        {"EVALGENT_DEFER_TIMEOUT_S": "99999"},
    ],
)
def test_malformed_switch_fails_with_a_fix(httpx_mock: HTTPXMock, extra: dict[str, str]) -> None:
    result = _run(_env(**extra))
    switches = _check(result, "switches")
    assert switches.status == "fail"
    assert switches.fix
    assert next(iter(extra)) in switches.message
    assert _check(result, "connection").status == "skip"
    assert httpx_mock.get_requests() == []


def test_privacy_switches_dont_change_verify(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url=STARTED, method="POST", status_code=202, json={"status": "received"}
    )
    result = _run(
        _env(
            EVALGENT_ENABLED="true",
            EVALGENT_CAPTURE_CONTENT="false",
            EVALGENT_TRACE="off",
            EVALGENT_DEFER_UPLOAD="yes",
            EVALGENT_DEFER_TIMEOUT_S="60",
        )
    )
    assert result.ok
    assert _check(result, "switches").message == "on"


def test_verify_sends_no_content(httpx_mock: HTTPXMock) -> None:
    """With content capture off, verify's one request is still only the start-up signal: no
    prompt, tools, transcript or audio for capture_content or a redact hook to act on."""
    httpx_mock.add_response(
        url=STARTED, method="POST", status_code=202, json={"status": "received"}
    )
    result = _run(_env(EVALGENT_CAPTURE_CONTENT="false"))
    assert result.ok
    body = json.dumps(json.loads(httpx_mock.get_requests()[-1].content))
    for word in ("prompt", "tools", "transcript", "audio"):
        assert word not in body


def test_agent_id_says_where_it_came_from(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url=STARTED, method="POST", status_code=202, json={"status": "received"}
    )
    from_env = _run(_env())
    assert "(from EVALGENT_AGENT_ID)" in _check(from_env, "agent_id").message
    httpx_mock.add_response(
        url=STARTED, method="POST", status_code=202, json={"status": "received"}
    )
    from_flag = _run(_env(EVALGENT_AGENT_ID=""), agent_id=AGENT)
    assert "(from --agent-id)" in _check(from_flag, "agent_id").message
    assert "the settings" not in from_flag.report()

"""The SDK's settings: from init()'s arguments, else the environment; a
missing or malformed one leaves the agent as it was."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import pytest
from opentelemetry import trace
from opentelemetry.trace import ProxyTracerProvider
from pipecat.pipeline.worker import PipelineWorker

import evalgent
from evalgent import _config, _pipecat
from evalgent._config import INGEST_URLS, Config, ConfigError, environment_of, load
from support import AGENT, INGEST, KEY, REPO


def test_config_from_the_environment(settings: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVALGENT_BUILD", "v14")
    monkeypatch.setenv("EVALGENT_ENVIRONMENT", "staging")
    monkeypatch.setenv("EVALGENT_END_WAIT_S", "2.5")
    config = load()
    assert (config.api_key, config.agent_id, config.ingest_url) == (KEY, AGENT, INGEST)
    assert (config.build, config.environment) == ("v14", "staging")
    assert (config.record, config.announce, config.prompt_template) == (True, True, None)
    assert config.end_wait_s == 2.5


def test_config_arguments_win_over_the_environment(settings: None) -> None:
    other = "ev_" + "c" * 16 + "d" * 32
    config = load(
        api_key=other,
        agent_id="admissions-bot",
        ingest_url="https://ingest.in.example.com/",
        build="2026.10.17",
        environment="production",
        record=False,
        announce=False,
        prompt_template="You help {caller_name} book a visit.",
        end_wait_s=0,
    )
    assert config.api_key == other
    assert config.agent_id == "admissions-bot"
    assert config.ingest_url == "https://ingest.in.example.com"  # no trailing slash
    assert (config.build, config.environment) == ("2026.10.17", "production")
    assert (config.record, config.announce) == (False, False)
    assert config.prompt_template == "You help {caller_name} book a visit."
    assert config.end_wait_s == 0
    assert "caller_name" not in repr(config)


def test_config_end_wait_defaults_to_five_seconds(settings: None) -> None:
    assert load().end_wait_s == 5.0


def test_config_build_falls_back_to_service_version(
    settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert load().build is None
    monkeypatch.setenv("SERVICE_VERSION", "1.4.2")
    assert load().build == "1.4.2"
    monkeypatch.setenv("EVALGENT_BUILD", "v15")
    assert load().build == "v15"


@pytest.mark.parametrize(
    ("evalgent", "pipecat", "expected"),
    [
        (None, None, "production"),
        (None, "development", "staging"),
        (None, "staging", "staging"),
        (None, "prod-eu", "production"),
        ("live", "development", "production"),
        ("staging", "production", "staging"),
    ],
)
def test_config_environment_honours_pipecats(
    settings: None,
    monkeypatch: pytest.MonkeyPatch,
    evalgent: str | None,
    pipecat: str | None,
    expected: str,
) -> None:
    if evalgent:
        monkeypatch.setenv("EVALGENT_ENVIRONMENT", evalgent)
    if pipecat:
        monkeypatch.setenv("ENVIRONMENT", pipecat)  # Pipecat's own
    assert load().environment == expected


def test_config_environment_names_as_the_server_reads_them() -> None:
    """Prod, prd or live first is production; any other name staging."""
    names = (None, "", "PROD", "prd1", "Live", "dev", "qa")
    assert [environment_of(n) for n in names] == ["production"] * 5 + ["staging"] * 2


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("EVALGENT_OBS_API_KEY", ""),
        ("EVALGENT_OBS_API_KEY", "sk-not-ours"),
        ("EVALGENT_OBS_API_KEY", "evg_us_xyz_abc_def"),
        ("EVALGENT_OBS_API_KEY", "evg_us_ing_" + "a" * 16 + "_" + "b" * 32),  # an old key
        ("EVALGENT_OBS_API_KEY", "ev_" + "a" * 47),  # one short
        ("EVALGENT_OBS_API_KEY", "ev_" + "a" * 49),  # one long
        ("EVALGENT_OBS_API_KEY", "ev_" + "A" * 48),  # base32 is lowercase here
        ("EVALGENT_OBS_API_KEY", "ev_" + "a" * 16 + "_" + "b" * 32),  # no separator
        ("EVALGENT_OBS_API_KEY", "ev_" + "1" * 48),  # 0, 1, 8, 9 aren't base32
        ("EVALGENT_AGENT_ID", "Admissions Bot"),
        ("EVALGENT_AGENT_ID", "-x"),  # a single "x" is an ID now
        ("EVALGENT_INGEST_URL", "ingest.example.com"),
        ("EVALGENT_INGEST_URL", "ftp://ingest.example.com"),
        ("EVALGENT_INGEST_URL", "http://ingest.example.com"),  # the key in clear: https only
        ("EVALGENT_INGEST_URL", "http://ingest.test"),
        ("EVALGENT_INGEST_URL", "http://ingest:8090"),
        ("EVALGENT_INGEST_URL", "https://ingest.example.com/?x=1"),
        ("EVALGENT_INGEST_URL", "https://ingest.example.com:99999"),
        ("EVALGENT_BUILD", "v" * 65),
        ("EVALGENT_END_WAIT_S", "soon"),
        ("EVALGENT_END_WAIT_S", "-1"),
    ],
)
def test_config_bad_setting_refused(
    settings: None, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    if not value:
        monkeypatch.delenv(name)
    with pytest.raises(ConfigError) as caught:
        load()
    assert KEY not in str(caught.value)


OLD_KEY = "evg_us_ing_" + "a" * 16 + "_" + "b" * 32
WANTED = (
    "EVALGENT_OBS_API_KEY isn't an Evalgent SDK key (they start with ev_). Create one in "
    "Settings \u203a API keys, and upgrade the evalgent package if you have an older key."
)


@pytest.mark.parametrize("value", ["", "sk-not-ours", OLD_KEY, "evg_us_mgt_" + "a" * 48])
def test_config_not_an_sdk_key_said_plainly(
    settings: None, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """Missing, someone else's or an old evg_ key: one message, what to do, never the value."""
    if value:
        monkeypatch.setenv("EVALGENT_OBS_API_KEY", value)
    else:
        monkeypatch.delenv("EVALGENT_OBS_API_KEY")
    with pytest.raises(ConfigError) as caught:
        load()
    assert str(caught.value) == WANTED
    assert not value or value not in str(caught.value)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8090",
        "http://127.0.0.1:8090",
        "http://[::1]:8090",
        "http://ingest.localhost:8090",
        "https://ingest.us.example.com",
    ],
)
def test_config_http_only_for_localhost(settings: None, url: str) -> None:
    assert load(ingest_url=url).ingest_url == url


def test_config_record_must_be_a_bool_or_a_function(settings: None) -> None:
    with pytest.raises(ConfigError):
        load(record="yes")  # pyright: ignore[reportArgumentType]
    assert callable(load(record=lambda _call: True).record)


def test_config_key_never_printed(settings: None) -> None:
    assert KEY not in repr(load())


@pytest.mark.parametrize("missing", ["EVALGENT_OBS_API_KEY"])
def test_init_bad_setting_leaves_the_agent_as_it_was(
    settings: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    missing: str,
) -> None:
    monkeypatch.delenv(missing)
    before = vars(PipelineWorker)["__init__"]
    get_tracer = trace.get_tracer
    with caplog.at_level(logging.ERROR, logger="evalgent"):
        assert evalgent.init() is False
    assert vars(PipelineWorker)["__init__"] is before
    assert trace.get_tracer is get_tracer
    assert isinstance(trace.get_tracer_provider(), ProxyTracerProvider)  # no provider set
    # The SDK's own: an earlier test's leftover asyncio task may log as it's collected.
    errors = [r for r in caplog.records if r.levelno == logging.ERROR and r.name == "evalgent"]
    assert len(errors) == 1
    assert missing in errors[0].getMessage()
    assert KEY not in caplog.text
    assert evalgent.flush() is True  # off: nothing to wait for


def test_init_touches_no_opentelemetry_until_a_call(settings: None) -> None:
    """A client setting up OpenTelemetry after init() keeps its own."""
    get_tracer = trace.get_tracer
    assert evalgent.init() is True
    assert isinstance(trace.get_tracer_provider(), ProxyTracerProvider)
    assert trace.get_tracer is get_tracer


def test_init_twice_is_once(settings: None) -> None:
    assert evalgent.init() is True
    wrapped = vars(PipelineWorker)["__init__"]
    assert evalgent.init(agent_id="another-agent") is True
    assert vars(PipelineWorker)["__init__"] is wrapped


def test_init_false_when_the_pipecat_hook_fails(
    settings: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No half-on state."""

    def broken(_observed: object) -> None:
        raise RuntimeError("an incompatible Pipecat")

    monkeypatch.setattr(_pipecat, "install", broken)
    with caplog.at_level(logging.ERROR, logger="evalgent"):
        assert evalgent.init() is False
    assert evalgent._state is None  # pyright: ignore[reportPrivateUsage]
    assert "Pipecat" in caplog.text


def test_init_removes_day_old_recordings(settings: None, tmp_path: Path) -> None:
    """What a killed process left behind; today's files (a call in progress) stay."""
    old_wav, old_ogg = tmp_path / "evalgent-a1.wav", tmp_path / "evalgent-b2.ogg"
    fresh, other = tmp_path / "evalgent-c3.wav", tmp_path / "someone-else.wav"
    for path in (old_wav, old_ogg, fresh, other):
        path.write_bytes(b"RIFF")
    two_days_ago = time.time() - 2 * 24 * 3600
    for path in (old_wav, old_ogg, other):
        os.utime(path, (two_days_ago, two_days_ago))
    assert evalgent.init() is True
    assert sorted(p.name for p in tmp_path.iterdir()) == ["evalgent-c3.wav", "someone-else.wav"]


@pytest.mark.serial
async def test_record_function_asked_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    async def consented(call_id: str) -> bool:
        asked.append(call_id)
        return call_id == "yes"

    def broken(_call_id: str) -> bool:
        raise RuntimeError("the client's bug")

    async def silent(_call_id: str) -> bool:
        import asyncio

        await asyncio.sleep(60)
        return True

    config = Config(api_key=KEY, agent_id=AGENT, ingest_url=INGEST, record=consented)
    assert await config.records("yes") is True
    assert await config.records("no") is False
    assert asked == ["yes", "no"]
    assert await Config(KEY, AGENT, INGEST, record=broken).records("x") is False
    monkeypatch.setattr(_config, "RECORD_TIMEOUT_S", 0.05)
    started = time.monotonic()
    assert await Config(KEY, AGENT, INGEST, record=silent).records("x") is False
    assert time.monotonic() - started < 1


# ----------------------------------------------------------------------------- the address
# An SDK key names no region: the default region's ingest address, unless EVALGENT_INGEST_URL or
# ingest_url= gives another (another region, local runs, self-hosted).


def test_config_ingest_url_is_the_default_regions(
    settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No address given: the us region's, Evalgent's region config's
    (tests/fixtures/sdk/ingest_urls.json, which Evalgent's server checks its region
    config against)."""
    monkeypatch.delenv("EVALGENT_INGEST_URL")
    vectors = json.loads(
        (REPO / "tests" / "fixtures" / "sdk" / "ingest_urls.json").read_text(encoding="utf-8")
    )
    assert dict(INGEST_URLS) == vectors["regions"]
    assert load().ingest_url == vectors["regions"]["us"].rstrip("/")


def test_config_ingest_url_override_wins(settings: None) -> None:
    """EVALGENT_INGEST_URL, then ingest_url=, win over the default address (another region,
    local runs, self-hosted)."""
    assert load().ingest_url == INGEST  # the settings fixture's EVALGENT_INGEST_URL
    assert load(ingest_url="http://ingest.localhost:8090").ingest_url == (
        "http://ingest.localhost:8090"
    )
    assert load(ingest_url="https://ingest.eu.example.com").ingest_url == (
        "https://ingest.eu.example.com"
    )


def test_init_old_key_leaves_the_agent_as_it_was(
    settings: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An old evg_ key: the SDK-key message, and the agent left as it was (init() is False)."""
    monkeypatch.setenv("EVALGENT_OBS_API_KEY", OLD_KEY)
    before = vars(PipelineWorker)["__init__"]
    with caplog.at_level(logging.ERROR, logger="evalgent"):
        assert evalgent.init() is False
    assert vars(PipelineWorker)["__init__"] is before
    assert "isn't an Evalgent SDK key (they start with ev_)" in caplog.text
    assert OLD_KEY not in caplog.text

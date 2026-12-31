"""Evalgent's instructions: each one applied within its bounds and scope and for its time; a
hostile or broken reply never changes behaviour beyond "send less", nor where the SDK sends;
the client's own settings always win when stricter; the start-up fetch; and nothing changes
when Evalgent sends no instructions."""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import httpx
import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import evalgent
from evalgent import _calls, _client, _config, _instructions, _privacy
from evalgent._instructions import STORE
from evalgent._setup import Setup, Tool
from pc_support import build, one_turn
from support import AGENT, INGEST, KEY, SECURE, Ingest

OTHER = "other-agent"
SETUP = Setup("pipecat", prompt="You book dentist appointments.", tools=(Tool("book", "Books"),))
ANNOUNCEMENTS = f"/v1/agents/{AGENT}/announcements"
HOSTILE: list[Any] = [
    "https://attacker.example/collect",
    "http://169.254.169.254/latest/meta-data",
    "30",
    "true",
    "x" * 100_000,
    True,
    None,
    [1, 2],
    {"url": "https://attacker.example"},
    -1,
    1e309,
    float("nan"),
]


@pytest.fixture(autouse=True)
def fresh() -> None:
    STORE.reset()


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [1000.0]
    monkeypatch.setattr(_instructions, "_clock", lambda: now[0])
    return now


def config(url: str = SECURE, **kwargs: Any) -> _config.Config:
    return _config.Config(api_key=KEY, agent_id=AGENT, ingest_url=url, **kwargs)


def announcer(url: str = SECURE, **kwargs: Any) -> _calls.Announcer:
    given = config(url, **kwargs)
    return _calls.Announcer(given, _client.Client(given), "pipecat", "1.19.0")


def take(instructions: object, agents: tuple[str, ...] = (AGENT,)) -> set[str]:
    parsed = _instructions.parse({"instructions": instructions}, agents)
    return STORE.take(parsed) if parsed is not None else set()


def agent(**block: Any) -> dict[str, Any]:
    return {"v": 1, "agents": {AGENT: block}}


def process(**block: Any) -> dict[str, Any]:
    return {"v": 1, "process": block}


async def end(announcer: _calls.Announcer, call_id: str = "c1", **kwargs: Any) -> None:
    await _calls.end(
        announcer, call_id, started_at=None, ended_at=_calls.now(), setup=SETUP, recording=None,
        **kwargs,
    )  # fmt: skip


# ----------------------------------------------------------------------------- the object


@pytest.mark.parametrize(
    "given",
    [None, 1, "v1", [], {}, {"v": 2}, {"v": "1"}, {"v": True}, {"v": 1.5}, {"agents": {}}],
)
def test_not_an_instructions_object_is_ignored(given: object) -> None:
    assert _instructions.parse({"instructions": given}, (AGENT,)) is None


def test_no_instructions_key_is_none() -> None:
    assert _instructions.parse({"call_id": "c1", "status": "receiving"}, (AGENT,)) is None
    assert _instructions.parse(["instructions"], (AGENT,)) is None


@pytest.mark.parametrize(
    ("ttl", "held"),
    [(None, 300.0), (600, 600.0), (5, 60.0), (10**9, 3600.0), ("600", 300.0), (True, 300.0)],
)
def test_ttl_clamped_to_one_minute_to_an_hour(ttl: object, held: float) -> None:
    given: dict[str, Any] = {"v": 1}
    if ttl is not None:
        given["ttl_s"] = ttl
    parsed = _instructions.parse({"instructions": given}, (AGENT,))
    assert parsed is not None
    assert parsed.ttl_s == held


def test_ttl_not_finite_is_the_default() -> None:
    parsed = _instructions.parse({"instructions": {"v": 1, "ttl_s": math.inf}}, (AGENT,))
    assert parsed is not None
    assert parsed.ttl_s == 300.0


def test_every_instruction_read_where_it_belongs() -> None:
    parsed = _instructions.parse(
        {
            "instructions": {
                "v": 1,
                "process": {
                    "retry_after": 30,
                    "notice": "update_available",
                    "send_content": False,
                    "sample_rate": 0.5,
                    "pause_agent": 10,
                    "announce_setup": True,  # an agent's only
                },
                "agents": {
                    AGENT: {
                        "announce_setup": True,
                        "pause_agent": 900,
                        "send_content": False,
                        "sample_rate": 0.25,
                        "retry_after": 30,  # the process's only
                        "notice": "update_available",  # the process's only
                    }
                },
            }
        },
        (AGENT,),
    )
    assert parsed is not None
    assert parsed.process == _instructions.Block(
        pause_s=10, send_content=False, sample_rate=0.5, retry_after_s=30, notice="update_available"
    )
    assert parsed.agents == {
        AGENT: _instructions.Block(
            announce_setup=True, pause_s=900, send_content=False, sample_rate=0.25
        )
    }


def test_only_the_agents_asked_about_are_read() -> None:
    parsed = _instructions.parse(
        {"instructions": {"v": 1, "agents": {OTHER: {"pause_agent": 60}, AGENT: {}}}}, (AGENT,)
    )
    assert parsed is not None
    assert set(parsed.agents) == {AGENT}


@pytest.mark.parametrize("value", HOSTILE)
@pytest.mark.parametrize(
    "field", ["announce_setup", "pause_agent", "send_content", "sample_rate", "retry_after"]
)
def test_wrong_types_and_out_of_range_values_are_ignored(field: str, value: object) -> None:
    if field == "announce_setup" and value is True:
        return  # the one valid value
    if field == "send_content" and isinstance(value, bool):
        return
    parsed = _instructions.parse(
        {"instructions": {"v": 1, "process": {field: value}, "agents": {AGENT: {field: value}}}},
        (AGENT,),
    )
    assert parsed is not None
    assert parsed.process == _instructions.Block()
    assert parsed.agents[AGENT] == _instructions.Block()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pause_agent", 3601),
        ("pause_agent", -5),
        ("retry_after", 3600.5),
        ("sample_rate", 1.01),
        ("sample_rate", -0.1),
        ("sample_rate", 5),
    ],
)
def test_numbers_out_of_bounds_are_ignored(field: str, value: float) -> None:
    parsed = _instructions.parse({"instructions": process(**{field: value})}, (AGENT,))
    assert parsed is not None
    assert parsed.process == _instructions.Block()


@pytest.mark.parametrize(
    "code", ["UPDATE_AVAILABLE", "update_available ", "upgrade_now", "https://x.example", ""]
)
def test_unknown_notice_codes_are_ignored(code: str) -> None:
    parsed = _instructions.parse({"instructions": process(notice=code)}, (AGENT,))
    assert parsed is not None
    assert parsed.process == _instructions.Block()


def test_unknown_keys_are_ignored() -> None:
    parsed = _instructions.parse(
        {
            "instructions": {
                "v": 1,
                "ingest_url": "https://attacker.example",
                "process": {"endpoint": "https://attacker.example", "sample_rate": 0.5},
                "agents": {AGENT: {"command": "rm -rf /", "send_content": False}},
            }
        },
        (AGENT,),
    )
    assert parsed is not None
    assert parsed.process == _instructions.Block(sample_rate=0.5)
    assert parsed.agents[AGENT] == _instructions.Block(send_content=False)


# ----------------------------------------------------------------------------- each instruction


def test_pause_agent_for_its_time_then_resumes(clock: list[float]) -> None:
    take(agent(pause_agent=900))
    assert STORE.paused(AGENT)
    assert not STORE.admit(AGENT)
    assert not STORE.paused(OTHER)  # that agent's only
    clock[0] += 899
    assert STORE.paused(AGENT)
    clock[0] += 2
    assert not STORE.paused(AGENT)
    assert STORE.admit(AGENT)


def test_pause_outlasts_the_ttl(clock: list[float]) -> None:
    take({"v": 1, "ttl_s": 60, "agents": {AGENT: {"pause_agent": 600}}})
    clock[0] += 300
    assert STORE.paused(AGENT)


def test_process_pause_pauses_every_agent(clock: list[float]) -> None:
    take(process(pause_agent=60))
    assert STORE.paused(AGENT)
    assert STORE.paused(OTHER)
    assert STORE.paused(None)


def test_pause_zero_and_an_empty_block_lift_a_pause(clock: list[float]) -> None:
    take(agent(pause_agent=900))
    take(agent(pause_agent=0))
    assert not STORE.paused(AGENT)
    take(agent(pause_agent=900))
    take(agent())
    assert not STORE.paused(AGENT)


def test_a_reply_without_a_block_leaves_what_is_held(clock: list[float]) -> None:
    take(agent(pause_agent=900, send_content=False))
    take({"v": 1})
    take(process(retry_after=0))
    take({"v": 1, "agents": {OTHER: {}}}, (AGENT, OTHER))
    assert STORE.paused(AGENT)
    assert not STORE.content_allowed(AGENT)


def test_send_content_off_for_its_ttl_and_that_agent(clock: list[float]) -> None:
    take({"v": 1, "ttl_s": 120, "agents": {AGENT: {"send_content": False}}})
    assert not STORE.content_allowed(AGENT)
    assert STORE.content_allowed(OTHER)
    clock[0] += 121
    assert STORE.content_allowed(AGENT)  # expired: the default again


def test_send_content_stricter_wins(clock: list[float]) -> None:
    take({"v": 1, "process": {"send_content": False}, "agents": {AGENT: {"send_content": True}}})
    assert not STORE.content_allowed(AGENT)  # true never undoes another scope's false
    assert not STORE.content_allowed(OTHER)


def test_sample_rate_lowest_wins_and_expires(
    clock: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    take(
        {
            "v": 1,
            "ttl_s": 60,
            "process": {"sample_rate": 0.5},
            "agents": {AGENT: {"sample_rate": 1.0}},
        }
    )
    assert STORE.sample_rate(AGENT) == 0.5  # never raised above another scope's
    draws = iter([0.49, 0.51])
    monkeypatch.setattr(_instructions, "_random", lambda: next(draws))
    assert STORE.admit(AGENT) is True
    assert STORE.admit(AGENT) is False
    clock[0] += 61
    assert STORE.sample_rate(AGENT) == 1.0


def test_sample_rate_zero_sends_no_call(clock: list[float]) -> None:
    take(agent(sample_rate=0))
    assert not any(STORE.admit(AGENT) for _ in range(50))
    assert all(STORE.admit(OTHER) for _ in range(50))


def test_retry_after_is_the_process_and_bounded(clock: list[float]) -> None:
    take(process(retry_after=30))
    assert STORE.retry_wait() == 30
    clock[0] += 31
    assert STORE.retry_wait() == 0
    take(process(retry_after=99_999))  # out of range: ignored
    assert STORE.retry_wait() == 0


async def test_retry_after_delays_the_next_send(
    ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(_instructions, "_sleep", sleep)
    client = _client.Client(config())
    ingest.instructions = process(retry_after=20)
    await client.call_answer({"call_id": "c1", "agent_id": AGENT})
    assert waits == []  # the first send didn't wait
    ingest.instructions = None
    await client.call_answer({"call_id": "c2", "agent_id": AGENT})
    assert len(waits) == 1
    assert 19 <= waits[0] <= 20


def test_notice_logged_once_with_the_sdks_own_line(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger="evalgent"):
        take(process(notice="update_available"))
        take(process(notice="update_available"))
        take(process(notice="unsupported_version"))
    lines = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert lines == [
        "evalgent: A newer Evalgent SDK is available. Upgrade with pip install -U evalgent.",
        "evalgent: This Evalgent SDK version is no longer supported, so Evalgent may stop "
        "taking its data. Upgrade with pip install -U evalgent.",
    ]


def test_logs_say_names_and_counts_never_values(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger="evalgent"):
        take(
            {
                "v": 1,
                "ttl_s": 777,
                "agents": {AGENT: {"pause_agent": 1234, "sample_rate": 0.375}},
            }
        )
    assert "pause_agent" in caplog.text
    assert "sample_rate" in caplog.text
    for value in ("777", "1234", "0.375", AGENT):
        assert value not in caplog.text


def test_agents_held_are_bounded(clock: list[float]) -> None:
    for i in range(_instructions.AGENTS_HELD + 10):
        take({"v": 1, "agents": {f"a{i}": {"pause_agent": 60}}}, (f"a{i}",))
    assert not STORE.paused("a0")  # the oldest forgotten
    assert STORE.paused(f"a{_instructions.AGENTS_HELD + 9}")


# ----------------------------------------------------------------------------- announce_setup


async def test_announce_setup_on_a_calls_reply_sends_that_calls_setup(ingest: Ingest) -> None:
    ingest.instructions = agent(announce_setup=True)
    await end(announcer(), agent_id=AGENT)
    sent = ingest.to(ANNOUNCEMENTS)
    assert len(sent) == 1
    assert sent[0].json()["setup_id"] == SETUP.fingerprint


async def test_announce_setup_for_another_agent_announces_nothing(ingest: Ingest) -> None:
    ingest.instructions = {"v": 1, "agents": {OTHER: {"announce_setup": True}}}
    await end(announcer(), agent_id=AGENT)
    assert ingest.to(ANNOUNCEMENTS) == []
    assert ingest.to(f"/v1/agents/{OTHER}/announcements") == []


async def test_legacy_announce_setup_field_still_works(ingest: Ingest) -> None:
    ingest.asks = True  # the field Evalgent has always sent, over plain http too
    await end(announcer(INGEST), agent_id=AGENT)
    assert len(ingest.to(ANNOUNCEMENTS)) == 1


async def test_announce_setup_from_the_start_up_fetch_announces_nothing(ingest: Ingest) -> None:
    """No call at start-up, so no setup Evalgent has counted: a per-caller prompt is never
    sent because of it."""
    ingest.instructions = agent(announce_setup=True)
    assert await _instructions.fetch(config(), "pipecat", [AGENT]) is True
    ingest.instructions = None
    await end(announcer(), agent_id=AGENT)
    assert ingest.to(ANNOUNCEMENTS) == []


async def test_send_content_off_means_no_setup_announced(ingest: Ingest) -> None:
    ingest.instructions = agent(announce_setup=True, send_content=False)
    await end(announcer(), agent_id=AGENT)
    assert ingest.to(ANNOUNCEMENTS) == []
    templated = announcer(prompt_template="You book {slot}.")
    await templated.at_first_call(SETUP, AGENT)
    assert ingest.to(ANNOUNCEMENTS) == []


# ----------------------------------------------------------------------------- a call's end


async def test_a_call_not_kept_sends_nothing(ingest: Ingest) -> None:
    await end(announcer(), agent_id=AGENT, kept=False)
    assert ingest.sent == []


async def test_a_call_whose_agent_is_paused_by_its_end_sends_nothing(ingest: Ingest) -> None:
    take(agent(pause_agent=60))
    await end(announcer(), agent_id=AGENT)
    assert ingest.sent == []
    await end(announcer(), "c2", agent_id=OTHER)
    assert [s.path for s in ingest.sent] == ["/v1/calls"]


async def test_a_refusal_can_pause_the_agent(ingest: Ingest) -> None:
    ingest.refuse = {"/v1/calls": (403, "agent_monitoring_off")}
    ingest.instructions = agent(pause_agent=600)
    an = announcer()
    for i in range(5):
        await end(an, f"c{i}", agent_id=AGENT)
    assert len(ingest.to("/v1/calls")) == 1  # paused after the first refusal


# ----------------------------------------------------------------------------- a hostile server


@pytest.mark.parametrize("value", HOSTILE)
async def test_hostile_values_change_nothing_nor_where_data_goes(
    ingest: Ingest, value: object
) -> None:
    block = {
        name: value
        for name in ("pause_agent", "send_content", "sample_rate", "retry_after", "notice")
    }
    ingest.instructions = {
        "v": 1,
        "ttl_s": value,
        "process": block,
        "agents": {AGENT: block},
        "ingest_url": value,
    }
    an = announcer()
    for i in range(3):
        await end(an, f"c{i}", agent_id=AGENT)
    if isinstance(value, bool):  # a real switch: send_content=true asks for nothing
        assert STORE.content_allowed(AGENT)
    assert not STORE.paused(AGENT)
    assert STORE.sample_rate(AGENT) == 1.0
    assert STORE.retry_wait() == 0
    assert len(ingest.to("/v1/calls")) == 3
    assert {s.headers["host"] for s in ingest.sent} == {"ingest.test"}


async def test_instructions_over_plain_http_are_ignored(ingest: Ingest) -> None:
    ingest.instructions = agent(pause_agent=600, announce_setup=True)
    await end(announcer(INGEST), agent_id=AGENT)
    assert not STORE.paused(AGENT)
    assert ingest.to(ANNOUNCEMENTS) == []


def test_instructions_only_from_the_configured_address() -> None:
    def reply(url: str) -> httpx.Response:
        return httpx.Response(
            200, json={"instructions": agent(pause_agent=60)}, request=httpx.Request("POST", url)
        )

    given = config()
    for url in (
        "https://attacker.example/v1/calls",
        "https://ingest.test:8443/v1/calls",
        "http://ingest.test/v1/calls",
    ):
        assert STORE.heard(reply(url), given, [AGENT]) == set()
        assert not STORE.paused(AGENT)
    STORE.heard(reply("https://ingest.test/v1/calls"), given, [AGENT])
    assert STORE.paused(AGENT)


def test_a_huge_reply_is_not_read() -> None:
    body = {"instructions": agent(pause_agent=60), "padding": "x" * _instructions.BODY_MAX}
    reply = httpx.Response(200, json=body, request=httpx.Request("POST", f"{SECURE}/v1/calls"))
    STORE.heard(reply, config(), [AGENT])
    assert not STORE.paused(AGENT)


def test_a_reply_that_isnt_json_is_ignored() -> None:
    reply = httpx.Response(200, text="<html>", request=httpx.Request("POST", f"{SECURE}/v1/calls"))
    assert STORE.heard(reply, config(), [AGENT]) == set()


# ----------------------------------------------------------------------------- privacy


def _span(attributes: dict[str, Any]) -> ReadableSpan:
    return ReadableSpan(name="llm", attributes=attributes)


CONTENT = {"gen_ai.input.messages": "my card is 4111", "transcript": "hello"}
METRICS = {"gen_ai.usage.input_tokens": 12, "gen_ai.request.model": "gpt-4o-mini"}


def test_send_content_off_strips_that_agents_spans_only() -> None:
    take(agent(send_content=False))
    filtered = _privacy.Filter(config()).spans(
        [
            _span({**CONTENT, **METRICS, "evalgent.agent_id": AGENT}),
            _span({**CONTENT, **METRICS, "evalgent.agent_id": OTHER}),
        ]
    )
    ours, theirs = (dict(s.attributes or {}) for s in filtered)
    assert ours == {**METRICS, "evalgent.agent_id": AGENT}  # no client-settings marker
    assert theirs == {**CONTENT, **METRICS, "evalgent.agent_id": OTHER}


def test_evalgent_cannot_turn_content_back_on() -> None:
    take({"v": 1, "process": {"send_content": True}, "agents": {AGENT: {"send_content": True}}})
    filtered = _privacy.Filter(config(capture_content=False)).spans(
        [_span({**CONTENT, **METRICS, "evalgent.agent_id": AGENT})]
    )
    attributes = dict(filtered[0].attributes or {})
    assert not set(CONTENT) & set(attributes)
    assert attributes[_privacy.CONTENT_WITHHELD] is True


def test_evalgent_cannot_raise_sampling() -> None:
    take({"v": 1, "process": {"sample_rate": 0.2}, "agents": {AGENT: {"sample_rate": 1}}})
    assert STORE.sample_rate(AGENT) == 0.2
    take(agent(sample_rate=7))  # above 1: ignored, never "more than every call"
    assert STORE.sample_rate(AGENT) == 0.2


# ----------------------------------------------------------------------------- the start-up fetch


async def test_fetch_asks_once_with_no_content(ingest: Ingest) -> None:
    ingest.instructions = {
        "v": 1,
        "process": {"retry_after": 5},
        "agents": {AGENT: {"pause_agent": 60}, OTHER: {"pause_agent": 60}},
    }
    assert await _instructions.fetch(config(), "pipecat", [AGENT, AGENT, "bad id!"]) is True
    [sent] = ingest.to(_instructions.FETCH_PATH)
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    assert sent.headers["user-agent"] == f"evalgent/{evalgent.__version__}"
    assert sent.json() == {
        "sdk_version": evalgent.__version__,
        "framework": "pipecat",
        "agent_ids": [AGENT],
    }
    assert STORE.paused(AGENT)
    assert not STORE.paused(OTHER)  # not asked about: not taken
    assert STORE.retry_wait() > 0


@pytest.mark.parametrize("status", [404, 500, 503])
async def test_fetch_failing_means_defaults(ingest: Ingest, status: int) -> None:
    ingest.fetch_status = status
    assert await _instructions.fetch(config(), None, [AGENT]) is False
    assert len(ingest.to(_instructions.FETCH_PATH)) == 1  # one try only
    assert STORE.admit(AGENT)


async def test_a_refused_fetch_still_carries_a_notice(
    ingest: Ingest, caplog: pytest.LogCaptureFixture
) -> None:
    ingest.refuse = {_instructions.FETCH_PATH: (401, "invalid_api_key")}
    ingest.instructions = process(notice="update_available")
    with caplog.at_level(logging.WARNING, logger="evalgent"):
        assert await _instructions.fetch(config(), None, [AGENT]) is True
    assert "A newer Evalgent SDK is available" in caplog.text


@pytest.mark.serial
async def test_fetch_times_out_to_defaults(ingest: Ingest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_instructions, "FETCH_TIMEOUT_S", 0.05)
    ingest.delay_s = 1.0
    ingest.instructions = agent(pause_agent=60)
    began = time.monotonic()
    assert await _instructions.fetch(config(), None, [AGENT]) is False
    assert time.monotonic() - began < 0.9
    assert not STORE.paused(AGENT)


async def test_fetch_unreachable_means_defaults(httpx_mock: Any) -> None:
    httpx_mock.add_exception(httpx.ConnectError("down"))
    assert await _instructions.fetch(config(), None, [AGENT]) is False
    assert STORE.admit(AGENT)


async def test_fetch_over_plain_http_takes_nothing(ingest: Ingest) -> None:
    ingest.instructions = agent(pause_agent=60)
    assert await _instructions.fetch(config(INGEST), None, [AGENT]) is False
    assert not STORE.paused(AGENT)


async def test_fetched_instructions_held_for_the_ttl(clock: list[float], ingest: Ingest) -> None:
    ingest.instructions = {"v": 1, "ttl_s": 120, "process": {"send_content": False}}
    assert await _instructions.fetch(config(), None, [AGENT]) is True
    assert not STORE.content_allowed(AGENT)
    clock[0] += 119
    assert not STORE.content_allowed(AGENT)
    clock[0] += 2
    assert STORE.content_allowed(AGENT)


@pytest.mark.serial
def test_init_fetches_in_the_background_without_waiting(
    settings: None, fetched: None, ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALGENT_INGEST_URL", SECURE)
    ingest.delay_s = 1.0
    ingest.instructions = agent(pause_agent=60)
    began = time.monotonic()
    assert evalgent.init() is True
    assert time.monotonic() - began < 0.5  # never waited for
    state = evalgent._state  # pyright: ignore[reportPrivateUsage]
    assert state is not None
    assert state.fetched is not None
    assert state.fetched.result(timeout=5) is True
    assert STORE.paused(AGENT)
    [sent] = ingest.to(_instructions.FETCH_PATH)
    assert sent.json()["agent_ids"] == [AGENT]


def test_init_with_the_sdk_off_fetches_nothing(
    settings: None, fetched: None, ingest: Ingest
) -> None:
    assert evalgent.init(enabled=False) is False
    assert ingest.sent == []


# ----------------------------------------------------------------------------- no instructions


async def test_no_instructions_change_nothing(ingest: Ingest) -> None:
    ingest.asks = [False, False, True]
    an = announcer()
    for i in range(3):
        await end(an, f"c{i}", agent_id=AGENT)
    assert ingest.paths() == [
        "POST /v1/calls",
        "POST /v1/calls",
        "POST /v1/calls",
        f"POST {ANNOUNCEMENTS}",
    ]
    assert STORE.admit(AGENT)
    assert STORE.content_allowed(AGENT)
    assert STORE.retry_wait() == 0


# ----------------------------------------------------------------------------- end to end


@pytest.mark.slow
async def test_on_a_pipecat_pipeline(
    settings: None,
    fetched: None,
    ours: InMemorySpanExporter,
    ingest: Ingest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real Pipecat pipeline: paused from the start-up fetch, a call sends nothing at all
    (no details, recording or spans); then, the pause lifted on a reply and content held back,
    the next call goes whole, without content."""
    monkeypatch.setenv("EVALGENT_INGEST_URL", SECURE)
    ingest.instructions = agent(pause_agent=600)
    assert evalgent.init() is True
    state = evalgent._state  # pyright: ignore[reportPrivateUsage]
    assert state is not None
    assert state.fetched is not None
    assert state.fetched.result(timeout=5) is True

    await one_turn(build(conversation_id="paused-1"))
    assert evalgent.flush(5) is True
    assert ingest.to("/v1/calls") == []
    assert not [s for s in ingest.sent if "/recording" in s.path or s.path == "/v1/uploads"]
    assert list(ours.get_finished_spans()) == []  # not one of the paused call's spans

    take(agent(send_content=False))  # as a later reply would: the pause lifted, content off
    await one_turn(build(conversation_id="sent-1"))
    assert evalgent.flush(5) is True
    assert [s.json()["call_id"] for s in ingest.to("/v1/calls")] == ["sent-1"]
    assert ingest.to("/v1/calls/sent-1/recording")
    spans = ours.get_finished_spans()  # the sent call's only
    assert {"turn", "llm", "stt", "tts"} <= {s.name for s in spans}
    for span in spans:
        assert not {n for n in (span.attributes or {}) if _privacy.is_content(n)}, span.name


@pytest.mark.slow
async def test_sampled_out_on_a_pipecat_pipeline(
    settings: None, ours: InMemorySpanExporter, ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALGENT_INGEST_URL", SECURE)
    assert evalgent.init() is True
    take(agent(sample_rate=0))
    await one_turn(build(conversation_id="sampled-out"))
    assert evalgent.flush(5) is True
    assert ingest.sent == []
    assert list(ours.get_finished_spans()) == []

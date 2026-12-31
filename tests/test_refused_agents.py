"""An agent whose calls Evalgent refuses (not added yet: 403 agent_not_onboarded; Monitoring off:
403 agent_monitoring_off) still has its setup announced, when Evalgent asks for it with
``announce_setup`` on its refusal (Evalgent counts the calls, so a prompt filled in per caller
still isn't sent). The SDK no longer counts refused calls itself. The calls stay refused."""

from __future__ import annotations

import logging
from typing import Any

import pytest

import evalgent
from evalgent import _calls, _client, _config
from evalgent._setup import Service, Setup, Tool
from pc_support import build, quick
from support import AGENT, KEY, SECURE, Ingest

ANNOUNCEMENTS = f"/v1/agents/{AGENT}/announcements"
PROMPT = "You book dentist appointments."
SETUP = Setup(
    "pipecat",
    prompt=PROMPT,
    tools=(Tool("book", "Books a slot"),),
    services=(Service("llm", vendor="openai", model="gpt-4o-mini"),),
)
CODES = ["agent_not_onboarded", "agent_monitoring_off"]


def asks(agent: str = AGENT) -> dict[str, Any]:
    """Evalgent's instructions asking for an agent's setup."""
    return {"v": 1, "agents": {agent: {"announce_setup": True}}}


def _announcer(**kwargs: Any) -> _calls.Announcer:
    config = _config.Config(api_key=KEY, agent_id=AGENT, ingest_url=SECURE, **kwargs)
    return _calls.Announcer(config, _client.Client(config), "pipecat", "1.19.0")


async def _calls_end(
    announcer: _calls.Announcer, n: int, setup: Setup | None = SETUP, agent: str = AGENT
) -> None:
    for i in range(n):
        await _calls.end(
            announcer,
            f"call-{agent}-{i}",
            started_at=None,
            ended_at=_calls.now(),
            setup=setup,
            recording=None,
            agent_id=agent,
        )


@pytest.mark.parametrize("code", CODES)
async def test_refused_agent_setup_never_sent_without_being_asked(
    ingest: Ingest, code: str
) -> None:
    """The retired rule: however many refused calls run the same setup, the SDK sends nothing
    unless Evalgent asks."""
    ingest.refuse = {"/v1/calls": (403, code)}
    announcer = _announcer()
    await _calls_end(announcer, 10)
    assert ingest.to(ANNOUNCEMENTS) == []
    assert len(ingest.to("/v1/calls")) == 10


@pytest.mark.parametrize("code", CODES)
async def test_setup_announced_when_the_refusal_asks(ingest: Ingest, code: str) -> None:
    ingest.refuse = {"/v1/calls": (403, code)}
    ingest.instructions = [None, None, asks()]  # Evalgent asks at the third refused call
    announcer = _announcer()
    await _calls_end(announcer, 2)
    assert ingest.to(ANNOUNCEMENTS) == []
    await _calls_end(announcer, 5)
    assert len(ingest.to(ANNOUNCEMENTS)) == 1
    announcement = ingest.to(ANNOUNCEMENTS)[0].json()
    assert announcement["setup_id"] == SETUP.fingerprint
    assert announcement["setup"] == SETUP.as_dict()
    assert announcement["sdk_version"] == evalgent.__version__
    # The third call's details, then its setup; the calls are still sent (and refused) once.
    at = ingest.paths().index(f"POST {ANNOUNCEMENTS}")
    assert ingest.sent[at - 1].json()["call_id"] == f"call-{AGENT}-0"
    assert len(ingest.to("/v1/calls")) == 7


async def test_each_agent_asked_and_announced_on_its_own(ingest: Ingest) -> None:
    ingest.refuse = {"/v1/calls": (403, "agent_not_onboarded")}
    announcer = _announcer()
    ingest.instructions = asks("new-a")
    await _calls_end(announcer, 1, agent="new-a")
    await _calls_end(announcer, 1, agent="new-b")  # asked for new-a's only: not new-b's
    assert len(ingest.to("/v1/agents/new-a/announcements")) == 1
    assert ingest.to("/v1/agents/new-b/announcements") == []
    ingest.instructions = asks("new-b")
    await _calls_end(announcer, 1, agent="new-b")
    assert len(ingest.to("/v1/agents/new-b/announcements")) == 1


async def test_asked_again_after_sent_not_again(ingest: Ingest) -> None:
    """Sent once a process per setup, however often Evalgent asks; a changed setup is sent."""
    ingest.refuse = {"/v1/calls": (403, "agent_monitoring_off")}
    ingest.instructions = asks()
    announcer = _announcer()
    await _calls_end(announcer, 3)
    changed = Setup("pipecat", prompt="You book dentist appointments, weekdays only.")
    await _calls_end(announcer, 2, setup=changed)
    assert [s.json()["setup_id"] for s in ingest.to(ANNOUNCEMENTS)] == [
        SETUP.fingerprint,
        changed.fingerprint,
    ]


async def test_no_setup_nothing_announced(ingest: Ingest) -> None:
    ingest.refuse = {"/v1/calls": (403, "agent_not_onboarded")}
    ingest.instructions = asks()
    announcer = _announcer()
    await _calls_end(announcer, 5, setup=None)
    assert ingest.to(ANNOUNCEMENTS) == []


async def test_announce_off_nothing_announced(ingest: Ingest) -> None:
    ingest.refuse = {"/v1/calls": (403, "agent_not_onboarded")}
    ingest.instructions = asks()
    announcer = _announcer(announce=False)
    await _calls_end(announcer, 5)
    assert ingest.to(ANNOUNCEMENTS) == []


@pytest.mark.parametrize(
    ("status", "code"), [(403, "agent_not_allowed"), (403, "wrong_key_type"), (400, "invalid")]
)
async def test_other_refusals_announce_nothing_unasked(
    ingest: Ingest, status: int, code: str
) -> None:
    ingest.refuse = {"/v1/calls": (status, code)}
    announcer = _announcer()
    await _calls_end(announcer, 5)
    assert ingest.to(ANNOUNCEMENTS) == []


@pytest.mark.parametrize("answer", [(403, "agent_not_onboarded"), (403, "agent_limit"), (500, "x")])
async def test_refused_or_failed_announcement_doesnt_repeat(
    ingest: Ingest, answer: tuple[int, str]
) -> None:
    """The announcement refused too (past Evalgent's limit of new agents, say) or failing:
    tried once per ask (a 5xx with its few retries), nothing raised."""
    ingest.refuse = {"/v1/calls": (403, "agent_not_onboarded"), ANNOUNCEMENTS: answer}
    ingest.instructions = [asks()] + [None] * 30  # asked once
    announcer = _announcer()
    await _calls_end(announcer, 20)
    tries = 3 if answer[0] >= 500 else 1  # one request, its retries on 5xx
    assert len(ingest.to(ANNOUNCEMENTS)) == tries


async def test_an_error_while_announcing_is_swallowed(
    ingest: Ingest, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def broken(*_args: Any, **_kwargs: Any) -> bool:
        raise RuntimeError("boom")

    ingest.refuse = {"/v1/calls": (403, "agent_not_onboarded")}
    ingest.instructions = asks()
    announcer = _announcer()
    monkeypatch.setattr(announcer.client, "announce", broken)
    with caplog.at_level(logging.DEBUG, logger="evalgent"):
        await _calls_end(announcer, 6)  # nothing raised
    assert PROMPT not in caplog.text


async def test_logs_say_what_the_refusal_means_never_the_content(
    ingest: Ingest, caplog: pytest.LogCaptureFixture
) -> None:
    ingest.refuse = {"/v1/calls": (403, "agent_not_onboarded")}
    with caplog.at_level(logging.DEBUG, logger="evalgent"):
        await _calls_end(_announcer(), 3)
    assert "isn't added in Evalgent yet" in caplog.text
    assert "SDK key" not in caplog.text  # not reported as a problem with the key
    assert PROMPT not in caplog.text


async def test_with_a_prompt_template_sent_at_the_first_call_only(ingest: Ingest) -> None:
    """With a prompt template the setup goes at the first call already: the refusals add
    nothing."""
    ingest.refuse = {"/v1/calls": (403, "agent_not_onboarded")}
    ingest.instructions = asks()
    announcer = _announcer(prompt_template=PROMPT)
    await _calls_end(announcer, 5)
    assert len(ingest.to(ANNOUNCEMENTS)) == 1
    assert ingest.paths()[0] == f"POST {ANNOUNCEMENTS}"


async def test_details_taken_and_asked_unchanged(ingest: Ingest) -> None:
    """Details taken: the setup goes only when Evalgent's reply asks for it, as before."""
    ingest.asks = [False, False, False, True]
    announcer = _announcer()
    await _calls_end(announcer, 3)
    assert ingest.to(ANNOUNCEMENTS) == []
    await _calls_end(announcer, 1)
    assert len(ingest.to(ANNOUNCEMENTS)) == 1


async def test_call_answer_says_the_refusal(ingest: Ingest) -> None:
    config = _config.Config(api_key=KEY, agent_id=AGENT, ingest_url=SECURE)
    client = _client.Client(config)
    ingest.refuse = {"/v1/calls": (403, "agent_monitoring_off")}
    answer = await client.call_answer({"call_id": "c1"})
    assert answer == _client.CallAnswer(None, "agent_monitoring_off")
    ingest.instructions = asks()
    answer = await client.call_answer({"call_id": "c1", "agent_id": AGENT})
    assert answer == _client.CallAnswer(None, "agent_monitoring_off", announce=True)
    ingest.instructions = None
    assert await client.call_details({"call_id": "c1"}) is None
    ingest.refuse = {}
    answer = await client.call_answer({"call_id": "c2"})
    assert answer.refused is None
    assert answer.reply is not None


@pytest.mark.slow
async def test_on_a_pipecat_pipeline(
    settings: None, ours: Any, ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end on a real Pipecat pipeline: refused calls, one announcement of the setup
    read from it once Evalgent asks (at the third), every call's details sent."""
    monkeypatch.setenv("EVALGENT_INGEST_URL", SECURE)
    assert evalgent.init() is True
    ingest.refuse = {"/v1/calls": (403, "agent_not_onboarded")}
    ingest.instructions = [None, None, asks(), asks()]
    for i in range(4):
        await quick(build(conversation_id=f"call-{i}"), seconds=0.1)
    assert len(ingest.to(ANNOUNCEMENTS)) == 1
    assert len(ingest.to("/v1/calls")) == 4

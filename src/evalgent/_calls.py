"""What every framework does the same way: a call's end (its details, the setup's announcement,
its recording), the wait for those sends, and the temporary recordings.

**Announcing.** A prompt can hold a caller's details (filled in per call), and
those must never be sent as the agent's setup. Each call's details carry its setup's fingerprint;
Evalgent counts the distinct calls that ran it and, once enough have (3 by default) and testing
has no version for it, its reply to a call's details says ``announce_setup: true``: the SDK then
sends that call's setup, before its recording, whichever call's reply it is (Evalgent counts
the calls it has processed), once a process per setup. A per-caller prompt doesn't repeat, so
it isn't asked for (unless the same filled-in prompt runs 3 calls). A reply
without the field, or details that weren't taken, announce
nothing. With ``prompt_template=``, the template is the prompt and the setup is announced at
once, at the first call. At most ``REMEMBERED`` setups sent are remembered per process.

**An agent whose calls Evalgent refuses** (403 ``agent_not_onboarded``: not added yet;
``agent_monitoring_off``: Monitoring switched off) still has its setup taken, so Evalgent can
show it before the agent is added or switched on: Evalgent asks for it the same way, with
``announce_setup`` on its refusal (``_instructions``), by the same rule (once the setup has run
enough calls). The refused calls themselves are dropped.

**Evalgent's other instructions** (``_instructions``): a call is sent whole or not at all,
decided when it starts (``kept``: an agent paused, or a call sampled out), and a call whose
agent is paused by its end isn't sent either; an agent whose content Evalgent holds back
(``send_content``) has no setup announced, its prompt and tools being content.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import dataclasses
import logging
import os
import platform
import tempfile
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from evalgent import _consent, _instructions
from evalgent._client import Client, Format
from evalgent._config import Config
from evalgent._privacy import redacted_setup
from evalgent._setup import Setup
from evalgent._version import __version__

__all__ = [
    "PREFIX",
    "REMEMBERED",
    "Announcer",
    "Recording",
    "details",
    "end",
    "iso",
    "now",
    "remove_leftovers",
    "templated",
    "temporary",
    "unlink",
    "wait",
]

log = logging.getLogger("evalgent")

REMEMBERED = 100  # setups sent, kept per process (the oldest forgotten)
_POLL_S: Final = 0.02
_LEFTOVER_AGE_S: Final = 24 * 3600
PREFIX: Final = "evalgent-"


# The start-up signal: tried for a few minutes, then dropped.
STARTED_FOR_S = 300.0
STARTED_FIRST_WAIT_S = 5.0  # between rounds of tries, doubled each round
_STARTED_WAIT_MAX_S: Final = 60.0


def client_details(framework: str, framework_version: str | None) -> dict[str, str]:
    """Which SDK sends: the framework and its version, the SDK's, the runtime (no content;
    the announcement's limits)."""
    out = {"framework": framework}
    if framework_version:
        out["framework_version"] = framework_version[:40]
    out["sdk_version"] = __version__[:40]
    out["runtime"] = f"python {platform.python_version()}"[:60]
    return out


def started_payload(
    config: Config, framework: str, framework_version: str | None
) -> dict[str, str]:
    """The start-up signal's body: which SDK runs, in which environment and build, where the
    agent's ID came from, and its readable name when given (here only, never with a
    call); no content."""
    out = client_details(framework, framework_version)
    out["environment"] = config.environment
    if config.build:
        out["build"] = config.build
    out["agent_id_source"] = config.agent_id_source
    if config.agent_name:
        out["agent_name"] = config.agent_name
    return out


async def started(client: Client, payload: Mapping[str, str]) -> None:
    """The start-up signal, on the SDK's loop: tried (each round its own few tries) with a
    growing wait between rounds for ``STARTED_FOR_S``, then dropped. Its reply's status is
    logged at debug only; nothing raises."""
    try:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + STARTED_FOR_S
        wait = STARTED_FIRST_WAIT_S
        while True:
            reply = await client.started(payload)
            if reply is not None:
                status: object = reply.get("status")
                said = status if isinstance(status, str) else "no status"
                log.debug("evalgent: the start-up signal was received (%s)", said[:40])
                return
            if loop.time() + wait > deadline:
                log.debug("evalgent: the start-up signal wasn't sent; dropped")
                return
            await asyncio.sleep(wait)
            wait = min(wait * 2, _STARTED_WAIT_MAX_S)
    except Exception as exc:
        log.debug("evalgent: the start-up signal failed (%s)", type(exc).__name__)


def now() -> str:
    return datetime.now(UTC).isoformat()


def iso(epoch_s: float | None) -> str | None:
    return datetime.fromtimestamp(epoch_s, UTC).isoformat() if epoch_s else None


def templated(setup: Setup, config: Config) -> Setup:
    """The setup with the client's prompt template in place of the prompt read, then
    the client's ``redact`` hook on its prompt and tools (before its fingerprint is taken)."""
    if config.prompt_template is not None:
        setup = dataclasses.replace(setup, prompt=config.prompt_template)
    return redacted_setup(setup, config)


class Announcer:
    """Sends setups: when Evalgent asks for one, or, with a prompt template, at the
    first call; either way once a process per agent and setup (a failed one is sent
    again when next due; each agent's setup is its own). The same setup on its way twice
    is sent once. On the SDK's loop only. ``agent_id`` defaults to the service's own."""

    def __init__(
        self, config: Config, client: Client, framework: str, framework_version: str | None
    ) -> None:
        self.config = config
        self.client = client
        self._framework = framework
        self._framework_version = framework_version
        # Sent, the oldest first, and on their way: by agent and setup.
        self._announced: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._announcing: dict[tuple[str, str], asyncio.Future[bool]] = {}

    def sdk(self) -> dict[str, str]:
        """Which SDK sends (``client_details``): on every call's details as ``client``, and in
        the announcement."""
        return client_details(self._framework, self._framework_version)

    @property
    def templating(self) -> bool:
        return self.config.announce and self.config.prompt_template is not None

    async def at_first_call(self, setup: Setup, agent_id: str | None = None) -> None:
        """With a prompt template, the setup at once. Never raises."""
        if self.templating:
            await self.announce(setup, agent_id)

    async def asked(
        self, setup: Setup, reply: Mapping[str, Any] | bool | None, agent_id: str | None = None
    ) -> None:
        """After a call's details: the setup whenever Evalgent asks for it (``announce_setup``:
        ``True``, or a reply saying it), not only at the third call: Evalgent counts the calls
        it has processed, per agent, refused ones included. Never raises."""
        if not self.config.announce or self.templating:
            return
        wanted = (
            reply
            if isinstance(reply, bool)
            else bool(reply and reply.get("announce_setup") is True)
        )
        if wanted:
            await self.announce(setup, agent_id)

    async def announce(self, setup: Setup, agent_id: str | None = None) -> bool:
        """The setup for ``agent_id``, unless this process already sent it, or Evalgent holds
        back that agent's content (the setup's prompt and tools are content). Never raises."""
        agent = agent_id or self.config.agent_id
        if not _instructions.STORE.content_allowed(agent):
            log.debug("evalgent: the setup isn't sent: Evalgent holds back this agent's content")
            return False
        key = (agent, setup.fingerprint)
        if key in self._announced:
            return True
        pending = self._announcing.get(key)
        if pending is None or pending.get_loop() is not asyncio.get_running_loop():
            pending = asyncio.ensure_future(self._announce(setup, agent))
            self._announcing[key] = pending
        try:
            sent = await asyncio.shield(pending)
        except Exception:
            return False
        if sent:
            self._remember(key)
        return sent

    def _remember(self, key: tuple[str, str]) -> None:
        self._announced[key] = None
        while len(self._announced) > REMEMBERED:
            self._announced.popitem(last=False)

    async def _announce(self, setup: Setup, agent_id: str) -> bool:
        fingerprint = setup.fingerprint
        try:
            sdk = self.sdk()
            payload: dict[str, Any] = {
                "setup_id": fingerprint,
                "setup": setup.as_dict(),
                "environment": self.config.environment,
                "sdk_version": sdk["sdk_version"],
                "runtime": sdk["runtime"],
            }
            if "framework_version" in sdk:
                payload["framework_version"] = sdk["framework_version"]
            if self.config.build:
                payload["build"] = self.config.build
            sent = await self.client.announce(payload, agent_id)
            if sent:  # remembered before it stops being on its way: never sent twice
                self._remember((agent_id, fingerprint))
            return sent
        finally:
            self._announcing.pop((agent_id, fingerprint), None)


@dataclass(frozen=True)
class Recording:
    path: str
    fmt: Format
    started_at: str | None


async def end(
    announcer: Announcer,
    call_id: str,
    *,
    started_at: str | None,
    ended_at: str,
    setup: Setup | None,
    recording: Recording | None,
    end_reason: str | None = None,
    agent_id: str | None = None,
    kept: bool = True,
) -> None:
    """A call's end, on the SDK's loop: a templated setup first (at the first call), the
    call's details, the setup if Evalgent asks for it (for an agent whose calls it refuses
    too), then the recording; all for the call's agent (``agent_id``, else the service's own).
    Nothing for a call not ``kept`` (Evalgent paused its agent, or sampled it out, when it
    started) or whose agent is paused now."""
    config, client = announcer.config, announcer.client
    agent = agent_id or config.agent_id
    if not kept or _instructions.STORE.paused(agent):
        log.debug("evalgent: this call isn't sent (Evalgent's pause_agent or sample_rate)")
        return
    if setup is not None:
        await announcer.at_first_call(setup, agent)
    answer = await client.call_answer(
        details(
            config,
            call_id,
            agent_id=agent,
            started_at=started_at,
            ended_at=ended_at,
            setup=setup,
            sdk=announcer.sdk(),
            end_reason=end_reason,
        )
    )
    if setup is not None:
        await announcer.asked(setup, answer.announce, agent)
    # Consent last: a discarded or aborted call's recording is never sent; with defer_upload,
    # only once upload_recording() says so (the details above aren't held up for it).
    if recording is not None and await _consent.allows(call_id, config):
        await client.recording(
            call_id,
            recording.path,
            started_at=recording.started_at,
            fmt=recording.fmt,
            agent_id=agent,
        )


def details(
    config: Config,
    call_id: str,
    *,
    agent_id: str | None = None,
    started_at: str | None,
    ended_at: str,
    setup: Setup | None,
    sdk: Mapping[str, str] | None = None,
    end_reason: str | None = None,
) -> dict[str, Any]:
    """A call's details at its end, with the SDK that sent them as ``client``,
    and who ended the call as ``end_reason`` when it is known; the call's agent is
    ``agent_id``, else the service's own."""
    out: dict[str, Any] = {"call_id": call_id, "agent_id": agent_id or config.agent_id}
    if config.build:
        out["agent_version"] = config.build
    out["environment"] = config.environment
    if started_at:
        out["started_at"] = started_at
    out["ended_at"] = ended_at
    if end_reason:
        out["end_reason"] = end_reason
    if setup is not None:
        out["setup_id"] = setup.fingerprint
    if sdk:
        out["client"] = dict(sdk)
    return out


async def wait(future: concurrent.futures.Future[Any], timeout_s: float) -> bool:
    """Wait on the agent's loop for a send on the SDK's loop, at most ``timeout_s``; polled, not
    chained to this loop, which may be closed by the time the send is done."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while not future.done():
        if loop.time() >= deadline:
            log.info("evalgent: still sending the call's end; it goes on in the background")
            return False
        await asyncio.sleep(_POLL_S)
    return True


def temporary(suffix: str) -> str:
    """A new temporary file of the SDK's (readable by this user only)."""
    fd, path = tempfile.mkstemp(prefix=PREFIX, suffix=suffix)
    os.close(fd)
    return path


def unlink(path: str | None) -> None:
    if path is not None:
        with contextlib.suppress(OSError):
            os.unlink(path)


def remove_leftovers() -> int:
    """Recordings a process left behind (killed before it could delete them), older than a
    day."""
    removed = 0
    cutoff = time.time() - _LEFTOVER_AGE_S
    for suffix in (".wav", ".ogg"):
        for path in Path(tempfile.gettempdir()).glob(f"{PREFIX}*{suffix}"):
            with contextlib.suppress(OSError):
                if path.is_file() and path.stat().st_mtime < cutoff:
                    path.unlink()
                    removed += 1
    if removed:
        log.info("evalgent: removed %d old temporary recording(s)", removed)
    return removed

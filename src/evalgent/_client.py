"""Talking to Evalgent's ingest API: the announcement, a call's details, its recording.

Each request is tried a few times on network errors, 429 and 5xx (with the same idempotency-key,
so a repeat is answered, not stored twice) and never raises: a failure is logged without any
content and the agent carries on.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal, cast
from urllib.parse import quote, urlsplit

import httpx

from evalgent import _instructions
from evalgent._config import Config
from evalgent._version import __version__

__all__ = [
    "CHANNEL_MAP",
    "FORMATS",
    "REFUSED_AGENT",
    "CallAnswer",
    "Client",
    "Format",
    "refusal",
]

log = logging.getLogger("evalgent")

_TRIES: Final = 3
_BACKOFF_S = 1.0  # doubled after each try
_RETRY_AFTER_MAX_S: Final = 10.0
_MULTIPART_MAX = 90 * 1024 * 1024  # under ingest's multipart limit; larger: an upload link
_CHUNK: Final = 1024 * 1024
# Both SDKs' stereo: the caller's audio on channel 0 (left), the agent's on channel 1 (right).
CHANNEL_MAP: Final = {"0": "caller", "1": "agent"}

Format = Literal["wav", "ogg"]
# A recording's format: its file name and content type, as ingest reads them.
FORMATS: Final[dict[str, tuple[str, str]]] = {
    "wav": ("call.wav", "audio/wav"),  # Pipecat's recorder, 16-bit PCM
    "ogg": ("call.ogg", "audio/ogg"),  # LiveKit's recorder, Opus
}


_LOCAL_HOSTS: Final = frozenset({"localhost", "127.0.0.1", "::1"})


def _upload_url_ok(url: str) -> bool:
    """An upload link the SDK will send a recording to: https only, or plain http to this
    machine (a local Evalgent). Anything else (http to another host, another scheme, no host) is
    refused, so a recording never leaves unencrypted."""
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        return False
    if not host:
        return False
    if parts.scheme == "https":
        return True
    return parts.scheme == "http" and host.lower() in _LOCAL_HOSTS


def _code(resp: httpx.Response) -> str:
    try:
        return str(resp.json()["error"]["code"])
    except (ValueError, KeyError, TypeError):
        return str(resp.status_code)


_CREATE: Final = "create an SDK key in Settings \u203a API keys"
# What Evalgent's refusals of the key mean, by error code (never with the key itself).
_KEY_REFUSALS: Final[Mapping[str, str]] = {
    "invalid_api_key": f"the key isn't a valid Evalgent SDK key: copy it again in full, or {_CREATE}",
    "api_key_invalid": f"the key isn't a valid Evalgent SDK key: copy it again in full, or {_CREATE}",
    "unauthorized": f"the key isn't a valid Evalgent SDK key: copy it again in full, or {_CREATE}",
    "api_key_revoked": f"the key was revoked: {_CREATE}",
    "api_key_expired": f"the key expired: {_CREATE}",
    "wrong_key_type": f"the key isn't an SDK key, so it can't send calls: {_CREATE}",
    "insufficient_scope": f"the key isn't an SDK key, so it can't send calls: {_CREATE}",
    "region_mismatch": "the key is another region's: set EVALGENT_INGEST_URL to that region's "
    "address",
    "module_not_enabled": "Observe isn't turned on for your organization in Evalgent",
}


# Refusals of a call's data for its agent, not the key: Evalgent doesn't keep this agent's calls
# (yet). Its setup is still taken when Evalgent asks for it (``announce_setup``).
_AGENT_REFUSALS: Final[Mapping[str, str]] = {
    "agent_not_onboarded": "the agent isn't added in Evalgent yet, so its calls aren't kept: "
    "add it in Evalgent",
    "agent_monitoring_off": "Monitoring is off for this agent in Evalgent, so its calls aren't "
    "kept: turn it on in Evalgent",
}
REFUSED_AGENT: Final = frozenset(_AGENT_REFUSALS)


def refusal(status: int, code: str) -> str | None:
    """What a 401 or 403 from Evalgent means for the key, said plainly; None for any other
    answer. An unknown code still says what to check."""
    if status not in (401, 403):
        return None
    known = _KEY_REFUSALS.get(code)
    if known is not None:
        return known
    if status == 401:
        return _KEY_REFUSALS["invalid_api_key"]
    return f"the key isn't allowed to send this; check it's an SDK key, or {_CREATE}"


def _retry_after(resp: httpx.Response) -> float:
    try:
        return min(float(resp.headers.get("retry-after", "0")), _RETRY_AFTER_MAX_S)
    except ValueError:
        return 0.0


def _ok(resp: httpx.Response | None, what: str) -> bool:
    if resp is None:
        return False
    if resp.status_code < 300:
        return True
    code = _code(resp)
    plainly = _AGENT_REFUSALS.get(code) if resp.status_code == 403 else None
    plainly = plainly or refusal(resp.status_code, code)
    if plainly is not None:
        log.warning("evalgent: Evalgent refused %s (%s): %s", what, code, plainly)
    else:
        log.warning("evalgent: Evalgent refused %s (%s)", what, code)
    return False


async def _read(path: str) -> AsyncIterator[bytes]:
    with open(path, "rb") as audio:  # noqa: ASYNC230 - the SDK's own thread, not the agent's loop
        while chunk := audio.read(_CHUNK):
            yield chunk


@dataclass(frozen=True)
class CallAnswer:
    """Evalgent's answer to a call's details: its reply when it took them, else None; the
    error code when it refused them with 403; and whether it asked for the call's setup
    (``announce_setup``, on a reply that took the details or refused them)."""

    reply: Mapping[str, Any] | None
    refused: str | None = None
    announce: bool = False


class Client:
    def __init__(self, config: Config) -> None:
        self._config = config

    def _http(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._config.ingest_url,
            headers={
                "authorization": f"Bearer {self._config.api_key}",
                "user-agent": f"evalgent/{__version__}",
            },
            timeout=self._config.timeout_s,
        )

    async def _send(
        self,
        what: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
        form: Mapping[str, str] | None = None,
        file: str | None = None,
        fmt: Format = "wav",
        quiet: bool = False,
        agent: str | None = None,
        asked: set[str] | None = None,
    ) -> httpx.Response | None:
        """POST, tried again on network errors, 429 and 5xx: the answer (any other status), or
        None when Evalgent couldn't be reached. Each answer's instructions (about ``agent``,
        else the service's own) are taken in; the agents asked to announce go into ``asked``.
        Waits out a ``retry_after`` first."""
        headers = {"idempotency-key": str(uuid.uuid4())}
        delay = _BACKOFF_S
        failure = ""
        about = [agent or self._config.agent_id]
        for attempt in range(1, _TRIES + 1):
            wait = 0.0
            await _instructions.wait_to_send()
            try:
                async with self._http() as http:
                    if file is not None:
                        name, content_type = FORMATS[fmt]
                        with open(file, "rb") as audio:  # noqa: ASYNC230 - the SDK's thread
                            files = {"file": (name, audio, content_type)}
                            resp = await http.post(
                                path, data=dict(form or {}), files=files, headers=headers
                            )
                    else:
                        resp = await http.post(path, json=dict(body or {}), headers=headers)
            except (httpx.HTTPError, RuntimeError) as exc:  # RuntimeError: e.g. at shutdown
                failure = type(exc).__name__
            except OSError as exc:  # the recording's file is gone
                log.warning("evalgent: couldn't send %s (%s)", what, type(exc).__name__)
                return None
            else:
                announce = _instructions.STORE.heard(resp, self._config, about)
                if asked is not None:
                    asked |= announce
                if resp.status_code != 429 and resp.status_code < 500:
                    return resp
                failure, wait = f"HTTP {resp.status_code}", _retry_after(resp)
            log.debug("evalgent: sending %s, try %d failed (%s)", what, attempt, failure)
            if attempt < _TRIES:
                await asyncio.sleep(max(delay, wait))
                delay *= 2
        level = logging.DEBUG if quiet else logging.WARNING
        log.log(level, "evalgent: couldn't send %s after %d tries (%s)", what, _TRIES, failure)
        return None

    async def started(self, payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """The start-up signal: Evalgent's reply when it answered (empty when it
        refused, said as a warning: the key, say), None when it couldn't be reached (quietly:
        it is tried again)."""
        what = "the start-up signal"
        path = f"/v1/agents/{quote(self._config.agent_id, safe='')}/started"
        resp = await self._send(what, path, body=payload, quiet=True, agent=self._config.agent_id)
        if resp is None:
            return None
        if not _ok(resp, what):
            return {}
        try:
            reply: object = resp.json()
        except ValueError:
            return {}
        return cast("Mapping[str, Any]", reply) if isinstance(reply, Mapping) else {}

    async def announce(self, payload: Mapping[str, Any], agent_id: str | None = None) -> bool:
        """An agent's setup (``agent_id``, else the service's own)."""
        agent = agent_id or self._config.agent_id
        path = f"/v1/agents/{quote(agent, safe='')}/announcements"
        resp = await self._send("the announcement", path, body=payload, agent=agent)
        return _ok(resp, "the announcement")

    async def call_details(self, details: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """The call's details; Evalgent's reply when it took them (it may ask for the call's
        setup), else None."""
        return (await self.call_answer(details)).reply

    async def call_answer(self, details: Mapping[str, Any]) -> CallAnswer:
        """The call's details, with Evalgent's answer: its reply when it took them, or the code
        of its 403 when it refused them (an agent it doesn't keep calls for, say)."""
        what = "the call's details"
        given = details.get("agent_id")
        agent = given if isinstance(given, str) else self._config.agent_id
        asked: set[str] = set()
        resp = await self._send(what, "/v1/calls", body=details, agent=agent, asked=asked)
        if resp is None:
            return CallAnswer(None)
        announce = agent in asked
        if not _ok(resp, what):
            refused = _code(resp) if resp.status_code == 403 else None
            return CallAnswer(None, refused, announce)
        try:
            reply: object = resp.json()
        except ValueError:
            return CallAnswer({}, announce=announce)
        if not isinstance(reply, Mapping):
            return CallAnswer({}, announce=announce)
        taken = cast("Mapping[str, Any]", reply)
        # The field Evalgent has always sent on a call's reply: the same instruction.
        return CallAnswer(taken, announce=announce or taken.get("announce_setup") is True)

    async def recording(
        self,
        call_id: str,
        path: str,
        *,
        started_at: str | None,
        fmt: Format = "wav",
        agent_id: str | None = None,
    ) -> bool:
        """The call's stereo recording: in one request when small enough, else through an upload
        link; for the call's agent (``agent_id``, else the service's own)."""
        agent = agent_id or self._config.agent_id
        size = os.path.getsize(path)  # noqa: ASYNC240 - the SDK's own thread
        target = f"/v1/calls/{quote(call_id, safe='')}/recording"
        if size <= _MULTIPART_MAX:
            form = {
                "channel_map": json.dumps(CHANNEL_MAP),
                "agent_id": agent,
                "format": fmt,
            }
            if started_at:
                form["recording_started_at"] = started_at
            resp = await self._send(
                "the recording", target, form=form, file=path, fmt=fmt, agent=agent
            )
            if resp is None or resp.status_code != 413:  # too large for this org: a link
                return _ok(resp, "the recording")
        return await self._uploaded(target, path, size, started_at, fmt, agent)

    async def _uploaded(
        self, target: str, path: str, size: int, started_at: str | None, fmt: Format, agent: str
    ) -> bool:
        content_type = FORMATS[fmt][1]
        link = await self._send(
            "the upload link",
            "/v1/uploads",
            body={"content_type": content_type, "size_bytes": size},
            agent=agent,
        )
        if not _ok(link, "the upload link") or link is None:
            return False
        try:
            upload = link.json()
            upload_id, url = str(upload["upload_id"]), str(upload["upload_url"])
            extra = {str(k): str(v) for k, v in dict(upload.get("headers") or {}).items()}
        except (ValueError, KeyError, TypeError, AttributeError):
            log.warning("evalgent: the upload link couldn't be read")
            return False
        if not _upload_url_ok(url):
            log.warning("evalgent: the upload link isn't https; the recording wasn't uploaded")
            return False
        if not await self._put(url, path, size, content_type, extra):
            return False
        body: dict[str, Any] = {
            "upload_id": upload_id,
            "format": fmt,
            "channel_map": dict(CHANNEL_MAP),
            "agent_id": agent,
        }
        if started_at:
            body["recording_started_at"] = started_at
        resp = await self._send("the recording", target, body=body, agent=agent)
        return _ok(resp, "the recording")

    async def _put(
        self, url: str, path: str, size: int, content_type: str, headers: Mapping[str, str]
    ) -> bool:
        """The file to the storage link (no Evalgent key on it), streamed with its length."""
        sent = {"content-type": content_type, **headers, "content-length": str(size)}
        delay = _BACKOFF_S
        failure = ""
        for attempt in range(1, _TRIES + 1):
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(self._config.timeout_s)) as http:
                    resp = await http.put(url, content=_read(path), headers=sent)
            except (httpx.HTTPError, OSError, RuntimeError) as exc:
                failure = type(exc).__name__
            else:
                if resp.status_code < 300:
                    return True
                failure = f"HTTP {resp.status_code}"
                if resp.status_code < 500 and resp.status_code != 429:
                    break
            log.debug("evalgent: uploading the recording, try %d failed (%s)", attempt, failure)
            if attempt < _TRIES:
                await asyncio.sleep(delay)
                delay *= 2
        log.warning("evalgent: couldn't upload the recording (%s)", failure)
        return False

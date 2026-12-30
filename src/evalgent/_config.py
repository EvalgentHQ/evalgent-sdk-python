"""The SDK's settings: from ``init()``'s arguments, else the environment.

A missing or malformed setting raises :class:`ConfigError`; ``init()`` then logs it and leaves
the agent as it was. No message here carries a setting's value (the key is a secret).
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import re
import sys
import unicodedata
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any, Final, Literal
from urllib.parse import urlsplit

__all__ = [
    "DEFAULT_REGION",
    "INGEST_URLS",
    "RECORD_TIMEOUT_S",
    "AgentIdSource",
    "Config",
    "ConfigError",
    "Environment",
    "Record",
    "Redact",
    "agent_id_from_name",
    "enabled",
    "environment_of",
    "is_agent_id",
    "is_key",
    "key_error",
    "load",
]

log = logging.getLogger("evalgent")

# An Evalgent SDK key: ev_{16 base32 public id}{32 base32 secret}, lowercase base32 (a-z, 2-7).
# It names neither a region nor a kind: the address is EVALGENT_INGEST_URL's, else the US one,
# and a key of the wrong kind is told apart by Evalgent's answer (401/403), not by its text.
_KEY: Final = re.compile(r"^ev_[a-z2-7]{48}$")
# Each region's ingest address; an SDK key uses the default region's unless EVALGENT_INGEST_URL
# or ingest_url= gives another (another region, local runs, self-hosted).
INGEST_URLS: Final[Mapping[str, str]] = {
    "us": "https://ingest.evalgent.com",
}
DEFAULT_REGION: Final = "us"
_KEY_ENV: Final = "EVALGENT_OBS_API_KEY"


def key_error(name: str = _KEY_ENV) -> str:
    """What's said when the key's setting is missing or isn't an SDK key (never its value)."""
    return (
        f"{name} isn't an Evalgent SDK key (they start with ev_). Create one in Settings \u203a "
        "API keys, and upgrade the evalgent package if you have an older key."
    )


def is_key(value: str) -> bool:
    """An Evalgent SDK key's form (``ev_`` and 48 lowercase base32 characters)."""
    return _KEY.fullmatch(value) is not None


# The agent's ID as ingest takes it: the client's own, kept as given.
_AGENT: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_BUILD_MAX: Final = 64
_NAME_MAX: Final = 100  # a readable name for the agent
_PROMPT_MAX: Final = 100_000  # what an announcement may carry
_LOCAL_HOSTS: Final = frozenset({"localhost", "127.0.0.1", "::1"})
_END_WAIT_S: Final = 5.0
_END_WAIT_MAX_S: Final = 600.0
RECORD_TIMEOUT_S = 5.0  # for an async record() to answer; no answer in time is no
_DEFER_TIMEOUT_S: Final = 30.0  # a deferred recording waits this long for upload_recording()
_DEFER_TIMEOUT_MAX_S: Final = 3600.0
_TRUE: Final = frozenset({"1", "true", "yes", "on"})
_FALSE: Final = frozenset({"0", "false", "no", "off"})

Environment = Literal["production", "staging"]
# Where the agent's ID came from: given, OTEL_SERVICE_NAME, or the program's name.
AgentIdSource = Literal["explicit", "service", "program"]
# Every call, none, or a function of the call's ID asked when the call ends (consent).
Record = bool | Callable[[str], bool | Awaitable[bool]]
# The client's redaction hook: (an attribute's name, its value) to the value sent, or None to
# drop it. Applied to every span attribute Evalgent gets and to the setup's prompt and tools.
Redact = Callable[[str, Any], Any]


class ConfigError(ValueError):
    """A setting is missing or malformed; the SDK then stays off (the agent runs as before)."""


def environment_of(name: str | None) -> Environment:
    """A name starting with prod, prd or live is production, any other staging; none is
    production."""
    if not name or not name.strip():
        return "production"
    return "production" if name.strip().lower().startswith(("prod", "prd", "live")) else "staging"


@dataclass(frozen=True)
class Config:
    api_key: str = field(repr=False)  # never printed
    agent_id: str
    ingest_url: str  # e.g. https://ingest.evalgent.com; the default region's unless given
    environment: Environment = "production"
    build: str | None = None  # the label the agent reports
    # A readable name, sent with the start-up signal only.
    agent_name: str | None = None
    agent_id_source: AgentIdSource = "explicit"  # also sent at start-up only
    record: Record = field(default=True, repr=False)
    announce: bool = True  # the agent's setup at start-up
    # The prompt announced instead of the one read (a dynamic prompt's template).
    prompt_template: str | None = field(default=None, repr=False)
    end_wait_s: float = _END_WAIT_S  # a call's end waits this long for its sends, then moves on
    timeout_s: float = 30.0
    # Privacy and consent. Content (transcripts, LLM messages, prompts, tool arguments and
    # results) on the spans Evalgent gets; False strips it before export.
    capture_content: bool = True
    redact: Redact | None = field(default=None, repr=False)
    trace: bool = True  # the frameworks' spans to Evalgent (False: none at all)
    # A recording is uploaded only after upload_recording(call), else discarded.
    defer_upload: bool = False
    defer_timeout_s: float = _DEFER_TIMEOUT_S

    async def records(self, call_id: str) -> bool:
        """Whether this call's recording is uploaded. An async function is awaited at most
        ``RECORD_TIMEOUT_S``; one that fails or doesn't answer in time says no."""
        if isinstance(self.record, bool):
            return self.record
        try:
            decided = self.record(call_id)
            if inspect.isawaitable(decided):
                decided = await asyncio.wait_for(decided, RECORD_TIMEOUT_S)
            return bool(decided)
        except TimeoutError:
            log.warning("evalgent: record() didn't answer in time; this call isn't uploaded")
            return False
        except Exception as exc:
            log.warning(
                "evalgent: record() failed (%s); this call isn't uploaded", type(exc).__name__
            )
            return False


def is_agent_id(value: str) -> bool:
    """An agent ID as ingest takes it."""
    return _AGENT.fullmatch(value) is not None


def _env(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def _arg(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ConfigError("init()'s settings are strings")
    return value.strip() or None


def _readable_name(value: object) -> str | None:
    """The agent's readable name, trimmed: 1 to 100 characters, no control characters.
    A malformed one is dropped with one debug log (never its value), never raised: it's only a
    label."""
    if value is None:
        return None
    if not isinstance(value, str):
        log.debug("evalgent: EVALGENT_AGENT_NAME isn't text; no name is sent")
        return None
    name = value.strip()
    if not name:
        return None
    if len(name) > _NAME_MAX or any(unicodedata.category(c) == "Cc" for c in name):
        log.debug(
            "evalgent: EVALGENT_AGENT_NAME isn't used (1 to %d characters, no control "
            "characters); no name is sent",
            _NAME_MAX,
        )
        return None
    return name


def agent_id_from_name(text: str | None) -> str:
    """A name reduced to an agent ID: ASCII, lower-cased, each run of other
    characters one ``-``, at most 64 long; ``agent`` if fewer than 2 characters are left."""
    folded = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", folded.lower()).strip("-")[:64].strip("-")
    return slug if len(slug) >= 2 else "agent"


def _program() -> str:
    """The program's name: the basename of ``sys.argv[0]`` without ``.py``; for
    ``python -m package``, the package's."""
    path = PurePath(sys.argv[0] if sys.argv else "")
    name = path.name.removesuffix(".py")
    return path.parent.name if name == "__main__" else name


def _local(host: str) -> bool:
    return host in _LOCAL_HOSTS or host.endswith(".localhost")


def _ingest_url(value: str | None) -> str:
    """The address given, else the default region's. It may have a path: every request
    goes under it (e.g. ``https://host/ingest``)."""
    if not value:
        return INGEST_URLS[DEFAULT_REGION]
    try:
        parts = urlsplit(value)
        host = (parts.hostname or "").lower()
        _ = parts.port  # raises on a malformed port
    except ValueError as exc:
        raise ConfigError("EVALGENT_INGEST_URL isn't a URL") from exc
    if not host or parts.query or parts.fragment or parts.username or parts.password:
        raise ConfigError(
            "EVALGENT_INGEST_URL isn't an ingest address (https://host or https://host/path)"
        )
    if parts.scheme != "https" and not (parts.scheme == "http" and _local(host)):
        raise ConfigError(
            "EVALGENT_INGEST_URL must be https (http only for localhost or *.localhost)"
        )
    return value.rstrip("/")


def _end_wait(value: float | None) -> float:
    given = _env("EVALGENT_END_WAIT_S") if value is None else value
    try:
        wait = _END_WAIT_S if given is None else float(given)
    except (TypeError, ValueError) as exc:
        raise ConfigError("EVALGENT_END_WAIT_S is a number of seconds") from exc
    if not 0 <= wait <= _END_WAIT_MAX_S:
        raise ConfigError(f"EVALGENT_END_WAIT_S is 0 to {_END_WAIT_MAX_S:.0f} seconds")
    return wait


def flag(name: str, given: bool | None, default: bool, fallback: str | None = None) -> bool:
    """A switch: ``given`` (init()'s argument), else the environment variable ``name``, else
    ``fallback``'s (another variable honoured when ours isn't set), else ``default``. Accepts
    true/false, 1/0, yes/no, on/off; anything else raises (never guessed)."""
    if given is not None:
        if not isinstance(given, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ConfigError(f"{name.removeprefix('EVALGENT_').lower()} is True or False")
        return given
    for source in (name, fallback):
        if source is None:
            continue
        value = _env(source)
        if value is None:
            continue
        if value.lower() in _TRUE:
            return True
        if value.lower() in _FALSE:
            return False
        raise ConfigError(f"{source} is true or false")
    return default


def enabled(given: bool | None = None) -> bool:
    """The kill switch: ``init(enabled=...)``, else ``EVALGENT_ENABLED``; on by default. A
    malformed value raises (init() then stays off)."""
    return flag("EVALGENT_ENABLED", given, True)


def _defer_timeout(value: float | None) -> float:
    given = _env("EVALGENT_DEFER_TIMEOUT_S") if value is None else value
    try:
        wait = _DEFER_TIMEOUT_S if given is None else float(given)
    except (TypeError, ValueError) as exc:
        raise ConfigError("EVALGENT_DEFER_TIMEOUT_S is a number of seconds") from exc
    if not 0 <= wait <= _DEFER_TIMEOUT_MAX_S:
        raise ConfigError(f"EVALGENT_DEFER_TIMEOUT_S is 0 to {_DEFER_TIMEOUT_MAX_S:.0f} seconds")
    return wait


def load(
    *,
    api_key: str | None = None,
    agent_id: str | None = None,
    ingest_url: str | None = None,
    build: str | None = None,
    environment: str | None = None,
    record: Record | None = None,
    announce: bool | None = None,
    prompt_template: str | None = None,
    end_wait_s: float | None = None,
    agent_name: str | None = None,
    capture_content: bool | None = None,
    redact: Redact | None = None,
    trace: bool | None = None,
    defer_upload: bool | None = None,
    defer_timeout_s: float | None = None,
) -> Config:
    # The observability key's own name: EVALGENT_API_KEY is testing's, never read here
    key = _arg(api_key) or _env(_KEY_ENV)
    name = _readable_name(
        agent_name if agent_name is not None else os.environ.get("EVALGENT_AGENT_NAME")
    )
    agent = _arg(agent_id) or _env("EVALGENT_AGENT_ID")
    source: AgentIdSource = "explicit"
    if agent is None:  # not given: OTEL_SERVICE_NAME, else the program's name
        service = _env("OTEL_SERVICE_NAME")
        source = "service" if service else "program"
        agent = agent_id_from_name(service or _program())
    url = _arg(ingest_url) or _env("EVALGENT_INGEST_URL")
    label = _arg(build) or _env("EVALGENT_BUILD") or _env("SERVICE_VERSION")
    where = _arg(environment) or _env("EVALGENT_ENVIRONMENT") or _env("ENVIRONMENT")  # Pipecat's
    if not key or not is_key(key):
        raise ConfigError(key_error())
    if not agent or not _AGENT.fullmatch(agent):
        raise ConfigError(
            "EVALGENT_AGENT_ID is missing or isn't an agent ID (up to 128 letters, digits, "
            "'.', '_' or '-', starting with a letter or digit)"
        )
    if label is not None and len(label) > _BUILD_MAX:
        raise ConfigError(f"EVALGENT_BUILD is longer than {_BUILD_MAX} characters")
    if record is not None and not isinstance(record, bool) and not callable(record):
        raise ConfigError("record is True, False or a function of the call's ID")
    if announce is not None and not isinstance(announce, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ConfigError("announce is True or False")
    if redact is not None and not callable(redact):
        raise ConfigError("redact is a function of (attribute name, value)")
    template = _arg(prompt_template)
    if template is not None and len(template) > _PROMPT_MAX:
        raise ConfigError(f"prompt_template is longer than {_PROMPT_MAX:,} characters")
    return Config(
        api_key=key,
        agent_id=agent,
        ingest_url=_ingest_url(url),
        environment=environment_of(where),
        build=label,
        agent_name=name,
        agent_id_source=source,
        record=True if record is None else record,
        announce=True if announce is None else announce,
        prompt_template=template,
        end_wait_s=_end_wait(end_wait_s),
        capture_content=flag(
            "EVALGENT_CAPTURE_CONTENT",
            capture_content,
            True,
            fallback="OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT",
        ),
        redact=redact,
        trace=flag("EVALGENT_TRACE", trace, True),
        defer_upload=flag("EVALGENT_DEFER_UPLOAD", defer_upload, False),
        defer_timeout_s=_defer_timeout(defer_timeout_s),
    )

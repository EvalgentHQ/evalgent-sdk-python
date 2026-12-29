"""``python -m evalgent_sdk verify``: is this process set up to send to Evalgent?

Six checks, each a pass or a fail with a fix: the SDK's switches (on, and well formed), the
key, the ingest address, reaching ingest with the key, the agent's ID, the framework. Settings are read as ``init()`` reads them. The
key is never printed (only its kind and region, ``evg_us_ing_…``).

Only one request is made, and only when the switches, key, address and agent ID pass (with the
SDK switched off, ``EVALGENT_ENABLED=false``, nothing is sent): the start-up signal
``init()`` sends (``POST /v1/agents/{agent_id}/started``, the same body, user-agent
``evalgent-sdk/<version> (verify)``), tried once with short timeouts. Its answer says whether
the key was taken and whether Evalgent has an agent with this ID. Like ``init()``'s, it records
that the agent started (an onboarded agent's last start, else a sighting with its labels);
it carries no call, no audio and no setup.
"""

from __future__ import annotations

import importlib.metadata
import json
import re
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Final, Literal, cast
from urllib.parse import quote

import httpx

from evalgent_sdk import _calls, _config
from evalgent_sdk._config import (
    AgentIdSource,
    Config,
    ConfigError,
    agent_id_from_name,
    environment_of,
    is_agent_id,
)
from evalgent_sdk._version import __version__

__all__ = ["Check", "VerifyResult", "verify"]

# init()'s own rules, so verify judges as it does.
_KEY_PATTERN: Final = _config._KEY  # pyright: ignore[reportPrivateUsage]
_ingest_url: Final = _config._ingest_url  # pyright: ignore[reportPrivateUsage]
_program: Final = _config._program  # pyright: ignore[reportPrivateUsage]

Status = Literal["pass", "fail", "skip"]

# One request, no retries. The start-up signal can take a few seconds when the server is cold
# (a staging test on 2026-12-28 saw 1.3-5 s), so: connect 5 s, waiting for the answer 15 s.
_TIMEOUT: Final = httpx.Timeout(15.0, connect=5.0)
_ENV_KEY: Final = "EVALGENT_OBS_API_KEY"

# What the SDK supports (pyproject's extras; README "Install"): its name, its distribution,
# the oldest version with everything, the oldest with part, and the first not supported.
_SUPPORT: Final = (
    ("pipecat", "pipecat-ai", (0, 0, 68), (0, 0, 55), (2,)),
    ("livekit", "livekit-agents", (1, 2, 3), (1, 2, 3), (2,)),
)

_ADD_AGENT: Final = (
    "add the agent with this ID in Evalgent (Agents > Add agent), or set EVALGENT_AGENT_ID "
    "to the ID of one you added"
)
# What ingest's error codes mean for the key (the ones the start-up signal can answer).
_KEY_ERRORS: Final[Mapping[str, str]] = {
    "invalid_api_key": "copy the ingest key again from Evalgent, in full",
    "api_key_revoked": "the key was revoked: make a new ingest key in Evalgent",
    "api_key_expired": "the key expired: make a new ingest key in Evalgent",
    "unauthorized": "copy the ingest key again from Evalgent, in full",
    "region_mismatch": "the key is another region's: leave EVALGENT_INGEST_URL unset, or set "
    "it to that region's address",
    "wrong_key_type": "use an ingest key (evg_..._ing_...)",
    "insufficient_scope": "use an ingest key (evg_..._ing_...)",
    "module_not_enabled": "turn Observe on for your organization in Evalgent",
}


@dataclass(frozen=True)
class Check:
    name: str  # switches, key, address, connection, agent_id, framework
    status: Status
    message: str
    fix: str | None = None  # what to do, when it didn't pass


@dataclass(frozen=True)
class VerifyResult:
    ok: bool  # every check passed
    checks: tuple[Check, ...]
    sdk_version: str = __version__
    agent_id: str | None = None
    agent_id_source: AgentIdSource | None = None
    ingest_url: str | None = None
    framework: str | None = None
    framework_version: str | None = None
    agent_status: str | None = None  # ingest's: received, not_onboarded or archived

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def report(self) -> str:
        """The checks, a line each (and a fix under each that didn't pass)."""
        marks = {"pass": "[ok]  ", "fail": "[FAIL]", "skip": "[skip]"}
        lines = [f"Evalgent SDK {self.sdk_version}: checking this setup"]
        for check in self.checks:
            lines.append(f"  {marks[check.status]} {check.name}: {check.message}")
            if check.fix and check.status != "pass":
                lines.append(f"         fix: {check.fix}")
        lines.append("All checks passed." if self.ok else "Not ready: fix the checks above.")
        return "\n".join(lines)


def _text(value: str | None, env: str, environ: Mapping[str, str]) -> str | None:
    if value is not None:
        return value.strip() or None
    return environ.get(env, "").strip() or None


# init()'s switches read from the environment: true/false, 1/0, yes/no, on/off, else init()
# refuses to start. (The capture setting falls back to OpenTelemetry's when ours isn't set.)
_SWITCHES: Final = (
    ("EVALGENT_CAPTURE_CONTENT", "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"),
    ("EVALGENT_TRACE", None),
    ("EVALGENT_DEFER_UPLOAD", None),
)
_DEFER_TIMEOUT_MAX_S: Final = _config._DEFER_TIMEOUT_MAX_S  # pyright: ignore[reportPrivateUsage]


def _switch(name: str, fallback: str | None, environ: Mapping[str, str]) -> tuple[str, bool] | None:
    """The variable that sets a switch and its value, or None when neither is set. Raises
    ConfigError for a value init() refuses."""
    for source in (name, fallback):
        if source is None:
            continue
        value = _text(None, source, environ)
        if value is None:
            continue
        if value.lower() in _config._TRUE:  # pyright: ignore[reportPrivateUsage]
            return source, True
        if value.lower() in _config._FALSE:  # pyright: ignore[reportPrivateUsage]
            return source, False
        raise ConfigError(f"{source} is true or false")
    return None


def _switches(environ: Mapping[str, str]) -> Check:
    """The kill switch and the other switches init() reads from the environment."""
    fix_value = "set it to true or false (or 1/0, yes/no, on/off), or unset it"
    try:
        enabled = _switch("EVALGENT_ENABLED", None, environ)
    except ConfigError as exc:
        return Check("switches", "fail", f"{exc}: init() won't start", fix_value)
    if enabled is not None and not enabled[1]:
        return Check(
            "switches",
            "fail",
            "the SDK is switched off (EVALGENT_ENABLED=false): init() sends nothing",
            "unset EVALGENT_ENABLED, or set it to true, for this agent to send to Evalgent",
        )
    try:
        for name, fallback in _SWITCHES:
            _switch(name, fallback, environ)
    except ConfigError as exc:
        return Check("switches", "fail", f"{exc}: init() won't start", fix_value)
    wait = _text(None, "EVALGENT_DEFER_TIMEOUT_S", environ)
    try:
        bad = wait is not None and not 0 <= float(wait) <= _DEFER_TIMEOUT_MAX_S
    except ValueError:
        bad = True
    if bad:
        return Check(
            "switches",
            "fail",
            "EVALGENT_DEFER_TIMEOUT_S isn't a number of seconds from 0 to "
            f"{_DEFER_TIMEOUT_MAX_S:.0f}: init() won't start",
            f"set it to 0 to {_DEFER_TIMEOUT_MAX_S:.0f}, or unset it (30 s)",
        )
    return Check("switches", "pass", "on")


def _key(given: str | None, environ: Mapping[str, str]) -> tuple[Check, str | None, str | None]:
    """The key's check, the key and its region (None when it fails)."""
    key = _text(given, _ENV_KEY, environ)
    if key is None:
        if environ.get("EVALGENT_API_KEY", "").strip():
            return (
                Check(
                    "key",
                    "fail",
                    f"{_ENV_KEY} isn't set (EVALGENT_API_KEY is set, but that one is Testing's)",
                    f"set {_ENV_KEY} to your Observe ingest key (evg_..._ing_...)",
                ),
                None,
                None,
            )
        return (
            Check(
                "key",
                "fail",
                f"{_ENV_KEY} isn't set",
                f"set {_ENV_KEY} to your ingest key from Evalgent (evg_..._ing_...)",
            ),
            None,
            None,
        )
    found = _KEY_PATTERN.match(key)
    if found is None:
        return (
            Check(
                "key",
                "fail",
                f"{_ENV_KEY} isn't an Evalgent key (evg_...)",
                "copy the ingest key again from Evalgent, in full, with no quotes or spaces",
            ),
            None,
            None,
        )
    region, kind = found.group(1), found.group(2)
    shown = f"evg_{region}_{kind}_…"
    if kind == "mgt":
        return (
            Check(
                "key",
                "fail",
                f"{shown} is a management key",
                "the SDK takes an ingest key (evg_..._ing_...): make one in Evalgent",
            ),
            None,
            None,
        )
    return Check("key", "pass", f"{shown} (ingest key, region {region})"), key, region


def _address(
    given: str | None, region: str | None, environ: Mapping[str, str]
) -> tuple[Check, str | None]:
    url = _text(given, "EVALGENT_INGEST_URL", environ)
    if region is None and url is None:
        return Check("address", "skip", "needs a valid key (its region names the address)"), None
    try:
        resolved = _ingest_url(url, region or "")
    except ConfigError as exc:
        fix = (
            "leave EVALGENT_INGEST_URL unset for Evalgent's own address, or use https://"
            if url
            else "set EVALGENT_INGEST_URL to your region's ingest address"
        )
        return Check("address", "fail", str(exc), fix), None
    where = "from EVALGENT_INGEST_URL" if url else f"region {region}'s default"
    return Check("address", "pass", f"{resolved} ({where})"), resolved


def _agent(
    given: str | None, environ: Mapping[str, str], program: Callable[[], str]
) -> tuple[Check, str | None, AgentIdSource | None]:
    """The agent ID as ``init()`` takes it. The program's name doesn't pass: Evalgent keeps
    calls only for an agent added with that ID, and it's rarely what was meant."""
    agent = _text(given, "EVALGENT_AGENT_ID", environ)
    named_by = "--agent-id" if given and given.strip() else "EVALGENT_AGENT_ID"
    if agent is not None:
        if not is_agent_id(agent):
            return (
                Check(
                    "agent_id",
                    "fail",
                    "EVALGENT_AGENT_ID isn't an agent ID (up to 128 letters, digits, '.', '_' "
                    "or '-', starting with a letter or digit)",
                    "set EVALGENT_AGENT_ID to the agent's ID as shown in Evalgent",
                ),
                None,
                None,
            )
        return Check("agent_id", "pass", f"{agent} (from {named_by})"), agent, "explicit"
    service = _text(None, "OTEL_SERVICE_NAME", environ)
    if service is not None:
        agent = agent_id_from_name(service)
        return (
            Check("agent_id", "pass", f"{agent} (from OTEL_SERVICE_NAME; EVALGENT_AGENT_ID unset)"),
            agent,
            "service",
        )
    agent = agent_id_from_name(program())
    # Run as python -m evalgent_sdk, the program is verify itself: the agent's isn't known.
    named = "" if agent == "evalgent-sdk" else f" ({agent!r})"
    return (
        Check(
            "agent_id",
            "fail",
            "no agent ID set (EVALGENT_AGENT_ID or OTEL_SERVICE_NAME): calls would be sent "
            f"under the program's name{named}, which Evalgent keeps only for an agent added "
            "with that ID",
            "set EVALGENT_AGENT_ID to your agent's ID in Evalgent (a service running many "
            "agents: also pass each call's with evalgent_sdk.agent(...))",
        ),
        None,
        "program",
    )


def _parse(text: str) -> tuple[int, ...]:
    """A version's leading numbers: ``1.8.6`` -> (1, 8, 6), ``0.0.68.dev1`` -> (0, 0, 68)."""
    parts: list[int] = []
    for piece in text.split("."):
        digits = re.match(r"\d+", piece)
        if digits is None:
            break
        parts.append(int(digits.group()))
        if digits.group() != piece:
            break
    return tuple(parts)


def _installed_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _framework(
    installed: Callable[[str], str | None],
) -> tuple[Check, str | None, str | None]:
    found: list[tuple[str, str, str]] = []  # name, version, how supported
    for name, distribution, full, part, stop in _SUPPORT:
        got = installed(distribution)
        if got is None:
            continue
        at = _parse(got)
        if at >= stop or at < part:
            how = "unsupported"
        elif at < full:
            how = "partial"
        else:
            how = "full"
        found.append((name, got, how))
    if not found:
        return (
            Check(
                "framework",
                "fail",
                "neither Pipecat (pipecat-ai) nor LiveKit Agents (livekit-agents) is installed "
                "here; the SDK observes only those",
                "run verify in the agent's environment (the same virtualenv)",
            ),
            None,
            None,
        )
    said = ", ".join(f"{n} {v}" for n, v, _ in found)
    usable = [f for f in found if f[2] != "unsupported"]
    if not usable:
        return (
            Check(
                "framework",
                "fail",
                f"{said}: not a supported version (Pipecat 0.0.55 to 1.x, LiveKit Agents 1.2.3 "
                "to 1.x)",
                "upgrade the framework, or use the SDK release that supports yours",
            ),
            found[0][0],
            found[0][1],
        )
    name, got, how = usable[0]
    note = (
        "supported in part (no traces before Pipecat 0.0.68)" if how == "partial" else "supported"
    )
    return Check("framework", "pass", f"{said}: {note}"), name, got


def _connection(
    url: str, key: str, agent: str, payload: Mapping[str, str], client: httpx.Client | None
) -> tuple[Check, Check, str | None]:
    """The start-up signal, once: the connection's check, the agent's, and ingest's status."""
    path = f"{url}/v1/agents/{quote(agent, safe='')}/started"
    headers = {
        "authorization": f"Bearer {key}",
        "user-agent": f"evalgent-sdk/{__version__} (verify)",
        "idempotency-key": str(uuid.uuid4()),
    }
    agent_ok = Check("agent_id", "pass", f"{agent}: an agent in Evalgent")
    try:
        http = client or httpx.Client(timeout=_TIMEOUT, follow_redirects=False)
        try:
            resp = http.post(path, json=dict(payload), headers=headers)
        finally:
            if client is None:
                http.close()
    except httpx.TimeoutException:
        return (
            Check(
                "connection",
                "fail",
                f"no answer from {url} in time",
                "check the network allows outbound HTTPS to this address (proxy, firewall)",
            ),
            Check("agent_id", "skip", f"{agent} (not checked: Evalgent wasn't reached)"),
            None,
        )
    except httpx.HTTPError as exc:
        return (
            Check(
                "connection",
                "fail",
                f"couldn't reach {url} ({type(exc).__name__})",
                "check the address and that this machine can reach it (DNS, proxy, firewall)",
            ),
            Check("agent_id", "skip", f"{agent} (not checked: Evalgent wasn't reached)"),
            None,
        )
    code = _code(resp)
    if resp.status_code < 300:
        status = _status(resp)
        connected = Check("connection", "pass", f"reached {url}; the key was accepted")
        if status == "not_onboarded":
            return (
                connected,
                Check(
                    "agent_id",
                    "fail",
                    f"Evalgent has no agent with the ID {agent!r} (it is listed among the "
                    "agents seen)",
                    _ADD_AGENT,
                ),
                status,
            )
        if status == "archived":
            return (
                connected,
                Check(
                    "agent_id",
                    "fail",
                    f"the agent {agent!r} is archived in Evalgent",
                    "restore the agent in Evalgent, or use another agent's ID",
                ),
                status,
            )
        return connected, agent_ok, status
    if code == "agent_not_allowed":
        return (
            Check("connection", "pass", f"reached {url}; the key was accepted"),
            Check(
                "agent_id",
                "fail",
                f"this key is tied to another agent, not {agent!r}",
                "set EVALGENT_AGENT_ID to the key's agent, or make a key for this agent",
            ),
            None,
        )
    if code in _KEY_ERRORS:
        return (
            Check("connection", "fail", f"Evalgent refused the key ({code})", _KEY_ERRORS[code]),
            Check("agent_id", "skip", f"{agent} (not checked: the key was refused)"),
            None,
        )
    if resp.status_code == 429:
        fix = "wait a minute and run verify again"
    elif resp.status_code >= 500:
        fix = "Evalgent isn't answering right now: run verify again in a minute"
    else:
        fix = "check EVALGENT_INGEST_URL points at Evalgent's ingest address"
    return (
        Check("connection", "fail", f"{url} answered {resp.status_code} ({code})", fix),
        Check("agent_id", "skip", f"{agent} (not checked)"),
        None,
    )


def _code(resp: httpx.Response) -> str:
    try:
        return str(resp.json()["error"]["code"])[:60]
    except (ValueError, KeyError, TypeError):
        return f"HTTP {resp.status_code}"


def _status(resp: httpx.Response) -> str | None:
    try:
        reply: object = resp.json()
    except ValueError:
        return None
    if not isinstance(reply, Mapping):
        return None
    status: object = cast("Mapping[str, object]", reply).get("status")
    return status[:40] if isinstance(status, str) else None


def verify(
    *,
    api_key: str | None = None,
    agent_id: str | None = None,
    ingest_url: str | None = None,
    environ: Mapping[str, str] | None = None,
    client: httpx.Client | None = None,
    installed: Callable[[str], str | None] = _installed_version,
    program: Callable[[], str] = _program,
) -> VerifyResult:
    """Check this setup: the key, the ingest address, reaching ingest with the key, the agent's
    ID, the framework. Arguments as ``init()``'s, else the environment. Never raises; makes at
    most one request (see the module's doc)."""
    import os

    env: Mapping[str, str] = os.environ if environ is None else environ
    switches_check = _switches(env)
    key_check, key, region = _key(api_key, env)
    address_check, url = _address(ingest_url, region, env)
    agent_check, agent, source = _agent(agent_id, env, program)
    agent_origin = "--agent-id" if agent_id and agent_id.strip() else "EVALGENT_AGENT_ID"
    framework_check, framework, framework_version = _framework(installed)
    status: str | None = None
    if switches_check.status != "pass":
        connection_check = Check(
            "connection", "skip", "not tried: the SDK's switches are off or malformed"
        )
    elif key is not None and url is not None and agent is not None and source is not None:
        config = Config(
            api_key=key,
            agent_id=agent,
            ingest_url=url,
            environment=environment_of(
                _text(None, "EVALGENT_ENVIRONMENT", env) or _text(None, "ENVIRONMENT", env)
            ),
            build=_text(None, "EVALGENT_BUILD", env) or _text(None, "SERVICE_VERSION", env),
            agent_id_source=source,
        )
        payload = _calls.started_payload(config, framework or "unknown", framework_version)
        try:
            connection_check, agent_check, status = _connection(url, key, agent, payload, client)
        except Exception as exc:  # never raises
            connection_check = Check("connection", "fail", f"check failed ({type(exc).__name__})")
        if agent_check.status == "pass":
            origin = "OTEL_SERVICE_NAME" if source == "service" else agent_origin
            agent_check = Check("agent_id", "pass", f"{agent_check.message} (from {origin})")
    else:
        connection_check = Check(
            "connection", "skip", "not tried: needs a valid key, address and agent ID"
        )
    checks = (
        switches_check,
        key_check,
        address_check,
        connection_check,
        agent_check,
        framework_check,
    )
    return VerifyResult(
        ok=all(c.status == "pass" for c in checks),
        checks=checks,
        agent_id=agent,
        agent_id_source=source,
        ingest_url=url,
        framework=framework,
        framework_version=framework_version,
        agent_status=status,
    )

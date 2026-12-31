"""Evalgent's SDK for voice agents.

    import evalgent
    evalgent.init()   # once at start-up, before the Pipecat pipeline worker is built

    with evalgent.agent(agent_id):   # a service running many agents: each call's own
        worker = PipelineWorker(...)

Settings come from ``init()``'s arguments, else the environment: ``EVALGENT_OBS_API_KEY``,
``EVALGENT_AGENT_ID``, ``EVALGENT_INGEST_URL``, ``EVALGENT_BUILD`` (else ``SERVICE_VERSION``),
``EVALGENT_ENVIRONMENT`` (else Pipecat's ``ENVIRONMENT``; production when neither is set). A
missing or malformed setting logs an error and leaves the agent as it was. Nothing the SDK does
raises into the agent. Each call's agent is the one given with ``agent(...)``, else the service's.
For LiveKit, see ``evalgent.livekit``.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import importlib.util
import logging
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import version

from evalgent import _agent, _calls, _config, _consent, _instructions
from evalgent._agent import agent
from evalgent._background import Background
from evalgent._client import Client
from evalgent._config import Config, ConfigError, Record, Redact, load
from evalgent._tracing import Tracing
from evalgent._verify import VerifyResult, verify
from evalgent._version import __version__

__all__ = [
    "VerifyResult",
    "__version__",
    "abort_recording",
    "agent",
    "discard_recording",
    "flush",
    "init",
    "upload_recording",
    "verify",
]

log = logging.getLogger("evalgent")

_EXIT_FLUSH_S = 5.0  # the exit flush in all


@dataclass
class _State:
    config: Config
    background: Background
    tracing: Tracing
    pipecat: bool
    started: concurrent.futures.Future[None] | None = None  # the start-up signal
    fetched: concurrent.futures.Future[bool] | None = None  # Evalgent's instructions at start-up


# The frameworks the SDK observes: (its name, its module, its distribution).
_FRAMEWORKS = (
    ("pipecat", "pipecat", "pipecat-ai"),
    ("livekit", "livekit.agents", "livekit-agents"),
)


_lock = threading.Lock()
_state: _State | None = None
_disabled = False  # the kill switch was off at init() (EVALGENT_ENABLED=false, enabled=False)
_exit_hooked = False


def init(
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
    enabled: bool | None = None,
    capture_content: bool | None = None,
    redact: Redact | None = None,
    trace: bool | None = None,
    defer_upload: bool | None = None,
    defer_timeout_s: float | None = None,
) -> bool:
    """Start observing this process's calls; True when on. Call it once at start-up, before
    any pipeline worker is built; a second call does nothing.

    ``record`` is True (every call), False (none), or a function of the call's ID, asked when
    the call ends (for example, whether the caller consented; an async one has 5 s to answer).
    ``announce=False`` keeps the agent's setup (its prompt, tools and services) from being read
    and sent. A setup is announced when Evalgent asks for it, once 3 calls have run it,
    so a prompt filled in with a caller's details isn't sent unless the same one repeats in 3
    calls; give ``prompt_template`` (the prompt as written, before it is filled in) to have it
    announced at the first call. An agent whose calls Evalgent refuses (not added yet, or
    Monitoring off) has its setup announced the same way, when Evalgent asks for it.
    Evalgent can also ask the SDK to send less (README, "How Evalgent adjusts the SDK"): never
    more than these settings allow.
    ``end_wait_s`` (default 5) is how long a call's end waits for its sends before they carry
    on in the background. ``ingest_url`` (else ``EVALGENT_INGEST_URL``) overrides Evalgent's
    default ingest address: for another region, a local run or a self-hosted Evalgent.
    ``agent_name`` (else ``EVALGENT_AGENT_NAME``) is an optional readable name, shown in
    Evalgent beside the agent's ID; up to 100 characters, sent only when the process starts.

    Privacy and consent (see the README's "Privacy and consent"):
    ``enabled=False`` (else ``EVALGENT_ENABLED=false``) makes this a no-op: nothing patched,
    no thread, nothing sent; it returns False.
    ``capture_content=False`` (else ``EVALGENT_CAPTURE_CONTENT``, else
    ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT``) strips transcripts, LLM messages,
    prompts and tool arguments and results from the spans Evalgent gets.
    ``redact(name, value)`` returns the value to send, or None to drop it: on every span
    attribute Evalgent gets and on the announced setup's prompt and tools.
    ``trace=False`` (else ``EVALGENT_TRACE``) sends no spans; with it on, a Pipecat worker the
    client built with ``enable_tracing=False`` keeps that.
    ``defer_upload=True`` (else ``EVALGENT_DEFER_UPLOAD``) uploads a call's recording only
    after ``upload_recording(call)``, waited for ``defer_timeout_s`` (default 30, else
    ``EVALGENT_DEFER_TIMEOUT_S``) after the call ends; otherwise it is deleted unsent.
    """
    global _state, _disabled
    try:
        with _lock:
            try:
                on = _config.enabled(enabled)
            except ConfigError as exc:
                log.error("evalgent: not started: %s", exc)
                return False
            if not on:
                _disabled = True
                log.info(
                    "evalgent: disabled (EVALGENT_ENABLED=false or enabled=False); nothing is sent"
                )
                return False
            _disabled = False
            if _state is not None:
                log.debug("evalgent: init() was already called")
                return True
            try:
                config = load(
                    api_key=api_key,
                    agent_id=agent_id,
                    ingest_url=ingest_url,
                    build=build,
                    environment=environment,
                    record=record,
                    announce=announce,
                    prompt_template=prompt_template,
                    end_wait_s=end_wait_s,
                    agent_name=agent_name,
                    capture_content=capture_content,
                    redact=redact,
                    trace=trace,
                    defer_upload=defer_upload,
                    defer_timeout_s=defer_timeout_s,
                )
            except ConfigError as exc:
                log.error("evalgent: not started: %s", exc)
                return False
            framework = _framework()  # before the SDK imports Pipecat for its hook
            state = _State(config, Background(), Tracing(config), pipecat=False)
            if importlib.util.find_spec("pipecat") is not None:
                if not _install_pipecat(state):
                    return False
                state.pipecat = True
            _calls.remove_leftovers()
            _instructions.STORE.reset()
            _state = state
            _hook_exit()
            _fetch_instructions(state, framework)
            _send_started(state, framework)
            log.info("evalgent: observing agent %s (%s)", config.agent_id, config.environment)
            return True
    except Exception as exc:  # never into the agent
        log.error("evalgent: not started (%s)", type(exc).__name__)
        return False


def _installed(module: str) -> object | None:
    try:
        return importlib.util.find_spec(module)
    except (ImportError, ValueError):  # a missing parent package
        return None


def _framework(
    modules: Mapping[str, object] = sys.modules,
    installed: Callable[[str], object | None] = _installed,
) -> str | None:
    """The framework this agent runs: the one it imported (before init()), else the one
    installed; None for neither."""
    for name, module, _ in _FRAMEWORKS:
        if modules.get(module) is not None:
            return name
    for name, module, _ in _FRAMEWORKS:
        if installed(module) is not None:
            return name
    return None


def _fetch_instructions(state: _State, framework: str | None) -> None:
    """Evalgent's instructions, asked for once a process, in the background: never waited
    for, never raising; until they come (or if they don't), the defaults."""
    try:
        fetch = _instructions.fetch(state.config, framework, [state.config.agent_id])
        state.fetched = state.background.submit(fetch, tracked=False)
    except Exception as exc:
        log.debug("evalgent: Evalgent's instructions weren't asked for (%s)", type(exc).__name__)


def _send_started(state: _State, framework: str | None) -> None:
    """The start-up signal, once a process, in the background: never waited for,
    never raising."""
    try:
        if framework is None:
            log.debug("evalgent: no Pipecat or LiveKit here; no start-up signal")
            return
        distribution = next(d for name, _, d in _FRAMEWORKS if name == framework)
        try:
            framework_version: str | None = version(distribution)
        except Exception:
            framework_version = None
        payload = _calls.started_payload(state.config, framework, framework_version)
        signal = _calls.started(Client(state.config), payload)
        state.started = state.background.submit(signal, tracked=False)
    except Exception as exc:
        log.debug("evalgent: the start-up signal wasn't sent (%s)", type(exc).__name__)


def _install_pipecat(state: _State) -> bool:
    try:
        from evalgent import _pipecat

        client = Client(state.config)
        _pipecat.install(_pipecat.Observed(state.config, client, state.background, state.tracing))
    except Exception as exc:
        log.error("evalgent: not started: Pipecat couldn't be observed (%s)", type(exc).__name__)
        return False
    return True


def upload_recording(call: object) -> bool:
    """Consent given: this call's recording may be uploaded (with ``defer_upload``, it isn't
    without this). ``call`` is the call's ID (Pipecat: its ``conversation_id``; LiveKit: the
    room's SID) or its handle (the Pipecat ``PipelineWorker`` or LiveKit ``AgentSession``).
    Call it during the call or within ``defer_timeout_s`` after it ends. False when the call
    isn't known or its recording was already discarded. Never raises."""
    try:
        return _consent.decide(call, "upload")
    except Exception as exc:
        log.warning("evalgent: upload_recording() failed (%s)", type(exc).__name__)
        return False


def discard_recording(call: object) -> bool:
    """No consent: this call's recording is deleted unsent at the call's end, whatever
    ``record`` says; final. ``call`` as for ``upload_recording``. Never raises."""
    try:
        return _consent.decide(call, "discard")
    except Exception as exc:
        log.warning("evalgent: discard_recording() failed (%s)", type(exc).__name__)
        return False


def abort_recording(call: object) -> bool:
    """Stop recording this call now: nothing more is written, what was recorded is deleted
    and nothing is uploaded; final. The call itself goes on, still observed. ``call`` as for
    ``upload_recording``. Never raises."""
    try:
        return _consent.abort(call)
    except Exception as exc:
        log.warning("evalgent: abort_recording() failed (%s)", type(exc).__name__)
        return False


def flush(timeout_s: float = 30.0) -> bool:
    """Wait for what is still being sent (calls' details, recordings, announcements) and send
    the spans held back; True when all of it went within ``timeout_s``. Call it before the
    process exits (it blocks)."""
    state = _state
    if state is None:
        return True
    try:
        deadline = time.monotonic() + max(0.0, timeout_s)  # one budget for both
        sent = state.background.wait(timeout_s)
        traced = state.tracing.flush(max(0.0, deadline - time.monotonic()))
        return sent and traced
    except Exception as exc:
        log.warning("evalgent: flush failed (%s)", type(exc).__name__)
        return False


def _at_exit() -> None:
    """Before the interpreter shuts down, while threads can still start (the sends need them):
    what is still being sent, the SDK's own provider shut down, then the SDK's thread
    stopped, all within ``_EXIT_FLUSH_S``. Nothing gets out of it, a second Ctrl-C included."""
    state = _state
    if state is None:
        return
    deadline = time.monotonic() + _EXIT_FLUSH_S
    try:
        if not flush(_EXIT_FLUSH_S):
            log.warning("evalgent: not everything was sent before the process exited")
        state.tracing.shutdown(max(0.0, deadline - time.monotonic()))
    except BaseException as exc:
        log.warning("evalgent: the exit flush stopped (%s)", type(exc).__name__)
    try:
        state.background.stop(max(0.1, min(1.0, deadline - time.monotonic())))
    except BaseException as exc:
        log.warning("evalgent: the SDK's thread didn't stop (%s)", type(exc).__name__)


def _hook_exit() -> None:
    global _exit_hooked
    if _exit_hooked:
        return
    _exit_hooked = True
    # Imported first, the thread pool's own exit hook runs after ours (they run in reverse):
    # the sends' DNS lookups still have their executor.
    import concurrent.futures.thread  # noqa: F401  # pyright: ignore[reportUnusedImport]

    register = getattr(threading, "_register_atexit", None)  # runs before threads are joined
    try:
        if callable(register):
            register(_at_exit)
            return
    except RuntimeError:  # already shutting down
        return
    atexit.register(_at_exit)


def _uninstall() -> None:  # pyright: ignore[reportUnusedFunction] - the tests'
    """Undo ``init()`` (tests). Span processors stay on their providers: OpenTelemetry has no
    way to remove one."""
    global _state, _disabled
    _agent.reset()
    _consent.reset()
    _instructions.STORE.reset()
    with _lock:
        _disabled = False
        state, _state = _state, None
        if state is None:
            return
        state.tracing.uninstall()
        if state.pipecat:
            from evalgent import _pipecat

            _pipecat.uninstall()
        livekit = sys.modules.get("evalgent.livekit")
        if livekit is not None:
            livekit.uninstall()  # its transfer hook
        state.background.stop()

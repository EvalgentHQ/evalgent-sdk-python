"""What leaves the process: content stripped (``capture_content=False``) and the client's
``redact`` hook, applied to the spans Evalgent gets (in Evalgent's exporter only: the client's
own exporters see what they saw before) and to the setup the SDK announces.

Content is what a caller or the agent said or was given: transcripts, LLM messages and
outputs, the system prompt, tool definitions, arguments and results, and LiveKit's ``lk.pii.*``
attributes. Kept: span names, timings, token counts, model and vendor ids, turn numbers, errors
and Evalgent's own names.

The hook never raises into the agent: one that fails drops the attribute it was given, with
one warning per process.

**Markers.** Each span Evalgent gets says what the client's settings took from it, so Evalgent
can say "withheld (your SDK settings)" instead of "needs X" (names only, never values):
``evalgent.privacy.content_withheld`` (``capture_content=False``), ``evalgent.privacy.redacted``
with ``evalgent.privacy.redacted_keys`` (the sorted names of the attributes the hook dropped or
changed on that span or its events, at most ``REDACTED_KEYS_MAX``) and
``evalgent.privacy.recording`` (``"off_by_customer"`` with ``record=False``).

**Evalgent's ``send_content``.** Where Evalgent holds back an agent's content
(``_instructions``), that agent's spans lose their content too, as with
``capture_content=False`` (without the marker: it isn't the client's setting). It can only
take content away, never put back what the client's settings strip.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from collections.abc import Mapping, Sequence
from typing import Any, Final, cast

from opentelemetry.sdk.trace import Event, ReadableSpan

from evalgent import _instructions
from evalgent._config import Config, Redact
from evalgent._setup import Setup, Tool

__all__ = [
    "CONTENT_KEYS",
    "CONTENT_PREFIXES",
    "CONTENT_WITHHELD",
    "RECORDING",
    "RECORDING_OFF",
    "REDACTED",
    "REDACTED_KEYS",
    "REDACTED_KEYS_MAX",
    "Filter",
    "is_content",
    "redacted_setup",
]

log = logging.getLogger("evalgent")

# Content attributes, by exact name: Pipecat's (its LLM, STT, TTS, tool and turn spans), the
# OpenTelemetry GenAI conventions' and LiveKit's.
CONTENT_KEYS: Final = frozenset(
    {
        # Pipecat
        "input",
        "output",
        "text",
        "text_output",
        "transcript",
        "messages",
        "system",
        "system_instruction",
        "system_instructions",
        "tools",
        "tools.definitions",
        "tool.arguments",
        "tool.result",
        "response.output_items",
        "user_id",
        # OpenTelemetry GenAI
        "gen_ai.system_instructions",
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "gen_ai.tool.call.arguments",
        "gen_ai.tool.call.result",
        "gen_ai.tool.definitions",
        "gen_ai.tool.description",
        "gen_ai.retrieval.documents",
        "gen_ai.retrieval.query.text",
        "gen_ai.memory.query.text",
        "gen_ai.memory.records",
        "gen_ai.evaluation.explanation",
        # OpenInference / Traceloop names some clients' instrumentations use
        "input.value",
        "output.value",
    }
)
# ... and by prefix: LiveKit marks every attribute that may carry content or a person's details
# as lk.pii.*; the older GenAI conventions put messages under gen_ai.prompt.* and
# gen_ai.completion.*.
CONTENT_PREFIXES: Final = (
    "lk.pii.",
    "gen_ai.prompt",
    "gen_ai.completion",
    "llm.input_messages",
    "llm.output_messages",
)
# Evalgent's own names: never content, never given to the hook (without them Evalgent can't
# tell whose span it is).
_OWN: Final = "evalgent."
_SCALARS: Final = (str, bool, int, float)

# The markers (names only, never values).
CONTENT_WITHHELD: Final = "evalgent.privacy.content_withheld"
REDACTED: Final = "evalgent.privacy.redacted"
REDACTED_KEYS: Final = "evalgent.privacy.redacted_keys"
RECORDING: Final = "evalgent.privacy.recording"
RECORDING_OFF: Final = "off_by_customer"
REDACTED_KEYS_MAX: Final = 32
_KEY_MAX: Final = 100


def is_content(name: str) -> bool:
    return name in CONTENT_KEYS or name.startswith(CONTENT_PREFIXES)


def _valid(value: object) -> bool:
    """An OpenTelemetry attribute value: a str, bool, int or float, or a sequence of one of
    them."""
    if isinstance(value, _SCALARS):
        return True
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        items: Sequence[object] = value  # pyright: ignore[reportUnknownVariableType]
        kinds = {type(item) for item in items}
        return len(kinds) <= 1 and all(isinstance(item, _SCALARS) for item in items)
    return False


class _Hook:
    """The client's hook, called safely: a failure or an unusable value drops the attribute,
    warned once a process."""

    def __init__(self, redact: Redact) -> None:
        self._redact = redact
        self._lock = threading.Lock()
        self._warned = False

    def _warn(self, message: str, *args: object) -> None:
        with self._lock:
            if self._warned:
                return
            self._warned = True
        log.warning(message, *args)

    def __call__(self, name: str, value: Any) -> Any:
        try:
            new = self._redact(name, value)
        except Exception as exc:
            self._warn(
                "evalgent: redact() failed (%s); the attributes it fails on aren't sent",
                type(exc).__name__,
            )
            return None
        if new is None or _valid(new):
            return new
        self._warn(
            "evalgent: redact() returned a %s, not a str, bool, int, float or a list of one; "
            "such attributes aren't sent",
            type(new).__name__,
        )
        return None


class Filter:
    """The attributes Evalgent gets: content stripped where ``capture_content`` is off, then
    the client's hook, and the markers saying so. ``active`` is False when there is nothing to
    do (the spans go as they are, without a copy)."""

    def __init__(self, config: Config) -> None:
        self._strip = not config.capture_content
        self._hook = _Hook(config.redact) if config.redact is not None else None
        self._recording_off = config.record is False

    @property
    def active(self) -> bool:
        return self._strip or self._hook is not None or self._recording_off

    def attributes(
        self,
        given: Mapping[str, Any] | None,
        changed: set[str] | None = None,
        withheld: bool = False,
    ) -> dict[str, Any]:
        """The attributes filtered; the names the hook dropped or changed go into ``changed``.
        ``withheld``: Evalgent holds back this span's content as well."""
        out: dict[str, Any] = {}
        strip = self._strip or withheld
        for name, value in (given or {}).items():
            if name.startswith(_OWN):
                out[name] = value
                continue
            if strip and is_content(name):
                continue
            if self._hook is not None:
                new = self._hook(name, value)
                if changed is not None and (new is None or (new is not value and new != value)):
                    changed.add(name)
                value = new
                if value is None:
                    continue
            out[name] = value
        return out

    def _marked(self, attributes: dict[str, Any], changed: set[str]) -> dict[str, Any]:
        """The markers, over any a span already carried."""
        if self._strip:
            attributes[CONTENT_WITHHELD] = True
        if changed:
            attributes[REDACTED] = True
            attributes[REDACTED_KEYS] = tuple(sorted(n[:_KEY_MAX] for n in changed))[
                :REDACTED_KEYS_MAX
            ]
        if self._recording_off:
            attributes[RECORDING] = RECORDING_OFF
        return attributes

    def span(self, span: ReadableSpan) -> ReadableSpan:
        """A copy of an ended span with its attributes and its events' attributes filtered,
        and the markers."""
        withheld = _withheld(span)
        if not self.active and not withheld:
            return span
        changed: set[str] = set()
        events = tuple(
            Event(e.name, self.attributes(e.attributes, changed, withheld), e.timestamp)
            for e in span.events
        )
        attributes = self._marked(self.attributes(span.attributes, changed, withheld), changed)
        return ReadableSpan(
            name=span.name,
            context=span.context,
            parent=span.parent,
            resource=span.resource,
            attributes=attributes,
            events=events,
            links=span.links,
            kind=span.kind,
            status=span.status,
            start_time=span.start_time,
            end_time=span.end_time,
            instrumentation_scope=span.instrumentation_scope,
        )

    def spans(self, spans: Sequence[ReadableSpan]) -> Sequence[ReadableSpan]:
        if not self.active and not _instructions.STORE.restricts_content():
            return spans
        return [self.span(s) for s in spans]


def _withheld(span: ReadableSpan) -> bool:
    """Whether Evalgent holds back the content of the agent this span is for."""
    if not _instructions.STORE.restricts_content():
        return False
    agent: object = (span.attributes or {}).get("evalgent.agent_id")
    return not _instructions.STORE.content_allowed(agent if isinstance(agent, str) else None)


def redacted_setup(setup: Setup, config: Config) -> Setup:
    """The setup with the client's hook applied to its prompt (``setup.prompt``) and each tool's
    description and parameters (``setup.tool.description``, ``setup.tool.parameters``), before
    its fingerprint is taken: the announcement and every call's details then agree. Services
    (vendor, model, voice, language) aren't content and aren't given to the hook."""
    if config.redact is None:
        return setup
    hook = _Hook(config.redact)
    prompt = setup.prompt
    if prompt is not None:
        new = hook("setup.prompt", prompt)
        prompt = new if isinstance(new, str) else None
    tools: list[Tool] = []
    for tool in setup.tools:
        description = tool.description
        if description is not None:
            new = hook("setup.tool.description", description)
            description = new if isinstance(new, str) else None
        parameters = tool.parameters
        if parameters is not None:
            new = _raw_hook(config.redact, "setup.tool.parameters", parameters)
            parameters = cast("Mapping[str, Any]", new) if isinstance(new, Mapping) else None
        tools.append(dataclasses.replace(tool, description=description, parameters=parameters))
    return dataclasses.replace(setup, prompt=prompt, tools=tuple(tools))


def _raw_hook(redact: Redact, name: str, value: Mapping[str, Any]) -> object:
    """The hook on a tool's parameters (a JSON schema, a mapping: not an attribute value, so
    not checked as one); a failure drops them."""
    try:
        return redact(name, value)
    except Exception as exc:
        log.warning("evalgent: redact() failed (%s) on %s; not sent", type(exc).__name__, name)
        return None

"""The agent's setup as the SDK announces it, and its fingerprint.

The setup is the template only, read before any turn: the system prompt, the tools, and each
service's role, vendor, model, voice and language. Never a prompt filled in for a call.

The fingerprint is the SHA-256 of the setup's canonical JSON (keys sorted, no spaces, UTF-8),
in hex. Evalgent computes the same from what it receives, so the same setup is always the same
version; ``tests/fixtures/sdk/setup_fingerprints.json`` holds vectors both sides check.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = ["Service", "Setup", "Tool", "fingerprint"]

Role = Literal["stt", "llm", "tts", "s2s"]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str | None = None
    parameters: Mapping[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name}
        if self.description:
            out["description"] = self.description
        if self.parameters:
            out["parameters"] = dict(self.parameters)
        return out


@dataclass(frozen=True)
class Service:
    role: Role
    vendor: str | None = None
    model: str | None = None
    voice: str | None = None
    language: str | None = None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role}
        for name in ("vendor", "model", "voice", "language"):
            value = getattr(self, name)
            if value:
                out[name] = value
        return out


@dataclass(frozen=True)
class Setup:
    framework: str
    prompt: str | None = None
    tools: Sequence[Tool] = field(default_factory=tuple)
    services: Sequence[Service] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "framework": self.framework,
            "tools": sorted((t.as_dict() for t in self.tools), key=lambda t: t["name"]),
            "services": sorted(
                (s.as_dict() for s in self.services),
                key=lambda s: (s["role"], s.get("vendor", ""), s.get("model", "")),
            ),
        }
        if self.prompt:
            out["prompt"] = self.prompt
        return out

    @property
    def fingerprint(self) -> str:
        return fingerprint(self.as_dict())


def fingerprint(setup: Mapping[str, Any]) -> str:
    """SHA-256 (hex) of the setup's canonical JSON."""
    text = json.dumps(setup, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

"""The setup document and its fingerprint, against the vectors the server
checks too (tests/fixtures/sdk/setup_fingerprints.json)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from evalgent_sdk._setup import Service, Setup, Tool, fingerprint
from support import REPO

VECTORS: list[dict[str, Any]] = json.loads(
    (REPO / "tests" / "fixtures" / "sdk" / "setup_fingerprints.json").read_text(encoding="utf-8")
)["cases"]


def _from(document: dict[str, Any], *, shuffle: bool) -> Setup:
    tools = [Tool(t["name"], t.get("description"), t.get("parameters")) for t in document["tools"]]
    services = [
        Service(s["role"], s.get("vendor"), s.get("model"), s.get("voice"), s.get("language"))
        for s in document["services"]
    ]
    if shuffle:
        tools.reverse()
        services.reverse()
    return Setup(document["framework"], document.get("prompt"), tuple(tools), tuple(services))


@pytest.mark.parametrize("case", VECTORS, ids=[c["name"] for c in VECTORS])
def test_setup_fingerprint_vectors(case: dict[str, Any]) -> None:
    assert fingerprint(case["setup"]) == case["setup_id"]
    for shuffle in (False, True):  # the SDK sorts tools and services itself
        setup = _from(case["setup"], shuffle=shuffle)
        assert setup.as_dict() == case["setup"]
        assert setup.fingerprint == case["setup_id"]


def test_setup_fingerprint_is_canonical_json() -> None:
    document: dict[str, Any] = {
        "services": [],
        "framework": "pipecat",
        "tools": [],
        "prompt": "Namaste — नमस्ते",
    }
    text = '{"framework":"pipecat","prompt":"Namaste — नमस्ते","services":[],"tools":[]}'
    import hashlib

    assert fingerprint(document) == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert len(fingerprint(document)) == 64


def test_setup_empty_fields_left_out() -> None:
    setup = Setup(
        "pipecat",
        prompt="",
        tools=(Tool("t", description="", parameters={}),),
        services=(Service("tts", vendor="cartesia", model=None, voice="", language=None),),
    )
    assert setup.as_dict() == {
        "framework": "pipecat",
        "tools": [{"name": "t"}],
        "services": [{"role": "tts", "vendor": "cartesia"}],
    }

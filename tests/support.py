"""What the tests share: the settings, a fake Evalgent ingest and OpenTelemetry's reset."""

from __future__ import annotations

import asyncio
import io
import json
import math
import sys
from dataclasses import dataclass, field
from email.parser import BytesParser
from email.policy import HTTP
from pathlib import Path
from typing import Any, cast

import httpx
import numpy as np
from opentelemetry import trace
from opentelemetry.util._once import Once  # pyright: ignore[reportPrivateUsage]

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "examples" / "pipecat-agent"))  # fakes.py

INGEST = "http://ingest.localhost"
SECURE = "https://ingest.test"  # an HTTPS ingest address: the only kind instructions come from
CALLER_HZ = 440
AGENT_HZ = 880
KEY = "ev_" + "a" * 16 + "b" * 32  # an SDK key: ev_, 16-character public ID, 32-character secret
AGENT = "pipecat-example"


def reset_otel() -> None:
    """OpenTelemetry's global tracer provider unset again (it can be set once a process)."""
    trace._TRACER_PROVIDER_SET_ONCE = Once()  # pyright: ignore[reportPrivateUsage]
    trace._TRACER_PROVIDER = None  # pyright: ignore[reportPrivateUsage]


class WrappingProvider(trace.TracerProvider):
    """Like Logfire's provider: the API's class, an SDK provider inside as ``.provider``."""

    def __init__(self, inner: Any) -> None:
        self.provider = inner

    def get_tracer(self, *args: Any, **kwargs: Any) -> trace.Tracer:
        return self.provider.get_tracer(*args, **kwargs)


class OpaqueProvider(trace.TracerProvider):
    """Like ddtrace's provider: the API's class over something the SDK can't reach."""

    def __init__(self, hidden: Any) -> None:
        self._hidden = hidden

    def get_tracer(self, *args: Any, **kwargs: Any) -> trace.Tracer:
        return self._hidden.get_tracer(*args, **kwargs)


def tone(hz: int, sample_rate: int, samples: int, start: int) -> bytes:
    """A 16-bit sine, continuing from sample ``start``."""
    out = bytearray()
    for n in range(start, start + samples):
        value = int(8000 * math.sin(2 * math.pi * hz * n / sample_rate))
        out += value.to_bytes(2, "little", signed=True)
    return bytes(out)


def energy(samples: Any, hz: int, rate: int) -> float:
    """How much of a tone a channel holds (its spectrum around ``hz``)."""
    spectrum = np.abs(np.fft.rfft(np.asarray(samples, dtype=np.float64)))
    freqs = np.fft.rfftfreq(len(samples), 1 / rate)
    return float(spectrum[(freqs > hz - 20) & (freqs < hz + 20)].sum())


def channels(wav: bytes) -> tuple[Any, Any, int]:
    """The left and right samples of a 16-bit stereo WAV, and its rate."""
    import io
    import wave

    with wave.open(io.BytesIO(wav), "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth()) == (2, 2)
        frames: Any = np.frombuffer(audio.readframes(audio.getnframes()), dtype=np.int16)  # pyright: ignore[reportUnknownMemberType]
        rate = audio.getframerate()
    return frames[0::2], frames[1::2], rate


@dataclass
class Sent:
    method: str
    path: str
    headers: httpx.Headers
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body)

    def form(self) -> tuple[dict[str, str], bytes | None]:
        """A multipart body's fields and its file."""
        fields, file, _, _ = self.parts()
        return fields, file

    def parts(self) -> tuple[dict[str, str], bytes | None, str | None, str | None]:
        """A multipart body's fields, and its file with the file's name and content type."""
        head = f"content-type: {self.headers['content-type']}\r\n\r\n".encode()
        message = BytesParser(policy=HTTP).parsebytes(head + self.body)
        fields: dict[str, str] = {}
        file: bytes | None = None
        filename: str | None = None
        content_type: str | None = None
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            payload = part.get_payload(decode=True)
            assert isinstance(payload, bytes)
            if part.get_filename():
                file, filename, content_type = payload, part.get_filename(), part.get_content_type()
            else:
                fields[str(name)] = payload.decode()
        return fields, file, filename, content_type


def ogg_channels(data: bytes) -> tuple[Any, Any, int]:
    """The left and right samples of a stereo Ogg/Opus recording, decoded, and its rate."""
    import av

    left: list[Any] = []
    right: list[Any] = []
    rate = 0
    opened: Any = av.open(io.BytesIO(data))  # PyAV's types: partly untyped
    with opened as container:
        assert container.streams.audio[0].codec_context.channels == 2
        for frame in container.decode(audio=0):
            samples: Any = frame.to_ndarray()  # planar float: (2, n)
            left.append(samples[0])
            right.append(samples[1])
            rate = int(frame.sample_rate)
    numpy: Any = np
    return numpy.concatenate(left) * 32767, numpy.concatenate(right) * 32767, rate


def written(ingest: Ingest) -> list[str]:
    """What the SDK wrote in each request: a JSON body, or a recording's form fields (its audio
    left out: any byte can be in it), as text."""
    out: list[str] = []
    for sent in ingest.sent:
        if sent.headers.get("content-type", "").startswith("multipart/"):
            fields, _ = sent.form()
            out.append(json.dumps(fields))
        elif sent.headers.get("host") != "storage.test":  # an upload's bytes: audio
            out.append(sent.body.decode("utf-8", errors="replace"))
    return out


@dataclass
class Ingest:
    """Evalgent's ingest, faked: every request kept; answers per path prefix. Its reply to a
    call's details says ``announce_setup`` as ``asks`` says: one value for every call, or one
    per call in turn; None leaves the field out."""

    sent: list[Sent] = field(default_factory=lambda: [])
    status: dict[str, int] = field(default_factory=lambda: {})  # by path prefix
    once: dict[str, int] = field(default_factory=lambda: {})  # by path, answered once
    refuse: dict[str, tuple[int, str]] = field(default_factory=lambda: {})  # by path prefix
    delay_s: float = 0.0
    asks: bool | list[bool | None] | None = False
    started: str = "received"  # the start-up signal's reply
    upload_url: str = "https://storage.test/bucket/abc?sig=1"  # the upload link it hands out
    # Evalgent's instructions on its replies (refusals too): one object on every reply, or a
    # list, one per reply to a call's details in turn (None: none on that one; the other
    # replies then carry none); None leaves the key out.
    instructions: Any = None
    fetch_status: int = 200  # the start-up fetch's status (404: a server without it)

    def _instructions(self, path: str) -> Any:
        found: object = self.instructions
        if isinstance(found, list):
            if path != "/v1/calls":
                return None
            given = cast("list[Any]", found)
            return given.pop(0) if given else None
        return self.instructions

    def _reply(
        self, status: int, body: dict[str, Any] | None = None, path: str = ""
    ) -> httpx.Response:
        out = dict(body or {})
        found = self._instructions(path)
        if found is not None:
            out["instructions"] = found
        if not out and body is None:
            return httpx.Response(status)
        # Python's own encoder: a hostile reply may hold NaN or Infinity, which httpx refuses.
        text = json.dumps(out)
        return httpx.Response(status, content=text, headers={"content-type": "application/json"})

    def _asks(self) -> bool | None:
        if isinstance(self.asks, list):
            return self.asks.pop(0) if self.asks else False
        return self.asks

    def paths(self) -> list[str]:
        return [f"{s.method} {s.path}" for s in self.sent]

    def to(self, path: str, method: str = "POST") -> list[Sent]:
        return [s for s in self.sent if s.path == path and s.method == method]

    async def handle(self, request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        self.sent.append(Sent(request.method, request.url.path, request.headers, body))
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        path = request.url.path
        if path in self.once:
            return self._reply(self.once.pop(path), {"error": {"code": "refused"}}, path)
        for prefix, (status, code) in self.refuse.items():
            if path.startswith(prefix):
                return self._reply(status, {"error": {"code": code}}, path)
        for prefix, status in self.status.items():
            if path.startswith(prefix):
                return self._reply(status, {"error": {"code": "unavailable"}}, path)
        if request.url.host == "storage.test":
            return httpx.Response(200)
        if path == "/v1/sdk/instructions":  # the start-up fetch
            if self.fetch_status == 404:
                return httpx.Response(404, json={"error": {"code": "not_found"}})
            return self._reply(self.fetch_status, {}, path)
        if path == "/v1/uploads":
            return self._reply(
                201,
                {
                    "upload_id": "0192f0e0-0000-7000-8000-000000000001",
                    "upload_url": self.upload_url,
                    "method": "PUT",
                    "headers": {"content-type": json.loads(body)["content_type"]},
                    "expires_at": "2026-10-17T12:00:00+00:00",
                    "max_bytes": 1_000_000_000,
                },
                path,
            )
        if path.endswith("/started"):
            return self._reply(202, {"status": self.started}, path)
        if path.endswith("/announcements"):
            setup_id = json.loads(body)["setup_id"]
            return self._reply(202, {"setup_id": setup_id, "status": "received"}, path)
        if path == "/v1/calls":  # ingest's reply to a call's details
            reply: dict[str, Any] = {"call_id": json.loads(body)["call_id"], "status": "receiving"}
            if (asks := self._asks()) is not None:  # None: an older Evalgent, no field
                reply["announce_setup"] = asks
            return self._reply(202, reply, path)
        return self._reply(202, {"status": "received"}, path)

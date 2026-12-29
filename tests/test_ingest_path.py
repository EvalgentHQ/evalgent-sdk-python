"""An ingest address with a path (a self-hosted or proxied Evalgent may serve ingest
under ``/ingest``). Everything the SDK sends goes under that path: its spans to ``…/ingest/v1/traces``,
the call's details to ``…/ingest/v1/calls``, and the rest beside them."""

from __future__ import annotations

import http.server
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from pytest_httpx import HTTPXMock

from evalgent_sdk import _tracing
from evalgent_sdk._client import Client
from evalgent_sdk._config import load
from support import AGENT, KEY, Ingest

PATHED = "https://example.test/ingest"


@pytest.fixture
def server() -> Iterator[tuple[str, list[str]]]:
    """A local Evalgent, keeping the path of every request it gets."""
    received: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            self.rfile.read(length)
            received.append(self.path)
            self.send_response(202)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "received"}).encode())

        def log_message(self, format: str, *args: Any) -> None:
            return None

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", received
    httpd.shutdown()


def test_an_ingest_url_with_a_path_is_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVALGENT_OBS_API_KEY", KEY)
    monkeypatch.setenv("EVALGENT_AGENT_ID", AGENT)
    monkeypatch.setenv("EVALGENT_INGEST_URL", f"{PATHED}/")
    assert load().ingest_url == PATHED  # no trailing slash
    assert load(ingest_url="http://localhost:8090/ingest").ingest_url == (
        "http://localhost:8090/ingest"
    )


def test_the_exporter_sends_spans_under_the_path() -> None:
    config = load(api_key=KEY, agent_id=AGENT, ingest_url=PATHED)
    exporter: Any = _tracing._exporter(config)  # pyright: ignore[reportPrivateUsage]
    assert exporter._endpoint == f"{PATHED}/v1/traces"


async def test_every_send_goes_under_the_path(httpx_mock: HTTPXMock) -> None:
    """The client's requests are made on the address's path (httpx's base_url)."""
    fake = Ingest()
    httpx_mock.add_callback(fake.handle, is_reusable=True)
    client = Client(load(api_key=KEY, agent_id=AGENT, ingest_url=PATHED))
    assert await client.call_details({"call_id": "call-1"}) is not None
    assert await client.announce({"setup_id": "s-1"})
    urls = [str(request.url) for request in httpx_mock.get_requests()]
    assert urls == [f"{PATHED}/v1/calls", f"{PATHED}/v1/agents/{AGENT}/announcements"]


async def test_on_the_wire_everything_is_under_the_path(
    server: tuple[str, list[str]], tmp_path: Path
) -> None:
    """Sent to a real server: the spans (OpenTelemetry's exporter), the call's details and its
    recording, each under /ingest."""
    base, received = server
    config = load(api_key=KEY, agent_id=AGENT, ingest_url=f"{base}/ingest")

    provider = TracerProvider()
    provider.add_span_processor(
        SimpleSpanProcessor(_tracing._exporter(config))  # pyright: ignore[reportPrivateUsage]
    )
    with provider.get_tracer("pipecat").start_as_current_span("turn"):
        pass
    provider.shutdown()

    client = Client(config)
    assert await client.call_details({"call_id": "call-1"}) is not None
    audio = tmp_path / "call.wav"
    audio.write_bytes(b"RIFF....WAVE")
    assert await client.recording("call-1", str(audio), started_at=None)

    assert received == [
        "/ingest/v1/traces",
        "/ingest/v1/calls",
        "/ingest/v1/calls/call-1/recording",
    ]

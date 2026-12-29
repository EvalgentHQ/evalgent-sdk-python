"""The SDK's sends: still made when the process exits, a RuntimeError counted as a
failed send, and at most MAX_PENDING waiting at once."""

from __future__ import annotations

import asyncio
import http.server
import json
import logging
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from evalgent_sdk import _background, _client
from evalgent_sdk._background import Background
from evalgent_sdk._config import Config
from support import AGENT, KEY


@pytest.fixture
def server() -> Iterator[tuple[str, list[str]]]:
    """A local Evalgent that answers slowly (0.5 s), keeping what it was sent."""
    received: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            time.sleep(0.5)
            received.append(f"{self.path} {body.get('call_id', '')}")
            self.send_response(202)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "received"}')

        def log_message(self, format: str, *args: Any) -> None:
            return None

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", received
    httpd.shutdown()


def test_sends_still_made_when_the_process_exits(
    server: tuple[str, list[str]], tmp_path: Path
) -> None:
    """A call's end still on its way when the agent's process ends is sent before the
    interpreter shuts down (the exit hook runs while threads can still start)."""
    url, received = server
    script = tmp_path / "agent.py"
    script.write_text(
        "import evalgent_sdk\n"
        "from evalgent_sdk import _client\n"
        f"assert evalgent_sdk.init(api_key={KEY!r}, agent_id={AGENT!r}, ingest_url={url!r})\n"
        "state = evalgent_sdk._state\n"
        "client = _client.Client(state.config)\n"
        "state.background.submit(client.call_details({'call_id': 'exit-1'}))\n"
        "# the process ends here, the send still on its way\n",
        encoding="utf-8",
    )
    done = subprocess.run(  # noqa: S603 - this test's own script, with this interpreter
        [sys.executable, str(script)], capture_output=True, timeout=120, check=False
    )
    assert done.returncode == 0, done.stderr.decode()[-2000:]
    assert [r for r in received if r.startswith("/v1/calls")] == ["/v1/calls exit-1"]


async def test_runtime_error_is_a_failed_send(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A "can't create new thread at interpreter shutdown" and the like: logged, tried again,
    never raised."""
    tries: list[str] = []

    async def post(self: httpx.AsyncClient, url: str, **_: Any) -> httpx.Response:
        tries.append(url)
        raise RuntimeError("can't create new thread at interpreter shutdown")

    monkeypatch.setattr(_client, "_BACKOFF_S", 0.01)
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    config = Config(api_key=KEY, agent_id=AGENT, ingest_url="http://localhost:9")
    with caplog.at_level(logging.WARNING, logger="evalgent_sdk"):
        assert await _client.Client(config).call_details({"call_id": "c1"}) is None
    assert len(tries) == 3
    assert "RuntimeError" in caplog.text


def test_pending_sends_bounded(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Past MAX_PENDING waiting sends, the oldest is dropped, with a log."""
    monkeypatch.setattr(_background, "MAX_PENDING", 2)
    background = Background()
    release = threading.Event()

    async def slow(i: int) -> int:
        while not release.is_set():  # noqa: ASYNC110 - set from the test's thread
            await asyncio.sleep(0.01)
        return i

    try:
        with caplog.at_level(logging.WARNING, logger="evalgent_sdk"):
            futures = [background.submit(slow(i)) for i in range(3)]
        release.set()
        assert background.wait(5) is True
        assert futures[0].cancelled()
        assert [f.result() for f in futures[1:]] == [1, 2]
        assert "oldest is dropped" in caplog.text
    finally:
        background.stop()


def test_pending_sends_drop_announcements_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """When too many sends wait, an announcement (sent again when next asked for)
    goes before a call's end (its details and recording, sent once)."""
    monkeypatch.setattr(_background, "MAX_PENDING", 2)
    background = Background()
    release = threading.Event()

    async def slow(i: int) -> int:
        while not release.is_set():  # noqa: ASYNC110 - set from the test's thread
            await asyncio.sleep(0.01)
        return i

    try:
        end_a = background.submit(slow(0))
        announcement = background.submit(slow(1), droppable=True)
        end_b = background.submit(slow(2))
        release.set()
        assert background.wait(5) is True
        assert announcement.cancelled()
        assert (end_a.result(), end_b.result()) == (0, 2)
    finally:
        background.stop()

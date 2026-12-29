"""Evalgent's exporter takes none of the client's OTEL_EXPORTER_OTLP_*
settings (meant for the client's own collector): not its CA or client certificate, timeout,
compression or credential provider."""

from __future__ import annotations

from typing import Any, cast

import certifi
import pytest
import requests
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SpanExportResult

from evalgent_sdk import _tracing
from evalgent_sdk._config import Config
from support import AGENT, INGEST, KEY

CLIENTS = {
    "OTEL_EXPORTER_OTLP_CERTIFICATE": "/client/ca.pem",
    "OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE": "/client/traces-ca.pem",
    "OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE": "/client/cert.pem",
    "OTEL_EXPORTER_OTLP_CLIENT_KEY": "/client/key.pem",
    "OTEL_EXPORTER_OTLP_TIMEOUT": "60",
    "OTEL_EXPORTER_OTLP_TRACES_TIMEOUT": "60",
    "OTEL_EXPORTER_OTLP_COMPRESSION": "gzip",
    "OTEL_EXPORTER_OTLP_HEADERS": "x-acme-key=secret",
    "OTEL_PYTHON_EXPORTER_OTLP_HTTP_TRACES_CREDENTIAL_PROVIDER": "acme_auth:session",
}


def test_exporter_ignores_the_clients_otlp_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What reaches the wire, whichever OpenTelemetry the exporter is (it keeps these settings
    on itself up to 1.45.2, on its transport and session from 1.45.3)."""
    for name, value in CLIENTS.items():
        monkeypatch.setenv(name, value)
    sent: list[tuple[requests.PreparedRequest, dict[str, Any]]] = []

    def send(
        _session: requests.Session, request: requests.PreparedRequest, **kwargs: Any
    ) -> requests.Response:
        sent.append((request, kwargs))
        response = requests.Response()
        response.status_code = 200
        response._content = b""  # pyright: ignore[reportPrivateUsage]
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    exporter = _tracing._exporter(  # pyright: ignore[reportPrivateUsage]
        Config(api_key=KEY, agent_id=AGENT, ingest_url=INGEST)
    )
    span = TracerProvider().get_tracer("test").start_span("one")
    span.end()
    assert exporter.export([cast(ReadableSpan, span)]) is SpanExportResult.SUCCESS
    [(request, kwargs)] = sent
    assert request.url == f"{INGEST}/v1/traces"
    assert kwargs["verify"] == certifi.where()
    assert kwargs.get("cert") is None
    assert 0 < kwargs["timeout"] <= _tracing.EXPORT_TIMEOUT_S
    headers = {key.lower(): value for key, value in request.headers.items()}
    assert "content-encoding" not in headers
    assert "x-acme-key" not in headers
    assert headers["authorization"] == f"Bearer {KEY}"
    assert headers["content-type"] == "application/x-protobuf"

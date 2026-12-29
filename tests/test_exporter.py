"""Evalgent's exporter takes none of the client's OTEL_EXPORTER_OTLP_*
settings (meant for the client's own collector): not its CA or client certificate, timeout,
compression or credential provider."""

from __future__ import annotations

from typing import Any

import certifi
import pytest
import requests
from opentelemetry.exporter.otlp.proto.http import Compression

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
    for name, value in CLIENTS.items():
        monkeypatch.setenv(name, value)
    exporter: Any = _tracing._exporter(  # pyright: ignore[reportPrivateUsage]
        Config(api_key=KEY, agent_id=AGENT, ingest_url=INGEST)
    )
    assert exporter._certificate_file == certifi.where()
    assert exporter._client_cert is None
    assert exporter._timeout == _tracing.EXPORT_TIMEOUT_S
    assert exporter._compression is Compression.NoCompression
    assert type(exporter._session) is requests.Session
    assert "content-encoding" not in exporter._session.headers
    assert "x-acme-key" not in exporter._session.headers
    assert exporter._session.headers["authorization"] == f"Bearer {KEY}"

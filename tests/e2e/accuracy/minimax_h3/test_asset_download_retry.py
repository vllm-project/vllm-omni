# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Bounded-retry contract for the MiniMax-H3 accuracy asset download (#10661).
# The accuracy job fetches conditioning inputs from cdn.hailuoai.com, whose DNS
# resolution is intermittent from CI runners. A transient name-resolution
# failure must be retried; a 4xx, an exhausted 5xx budget, or a changed asset
# must still fail. urllib3's sleeps are recorded instead of slept, so every
# case asserts the exact backoff schedule in milliseconds of wall time.

from __future__ import annotations

import hashlib
import http.server
import socket
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import pytest
import requests
import urllib3.util.connection
import urllib3.util.retry

from tests.e2e.accuracy.minimax_h3.asset_download import download_reference_asset

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

PAYLOAD = b"mini-max-h3-official-asset"
PAYLOAD_SHA256 = hashlib.sha256(PAYLOAD).hexdigest()
# Honoring this header would replace every backoff with a 60 s sleep.
RETRY_AFTER_SECONDS = "60"
# backoff_factor=2 doubles from the second retry on; the first retry is immediate
# and urllib3 does not call sleep for a zero backoff.
FULL_BACKOFF = [4.0, 8.0, 16.0]


class _ScriptedHandler(http.server.BaseHTTPRequestHandler):
    """Serve a scripted status sequence and count every request."""

    statuses: list[tuple[int, dict[str, str]]] = []
    hits: list[int] = []

    def do_GET(self) -> None:  # noqa: N802 - http.server dispatch name
        index = len(type(self).hits)
        type(self).hits.append(index)
        status, headers = type(self).statuses[min(index, len(type(self).statuses) - 1)]
        body = PAYLOAD if status == 200 else b""
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


@contextmanager
def _scripted_server(statuses: Sequence[tuple[int, dict[str, str]]]) -> Iterator[tuple[str, list[int]]]:
    handler = type("Handler", (_ScriptedHandler,), {"statuses": list(statuses), "hits": []})
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address[:2]
    try:
        yield f"http://{host}:{port}/asset.bin", handler.hits
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record urllib3's retry sleeps instead of sleeping."""
    recorded: list[float] = []
    monkeypatch.setattr(urllib3.util.retry.time, "sleep", recorded.append)
    return recorded


def _download(url: str, output_dir: Path, sha256: str = PAYLOAD_SHA256) -> Path:
    return download_reference_asset(output_dir, filename="asset.bin", url=url, sha256=sha256, label="test")


def test_transient_dns_failure_is_retried(tmp_path: Path, sleeps: list[float], monkeypatch: pytest.MonkeyPatch):
    # #10661: the CDN host failed to resolve. Fail resolution twice, then let it
    # through; the download must recover through the connect-retry budget.
    real_getaddrinfo = socket.getaddrinfo
    lookups: list[str] = []

    def flaky_getaddrinfo(host, *args, **kwargs):
        lookups.append(host)
        if len(lookups) <= 2:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(urllib3.util.connection.socket, "getaddrinfo", flaky_getaddrinfo)
    with _scripted_server([(200, {})]) as (url, hits):
        path = _download(url, tmp_path)
    assert len(lookups) == 3, f"resolution was attempted {len(lookups)} times"
    assert len(hits) == 1
    assert sleeps == [4.0]
    assert path.read_bytes() == PAYLOAD


def test_persistent_dns_failure_is_bounded(tmp_path: Path, sleeps: list[float], monkeypatch: pytest.MonkeyPatch):
    def failing_getaddrinfo(host, *args, **kwargs):
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    monkeypatch.setattr(urllib3.util.connection.socket, "getaddrinfo", failing_getaddrinfo)
    with pytest.raises(requests.exceptions.ConnectionError):
        _download("http://cdn.invalid/asset.bin", tmp_path)
    assert sleeps == FULL_BACKOFF
    assert not (tmp_path / "asset.bin").exists()


@pytest.mark.parametrize("status", [429, 413])
def test_4xx_with_retry_after_fails_fast(tmp_path: Path, sleeps: list[float], status: int):
    # urllib3 retries 413/429 carrying Retry-After unless the header is ignored.
    with _scripted_server([(status, {"Retry-After": RETRY_AFTER_SECONDS})]) as (url, hits):
        with pytest.raises(requests.exceptions.HTTPError):
            _download(url, tmp_path)
    assert len(hits) == 1, f"{status} was sent {len(hits)} times"
    assert sleeps == []


def test_404_is_not_retried(tmp_path: Path, sleeps: list[float]):
    with _scripted_server([(404, {})]) as (url, hits):
        with pytest.raises(requests.exceptions.HTTPError):
            _download(url, tmp_path)
    assert len(hits) == 1
    assert sleeps == []


def test_503_with_retry_after_uses_backoff_not_the_header(tmp_path: Path, sleeps: list[float]):
    with _scripted_server([(503, {"Retry-After": RETRY_AFTER_SECONDS})]) as (url, hits):
        with pytest.raises(requests.exceptions.RetryError):
            _download(url, tmp_path)
    assert len(hits) == 5, f"503 was sent {len(hits)} times"
    assert sleeps == FULL_BACKOFF
    assert not (tmp_path / "asset.bin").exists()


def test_500_then_success_writes_the_pinned_asset(tmp_path: Path, sleeps: list[float]):
    with _scripted_server([(500, {}), (500, {}), (200, {})]) as (url, hits):
        path = _download(url, tmp_path)
    assert len(hits) == 3
    assert sleeps == [4.0]
    assert path.read_bytes() == PAYLOAD


def test_production_https_assets_get_the_retry_adapter(tmp_path: Path, sleeps: list[float], monkeypatch):
    # Every production asset URL is https; the local server above only covers
    # the http mount. Fail resolution once for an https host and require the
    # same connect retry to run before the (unreachable) request is abandoned.
    lookups: list[str] = []

    def failing_getaddrinfo(host, *args, **kwargs):
        lookups.append(host)
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    monkeypatch.setattr(urllib3.util.connection.socket, "getaddrinfo", failing_getaddrinfo)
    with pytest.raises(requests.exceptions.ConnectionError):
        _download("https://cdn.hailuoai.invalid/asset.png", tmp_path)
    assert len(lookups) == 5, f"https resolution was attempted {len(lookups)} times"
    assert sleeps == FULL_BACKOFF


def test_content_gate_still_rejects_a_changed_asset(tmp_path: Path, sleeps: list[float]):
    with _scripted_server([(200, {})]) as (url, hits):
        with pytest.raises(AssertionError, match="reference changed"):
            _download(url, tmp_path, sha256="0" * 64)
    assert len(hits) == 1
    assert not (tmp_path / "asset.bin").exists()

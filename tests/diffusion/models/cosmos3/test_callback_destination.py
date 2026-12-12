# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The public stream descriptor cannot choose or redirect an HTTP destination."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import torch

from tests.diffusion.models.cosmos3.test_has_pipeline import Harness, denoise
from vllm_omni.diffusion.models.cosmos3.action_ready_stream import (
    CALLBACK_BASE_URL_ENV,
    ActionReadyPublisher,
    action_callback_url,
    validate_action_stream,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
TOKEN = "a" * 32


@pytest.fixture
def receivers(monkeypatch):
    posts: list[list[tuple[str, object]]] = [[], []]
    status = [200]
    servers: list[ThreadingHTTPServer] = []
    threads = []

    def handler(index):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = self.rfile.read(int(self.headers["Content-Length"]))
                posts[index].append((self.path, json.loads(body)))
                self.send_response(status[0] if index == 0 else 200)
                self.send_header("Location", f"http://127.0.0.1:{servers[1].server_port}/redirected")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self):  # noqa: N802
                posts[index].append((self.path, None))
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        return Handler

    for index in range(2):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(index))
        servers.append(server)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        threads.append(thread)
        thread.start()
    origin = f"http://127.0.0.1:{servers[0].server_port}"
    monkeypatch.setenv(CALLBACK_BASE_URL_ENV, origin)
    try:
        yield origin, status, posts
    finally:
        for server, thread in zip(servers, threads, strict=True):
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


def publish(publisher):
    ready = torch.ones(16, dtype=torch.bool)
    publisher.after_step(0, torch.zeros(1, 16, 64), ready)
    publisher.verify_complete()


def test_blocked_callback_does_not_block_later_steps_or_reorder_actions(monkeypatch):
    monkeypatch.setenv(CALLBACK_BASE_URL_ENV, "http://127.0.0.1:8080")
    publisher = ActionReadyPublisher(TOKEN, 10)
    started = threading.Event()
    release = threading.Event()
    events = []

    def post(url, *, json, timeout, allow_redirects):
        from requests import Response

        assert max(timeout) < 1 and not allow_redirects
        events.append(json)
        started.set()
        assert release.wait(3)
        response = Response()
        response.status_code = 200
        return response

    monkeypatch.setattr(publisher.session, "post", post)
    actions = torch.zeros(1, 16, 10)
    try:
        publisher.after_step(0, actions, torch.arange(16) == 0)
        assert started.wait(2)
        actions.fill_(1)
        publisher.after_step(1, actions, torch.ones(16, dtype=torch.bool))
        assert len(events) == 1 and not publisher.seen.any()
        release.set()
        publisher.verify_complete()
        assert [event["action_indices"] for event in events] == [[0], list(range(1, 16))]
        assert events[0]["actions"] == [[0.0] * 10]
    finally:
        release.set()
        publisher.close()


def test_drain_timeout_cancels_queued_callbacks(monkeypatch):
    monkeypatch.setenv(CALLBACK_BASE_URL_ENV, "http://127.0.0.1:8080")
    publisher = ActionReadyPublisher(TOKEN, 10)
    release = threading.Event()
    started = threading.Event()
    steps = []

    def post(url, *, json, **kwargs):
        from requests import Response

        steps.append(json["step"])
        started.set()
        assert release.wait(5)
        response = Response()
        response.status_code = 200
        return response

    monkeypatch.setattr(publisher.session, "post", post)
    try:
        publisher.after_step(0, torch.zeros(1, 16, 10), torch.arange(16) == 0)
        assert started.wait(2)
        with pytest.raises(TimeoutError, match="draining"):
            publish(publisher)
    finally:
        publisher.close()
        release.set()
        publisher._sender.join(timeout=2)
    assert steps == [1] and not publisher._sender.is_alive()


def test_callback_uses_only_worker_origin(receivers):
    origin, _, posts = receivers
    stream = {"version": 1, "token": TOKEN}
    publisher = ActionReadyPublisher(validate_action_stream(stream), 10)
    try:
        assert publisher.callback_url == f"{origin}/internal/action_events/{TOKEN}"
        assert not publisher.session.trust_env
        publish(publisher)
        assert publisher.seen.all()
    finally:
        publisher.close()
    assert len(posts[0]) == 1 and not posts[1]
    path, body = posts[0][0]
    assert path == f"/internal/action_events/{TOKEN}"
    assert body["action_indices"] == list(range(16))


@pytest.mark.parametrize("status_code", [301, 302, 303, 307, 308])
def test_callback_does_not_follow_redirects(receivers, status_code):
    _, status, posts = receivers
    status[0] = status_code
    publisher = ActionReadyPublisher(TOKEN, 10)
    try:
        with pytest.raises(RuntimeError, match="redirects are disabled"):
            publish(publisher)
        assert not publisher.seen.any()
    finally:
        publisher.close()
    assert len(posts[0]) == 1 and not posts[1]


@pytest.mark.parametrize("status_code", [400, 404, 500])
def test_callback_http_failure_preserves_unpublished_state(receivers, status_code):
    import requests

    _, status, posts = receivers
    status[0] = status_code
    publisher = ActionReadyPublisher(TOKEN, 10)
    try:
        with pytest.raises(requests.HTTPError):
            publish(publisher)
        assert not publisher.seen.any()
    finally:
        publisher.close()
    assert len(posts[0]) == 1 and not posts[1]


@pytest.mark.parametrize(
    "stream",
    [
        {"version": 1, "callback_url": "http://127.0.0.1/internal/action_events/untrusted"},
        {"version": 1, "token": TOKEN, "callback_url": "http://untrusted.invalid"},
        {"version": 1, "token": TOKEN, "callback_base_url": "http://untrusted.invalid"},
        {"version": True, "token": TOKEN},
        {"version": 2, "token": TOKEN},
    ],
)
def test_pipeline_rejects_destination_overrides_before_http(stream, monkeypatch):
    def unexpected_http(*args, **kwargs):
        pytest.fail("Invalid stream metadata must not send HTTP")

    monkeypatch.setattr("requests.Session.post", unexpected_http)
    harness = Harness()
    with pytest.raises(ValueError, match="stream protocol"):
        denoise(harness, stream=stream)
    assert not harness.calls


@pytest.mark.parametrize(
    "token", [None, 123, "", "a" * 31, "A" * 32, "../escape", "http://evil.invalid", "/" * 32, "%" * 32]
)
def test_invalid_token_cannot_construct_publisher(token):
    with pytest.raises(ValueError, match="stream token"):
        ActionReadyPublisher(token, 10)


@pytest.mark.parametrize(
    "base",
    [
        "",
        "ftp://policy",
        "http://user:password@policy",
        "http://policy/path",
        "http://policy?next=evil",
        "http://policy#evil",
        "http://policy:0",
        "http://policy:99999",
        "http://policy\n.evil",
    ],
)
def test_invalid_worker_origin_fails_before_http(monkeypatch, base):
    monkeypatch.setenv(CALLBACK_BASE_URL_ENV, base)
    with pytest.raises(ValueError):
        ActionReadyPublisher(TOKEN, 10)


def test_missing_worker_origin_fails_before_http(monkeypatch):
    monkeypatch.delenv(CALLBACK_BASE_URL_ENV)
    with pytest.raises(ValueError, match=CALLBACK_BASE_URL_ENV):
        ActionReadyPublisher(TOKEN, 10)


def test_server_config_supports_https_and_ipv6(monkeypatch):
    monkeypatch.setenv(CALLBACK_BASE_URL_ENV, "https://[::1]:8443/")
    assert action_callback_url(TOKEN) == f"https://[::1]:8443/internal/action_events/{TOKEN}"


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("rank", [0, 1])
def test_distributed_streaming_is_rejected_on_every_rank_before_publication(monkeypatch, world_size, rank):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)

    def unexpected_publisher(*args, **kwargs):
        pytest.fail("Multi-rank streaming must fail before constructing a publisher")

    monkeypatch.setattr(ActionReadyPublisher, "__init__", unexpected_publisher)
    harness = Harness()
    with pytest.raises(ValueError, match="single distributed rank"):
        denoise(harness, stream={"version": 1, "token": TOKEN})
    assert not harness.calls


def test_distributed_callback_guard_does_not_restrict_nonstreaming(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    harness = Harness()
    _, actions = denoise(harness)
    assert len(harness.calls) == 10 and actions.shape == (1, 16, 64)

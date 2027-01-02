# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import threading

import pytest
import torch
from requests import Response

from tests.diffusion.models.cosmos3.test_has_pipeline import Harness, denoise
from vllm_omni.diffusion.models.cosmos3.action_publisher import CALLBACK_ORIGIN, ActionPublisher, callback_url

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
TOKEN = "a" * 32
CHANNEL = {"version": 1, "token": TOKEN}


@pytest.mark.parametrize("inference", [True, False])
def test_published_actions_are_final_and_ordered(monkeypatch, inference):
    monkeypatch.setenv(CALLBACK_ORIGIN, "http://localhost:9000")
    events = []

    def post(session, url, *, json, allow_redirects, timeout):
        assert not session.trust_env and not allow_redirects and max(timeout) < 1
        assert url == f"http://localhost:9000/internal/action_events/{TOKEN}"
        events.append(json)
        response = Response()
        response.status_code = 204
        return response

    monkeypatch.setattr("requests.Session.post", post)
    harness = Harness()
    with torch.inference_mode(inference):
        _, streamed = denoise(harness, stream=CHANNEL)
    _, expected = denoise(Harness())
    assert events[0]["step"] == 1 and events[0]["action_indices"] == [0]
    assert events[-1]["step"] == len(harness.calls) == 10
    assert [i for event in events for i in event["action_indices"]] == list(range(16))
    merged = torch.tensor([a for event in events for a in event["actions"]])
    torch.testing.assert_close(merged, expected[0, :, :10], rtol=0, atol=0)
    torch.testing.assert_close(streamed, expected, rtol=0, atol=0)


def test_sampler_continues_while_http_is_blocked(monkeypatch):
    monkeypatch.setenv(CALLBACK_ORIGIN, "http://localhost:9000")
    later_step = threading.Event()
    harness = Harness()
    velocity = harness.velocity

    def predict(**kwargs):
        if harness.calls:
            later_step.set()
        return velocity(**kwargs)

    def post(*args, **kwargs):
        assert later_step.wait(2)
        response = Response()
        response.status_code = 302
        return response

    monkeypatch.setattr("requests.Session.post", post)
    monkeypatch.setattr(harness, "velocity", predict)
    with pytest.raises(RuntimeError, match="HTTP 302"):
        denoise(harness, stream=CHANNEL)
    assert harness.reset_count == 1


@pytest.mark.parametrize("base", ["", "http://user@host", "https://host/path", "http://host?x", "http://host:0"])
def test_reject_untrusted_origin(monkeypatch, base):
    monkeypatch.setenv(CALLBACK_ORIGIN, base)
    with pytest.raises(ValueError):
        callback_url(CHANNEL)


@pytest.mark.parametrize(
    "channel",
    [dict(CHANNEL, url="http://other"), dict(CHANNEL, version=True), dict(CHANNEL, token="../invalid")],
)
def test_invalid_channel_never_starts_sampling(channel):
    harness = Harness()
    with pytest.raises(ValueError):
        denoise(harness, stream=channel)
    assert not harness.calls


def test_drain_timeout_cancels_pending_callbacks(monkeypatch):
    monkeypatch.setenv(CALLBACK_ORIGIN, "http://localhost:9000")
    release = threading.Event()
    started = threading.Event()
    sent = []

    def post(*args, **kwargs):
        sent.append(kwargs["json"]["step"])
        started.set()
        release.wait(5)
        response = Response()
        response.status_code = 204
        return response

    monkeypatch.setattr("requests.Session.post", post)
    grid = torch.ones(3, 16)
    grid[1, 0] = 0
    grid[2] = 0
    publisher = ActionPublisher(CHANNEL, grid)
    try:
        publisher.publish(0, torch.zeros(1, 16, 10))
        assert started.wait(2)
        publisher.publish(1, torch.zeros(1, 16, 10))
        with pytest.raises(TimeoutError):
            publisher.finish()
    finally:
        publisher.close()
        release.set()
        publisher.sender.join(2)
    assert sent == [1] and not publisher.sender.is_alive()


def test_stream_requires_single_rank_and_has(monkeypatch):
    with pytest.raises(ValueError, match="native HAS"):
        denoise(Harness(), schedule="constant_euler", stream=CHANNEL)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    with pytest.raises(ValueError, match="single distributed rank"):
        denoise(Harness(), stream=CHANNEL)
    denoise(Harness())

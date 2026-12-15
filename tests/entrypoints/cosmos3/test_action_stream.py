# SPDX-License-Identifier: Apache-2.0 AND OpenMDW-1.1
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check early HTTP delivery, per-environment ordering, and sampler observation."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_policy_http import request_item

from vllm_omni.diffusion.models.cosmos3.action_ready_stream import CALLBACK_BASE_URL_ENV, ActionReadyPublisher
from vllm_omni.entrypoints.cosmos3.remote_action_stream import ActionStreamChannel


def enable_streaming(url, state):
    state.service.cfg = replace(state.service.cfg, streaming_enabled=True)


def test_worker_publisher_delivers_ordered_snapshots_to_real_registry(bridge, monkeypatch):
    url, state, _, _ = bridge
    monkeypatch.setenv(CALLBACK_BASE_URL_ENV, url)
    events: list[dict] = []
    channel = ActionStreamChannel(events.append)
    token = state.service.streams.add(channel)
    publisher = ActionReadyPublisher(token, 10)
    try:
        actions = torch.arange(160).reshape(1, 16, 10).float()
        publisher.after_step(0, actions, torch.arange(16) == 0)
        publisher.after_step(9, actions, torch.ones(16, dtype=torch.bool))
        publisher.verify_complete()
        channel.verify_final(actions[0].numpy())
        assert [event["step"] for event in events] == [1, 10]
    finally:
        publisher.close()
        state.service.streams.remove(token)


def test_partial_arrives_before_job_completion_and_matches_final(bridge):
    url, state, session, _ = bridge
    enable_streaming(url, state)
    state.release_final.clear()
    response = session.post(url + "/predict_stream", json=request_item(), stream=True, timeout=5)
    assert response.status_code == 200
    lines = response.iter_lines(chunk_size=1)
    first = json.loads(next(lines))
    assert first["type"] == "partial" and first["action_indices"] == [0]
    assert not state.callback_finished["job-1"].is_set()
    state.release_final.set()
    events = [first, *[json.loads(line) for line in lines if line]]
    assert [event["type"] for event in events] == ["partial", "partial", "final"]
    final = events[-1]
    merged = np.zeros((16, 10))
    for event in events[:-1]:
        merged[event["action_indices"]] = event["actions"]
    np.testing.assert_array_equal(merged, final["action"])
    assert final["timing_ms"]["ttfa"] < final["timing_ms"]["full_chunk"]
    assert final["performance"]["streaming"]
    worker = final["performance"]["worker_metrics"][0]
    assert worker["policy_infer_ms"] == 7.5
    assert worker["callback_drain_ms"] == 2.5
    assert final["policy_timing"]["infer_ms"] == final["benchmark"]["policy_wall_ms"]
    ready = final["performance"]["action_timings"]
    assert len(ready) == 16 and ready[0]["step"] == 1
    assert ready[0]["ready_ms"] == final["timing_ms"]["ttfa"]
    assert first["timing_ms"]["action_ready"] == ready[0]["ready_ms"]
    assert len(state.deleted) == 1 and not state.service.streams.channels
    assert session.post(state.callback_urls[0], json={}, timeout=3).status_code == 404
    response.close()


def test_batch_stream_preserves_sample_indices_and_returns_complete_chunks(bridge):
    url, state, session, _ = bridge
    enable_streaming(url, state)
    response = session.post(
        url + "/predict_batch_stream", json={"items": [request_item(10), request_item(90)]}, timeout=5
    )
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[-1]["type"] == "final"
    recovered = np.zeros((2, 16, 10))
    seen = np.zeros((2, 16), dtype=bool)
    for event in events[:-1]:
        for item in event["items"]:
            index, positions = item["sample_index"], item["action_indices"]
            assert not seen[index, positions].any()
            recovered[index, positions] = item["actions"]
            seen[index, positions] = True
    assert seen.all()
    assert events[-1]["performance"]["generated_chunks"] == 2
    assert events[-1]["performance"]["generated_actions"] == 32
    assert len(events[-1]["performance"]["action_timings"]) == 32
    np.testing.assert_array_equal(recovered, events[-1]["actions"])
    assert len(state.deleted) == 2 and not state.service.streams.channels


def test_old_backend_cannot_fake_streaming_with_final_only(bridge):
    url, state, session, _ = bridge
    enable_streaming(url, state)
    state.stream_callbacks = False
    response = session.post(url + "/predict_stream", json=request_item(), timeout=5)
    events = [json.loads(line) for line in response.text.splitlines()]
    assert len(events) == 1 and events[0]["type"] == "error"
    assert "did not stream every action" in events[0]["error"]
    assert len(state.deleted) == 1 and not state.service.streams.channels


@pytest.mark.parametrize(
    "change",
    [
        {"policy_profile": "old"},
        {"action_indices": [16]},
        {"action_indices": [0, 0]},
        {"actions": [[float("nan")] * 10]},
        {"step": 0},
        {"step": 11},
    ],
)
def test_callback_rejects_invalid_profile_indices_and_values(change):
    channel = ActionStreamChannel(lambda event: None)
    event = {
        "type": "partial",
        "step": 1,
        "total_steps": 10,
        "action_indices": [0],
        "actions": [[0] * 10],
        "policy_profile": "libero10_native_nonstream_v1",
        "action_stream_version": 1,
    }
    with pytest.raises(ValueError):
        channel.accept({**event, **change})
    assert not channel.seen.any()


pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

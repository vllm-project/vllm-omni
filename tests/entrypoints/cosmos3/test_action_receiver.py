# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import requests
import torch

from tests.diffusion.models.cosmos3.test_has_pipeline import Harness, denoise
from vllm_omni.diffusion.models.cosmos3.action_publisher import CALLBACK_ORIGIN
from vllm_omni.entrypoints.cosmos3.action_receiver import ActionReceiver, receive_actions

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_worker_to_receiver_over_loopback(monkeypatch):
    delivered = []
    with receive_actions(0, lambda index, row: delivered.append((index, row))) as receiver:
        origin = f"http://127.0.0.1:{receiver.port}"
        monkeypatch.setenv(CALLBACK_ORIGIN, origin)
        with requests.Session() as client:
            client.trust_env = False
            url = f"{origin}/internal/action_events/"
            assert client.post(url + "wrong", json={}, timeout=2).status_code == 404
            assert client.post(url + receiver.channel["token"], json={}, timeout=2).status_code == 400
        with torch.inference_mode():
            _, actions = denoise(Harness(), stream=receiver.channel)
        final = actions[0, :, :10].tolist()
        receiver.verify({"status": "completed", "action": {"data": final}})
        assert delivered == list(enumerate(final))
        with pytest.raises(RuntimeError):
            receiver.verify({"status": "failed"})
        final[0][0] += 1
        with pytest.raises(RuntimeError):
            receiver.verify({"status": "completed", "action": {"data": final}})


def test_reject_gaps_duplicates_and_partial_invalid_events():
    received = []
    receiver = ActionReceiver(lambda i, row: received.append(i))
    actions = [[0.0] * 10]
    event = dict(
        type="partial",
        action_stream_version=1,
        policy_profile="libero10_native_nonstream_v1",
        step=1,
        total_steps=10,
        action_indices=[0],
        actions=actions,
    )
    with pytest.raises(ValueError):
        receiver.accept(dict(event, action_indices=[1]))
    with pytest.raises(ValueError):
        receiver.accept(dict(event, action_indices=[0, 1], actions=actions + [[float("nan")] * 10]))
    assert not received
    receiver.accept(event)
    with pytest.raises(ValueError):
        receiver.accept(dict(event, step=2))
    assert received == [0]
    with pytest.raises(RuntimeError):
        receiver.verify({"status": "completed", "action": {"data": event["actions"]}})

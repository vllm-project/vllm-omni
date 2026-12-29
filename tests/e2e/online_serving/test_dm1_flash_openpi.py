# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Read-only replay of the checkpoint's synthetic PiperX observation."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tests.helpers.mark import hardware_test


def replay(endpoint, directory, seed):
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    policy = WebsocketClientPolicy(host=endpoint)
    metadata = policy.get_server_metadata()
    if (metadata.get("action_horizon"), metadata.get("action_dim")) != (50, 14):
        raise ValueError(f"Unexpected policy metadata {metadata!r}")
    obs = {
        "images": {
            k: np.array(Image.open(directory / (k.split("_")[0] + ".png")).convert("RGB"))
            for k in ("head", "left_wrist", "right_wrist")
        },
        "state": np.array(json.loads((directory / "states.json").read_text()), dtype=np.float64),
        "prompt": "pick up the blue block",
        "seed": seed,
    }
    assert metadata["supported_modes"] == ["no_cot"]
    rejected = policy.infer({**obs, "mode": "cot"})
    assert isinstance(rejected, dict) and rejected.get("type") == "error" and "actions" not in rejected
    previous = None
    for _ in range(2):
        response = policy.infer(obs.copy())
        if isinstance(response, dict):
            raise RuntimeError(f"Unexpected policy response {response!r}")
        actions = np.asarray(response)
        if actions.shape != (50, 14) or not np.isfinite(actions).all():
            raise ValueError("Expected 50 finite pairs of TCP targets")
        if previous is not None:
            np.testing.assert_allclose(actions, previous, rtol=0, atol=1e-5)
        previous = actions.copy()
    assert previous is not None
    print(f"Seed {seed}, two matching observations, actions {previous.shape}, {previous.dtype}")


@pytest.mark.full_model
@pytest.mark.diffusion
@hardware_test(res={"cuda": ["H100", "H200"], "npu": "A5"}, num_cards=1)
@pytest.mark.skipif(
    not os.getenv("DM1_ENDPOINT") or not os.getenv("DM1_CHECKPOINT"), reason="requires a running DM1-Flash server"
)
def test_openpi_replay():
    replay(os.environ["DM1_ENDPOINT"], Path(os.environ["DM1_CHECKPOINT"]) / "examples/piperx", 42)

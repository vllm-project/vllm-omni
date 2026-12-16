# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""End-to-end test for Alpamayo 2 Edge: reasoning stage, KV handoff, trajectory expert.

Runs the deploy config from ``recipes/NVIDIA/Alpamayo2-Edge-H100.md`` on
synthetic inputs (blank camera frames, straight constant-speed history) and
checks that the request returns a plausible trajectory and that a seed
reproduces it.
"""

import pytest
import torch
from transformers import AutoTokenizer
from vllm import SamplingParams

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniRunner
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.alpamayo2_edge import Alpamayo2EdgeConfig
from vllm_omni.model_executor.models.alpamayo2_edge.processing import CAMERA_FRAME_COUNTS, build_trajectory_prompt

MODEL_NAME = "nvidia/Alpamayo2-Edge"
DEPLOY_CONFIG = get_deploy_config_path("alpamayo2_edge.yaml")

pytestmark = [
    pytest.mark.full_model,
    pytest.mark.diffusion,
    pytest.mark.parametrize("omni_runner", [(MODEL_NAME, DEPLOY_CONFIG)], indirect=True),
]


def _request(seed: int) -> tuple[dict, list]:
    config = Alpamayo2EdgeConfig.from_pretrained(MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    offsets = {3: [-1_000_000, -100_000, 0], 5: [-2_000_000, -1_000_000, -500_000, -100_000, 0]}
    cameras, timestamps = [], []
    for camera, count in CAMERA_FRAME_COUNTS.items():
        cameras += [camera] * count
        timestamps += [5_000_000 + offset for offset in offsets[count]]
    frames = torch.full((len(cameras), 3, 1080, 1920), 128, dtype=torch.uint8)
    history_xyz = torch.zeros(20, 3)
    history_xyz[:, 0] = torch.arange(-19.0, 1.0)
    history_rot = torch.eye(3).expand(20, 3, 3)
    prompt = build_trajectory_prompt(
        tokenizer,
        config,
        frames=frames,
        camera_indices=cameras,
        timestamps_us=timestamps,
        nav_text="Continue straight",
        ego_history_xyz=history_xyz,
    )
    reasoning = SamplingParams(
        temperature=0.6,
        top_p=0.98,
        max_tokens=256,
        seed=seed,
        detokenize=False,
        stop_token_ids=[config.traj_ids["future_end"]],
    )
    expert = OmniDiffusionSamplingParams(
        seed=seed,
        num_inference_steps=10,
        extra_args={"robot_obs": {"ego_history_xyz": history_xyz.tolist(), "ego_history_rot": history_rot.tolist()}},
    )
    return prompt, [reasoning, expert]


def _trajectory(omni_runner: OmniRunner, seed: int) -> tuple[list[int], torch.Tensor]:
    prompt, params = _request(seed)
    outputs = {output.stage_id: output for output in omni_runner.omni.generate(prompt, params, use_tqdm=False)}
    return list(outputs[0].outputs[0].token_ids), outputs[1].multimodal_output["actions"]


@hardware_test(res={"cuda": "H100"})
def test_alpamayo2_edge_trajectory(omni_runner: OmniRunner) -> None:
    """
    Test reasoning, KV handoff and trajectory sampling end to end, and seeded replay.
    Deploy Setting: default yaml (alpamayo2_edge.yaml)
    Input Modal: 6 cameras, 22 frames + 20-pose ego history + navigation text
    Output Modal: reasoning tokens + (64, 3) trajectory
    Input Setting: seed=42, 10 expert steps
    Datasets: single synthetic request
    """
    reasoning, actions = _trajectory(omni_runner, seed=42)
    assert reasoning, "reasoning stage returned no tokens"
    assert actions.shape == (64, 3) and torch.isfinite(actions).all()
    assert 30.0 < actions[-1, 0] < 100.0

    again = _trajectory(omni_runner, seed=42)
    assert again[0] == reasoning
    torch.testing.assert_close(again[1], actions, rtol=0, atol=0.05)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the Alpamayo 2 Edge expert stage: course-heading action space and trajectory sampling."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.alpamayo2_edge.pipeline_alpamayo2_edge import Alpamayo2EdgePipeline
from vllm_omni.diffusion.models.alpamayo2_super.action_expert import (
    Alpamayo2SuperActionExpert,
    UnicycleAccelCurvatureActionSpace,
    UnicycleAccelCurvatureCourseActionSpace,
)
from vllm_omni.diffusion.models.alpamayo2_super.pipeline_alpamayo2_super import ACTIONS_KEY
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.alpamayo2_edge import Alpamayo2EdgeConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _rot_z(yaw: float) -> torch.Tensor:
    c, s = math.cos(yaw), math.sin(yaw)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _history(speed: float, slip: float) -> tuple[torch.Tensor, torch.Tensor]:
    """20 poses ending at the origin, moving at ``slip`` rad from the (zero) body yaw."""
    t = 0.1 * torch.arange(-19.0, 1.0)
    xyz = torch.zeros(1, 20, 3)
    xyz[0, :, 0] = speed * t * math.cos(slip)
    xyz[0, :, 1] = speed * t * math.sin(slip)
    return xyz, torch.eye(3).expand(1, 20, 3, 3)


def test_course_space_follows_the_direction_of_travel():
    yaw_space = UnicycleAccelCurvatureActionSpace(n_waypoints=64)
    course_space = UnicycleAccelCurvatureCourseActionSpace(n_waypoints=64)
    xyz, rot = _history(speed=10.0, slip=0.02)
    yaw_xyz, _ = yaw_space.action_to_traj(torch.zeros(1, 64, 2), xyz, rot)
    course_xyz, course_rot = course_space.action_to_traj(torch.zeros(1, 64, 2), xyz, rot)
    torch.testing.assert_close(yaw_xyz[0, -1, 1], torch.tensor(0.0), rtol=0, atol=1e-3)
    heading = torch.atan2(course_xyz[0, -1, 1], course_xyz[0, -1, 0])
    torch.testing.assert_close(heading, torch.tensor(0.02), rtol=0, atol=1e-4)
    decoded_yaw = torch.atan2(course_rot[0, :, 1, 0], course_rot[0, :, 0, 0])
    torch.testing.assert_close(decoded_yaw, torch.zeros(64), rtol=0, atol=1e-5)


def test_course_offset_fades_out_at_low_speed_and_ignores_large_offsets():
    space = UnicycleAccelCurvatureCourseActionSpace(n_waypoints=64)
    for speed, slip in ((0.3, 0.02), (10.0, 0.2)):
        xyz, rot = _history(speed=speed, slip=slip)
        assert space._initial_heading(xyz, rot).abs().item() < 1e-6
    xyz, rot = _history(speed=0.75, slip=0.02)
    torch.testing.assert_close(space._initial_heading(xyz, rot), torch.tensor([0.01]), rtol=0, atol=1e-4)


def test_expert_builds_the_configured_action_space():
    config = dict(_TINY_EXPERT)
    assert isinstance(Alpamayo2SuperActionExpert(config).action_space, UnicycleAccelCurvatureCourseActionSpace)
    config["action_space_cfg"] = {"_target_": "alpamayo2_edge.action_space.SomethingElse", "n_waypoints": 64}
    with pytest.raises(ValueError, match="Unsupported Alpamayo 2 action space"):
        Alpamayo2SuperActionExpert(config)


_TINY_EXPERT = {
    "llm_config": {
        "model_type": "cosmos3_edge_text",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 16,
        "hidden_act": "relu2",
        "rope_parameters": {"mrope_section": [2, 1, 1], "rope_theta": 100000000, "rope_type": "default"},
    },
    "action_in_proj_cfg": {"hidden_size": 16, "num_enc_layers": 2, "num_fourier_feats": 4},
    "action_space_cfg": {
        "_target_": "alpamayo2_edge.action_space.UnicycleAccelCurvatureCourseActionSpace",
        "n_waypoints": 64,
        "slip_gradient": 0.0025,
    },
}


def _make_pipeline() -> Alpamayo2EdgePipeline:
    torch.manual_seed(0)
    pipeline = Alpamayo2EdgePipeline.__new__(Alpamayo2EdgePipeline)
    nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.history_steps = 20
    pipeline.expert = Alpamayo2SuperActionExpert(_TINY_EXPERT).eval()
    return pipeline


def _expert_request(prefix_len: int, seed: int) -> OmniDiffusionRequest:
    generator = torch.Generator().manual_seed(prefix_len)
    keys = [torch.randn(prefix_len, 2, 8, generator=generator) for _ in range(2)]
    values = [torch.randn(prefix_len, 2, 8, generator=generator) for _ in range(2)]
    xyz, rot = _history(speed=10.0, slip=0.01)
    params = OmniDiffusionSamplingParams(
        past_key_values=SimpleNamespace(key_cache=keys, value_cache=values),
        kv_metadata={"seq_len": prefix_len, "prefix_len": prefix_len, "trigger_position": [prefix_len - 1] * 3},
        extra_args={"robot_obs": {"ego_history_xyz": xyz[0].tolist(), "ego_history_rot": rot[0].tolist()}},
        seed=seed,
        num_inference_steps=2,
    )
    return OmniDiffusionRequest(prompt="", sampling_params=params, request_id=f"req-{prefix_len}-{seed}")


def test_cosmos3_edge_expert_batch_matches_requests_run_alone():
    pipeline = _make_pipeline()
    lengths_and_seeds = [(5, 1), (9, 2)]
    batched = pipeline(DiffusionRequestBatch(requests=[_expert_request(*args) for args in lengths_and_seeds]))
    for output, args in zip(batched, lengths_and_seeds):
        (alone,) = pipeline(DiffusionRequestBatch(requests=[_expert_request(*args)]))
        assert output.error is None and output.output[ACTIONS_KEY].shape == (64, 3)
        torch.testing.assert_close(output.output[ACTIONS_KEY], alone.output[ACTIONS_KEY], rtol=1e-4, atol=1e-4)


def test_edge_history_is_twenty_poses():
    pipeline = _make_pipeline()
    request = _expert_request(5, 1)
    xyz, rot = _history(speed=10.0, slip=0.0)
    request.sampling_params.extra_args = {
        "robot_obs": {"ego_history_xyz": xyz[0, 4:].tolist(), "ego_history_rot": rot[0, 4:].tolist()}
    }
    (output,) = pipeline(DiffusionRequestBatch(requests=[request]))
    assert "must have shape (20, 3)" in output.error


def test_pipeline_reads_the_edge_config(monkeypatch, tmp_path):
    import vllm_omni.diffusion.models.alpamayo2_super.pipeline_alpamayo2_super as module

    def from_pretrained(model, revision=None):
        return Alpamayo2EdgeConfig(expert_config=_TINY_EXPERT, tokens_per_history_traj=57)

    monkeypatch.setattr(Alpamayo2EdgeConfig, "from_pretrained", from_pretrained)
    monkeypatch.setattr(module, "get_hf_file_to_dict", lambda *args: None)
    monkeypatch.setattr(module, "get_local_device", lambda: torch.device("cpu"))
    pipeline = Alpamayo2EdgePipeline(od_config=OmniDiffusionConfig(model=str(tmp_path), dtype=torch.float32))
    assert pipeline.history_steps == 20
    assert isinstance(pipeline.expert.action_space, UnicycleAccelCurvatureCourseActionSpace)


def test_edge_accepts_single_sample_action_noise():
    pipeline = _make_pipeline()
    request = _expert_request(5, 99)
    noise = torch.randn(1, 64, 2, generator=torch.Generator().manual_seed(7))
    request.sampling_params.action_latents = noise.double()
    (actual,) = pipeline(DiffusionRequestBatch(requests=[request]))
    (expected,) = pipeline(DiffusionRequestBatch(requests=[_expert_request(5, 7)]))
    torch.testing.assert_close(actual.output[ACTIONS_KEY], expected.output[ACTIONS_KEY])

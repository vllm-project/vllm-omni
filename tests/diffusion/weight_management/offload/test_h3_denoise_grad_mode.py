# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native H3 sampling retains managed Ring and Use tensor version semantics."""

import pytest
import torch

from tests.diffusion.models.minimax_h3.test_minimax_h3_step_execution import _make_branch, _SegmentMeanModel
from tests.diffusion.weight_management.offload import test_module_runtime as module_cases
from tests.diffusion.weight_management.offload import test_ring_rank_local as ring_cases
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import minimax_h3_denoise_loop

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
fixed_case = ring_cases.fixed_case
ring_case = ring_cases.ring_case
module_runtime = module_cases.module_runtime


class DenoiseModel(_SegmentMeanModel):
    """Keep native sampler math while exercising an actual managed block."""

    def __init__(self, block, columns):
        super().__init__()
        self.block = block
        self.columns = columns
        self.outputs = []

    def __call__(self, **kwargs):
        self.outputs.append(self.block(torch.ones(1, self.columns)))
        return super().__call__(**kwargs)


def denoise(model, **kwargs):
    branch, video, audio = _make_branch(text_len=2, latent_t=1, latent_h=4, latent_w=6, audio_t=1, seed=42)
    return minimax_h3_denoise_loop(
        model=model,
        positive=branch,
        initial_video_rows=video,
        initial_audio_rows=audio,
        keyframe_cond_rows=None,
        sigmas_video=[1.0, 0.0],
        sigmas_audio=[1.0, 0.0],
        device=torch.device("cpu"),
        **kwargs,
    )


@pytest.mark.parametrize("fixture_name,inference", [("ring_case", False), ("module_runtime", True)])
def test_unified_denoise_preserves_actual_managed_grad_mode(request, monkeypatch, fixture_name, inference):
    case = request.getfixturevalue(fixture_name)
    block = case.model.dit.blocks[0] if fixture_name == "ring_case" else case.model.dit
    model = DenoiseModel(block, 3 if fixture_name == "ring_case" else 2)
    entries = []
    original = case.runtime.enter_unit

    def enter(unit_id, path):
        entries.append((case.plan.units[unit_id].trigger.value, torch.is_inference_mode_enabled()))
        return original(unit_id, path)

    monkeypatch.setattr(case.runtime, "enter_unit", enter)
    with case.runtime.execution(), case.runtime.grad_mode():
        assert torch.is_inference_mode_enabled() is inference
        denoise(model, unified_weights=True)
        assert torch.is_inference_mode_enabled() is inference
    assert entries == [("use" if inference else "ring", inference)]
    assert len(model.outputs) == 1 and model.outputs[0].is_inference() is inference
    if not inference:
        assert model.outputs[0]._version >= 0
    assert all(depth == 0 for depth in case.runtime._depths.values())


@pytest.mark.parametrize("outer_inference", [False, True])
def test_legacy_denoise_keeps_default_inference_mode(outer_inference):
    model = DenoiseModel(torch.nn.Identity(), 3)
    context = torch.inference_mode() if outer_inference else torch.no_grad()
    with context:
        denoise(model)
        assert torch.is_inference_mode_enabled() is outer_inference
    assert len(model.outputs) == 1 and model.outputs[0].is_inference()

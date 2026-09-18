# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.diffusion.cache.test_seacache import (
    TinyCosmos3Transformer,
    _extract_tiny_cosmos3_context,
)
from tests.diffusion.models.cosmos3.test_cosmos3_pipeline import StubScheduler
from tests.diffusion.models.cosmos3.test_cosmos3_pipeline import (
    make_cosmos3_pipeline as make_cosmos3_pipeline,
)
from tests.diffusion.models.cosmos3.test_cosmos3_pipeline import (
    sequential_cfg_parallel as sequential_cfg_parallel,
)
from vllm_omni.diffusion.cache.seacache import SeaCacheConfig, apply_sea_cache_hook

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _PipelineTransformer(TinyCosmos3Transformer):
    def __init__(self):
        super().__init__()
        self.reset_cache()

    def reset_cache(self):
        self.cached_kv = None
        self.cached_freqs_gen = None


@pytest.mark.parametrize("guidance_scale", [1.0, 3.0])
@pytest.mark.usefixtures("sequential_cfg_parallel")
def test_upstream_transfer_preflight_and_hook_share_bf16_inputs_with_fp32_sampling(
    request, monkeypatch, guidance_scale
):
    """Exercise the upstream hook through the real FP32 Transfer sampling loop."""
    pipeline = request.getfixturevalue("make_cosmos3_pipeline")()
    pipeline.dtype = torch.bfloat16
    pipeline.transformer = _PipelineTransformer()
    planned_inputs = {}
    contexts = ("cond", "cond_no_control") if guidance_scale == 1 else ("cond", "cond_no_control", "uncond")
    execution_dtypes: list[torch.dtype] = []

    def extract(module, **kwargs):
        target = kwargs["hidden_states"]
        controls = kwargs.get("control_latents") or []
        name = hook.state_manager._current_context
        assert (
            tuple(item.data_ptr() for item in [*controls, target])
            == planned_inputs[(pipeline.current_step_index, name)]
        )
        assert all(item.dtype == torch.bfloat16 for item in [*controls, target])
        execution_dtypes.append(target.dtype)
        ctx = _extract_tiny_cosmos3_context(
            module,
            hidden_states=target,
            timestep=kwargs["timestep"],
            control_latents=controls,
            noisy_frame_mask=kwargs.get("noisy_frame_mask"),
        )
        batch, channels, frames, height, width = target.shape
        target_tokens = frames * height * width
        ctx.postprocess = (
            lambda output: output[:, -target_tokens:].reshape(batch, frames, height, width, channels).movedim(-1, 1)
        )
        return ctx

    hook = apply_sea_cache_hook(
        pipeline.transformer,
        SeaCacheConfig(threshold=1e9, residual_order=1, max_consecutive_cached=2),
        current_step_callback=lambda: pipeline.current_step_index,
        current_sigma_callback=lambda: pipeline.current_sigma,
        num_inference_steps_callback=lambda: pipeline.num_timesteps,
        extractor_fn=extract,
    )
    build_indicator = hook._build_indicator

    def record_indicator(items, sigma):
        assert all(item.dtype == torch.bfloat16 for item in items)
        planned_inputs[(pipeline.current_step_index, hook.state_manager._current_context)] = tuple(
            item.data_ptr() for item in items
        )
        return build_indicator(items, sigma)

    monkeypatch.setattr(hook, "_build_indicator", record_indicator)
    pipeline._cache_context_factory = hook.cache_context
    pipeline._control_cfg_cache_context_factory = hook.control_cfg_step

    class RecordingScheduler(StubScheduler):
        def step(self, noise_pred, timestep, latents, **kwargs):
            assert noise_pred.dtype == latents.dtype == torch.float32
            return super().step(noise_pred, timestep, latents, **kwargs)

    pipeline.scheduler = RecordingScheduler([900, 600, 300, 100])
    pipeline.scheduler.sigmas = torch.tensor([0.9, 0.6, 0.3, 0.1])
    for _ in range(2):
        latents = torch.ones(1, 2, 2, 2, 2, dtype=torch.float32)
        control = torch.full_like(latents, 0.25)
        mask = torch.ones(1, 1, 2, 1, 1, dtype=torch.float32)
        with torch.inference_mode():
            result = pipeline.diffuse_transfer(
                latents=latents,
                timesteps=pipeline.scheduler.timesteps,
                cond_ids=torch.tensor([[2]]),
                cond_mask=torch.ones(1, 1, dtype=torch.long),
                uncond_ids=torch.tensor([[4]]),
                uncond_mask=torch.ones(1, 1, dtype=torch.long),
                guidance_scale=guidance_scale,
                control_guidance=1.5,
                control_guidance_interval=None,
                control_latents=[control],
                control_weights=[1.0],
                shared_kwargs={"video_shape": (2, 2, 2), "fps": 24.0, "noisy_frame_mask": mask},
                velocity_mask=mask,
                condition_latents=torch.zeros_like(latents),
            )
        assert result.dtype == latents.dtype == control.dtype == mask.dtype == torch.float32
        assert set(hook.state_manager._states) == set(contexts)
        for state in hook.state_manager._states.values():
            assert [step for step, _ in state.history] == [0, 3]
            assert all(residual.dtype == torch.bfloat16 for _, residual in state.history)
        assert hook._control_cfg_pending is None
    assert execution_dtypes == [torch.bfloat16] * (8 * len(contexts))
    assert hook.full_count == hook.skip_count == 4 * len(contexts)

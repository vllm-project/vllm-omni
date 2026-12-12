# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers import HunyuanVideo15Transformer3DModel as DiffusersTransformer
from PIL import Image

from vllm_omni.diffusion.cache.cachedit import CacheDiTBackend
from vllm_omni.diffusion.models.hunyuan_video import pipeline_hunyuan_video_1_5_i2v as i2v
from vllm_omni.diffusion.models.hunyuan_video.hunyuan_video_15_transformer import HunyuanVideo15Transformer3DModel
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@torch.random.fork_rng(devices=[])
@torch.inference_mode()
def test_i2v_cache_dit_counts_steps_when_cfg_changes(mocker):
    torch.random.default_generator.manual_seed(19)
    pipeline = i2v.HunyuanVideo15I2VPipeline.__new__(i2v.HunyuanVideo15I2VPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.use_meanflow = False
    pipeline.scheduler = FlowMatchEulerDiscreteScheduler()
    pipeline.set_progress_bar_config(disable=True)

    model = DiffusersTransformer(
        in_channels=5,
        out_channels=2,
        num_attention_heads=2,
        attention_head_dim=32,
        num_layers=2,
        num_refiner_layers=1,
        mlp_ratio=2.0,
        text_embed_dim=32,
        text_embed_2_dim=16,
        image_embed_dim=16,
        rope_axes_dim=(8, 12, 12),
        task_type="i2v",
    ).eval()
    model._cache_dit_adapter_config = HunyuanVideo15Transformer3DModel._cache_dit_adapter_config
    pipeline.transformer = model

    text = torch.randn(1, 4, 32)
    byt5 = torch.randn(1, 4, 16)
    mask = torch.ones(1, 4, dtype=torch.bool)
    positive = (text, mask, byt5, mask)
    negative = (torch.zeros_like(text), mask, torch.zeros_like(byt5), mask)

    def encode_prompt(*, do_classifier_free_guidance, **_kwargs):
        return positive + (negative if do_classifier_free_guidance else (None,) * 4)

    pipeline.encode_prompt = encode_prompt
    image = Image.new("RGB", (16, 16))
    image_embeds = torch.randn(1, 2, 16)
    mocker.patch.object(pipeline, "_get_image_embeds", return_value=image_embeds)
    mocker.patch.object(pipeline, "_get_image_latents", return_value=torch.randn(1, 2, 1, 4, 4))
    latents = torch.randn(1, 2, 2, 4, 4)
    backend = CacheDiTBackend({"max_warmup_steps": 4})
    mocker.patch.object(i2v, "current_omni_platform").is_available.return_value = False
    backend.enable(pipeline)
    try:
        for index, (guidance_scale, expected_forwards) in enumerate(((1.0, 4), (4.0, 8), (1.0, 4))):
            backend.refresh(pipeline, 4, verbose=False)
            request = OmniDiffusionRequest(
                prompt={"prompt": "a short video", "multi_modal_data": {"image": image}},
                request_id=f"hunyuan-i2v-cfg-{index}",
                sampling_params=OmniDiffusionSamplingParams(
                    guidance_scale=guidance_scale,
                    num_inference_steps=4,
                    latents=latents.clone(),
                    seed=0,
                ),
            )
            result = pipeline(DiffusionRequestBatch(requests=[request]), output_type="latent")
            assert pipeline.scheduler.step_index == 4
            assert result.output.shape == latents.shape
            assert torch.isfinite(result.output).all()
            context = model._context_manager.get_context()
            assert context.transformer_executed_steps == expected_forwards
            assert context.executed_steps == 4
    finally:
        backend.disable(pipeline)

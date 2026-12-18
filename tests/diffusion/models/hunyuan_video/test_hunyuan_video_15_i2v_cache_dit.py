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


@pytest.fixture
@torch.random.fork_rng(devices=[])
def i2v_pipeline(mocker):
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
    mocker.patch.object(pipeline, "_get_mllm_prompt_embeds", return_value=(text, mask))
    mocker.patch.object(pipeline, "_get_byte5_prompt_embeds", return_value=(byt5, mask))
    image_embeds = torch.randn(1, 2, 16)
    mocker.patch.object(pipeline, "_get_image_embeds", return_value=image_embeds)
    mocker.patch.object(pipeline, "_get_image_latents", return_value=torch.randn(1, 2, 1, 4, 4))
    mocker.patch.object(i2v, "current_omni_platform").is_available.return_value = False
    return pipeline


@torch.inference_mode()
def test_i2v_cache_dit_counts_steps_when_cfg_changes(i2v_pipeline, mocker, subtests):
    pipeline = i2v_pipeline
    image = Image.new("RGB", (16, 16))
    latents = torch.randn(1, 2, 2, 4, 4, generator=torch.Generator().manual_seed(19))
    predict_noise = mocker.spy(pipeline, "predict_noise_maybe_with_cfg")
    backend = CacheDiTBackend({"max_warmup_steps": 4})
    backend.enable(pipeline)
    try:
        # Reuse the same cache so the last request catches CFG state leaking from the second.
        for index, (guidance_scale, expected_cfg) in enumerate(((1.0, False), (4.0, True), (1.0, False))):
            with subtests.test(request_index=index, guidance_scale=guidance_scale):
                backend.refresh(pipeline, 4, verbose=False)
                predict_noise.reset_mock()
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
                assert predict_noise.call_count == 4
                for call in predict_noise.call_args_list:
                    assert call.kwargs["do_true_cfg"] is expected_cfg
                    assert (call.kwargs["negative_kwargs"] is not None) is expected_cfg
                assert pipeline.scheduler.step_index == 4
                assert result.output.shape == latents.shape
                assert torch.isfinite(result.output).all()
                context = pipeline.transformer._context_manager.get_context()
                assert context.transformer_executed_steps == (8 if expected_cfg else 4)
                assert context.executed_steps == 4
    finally:
        backend.disable(pipeline)

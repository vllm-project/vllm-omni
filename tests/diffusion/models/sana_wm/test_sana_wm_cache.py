# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import pytest
import torch
from vllm.utils.network_utils import get_file_store_init_method

from vllm_omni.diffusion.cache.seacache import SeaCacheBackend, SeaCacheRootHook
from vllm_omni.diffusion.cache.teacache.extractors import (
    EXTRACTOR_REGISTRY,
    extract_sana_wm_context,
    get_extractor,
)
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import DiffusionCacheConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_env,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.models.sana_wm.pipeline_sana_wm import SanaWmPipeline
from vllm_omni.diffusion.models.sana_wm.sana_wm_transformer import (
    SanaWmConfig,
    SanaWmTransformer3DModel,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(scope="module", autouse=True)
def _single_rank_distributed():
    cpu_config = OmniDiffusionConfig.from_kwargs(
        model="sana-wm-cache-unit-test",
        dtype=torch.float32,
        diffusion_attention_backend="TORCH_SDPA",
    )
    with set_current_diffusion_config(cpu_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=get_file_store_init_method(),
            backend="gloo",
        )
        initialize_model_parallel()
        try:
            yield
        finally:
            destroy_model_parallel()
            destroy_distributed_env()


def _tiny_sana_wm_transformer() -> SanaWmTransformer3DModel:
    cfg = SanaWmConfig(
        num_blocks=2,
        hidden_size=32,
        linear_head_dim=16,
        softmax_every_n=2,
        patch_size=(1, 1, 1),
        pos_embed_type="wan_rope",
        use_chunk_plucker_post_attn=False,
        chunk_plucker_post_attn_blocks=0,
    )
    model = SanaWmTransformer3DModel(config=cfg, latent_channels=4, prompt_channels=16)
    torch.manual_seed(0)
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0.0, 0.02)
    model.eval()
    return model


def test_sana_wm_extractor_registered_and_excludes_clean_first_frame():
    assert "SanaWmTransformer3DModel" in EXTRACTOR_REGISTRY
    assert get_extractor(SanaWmTransformer3DModel) is extract_sana_wm_context

    model = _tiny_sana_wm_transformer()
    latents = torch.randn(1, 4, 3, 2, 2)
    # Frame 0 pinned at t=0 (I2V condition), frames 1..2 noisy
    timestep = torch.tensor([[[0.0, 500.0, 500.0]]])
    prompt_embeds = torch.randn(1, 4, 16)

    with torch.no_grad():
        direct = model(latents, timestep, encoder_hidden_states=prompt_embeds)
        ctx = extract_sana_wm_context(model, latents, timestep, encoder_hidden_states=prompt_embeds)
        via_ctx = ctx.postprocess(ctx.run_transformer_blocks()[0])

    assert torch.equal(direct, via_ctx)
    # Spatial tokens per frame = 2*2 = 4 (patch_size=(1, 1, 1)); 3 total frames -> 12 tokens;
    # clean frame 0 excluded -> 2 noisy frames -> 8 tokens in modulated_input.
    assert ctx.hidden_states.shape == (1, 12, 32)
    assert ctx.modulated_input.shape == (1, 8, 32)
    assert ctx.extra_states["sea_cache_latents"] == [latents]
    mask = ctx.extra_states["sea_cache_noisy_frame_mask"]
    assert mask is not None
    assert mask.tolist() == [[[False, True, True]]]


def test_sana_wm_seacache_backend_enable_refresh_and_skip():
    pipe = object.__new__(SanaWmPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.transformer = _tiny_sana_wm_transformer()
    pipe._current_step_index = None
    pipe._current_sigma = None
    pipe._num_timesteps = None

    # 1. Zero threshold: never skips, output bit-identical to uncached forward
    latents = torch.randn(1, 4, 3, 2, 2)
    prompt_pos = torch.randn(1, 4, 16)
    prompt_neg = torch.randn(1, 4, 16)
    timestep = torch.tensor([[[0.0, 500.0, 500.0]]])

    with torch.no_grad():
        ref_pos = pipe.transformer(latents, timestep, encoder_hidden_states=prompt_pos)
        ref_neg = pipe.transformer(latents, timestep, encoder_hidden_states=prompt_neg)

    backend = SeaCacheBackend(
        DiffusionCacheConfig(
            sea_threshold=0.0,
            sea_residual_order=1,
            sea_max_consecutive_cached=2,
            sea_power_exp=3.0,
        )
    )
    backend.enable(pipe)
    hook = pipe.transformer._hook_registry.get_hook(SeaCacheRootHook._HOOK_NAME)
    assert isinstance(hook, SeaCacheRootHook)

    sigmas = torch.linspace(1.0, 0.0, 6)
    pipe._num_timesteps = 5
    with torch.no_grad():
        pipe._current_step_index = 0
        pipe._current_sigma = sigmas[0]
        pipe._begin_cache_evaluation(("positive", "negative"))
        pipe.transformer.cfg_branch = "positive"
        out_pos = pipe.predict_noise(hidden_states=latents, timestep=timestep, encoder_hidden_states=prompt_pos)
        pipe.transformer.cfg_branch = "negative"
        out_neg = pipe.predict_noise(hidden_states=latents, timestep=timestep, encoder_hidden_states=prompt_neg)

    assert torch.equal(out_pos, ref_pos)
    assert torch.equal(out_neg, ref_neg)
    assert hook.full_count == 2
    assert hook.skip_count == 0

    # 2. High threshold: skips middle steps across both CFG branches
    backend_high = SeaCacheBackend(
        DiffusionCacheConfig(
            sea_threshold=10.0,
            sea_residual_order=1,
            sea_max_consecutive_cached=2,
            sea_power_exp=3.0,
        )
    )
    backend_high.enable(pipe)
    hook_high = pipe.transformer._hook_registry.get_hook(SeaCacheRootHook._HOOK_NAME)
    with torch.no_grad():
        for step_idx in range(5):
            pipe._current_step_index = step_idx
            pipe._current_sigma = sigmas[step_idx]
            pipe._begin_cache_evaluation(("positive", "negative"))
            pipe.transformer.cfg_branch = "positive"
            out_p = pipe.predict_noise(hidden_states=latents, timestep=timestep, encoder_hidden_states=prompt_pos)
            pipe.transformer.cfg_branch = "negative"
            out_n = pipe.predict_noise(hidden_states=latents, timestep=timestep, encoder_hidden_states=prompt_neg)
            assert not torch.equal(out_p, out_n)
    assert hook_high.skip_count > 0

    backend_high.refresh(pipe, num_inference_steps=5)
    assert hook_high.skip_count == 0
    assert hook_high.full_count == 0


def test_sana_wm_extractor_edge_cases():
    model = _tiny_sana_wm_transformer()
    latents = torch.randn(1, 4, 3, 2, 2)
    prompt_embeds = torch.randn(1, 4, 16)

    with torch.no_grad():
        # All-noisy multi-frame input: frame 0 must NOT be excluded
        ctx_all_noisy = extract_sana_wm_context(
            model,
            latents,
            torch.tensor([[[500.0, 500.0, 500.0]]]),
            encoder_hidden_states=prompt_embeds,
        )
        assert ctx_all_noisy.modulated_input.shape == (1, 12, 32)

        # Scalar timestep path
        ctx_scalar = extract_sana_wm_context(
            model,
            latents,
            500.0,
            encoder_hidden_states=prompt_embeds,
        )
        assert ctx_scalar.modulated_input.shape == (1, 12, 32)

    with pytest.raises(TypeError, match="Unexpected SANA-WM transformer kwargs"):
        extract_sana_wm_context(model, latents, 500.0, unknown_arg=1)

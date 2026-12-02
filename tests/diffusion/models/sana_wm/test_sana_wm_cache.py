# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm.distributed import parallel_state as vllm_parallel_state
from vllm.utils.network_utils import get_file_store_init_method

from vllm_omni.diffusion.cache.seacache import SeaCacheBackend, SeaCacheRootHook
from vllm_omni.diffusion.cache.teacache import TeaCacheBackend
from vllm_omni.diffusion.cache.teacache.extractors import (
    EXTRACTOR_REGISTRY,
    CacheContext,
    extract_sana_wm_context,
    get_extractor,
)
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import (
    AttentionConfig,
    AttentionSpec,
    DiffusionCacheConfig,
    OmniDiffusionConfig,
)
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

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture(scope="module", autouse=True)
def _single_rank_distributed():
    from vllm.model_executor.layers.utils import default_unquantized_gemm

    from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend, SDPAImpl

    cpu_config = OmniDiffusionConfig.from_kwargs(
        model="sana-wm-cache-unit-test",
        dtype=torch.float32,
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
    )
    dist_kwargs = {
        "world_size": 1,
        "rank": 0,
        "local_rank": 0,
        "distributed_init_method": get_file_store_init_method(),
        "backend": "gloo",
    }
    with set_current_diffusion_config(cpu_config), pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "vllm.model_executor.layers.linear.dispatch_unquantized_gemm", lambda *_, **__: default_unquantized_gemm
        )
        mp.setattr("vllm_omni.diffusion.attention.selector._cached_get_backend_cls", lambda *_, **__: SDPABackend)
        mp.setattr(SDPAImpl, "forward", SDPAImpl.forward_cuda)
        # Bootstrap torch.distributed via vLLM first so GPU-less runners skip Omni's device_id modulo.
        vllm_parallel_state.init_distributed_environment(**dist_kwargs)
        try:
            init_distributed_environment(**dist_kwargs)
            initialize_model_parallel(backend="gloo")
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


def test_sana_wm_extractor_registered_and_exposes_lazy_modulated_input(monkeypatch):
    assert "SanaWmTransformer3DModel" in EXTRACTOR_REGISTRY
    assert get_extractor(SanaWmTransformer3DModel) is extract_sana_wm_context

    model = _tiny_sana_wm_transformer()
    latents = torch.randn(1, 4, 3, 2, 2)
    # Frame 0 pinned at t=0 (I2V condition), frames 1..2 noisy
    timestep = torch.tensor([[[0.0, 500.0, 500.0]]])
    timestep_later = torch.tensor([[[0.0, 100.0, 100.0]]])
    prompt_embeds = torch.randn(1, 4, 16)

    compute_calls = 0
    orig_compute = model.compute_first_block_modulated_input

    def _spy_compute(prep):
        nonlocal compute_calls
        compute_calls += 1
        return orig_compute(prep)

    monkeypatch.setattr(model, "compute_first_block_modulated_input", _spy_compute)

    with torch.no_grad():
        direct = model(latents, timestep, encoder_hidden_states=prompt_embeds)
        ctx = extract_sana_wm_context(model, latents, timestep, encoder_hidden_states=prompt_embeds)
        via_ctx = ctx.postprocess(ctx.run_transformer_blocks()[0])
        assert compute_calls == 0

        # First access computes block-0 modulated input (excluding clean frame 0) and memoizes it.
        modulated = ctx.modulated_input
        assert compute_calls == 1
        assert ctx.modulated_input is modulated
        assert compute_calls == 1
        ctx.validate()

        ctx_later = extract_sana_wm_context(model, latents, timestep_later, encoder_hidden_states=prompt_embeds)
        modulated_later = ctx_later.modulated_input

    assert torch.equal(direct, via_ctx)
    # Spatial tokens per frame = 2*2 = 4 (patch_size=(1, 1, 1)); 3 total frames -> 12 tokens, 2 noisy frames -> 8.
    assert ctx.hidden_states.shape == (1, 12, 32)
    assert modulated.shape == (1, 8, 32)
    assert torch.equal(ctx.hidden_states, ctx_later.hidden_states)
    assert not torch.equal(modulated, modulated_later)
    assert ctx.extra_states["sea_cache_latents"] == [latents]
    mask = ctx.extra_states["sea_cache_noisy_frame_mask"]
    assert mask is not None
    assert mask.tolist() == [[[False, True, True]]]


def test_sana_wm_seacache_backend_enable_refresh_and_skip(monkeypatch):
    pipe = object.__new__(SanaWmPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.transformer = _tiny_sana_wm_transformer()
    pipe._current_step_index = None
    pipe._current_sigma = None
    pipe._num_timesteps = None

    modulated_calls = 0
    orig_compute = pipe.transformer.compute_first_block_modulated_input

    def _spy_compute(prep):
        nonlocal modulated_calls
        modulated_calls += 1
        return orig_compute(prep)

    monkeypatch.setattr(pipe.transformer, "compute_first_block_modulated_input", _spy_compute)

    # 1. Zero threshold: never skips, including an intermediate step with warmed history
    latents_step0 = torch.randn(1, 4, 3, 2, 2)
    latents_step1 = latents_step0 + 0.05 * torch.randn_like(latents_step0)
    prompt_pos = torch.randn(1, 4, 16)
    prompt_neg = torch.randn(1, 4, 16)
    timestep_step0 = torch.tensor([[[0.0, 500.0, 500.0]]])
    timestep_step1 = torch.tensor([[[0.0, 400.0, 400.0]]])
    pos_kwargs = {"hidden_states": latents_step0, "timestep": timestep_step0, "encoder_hidden_states": prompt_pos}
    neg_kwargs = {"hidden_states": latents_step0, "timestep": timestep_step0, "encoder_hidden_states": prompt_neg}
    pos_kwargs_step1 = {"hidden_states": latents_step1, "timestep": timestep_step1, "encoder_hidden_states": prompt_pos}
    neg_kwargs_step1 = {"hidden_states": latents_step1, "timestep": timestep_step1, "encoder_hidden_states": prompt_neg}
    cfg_scale = 5.0

    with torch.no_grad():
        ref_pos = pipe.transformer(**pos_kwargs)
        ref_neg = pipe.transformer(**neg_kwargs)
        ref_cfg = ref_neg + cfg_scale * (ref_pos - ref_neg)
        ref_pos_step1 = pipe.transformer(**pos_kwargs_step1)
        ref_neg_step1 = pipe.transformer(**neg_kwargs_step1)
        ref_cfg_step1 = ref_neg_step1 + cfg_scale * (ref_pos_step1 - ref_neg_step1)

    backend = SeaCacheBackend(
        DiffusionCacheConfig(sea_threshold=0.0, sea_residual_order=1, sea_max_consecutive_cached=2, sea_power_exp=3.0)
    )
    backend.enable(pipe)
    hook = pipe.transformer._hook_registry.get_hook(SeaCacheRootHook._HOOK_NAME)
    assert isinstance(hook, SeaCacheRootHook)

    sigmas = torch.linspace(1.0, 0.0, 6)
    host_sigmas = pipe._prepare_cache_sigmas(SimpleNamespace(sigmas=sigmas))
    assert host_sigmas is not None
    with torch.no_grad():
        pipe._set_denoise_step_metadata(0, 5, host_sigmas)
        assert isinstance(pipe.current_sigma, float)
        pipe._begin_cache_evaluation(("positive", "negative"))
        out_cfg = pipe.predict_noise_maybe_with_cfg(True, cfg_scale, pos_kwargs, neg_kwargs, cfg_normalize=False)

        # Intermediate step (step 1 of 5) with warmed history from step 0 must still run both branches in full.
        pipe._set_denoise_step_metadata(1, 5, host_sigmas)
        pipe._begin_cache_evaluation(("positive", "negative"))
        out_cfg_step1 = pipe.predict_noise_maybe_with_cfg(
            True, cfg_scale, pos_kwargs_step1, neg_kwargs_step1, cfg_normalize=False
        )

    assert torch.equal(out_cfg, ref_cfg)
    assert torch.equal(out_cfg_step1, ref_cfg_step1)
    assert getattr(pipe.transformer, "cfg_branch", None) is None
    assert hook.full_count == 4
    assert hook.skip_count == 0
    assert set(hook.state_manager._states) == {"positive", "negative"}
    assert [step for step, _ in hook.state_manager._states["positive"].history] == [0, 1]
    assert [step for step, _ in hook.state_manager._states["negative"].history] == [0, 1]

    # 2. High threshold: skips middle steps across both CFG branches via predict_noise_maybe_with_cfg
    backend_high = SeaCacheBackend(
        DiffusionCacheConfig(sea_threshold=10.0, sea_residual_order=1, sea_max_consecutive_cached=2, sea_power_exp=3.0)
    )
    backend_high.enable(pipe)
    hook_high = pipe.transformer._hook_registry.get_hook(SeaCacheRootHook._HOOK_NAME)
    host_sigmas_high = pipe._prepare_cache_sigmas(SimpleNamespace(sigmas=sigmas))
    with torch.no_grad():
        for step_idx in range(5):
            pipe._set_denoise_step_metadata(step_idx, 5, host_sigmas_high)
            pipe._begin_cache_evaluation(("positive", "negative"))
            out_step = pipe.predict_noise_maybe_with_cfg(True, cfg_scale, pos_kwargs, neg_kwargs, cfg_normalize=False)
            assert out_step.shape == ref_cfg.shape
            assert getattr(pipe.transformer, "cfg_branch", None) is None
    assert hook_high.skip_count > 0
    assert modulated_calls == 0
    pos_state = hook_high.state_manager._states["positive"]
    neg_state = hook_high.state_manager._states["negative"]
    assert not torch.equal(pos_state.history[-1][1], neg_state.history[-1][1])

    backend_high.refresh(pipe, num_inference_steps=5)
    assert hook_high.skip_count == 0
    assert hook_high.full_count == 0


def test_sana_wm_teacache_custom_coefficients_uses_modulated_input_and_skips(monkeypatch):
    pipe = object.__new__(SanaWmPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.transformer = _tiny_sana_wm_transformer()

    # Without user-supplied coefficients, TeaCache fails fast because no default table is fitted yet.
    with pytest.raises(ValueError, match="Cannot find coefficients for SanaWmTransformer3DModel"):
        TeaCacheBackend(DiffusionCacheConfig()).enable(pipe)

    latents = torch.randn(1, 4, 3, 2, 2)
    prompt_pos = torch.randn(1, 4, 16)
    prompt_neg = torch.randn(1, 4, 16)
    t_step0 = torch.tensor([[[0.0, 500.0, 500.0]]])
    t_close = torch.tensor([[[0.0, 499.0, 499.0]]])
    t_far = torch.tensor([[[0.0, 50.0, 50.0]]])
    cfg_scale = 5.0

    def _branch_kwargs(timestep: torch.Tensor) -> tuple[dict, dict]:
        pos = {"hidden_states": latents, "timestep": timestep, "encoder_hidden_states": prompt_pos}
        neg = {"hidden_states": latents, "timestep": timestep, "encoder_hidden_states": prompt_neg}
        return pos, neg

    pos0, neg0 = _branch_kwargs(t_step0)
    with torch.no_grad():
        ref_cfg0 = pipe.transformer(**neg0) + cfg_scale * (pipe.transformer(**pos0) - pipe.transformer(**neg0))
        ctx0 = extract_sana_wm_context(pipe.transformer, **pos0)
        ctx_close = extract_sana_wm_context(pipe.transformer, **(_branch_kwargs(t_close)[0]))
        ctx_far = extract_sana_wm_context(pipe.transformer, **(_branch_kwargs(t_far)[0]))
        rel_close = float(
            (ctx_close.modulated_input - ctx0.modulated_input).abs().mean() / (ctx0.modulated_input.abs().mean() + 1e-8)
        )
        rel_far = float(
            (ctx_far.modulated_input - ctx_close.modulated_input).abs().mean()
            / (ctx_close.modulated_input.abs().mean() + 1e-8)
        )
    assert rel_far > rel_close > 0.0
    threshold = 0.5 * (rel_close + rel_far)

    run_blocks_calls = 0
    orig_run_blocks = pipe.transformer._run_blocks

    def _spy_run_blocks(hidden_states, prep):
        nonlocal run_blocks_calls
        run_blocks_calls += 1
        return orig_run_blocks(hidden_states, prep)

    monkeypatch.setattr(pipe.transformer, "_run_blocks", _spy_run_blocks)

    # Identity polynomial p(d) = d so rescaled distance equals raw relative L1 distance.
    backend = TeaCacheBackend(DiffusionCacheConfig(rel_l1_thresh=threshold, coefficients=[0.0, 0.0, 0.0, 1.0, 0.0]))
    backend.enable(pipe)

    with torch.no_grad():
        # Step 0 always computes both CFG branches in full and matches uncached output.
        out0 = pipe.predict_noise_maybe_with_cfg(True, cfg_scale, pos0, neg0, cfg_normalize=False)
        assert torch.equal(out0, ref_cfg0)
        assert run_blocks_calls == 2

        # Step 1 with a tiny timestep delta reuses cached residuals on both CFG branches.
        pos1, neg1 = _branch_kwargs(t_close)
        out1 = pipe.predict_noise_maybe_with_cfg(True, cfg_scale, pos1, neg1, cfg_normalize=False)
        assert out1.shape == ref_cfg0.shape
        assert torch.isfinite(out1).all()
        assert run_blocks_calls == 2

        # Step 2 keeps latents identical but jumps timestep: timestep-modulated signal forces recompute.
        pos2, neg2 = _branch_kwargs(t_far)
        out2 = pipe.predict_noise_maybe_with_cfg(True, cfg_scale, pos2, neg2, cfg_normalize=False)
        assert out2.shape == ref_cfg0.shape
        assert torch.isfinite(out2).all()
        assert run_blocks_calls == 4


def test_sana_wm_prepare_cache_sigmas_copies_once_as_python_floats():
    pipe = object.__new__(SanaWmPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.transformer = _tiny_sana_wm_transformer()
    pipe._current_step_index = None
    pipe._current_sigma = None
    pipe._num_timesteps = None

    sigmas = torch.tensor([1.0, 0.75, 0.5, 0.0], dtype=torch.float32)
    scheduler = SimpleNamespace(sigmas=sigmas)

    # When caching is disabled, no host sigma list is prepared.
    assert pipe._prepare_cache_sigmas(scheduler) is None
    pipe._set_denoise_step_metadata(0, 3, None)
    assert pipe.current_sigma is None

    # When SeaCache is enabled, sigmas are converted once into plain Python floats.
    SeaCacheBackend(DiffusionCacheConfig()).enable(pipe)
    host_sigmas = pipe._prepare_cache_sigmas(scheduler)
    assert host_sigmas is not None
    assert all(type(value) is float for value in host_sigmas)
    pipe._set_denoise_step_metadata(1, 3, host_sigmas)
    assert type(pipe.current_sigma) is float
    assert pipe.current_sigma == pytest.approx(0.75)


def test_sana_wm_extractor_edge_cases():
    model = _tiny_sana_wm_transformer()
    latents = torch.randn(1, 4, 3, 2, 2)
    prompt_embeds = torch.randn(1, 4, 16)

    with torch.no_grad():
        ctx_all_noisy = extract_sana_wm_context(
            model, latents, torch.tensor([[[500.0, 500.0, 500.0]]]), encoder_hidden_states=prompt_embeds
        )
        assert ctx_all_noisy.modulated_input.shape == (1, 12, 32)
        assert not torch.equal(ctx_all_noisy.modulated_input, ctx_all_noisy.hidden_states)
        ctx_all_noisy.validate()
        assert ctx_all_noisy.extra_states["sea_cache_noisy_frame_mask"].tolist() == [[[True, True, True]]]

        ctx_scalar = extract_sana_wm_context(model, latents, 500.0, encoder_hidden_states=prompt_embeds)
        assert ctx_scalar.modulated_input.shape == (1, 12, 32)
        assert not torch.equal(ctx_scalar.modulated_input, ctx_scalar.hidden_states)
        ctx_scalar.validate()
        assert bool(ctx_scalar.extra_states["sea_cache_noisy_frame_mask"].all())

    empty_ctx = CacheContext(
        modulated_input=None,
        hidden_states=torch.zeros(1, 4, 32),
        encoder_hidden_states=None,
        temb=torch.zeros(1, 32),
        run_transformer_blocks=lambda: (torch.zeros(1, 4, 32),),
        postprocess=lambda x: x,
    )
    with pytest.raises(TypeError, match="modulated_input must be torch.Tensor"):
        empty_ctx.validate()

    with pytest.raises(TypeError, match="Unexpected SANA-WM transformer kwargs"):
        extract_sana_wm_context(model, latents, 500.0, unknown_arg=1)

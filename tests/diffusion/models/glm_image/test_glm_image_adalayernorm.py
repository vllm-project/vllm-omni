# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Tests for shared fused AdaLayerNorm adoption in GLM-Image transformer blocks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.network_utils import get_file_store_init_method
from vllm.utils.torch_utils import set_default_torch_dtype

import vllm_omni.diffusion.layers.adalayernorm as adaln_mod
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.compile import regionally_compile
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.layers.adalayernorm import AdaLayerNorm
from vllm_omni.diffusion.models.glm_image.glm_image_transformer import (
    GlmImageAdaLayerNormContinuous,
    GlmImageAdaLayerNormZero,
    GlmImageTransformer2DModel,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.fixture
def _dist_env():
    vllm_config = VllmConfig()
    current_omni_platform.init_diffusion_worker_vllm_config(vllm_config)
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=get_file_store_init_method(),
        )
        try:
            initialize_model_parallel()
            yield vllm_config
        finally:
            cleanup_dist_env_and_memory()


def _make_tiny_od_config(num_layers: int = 1) -> OmniDiffusionConfig:
    od_config = OmniDiffusionConfig(model="dummy", parallel_config=DiffusionParallelConfig())
    od_config.tf_model_config = SimpleNamespace(
        patch_size=2,
        in_channels=16,
        out_channels=16,
        num_attention_heads=4,
        attention_head_dim=32,
        time_embed_dim=64,
        condition_dim=32,
        prior_vq_quantizer_codebook_size=64,
        text_embed_dim=64,
        num_layers=num_layers,
    )
    return od_config


@pytest.mark.cpu
def test_glm_image_uses_shared_adalayernorm_and_preserves_state_dict(_dist_env) -> None:
    od_config = _make_tiny_od_config(num_layers=1)
    model = GlmImageTransformer2DModel(od_config=od_config)
    block = model.transformer_blocks[0]

    for norm in (
        block.norm1.norm,
        block.norm1.norm_context,
        block.norm2,
        block.norm2_context,
        model.norm_out.norm,
    ):
        assert isinstance(norm, AdaLayerNorm)
        assert not norm.elementwise_affine
        assert list(norm.parameters()) == []
        assert list(norm.buffers()) == []

    # Continuous norm with elementwise_affine=True keeps nn.LayerNorm weight/bias keys intact.
    affine_norm = GlmImageAdaLayerNormContinuous(128, 64, elementwise_affine=True)
    assert isinstance(affine_norm.norm, torch.nn.LayerNorm)
    assert "norm.weight" in affine_norm.state_dict()
    assert "norm.bias" in affine_norm.state_dict()


@pytest.mark.cpu
def test_glm_image_adalayernorm_zero_and_continuous_cpu_parity(_dist_env) -> None:
    torch.manual_seed(3)
    zero = GlmImageAdaLayerNormZero(embedding_dim=32, dim=64).eval()
    h = torch.randn(2, 5, 64)
    e = torch.randn(2, 4, 64)
    temb = torch.randn(2, 32)
    ref_ln = torch.nn.LayerNorm(64, elementwise_affine=False, eps=1e-5)

    with torch.no_grad():
        actual = zero(h, e, temb)
        emb = zero.linear(temb)
        if isinstance(emb, tuple):
            emb = emb[0]
        chunks = emb.chunk(12, dim=1)
        expected_h = ref_ln(h) * (1 + chunks[2].unsqueeze(1)) + chunks[0].unsqueeze(1)
        expected_e = ref_ln(e) * (1 + chunks[3].unsqueeze(1)) + chunks[1].unsqueeze(1)
        torch.testing.assert_close(actual[0], expected_h, atol=0, rtol=0)
        torch.testing.assert_close(actual[5], expected_e, atol=0, rtol=0)

    # Mixed-dtype encoder_hidden_states (fp32) vs hidden_states (bf16) preserves cast-after-LayerNorm.
    zero_bf16 = GlmImageAdaLayerNormZero(embedding_dim=32, dim=64).to(dtype=torch.bfloat16).eval()
    h_bf16 = h.to(torch.bfloat16)
    e_fp32 = e.to(torch.float32)
    temb_bf16 = temb.to(torch.bfloat16)
    with torch.no_grad():
        actual_mixed = zero_bf16(h_bf16, e_fp32, temb_bf16)
        emb_m = zero_bf16.linear(temb_bf16)
        if isinstance(emb_m, tuple):
            emb_m = emb_m[0]
        chunks_m = emb_m.chunk(12, dim=1)
        expected_e_mixed = ref_ln(e_fp32).to(torch.bfloat16) * (1 + chunks_m[3].unsqueeze(1)) + chunks_m[1].unsqueeze(1)
        assert actual_mixed[5].dtype == torch.bfloat16
        torch.testing.assert_close(actual_mixed[5], expected_e_mixed, atol=0, rtol=0)

    # Continuous norm parity for both elementwise_affine=False and elementwise_affine=True.
    cont = GlmImageAdaLayerNormContinuous(64, 32, elementwise_affine=False, eps=1e-5).eval()
    with torch.no_grad():
        out = cont(h, temb)
        emb_c = cont.linear(temb)
        if isinstance(emb_c, tuple):
            emb_c = emb_c[0]
        scale, shift = emb_c.chunk(2, dim=1)
        expected_c = ref_ln(h) * (1 + scale)[:, None, :] + shift[:, None, :]
        torch.testing.assert_close(out, expected_c, atol=0, rtol=0)

    cont_affine = GlmImageAdaLayerNormContinuous(64, 32, elementwise_affine=True, eps=1e-5).eval()
    with torch.no_grad():
        cont_affine.norm.weight.normal_(1.0, 0.1)
        cont_affine.norm.bias.normal_(0.0, 0.1)
        out_a = cont_affine(h, temb)
        emb_a = cont_affine.linear(temb)
        if isinstance(emb_a, tuple):
            emb_a = emb_a[0]
        scale_a, shift_a = emb_a.chunk(2, dim=1)
        expected_a = cont_affine.norm(h) * (1 + scale_a)[:, None, :] + shift_a[:, None, :]
        torch.testing.assert_close(out_a, expected_a, atol=0, rtol=0)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not current_platform.is_cuda() or not torch.cuda.is_available(), reason="NVIDIA CUDA required")
@pytest.mark.skipif(not HAS_TRITON, reason="Triton required")
def test_glm_image_fused_adalayernorm_cuda_parity_and_compile(_dist_env, monkeypatch: pytest.MonkeyPatch) -> None:
    od_config = _make_tiny_od_config(num_layers=2)
    torch.manual_seed(11)
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        model = GlmImageTransformer2DModel(od_config=od_config).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.normal_(0.0, 0.02)
            else:
                p.zero_()

    batch = 2
    hidden = torch.randn(batch, 16, 16, 16, device="cuda", dtype=torch.bfloat16)
    enc = torch.randn(batch, 16, 64, device="cuda", dtype=torch.bfloat16)
    prior_ids = torch.randint(0, 64, (batch, 64), device="cuda", dtype=torch.long)
    prior_drop = torch.zeros(batch, dtype=torch.bool, device="cuda")
    timestep = torch.full((batch,), 500, device="cuda", dtype=torch.long)
    target_size = torch.tensor([[128, 128]] * batch, device="cuda", dtype=torch.long)
    crop_coords = torch.zeros(batch, 2, device="cuda", dtype=torch.long)

    def run_once() -> torch.Tensor:
        with torch.inference_mode(), set_forward_context(vllm_config=_dist_env, omni_diffusion_config=od_config):
            return model(
                hidden_states=hidden,
                encoder_hidden_states=enc,
                prior_token_id=prior_ids,
                prior_token_drop=prior_drop,
                timestep=timestep,
                target_size=target_size,
                crop_coords=crop_coords,
                return_dict=False,
            )[0]

    orig_fn = adaln_mod._adaln_fused_forward
    assert orig_fn is not None

    adaln_hits = 0

    def counting_adaln(*args, **kwargs):
        nonlocal adaln_hits
        out = orig_fn(*args, **kwargs)
        if out is not None:
            adaln_hits += 1
        return out

    monkeypatch.setattr(adaln_mod, "_adaln_fused_forward", counting_adaln)
    fused = run_once()
    assert adaln_hits == 9  # 2 layers * 4 block AdaLN sites + 1 norm_out

    monkeypatch.setattr(adaln_mod, "_adaln_fused_forward", None)
    native = run_once()
    monkeypatch.setattr(adaln_mod, "_adaln_fused_forward", orig_fn)

    torch.testing.assert_close(fused, native, atol=0.05, rtol=0.05)
    assert torch.nn.functional.cosine_similarity(fused.float().flatten(), native.float().flatten(), dim=0) > 0.9999

    regionally_compile(model, dynamic=False)
    compiled = run_once()
    torch.testing.assert_close(compiled, native, atol=0.05, rtol=0.05)
    assert torch.nn.functional.cosine_similarity(compiled.float().flatten(), native.float().flatten(), dim=0) > 0.9999

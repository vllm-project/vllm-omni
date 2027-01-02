# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Tests for Flux.2-Klein fused QK-RMSNorm+RoPE and shared AdaLayerNorm paths."""

from __future__ import annotations

from unittest.mock import patch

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

import vllm_omni.diffusion.envs as diff_envs
import vllm_omni.diffusion.layers.adalayernorm as adaln_mod
import vllm_omni.diffusion.models.flux2_klein.flux2_klein_transformer as fk_mod
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.cache.teacache.extractors import (
    extract_flux2_context,
    extract_flux2_klein_context,
)
from vllm_omni.diffusion.compile import regionally_compile
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.layers.adalayernorm import AdaLayerNorm
from vllm_omni.diffusion.layers.fused_qk_norm_rope import (
    QK_NORM_ROPE_TABLE_KEY,
    fused_joint_qkv_norm_rope,
    fused_qk_norm_rope,
    pack_qk_norm_rope_table,
)
from vllm_omni.diffusion.models.flux2_klein.flux2_klein_transformer import (
    Flux2Attention,
    Flux2ParallelSelfAttention,
    Flux2Transformer2DModel,
    _can_use_fused_qk_norm_rope,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_HEADS, _HEAD_DIM = 4, 128
_DIM = _HEADS * _HEAD_DIM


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


def _init_deterministic_weights(module: torch.nn.Module, seed: int = 7) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for param in module.parameters():
            if param.dim() > 1:
                param.normal_(0.0, 0.02)
            else:
                param.fill_(1.0)


@pytest.mark.cpu
def test_flux2_klein_blocks_use_shared_adalayernorm_with_no_extra_state(_dist_env) -> None:
    od_config = OmniDiffusionConfig(model="dummy", parallel_config=DiffusionParallelConfig())
    with set_default_torch_dtype(torch.bfloat16):
        model = Flux2Transformer2DModel(
            num_layers=1,
            num_single_layers=1,
            num_attention_heads=2,
            attention_head_dim=32,
            joint_attention_dim=64,
            mlp_ratio=2.0,
            axes_dims_rope=(8, 8, 8, 8),
            guidance_embeds=False,
            od_config=od_config,
        )

    dbl = model.transformer_blocks[0]
    sgl = model.single_transformer_blocks[0]
    for norm in (dbl.norm1, dbl.norm1_context, dbl.norm2, dbl.norm2_context, sgl.norm):
        assert isinstance(norm, AdaLayerNorm)
        assert not norm.elementwise_affine
        assert list(norm.parameters()) == []
        assert list(norm.buffers()) == []

    # Host weight restore invariants must stay satisfied on CPU BF16 weights.
    model.validate_restored_host_weights()


@pytest.mark.cpu
def test_flux2_klein_fused_guards_and_cpu_adalayernorm_parity(_dist_env) -> None:
    od_config = OmniDiffusionConfig(model="dummy", parallel_config=DiffusionParallelConfig())
    model = Flux2Transformer2DModel(
        num_layers=1,
        num_single_layers=1,
        num_attention_heads=2,
        attention_head_dim=32,
        joint_attention_dim=64,
        mlp_ratio=2.0,
        axes_dims_rope=(8, 8, 8, 8),
        guidance_embeds=False,
        od_config=od_config,
    ).eval()
    _init_deterministic_weights(model)

    cos = torch.randn(16, 64)
    sin = torch.randn(16, 64)
    assert pack_qk_norm_rope_table(cos, sin, 2, dtype=torch.bfloat16, head_dim=128, cuda_rms_norm=True) is None
    assert (
        pack_qk_norm_rope_table(
            cos, sin, 2, dtype=torch.bfloat16, head_dim=128, sequence_parallel_size=2, cuda_rms_norm=True
        )
        is None
    )

    q = torch.randn(1, 8, 2, 32)
    attn = model.transformer_blocks[0].attn
    assert not _can_use_fused_qk_norm_rope(q, q, (attn.norm_q, attn.norm_k), None, 8)
    assert not _can_use_fused_qk_norm_rope(q, q, (attn.norm_q, attn.norm_k), torch.randn(8, 32), 8)
    assert not _can_use_fused_qk_norm_rope(
        torch.randn(1, 8, 2, 128), torch.randn(1, 8, 2, 128), (attn.norm_q, attn.norm_k), torch.randn(7, 128), 8
    )
    assert not _can_use_fused_qk_norm_rope(
        torch.randn(1, 8, 2, 128), torch.randn(1, 8, 2, 128), (attn.norm_q, attn.norm_k), torch.randn(8, 1, 128), 8
    )

    # Verify AdaLayerNorm native path matches LayerNorm + (1 + scale) * x + shift on CPU.
    ref_ln = torch.nn.LayerNorm(64, elementwise_affine=False, eps=1e-6)
    x = torch.randn(2, 5, 64)
    mod = torch.randn(2, 1, 64 * 3)
    shift, scale, _ = mod.chunk(3, dim=-1)
    expected = (1 + scale) * ref_ln(x) + shift
    actual = model.single_transformer_blocks[0].norm(x, scale, shift)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not current_platform.is_cuda() or not torch.cuda.is_available(), reason="NVIDIA CUDA required")
@pytest.mark.skipif(not HAS_TRITON, reason="Triton required")
def test_flux2_attention_fused_joint_and_single_match_eager(_dist_env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(diff_envs, "VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS", "0")
    od_config = OmniDiffusionConfig(model="dummy", parallel_config=DiffusionParallelConfig())
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        attn = Flux2Attention(
            parallel_config=od_config.parallel_config,
            query_dim=_DIM,
            added_kv_proj_dim=_DIM,
            heads=_HEADS,
            dim_head=_HEAD_DIM,
            out_dim=_DIM,
            bias=False,
            added_proj_bias=False,
            out_bias=False,
            eps=1e-6,
        ).eval()
    _init_deterministic_weights(attn, seed=11)

    batch, s_img, s_txt = 2, 128, 32
    hidden = torch.randn(batch, s_img, _DIM, device="cuda", dtype=torch.bfloat16)
    encoder = torch.randn(batch, s_txt, _DIM, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(s_txt + s_img, _HEAD_DIM // 2, device="cuda", dtype=torch.float64)
    rotary = (torch.cos(angles), torch.sin(angles))
    table = pack_qk_norm_rope_table(
        rotary[0], rotary[1], batch, dtype=torch.bfloat16, head_dim=_HEAD_DIM, cuda_rms_norm=True
    )
    assert table is not None

    with torch.inference_mode(), set_forward_context(vllm_config=_dist_env, omni_diffusion_config=od_config):
        # Dual-stream joint attention
        eager_img, eager_txt = attn(hidden, encoder_hidden_states=encoder, image_rotary_emb=rotary)
        with patch.object(fk_mod, "fused_joint_qkv_norm_rope", wraps=fused_joint_qkv_norm_rope) as spy:
            fused_img, fused_txt = attn(
                hidden,
                encoder_hidden_states=encoder,
                image_rotary_emb=rotary,
                **{QK_NORM_ROPE_TABLE_KEY: table},
            )
            spy.assert_called_once()
        torch.testing.assert_close(fused_img, eager_img, atol=0.05, rtol=0.05)
        torch.testing.assert_close(fused_txt, eager_txt, atol=0.05, rtol=0.05)
        assert (
            torch.nn.functional.cosine_similarity(fused_img.float().flatten(), eager_img.float().flatten(), dim=0)
            > 0.9999
        )
        assert (
            torch.nn.functional.cosine_similarity(fused_txt.float().flatten(), eager_txt.float().flatten(), dim=0)
            > 0.9999
        )

        # image_rotary_emb=None must not apply fused RoPE even if a table kwarg is passed.
        with patch.object(fk_mod, "fused_joint_qkv_norm_rope", wraps=fused_joint_qkv_norm_rope) as spy:
            no_rope_a = attn(hidden, encoder_hidden_states=encoder, image_rotary_emb=None)
            no_rope_b = attn(
                hidden,
                encoder_hidden_states=encoder,
                image_rotary_emb=None,
                **{QK_NORM_ROPE_TABLE_KEY: table},
            )
            spy.assert_not_called()
        torch.testing.assert_close(no_rope_b[0], no_rope_a[0], atol=0, rtol=0)
        torch.testing.assert_close(no_rope_b[1], no_rope_a[1], atol=0, rtol=0)

        # Single-stream branch (encoder_hidden_states=None)
        img_rotary = (rotary[0][s_txt:], rotary[1][s_txt:])
        img_table = pack_qk_norm_rope_table(
            img_rotary[0], img_rotary[1], batch, dtype=torch.bfloat16, head_dim=_HEAD_DIM, cuda_rms_norm=True
        )
        assert img_table is not None
        eager_sgl = attn(hidden, encoder_hidden_states=None, image_rotary_emb=img_rotary)
        with patch.object(fk_mod, "fused_qk_norm_rope", wraps=fused_qk_norm_rope) as spy:
            fused_sgl = attn(
                hidden,
                encoder_hidden_states=None,
                image_rotary_emb=img_rotary,
                **{QK_NORM_ROPE_TABLE_KEY: img_table},
            )
            spy.assert_called_once()
        torch.testing.assert_close(fused_sgl, eager_sgl, atol=0.05, rtol=0.05)
        assert (
            torch.nn.functional.cosine_similarity(fused_sgl.float().flatten(), eager_sgl.float().flatten(), dim=0)
            > 0.9999
        )


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not current_platform.is_cuda() or not torch.cuda.is_available(), reason="NVIDIA CUDA required")
@pytest.mark.skipif(not HAS_TRITON, reason="Triton required")
def test_flux2_parallel_self_attention_fused_matches_eager(_dist_env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(diff_envs, "VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS", "0")
    od_config = OmniDiffusionConfig(model="dummy", parallel_config=DiffusionParallelConfig())
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        attn = Flux2ParallelSelfAttention(
            parallel_config=od_config.parallel_config,
            query_dim=_DIM,
            heads=_HEADS,
            dim_head=_HEAD_DIM,
            out_dim=_DIM,
            bias=False,
            out_bias=False,
            eps=1e-6,
            mlp_ratio=3.0,
        ).eval()
    _init_deterministic_weights(attn, seed=13)

    batch, seq_len = 2, 160
    hidden = torch.randn(batch, seq_len, _DIM, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(seq_len, _HEAD_DIM // 2, device="cuda", dtype=torch.float64)
    rotary = (torch.cos(angles), torch.sin(angles))
    table = pack_qk_norm_rope_table(
        rotary[0], rotary[1], batch, dtype=torch.bfloat16, head_dim=_HEAD_DIM, cuda_rms_norm=True
    )
    assert table is not None

    with torch.inference_mode(), set_forward_context(vllm_config=_dist_env, omni_diffusion_config=od_config):
        eager = attn(hidden, image_rotary_emb=rotary)
        with patch.object(fk_mod, "fused_qk_norm_rope", wraps=fused_qk_norm_rope) as spy:
            fused = attn(hidden, image_rotary_emb=rotary, **{QK_NORM_ROPE_TABLE_KEY: table})
            spy.assert_called_once()
        # image_rotary_emb=None must bypass fused RoPE.
        with patch.object(fk_mod, "fused_qk_norm_rope", wraps=fused_qk_norm_rope) as spy:
            no_rope = attn(hidden, image_rotary_emb=None, **{QK_NORM_ROPE_TABLE_KEY: table})
            spy.assert_not_called()
        assert no_rope.shape == eager.shape

    torch.testing.assert_close(fused, eager, atol=0.05, rtol=0.05)
    assert torch.nn.functional.cosine_similarity(fused.float().flatten(), eager.float().flatten(), dim=0) > 0.9999


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not current_platform.is_cuda() or not torch.cuda.is_available(), reason="NVIDIA CUDA required")
@pytest.mark.skipif(not HAS_TRITON, reason="Triton required")
def test_flux2_klein_model_fused_parity_gate_and_compile(_dist_env, monkeypatch: pytest.MonkeyPatch) -> None:
    od_config = OmniDiffusionConfig(model="dummy", parallel_config=DiffusionParallelConfig())
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        model = Flux2Transformer2DModel(
            num_layers=1,
            num_single_layers=1,
            num_attention_heads=_HEADS,
            attention_head_dim=_HEAD_DIM,
            joint_attention_dim=256,
            mlp_ratio=3.0,
            guidance_embeds=False,
            od_config=od_config,
        ).eval()
    _init_deterministic_weights(model, seed=17)

    batch, s_img, s_txt = 2, 64, 32
    hidden = torch.randn(batch, s_img, 128, device="cuda", dtype=torch.bfloat16)
    enc = torch.randn(batch, s_txt, 256, device="cuda", dtype=torch.bfloat16)
    timestep = torch.full((batch,), 0.5, device="cuda", dtype=torch.bfloat16)
    img_ids = torch.zeros(s_img, 4, device="cuda")
    img_ids[:, 1] = torch.arange(s_img, device="cuda") // 8
    img_ids[:, 2] = torch.arange(s_img, device="cuda") % 8
    txt_ids = torch.zeros(s_txt, 4, device="cuda")
    txt_ids[:, 3] = torch.arange(s_txt, device="cuda")
    # Non-empty caller dict verifies Flux2Transformer2DModel.forward does not mutate it.
    caller_kwargs: dict[str, object] = {"custom_flag": True}
    orig_adaln = adaln_mod._adaln_fused_forward
    assert orig_adaln is not None

    with torch.inference_mode(), set_forward_context(vllm_config=_dist_env, omni_diffusion_config=od_config):
        # Unfused baseline: disable both fused QK-RoPE (via min_tokens gate) and fused AdaLN.
        monkeypatch.setattr(diff_envs, "VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS", str(batch * (s_img + s_txt) + 1))
        monkeypatch.setattr(adaln_mod, "_adaln_fused_forward", None)
        with (
            patch.object(fk_mod, "fused_joint_qkv_norm_rope", wraps=fused_joint_qkv_norm_rope) as spy_joint,
            patch.object(fk_mod, "fused_qk_norm_rope", wraps=fused_qk_norm_rope) as spy_single,
        ):
            ref = model(
                hidden, enc, timestep, img_ids, txt_ids, joint_attention_kwargs=caller_kwargs, return_dict=False
            )[0]
            spy_joint.assert_not_called()
            spy_single.assert_not_called()
        assert caller_kwargs == {"custom_flag": True}

        # Fused path: enable both and verify QK-RoPE ops AND all 5 AdaLayerNorm sites actually hit Triton.
        adaln_hits = 0

        def counting_adaln(*args, **kwargs):
            nonlocal adaln_hits
            out = orig_adaln(*args, **kwargs)
            if out is not None:
                adaln_hits += 1
            return out

        monkeypatch.setattr(diff_envs, "VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS", "0")
        monkeypatch.setattr(adaln_mod, "_adaln_fused_forward", counting_adaln)
        with (
            patch.object(fk_mod, "fused_joint_qkv_norm_rope", wraps=fused_joint_qkv_norm_rope) as spy_joint,
            patch.object(fk_mod, "fused_qk_norm_rope", wraps=fused_qk_norm_rope) as spy_single,
        ):
            fused = model(
                hidden, enc, timestep, img_ids, txt_ids, joint_attention_kwargs=caller_kwargs, return_dict=False
            )[0]
            spy_joint.assert_called_once()
            spy_single.assert_called_once()

        assert adaln_hits == 5  # 4 in double block + 1 in single block
        assert caller_kwargs == {"custom_flag": True}
        torch.testing.assert_close(fused, ref, atol=0.05, rtol=0.05)
        assert torch.nn.functional.cosine_similarity(fused.float().flatten(), ref.float().flatten(), dim=0) > 0.9999

        # Regional torch.compile compatibility check.
        monkeypatch.setattr(adaln_mod, "_adaln_fused_forward", orig_adaln)
        regionally_compile(model, dynamic=False)
        compiled = model(hidden, enc, timestep, img_ids, txt_ids, return_dict=False)[0]
        torch.testing.assert_close(compiled, ref, atol=0.05, rtol=0.05)
        assert torch.nn.functional.cosine_similarity(compiled.float().flatten(), ref.float().flatten(), dim=0) > 0.9999


@pytest.mark.cpu
def test_flux2_klein_teacache_extractors_support_adalayernorm(_dist_env) -> None:
    od_config = OmniDiffusionConfig(model="dummy", parallel_config=DiffusionParallelConfig())
    model = Flux2Transformer2DModel(
        num_layers=1,
        num_single_layers=1,
        num_attention_heads=2,
        attention_head_dim=32,
        joint_attention_dim=64,
        mlp_ratio=2.0,
        axes_dims_rope=(8, 8, 8, 8),
        guidance_embeds=False,
        od_config=od_config,
    ).eval()
    _init_deterministic_weights(model, seed=19)

    sample_inputs = {
        "hidden_states": torch.randn(1, 8, 128),
        "encoder_hidden_states": torch.randn(1, 4, 64),
        "timestep": torch.tensor([0.5]),
        "img_ids": torch.zeros(1, 8, 4),
        "txt_ids": torch.zeros(1, 4, 4),
        "guidance": None,
    }
    with torch.no_grad():
        ctx_klein = extract_flux2_klein_context(model, **sample_inputs)
        ctx_flux2 = extract_flux2_context(model, **sample_inputs)

    assert ctx_klein.modulated_input.shape == (1, 8, model.inner_dim)
    torch.testing.assert_close(ctx_klein.modulated_input, ctx_flux2.modulated_input, atol=0, rtol=0)

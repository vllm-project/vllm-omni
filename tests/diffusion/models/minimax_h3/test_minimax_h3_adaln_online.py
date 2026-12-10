# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from vllm_omni.diffusion.models.minimax_h3.adaln_cache import MiniMaxH3RuntimeAdalnCache
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3AdalnProj, MiniMaxH3DiTArchConfig

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _small_arch() -> MiniMaxH3DiTArchConfig:
    return MiniMaxH3DiTArchConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        attention_head_dim=16,
        ffn_hidden_size=128,
        time_embed_dim=32,
        time_embed_hidden_size=64,
        timestep_input_dim=16,
        text_dim=32,
        adaln_out_features=18 * 64,
        final_adaln_out_features=2 * 64,
        token_refiner_num_layers=1,
        audio_enabled=False,
    )


def _dense_ref(
    t_emb: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    modality_num: int,
    expand_ratio: int,
    hidden: int,
):
    x = F.linear(F.silu(t_emb).to(torch.bfloat16), w, b)
    x = x.view(x.shape[0] * modality_num, expand_ratio * hidden)
    return tuple(x.chunk(expand_ratio, dim=-1))


def test_online_checkpoint_adaln_matches_dense_and_drops_weights(tmp_path):
    arch = _small_arch()
    torch.manual_seed(7)

    block_out = arch.adaln_out_features
    final_out = arch.final_adaln_out_features
    weights = {}
    refs = {}

    for layer in range(arch.num_layers):
        prefix = f"blocks.{layer}.adaln_proj"
        w = torch.randn(block_out, arch.time_embed_dim, dtype=torch.bfloat16)
        b = torch.randn(block_out, dtype=torch.bfloat16)
        weights[f"{prefix}.linear.weight"] = w
        weights[f"{prefix}.linear.bias"] = b
        refs[prefix] = (w, b, 3, 6)

    final_prefix = "final_layer.adaln_proj"
    fw = torch.randn(final_out, arch.time_embed_dim, dtype=torch.bfloat16)
    fb = torch.randn(final_out, dtype=torch.bfloat16)
    weights[f"{final_prefix}.linear.weight"] = fw
    weights[f"{final_prefix}.linear.bias"] = fb
    refs[final_prefix] = (fw, fb, 1, 2)

    save_file(weights, str(tmp_path / "model.safetensors"))

    cache = MiniMaxH3RuntimeAdalnCache(online_checkpoint=True)
    cache.bind_online_checkpoint(
        tmp_path,
        num_layers=arch.num_layers,
        block_out_features=block_out,
        final_out_features=final_out,
    )

    online_projs = {
        f"blocks.{layer}.adaln_proj": MiniMaxH3AdalnProj(
            arch,
            block_out,
            None,
            expand_ratio=6,
            modality_num=3,
            prefix=f"blocks.{layer}.adaln_proj",
            adaln_cache=cache,
        )
        for layer in range(arch.num_layers)
    }
    online_projs[final_prefix] = MiniMaxH3AdalnProj(
        arch,
        final_out,
        None,
        expand_ratio=2,
        modality_num=1,
        prefix=final_prefix,
        adaln_cache=cache,
    )

    # Zero weights retained inside any online AdaLN module.
    for proj in online_projs.values():
        assert proj.linear is None
        assert list(proj.parameters()) == []

    # Check both T2I (M=1) and Edit (M=2) plans match dense projection bit-for-bit.
    t_t2i = torch.randn(1, arch.time_embed_dim, dtype=torch.float32)
    t_edit = torch.randn(2, arch.time_embed_dim, dtype=torch.float32)
    cache.prefill_online_plans({"t2i": t_t2i, "edit": t_edit})

    for digest, t_emb in (("t2i", t_t2i), ("edit", t_edit)):
        cache.prepare(t_emb, digest=digest)
        for name, (w, b, mod, exp) in refs.items():
            expected = _dense_ref(t_emb, w, b, mod, exp, arch.hidden_size)
            actual = online_projs[name](t_emb)
            assert len(actual) == len(expected)
            for a, e in zip(actual, expected, strict=True):
                assert torch.equal(a, e)

    # clear() drops cached plan tensors but retains checkpoint binding for lazy rebuild.
    cache.clear()
    assert not cache.has_online_plan("t2i", "cpu")
    cache.prepare(t_t2i, digest="t2i")
    for name, (w, b, mod, exp) in refs.items():
        expected = _dense_ref(t_t2i, w, b, mod, exp, arch.hidden_size)
        actual = online_projs[name](t_t2i)
        for a, e in zip(actual, expected, strict=True):
            assert torch.equal(a, e)

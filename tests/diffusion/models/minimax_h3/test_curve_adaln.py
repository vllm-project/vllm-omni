# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def tp1(monkeypatch):
    from vllm.distributed import parallel_state

    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))


def _arch(**overrides):
    values = dict(
        num_layers=1,
        hidden_size=4,
        timestep_input_dim=4,
        time_embed_hidden_size=8,
        time_embed_dim=2,
        adaln_out_features=18 * 4,
        final_adaln_out_features=2 * 4,
    )
    values.update(overrides)
    return blocks.MiniMaxH3DiTArchConfig(**values)


def test_curve_config_sets_the_low_rank_time_dim():
    arch = blocks.MiniMaxH3DiTArchConfig.from_mapping(
        {"adaln_curve": True, "adaln_table_size": 1025, "adaln_table_dim": 8, "time_embed_dim": 2688}
    )
    assert arch.adaln_curve
    assert arch.adaln_table_size == 1025
    assert arch.adaln_table_dim == 8
    assert arch.time_embed_dim == 8


@pytest.mark.parametrize(
    "mapping",
    [
        {"adaln_curve": "yes"},
        {"adaln_curve": True, "adaln_table_size": 1},
        {"adaln_curve": True, "adaln_table_dim": 0},
    ],
)
def test_curve_config_rejects_invalid_values(mapping):
    with pytest.raises(ValueError):
        blocks.MiniMaxH3DiTArchConfig.from_mapping(mapping)


def test_curve_time_embedder_interpolates_and_clamps():
    arch = _arch(adaln_curve=True, adaln_table_size=3, adaln_table_dim=2, time_embed_dim=2)
    embedder = h3.MiniMaxH3CurveTimeEmbedder(arch)
    embedder.adaln_t_table.copy_(torch.tensor([[0.0, 0.0], [2.0, 4.0], [4.0, 8.0]]))
    out = embedder(torch.tensor([0.0, 0.25, 0.5, 1.0, 1.5, -0.5]))
    assert out.dtype == torch.float32
    expected = torch.tensor(
        [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [4.0, 8.0], [4.0, 8.0], [0.0, 0.0]]
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-6)


def test_curve_adaln_projection_skips_silu_and_stays_fp32():
    arch = _arch(adaln_curve=True, adaln_table_dim=2, time_embed_dim=2)
    proj = blocks.MiniMaxH3AdalnProj(
        arch,
        out_features=2 * 4,
        quant_config=None,
        expand_ratio=2,
        modality_num=1,
        prefix="test",
    )
    assert proj.linear.weight.dtype == torch.float32
    proj.linear.weight.data.fill_(1.0)
    proj.linear.bias.data.fill_(0.125)
    embedding = torch.tensor([[-2.0, 1.0], [0.5, 2.0]], dtype=torch.float32)
    expected = torch.nn.functional.linear(embedding, proj.linear.weight, proj.linear.bias).chunk(2, dim=-1)
    for part, want in zip(proj(embedding), expected):
        assert part.dtype == torch.float32
        torch.testing.assert_close(part, want, rtol=0, atol=1e-6)


def test_curve_adaln_projection_applies_and_clears_curve_native_lora():
    arch = _arch(adaln_curve=True, adaln_table_dim=2, time_embed_dim=2)
    proj = blocks.MiniMaxH3AdalnProj(
        arch,
        out_features=2 * 4,
        quant_config=None,
        expand_ratio=2,
        modality_num=1,
        prefix="test",
    )
    proj.linear.weight.data.copy_(torch.arange(16, dtype=torch.float32).view(8, 2) / 16)
    proj.linear.bias.data.copy_(torch.arange(8, dtype=torch.float32) / 8)
    embedding = torch.tensor([[-2.0, 1.0], [0.5, 2.0]], dtype=torch.float32)
    base = torch.nn.functional.linear(embedding, proj.linear.weight, proj.linear.bias)

    a = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    b = torch.arange(16, dtype=torch.float32).view(8, 2) / 32
    diff_b = torch.arange(8, dtype=torch.float32) / 16
    proj.set_curve_lora_native(a, b, diff_b, scale=0.5)
    delta = (torch.nn.functional.linear(torch.nn.functional.linear(embedding, a), b) + diff_b) * 0.5
    torch.testing.assert_close(torch.cat(proj(embedding), dim=-1), base + delta, rtol=0, atol=1e-6)

    proj.clear_curve_lora_native()
    torch.testing.assert_close(torch.cat(proj(embedding), dim=-1), base, rtol=0, atol=1e-6)


def test_dense_adaln_projection_rejects_curve_native_lora():
    arch = _arch()
    proj = blocks.MiniMaxH3AdalnProj(
        arch, out_features=2 * 4, quant_config=None, expand_ratio=2, modality_num=1, prefix="test"
    )
    with pytest.raises(ValueError, match="curve AdaLN checkpoint"):
        proj.set_curve_lora_native(
            torch.zeros(2, 8),
            torch.zeros(8, 2),
            torch.zeros(8),
        )


def test_dense_adaln_projection_keeps_the_bf16_silu_path():
    arch = _arch()
    proj = blocks.MiniMaxH3AdalnProj(
        arch, out_features=2 * 4, quant_config=None, expand_ratio=2, modality_num=1, prefix="test"
    )
    assert proj.linear.weight.dtype == torch.bfloat16
    assert not getattr(proj, "_curve", False)
    assert proj.input_dtype == torch.bfloat16
    proj.linear.weight.data.fill_(1.0)
    proj.linear.bias.data.zero_()
    embedding = torch.tensor([[-2.0, 1.0]], dtype=torch.float32)
    expected = torch.nn.functional.linear(
        torch.nn.functional.silu(embedding).to(torch.bfloat16), proj.linear.weight, proj.linear.bias
    )
    out = torch.cat(proj(embedding), dim=-1)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_curve_model_swaps_the_time_embedder(monkeypatch):
    from tests.diffusion.models.minimax_h3.test_minimax_h3_quantization import (
        _FakeAttention,
        _FakeLinear,
        _small_od_config,
    )

    for name in ("ColumnParallelLinear", "RowParallelLinear"):
        monkeypatch.setattr(h3, name, _FakeLinear)
    for name in ("ColumnParallelLinear", "RowParallelLinear", "MergedColumnParallelLinear", "QKVParallelLinear"):
        monkeypatch.setattr(blocks, name, _FakeLinear)
    monkeypatch.setattr(blocks, "build_attention", _FakeAttention)
    monkeypatch.setattr(h3.current_omni_platform, "is_cuda", lambda: False)
    config = _small_od_config()
    config.tf_model_config.update(
        {"adaln_curve": True, "adaln_table_size": 4, "adaln_table_dim": 2, "time_embed_dim": 2}
    )
    model = h3.MiniMaxH3DiTModel(config, diffusers_weights=False)
    assert isinstance(model.time_embedder, h3.MiniMaxH3CurveTimeEmbedder)
    assert model.time_embedder.adaln_t_table.dtype == torch.float32
    assert model.blocks[0].adaln_proj.linear.weight.dtype == torch.float32
    assert model.final_layer.adaln_proj.linear.weight.dtype == torch.float32
    assert "time_embedder.adaln_t_table" in dict(model.named_buffers())
    model.post_load_weights()

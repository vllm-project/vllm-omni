# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
    MiniMaxH3AdalnProj,
    MiniMaxH3DiTArchConfig,
)
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3CurveTimeEmbedder

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _curve_arch(**overrides) -> MiniMaxH3DiTArchConfig:
    values = {
        "hidden_size": 4,
        "adaln_curve": True,
        "adaln_table_size": 3,
        "adaln_table_dim": 2,
    }
    values.update(overrides)
    return MiniMaxH3DiTArchConfig(**values)


def test_curve_arch_config_parses_and_validates() -> None:
    arch = MiniMaxH3DiTArchConfig.from_mapping(
        {"adaln_curve": True, "adaln_table_size": 1025, "adaln_table_dim": 8}
    )
    assert arch.adaln_curve
    assert arch.adaln_table_size == 1025
    assert arch.adaln_table_dim == 8
    with pytest.raises(ValueError, match="adaln_table_size"):
        MiniMaxH3DiTArchConfig.from_mapping({"adaln_curve": True, "adaln_table_size": 1})
    with pytest.raises(ValueError, match="adaln_table_dim"):
        MiniMaxH3DiTArchConfig.from_mapping({"adaln_curve": True, "adaln_table_dim": 0})


def test_curve_time_embedder_interpolates_table() -> None:
    arch = _curve_arch()
    emb = MiniMaxH3CurveTimeEmbedder(arch)
    emb.adaln_t_table.copy_(torch.tensor([[0.0, 0.0], [2.0, 4.0], [10.0, 20.0]]))
    out = emb(torch.tensor([0.0, 0.25, 0.5, 1.0]))
    expected = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 2.0],
            [2.0, 4.0],
            [10.0, 20.0],
        ]
    )
    torch.testing.assert_close(out, expected)


def test_curve_adaln_proj_skips_silu_and_uses_fp32_linear() -> None:
    arch = _curve_arch()
    proj = MiniMaxH3AdalnProj(
        arch,
        out_features=2 * arch.hidden_size,
        quant_config=None,
        expand_ratio=2,
        modality_num=1,
        prefix="blocks.0.adaln_proj",
    )
    assert isinstance(proj.linear, torch.nn.Linear)
    assert proj.linear.weight.dtype == torch.float32
    torch.manual_seed(0)
    with torch.no_grad():
        proj.linear.weight.copy_(torch.randn_like(proj.linear.weight))
        proj.linear.bias.copy_(torch.randn_like(proj.linear.bias))
    x = torch.tensor([[1.0, -2.0], [0.5, 3.0]])
    out = proj(x)
    assert isinstance(out, tuple)
    flat = torch.nn.functional.linear(x, proj.linear.weight, proj.linear.bias)
    expected = flat.view(2, 2 * arch.hidden_size).chunk(2, dim=-1)
    for actual, want in zip(out, expected, strict=True):
        torch.testing.assert_close(actual, want)


def test_curve_adaln_proj_attaches_curve_native_lora() -> None:
    arch = _curve_arch()
    proj = MiniMaxH3AdalnProj(
        arch,
        out_features=2 * arch.hidden_size,
        quant_config=None,
        expand_ratio=2,
        modality_num=1,
        prefix="blocks.0.adaln_proj",
    )
    torch.manual_seed(1)
    with torch.no_grad():
        proj.linear.weight.copy_(torch.randn_like(proj.linear.weight))
        proj.linear.bias.copy_(torch.randn_like(proj.linear.bias))
    x = torch.randn(3, arch.adaln_table_dim)
    base = proj(x)
    a = torch.randn(2, arch.adaln_table_dim)
    b = torch.randn(2 * arch.hidden_size, 2)
    diff_b = torch.randn(2 * arch.hidden_size)
    scale = 0.5
    proj.set_curve_lora_native(a, b, diff_b, scale)
    out = proj(x)
    delta = (torch.nn.functional.linear(x, a).to(a.dtype) @ b.T + diff_b) * scale
    deltas = delta.view(3, 2 * arch.hidden_size).chunk(2, dim=-1)
    for actual, before, want_delta in zip(out, base, deltas, strict=True):
        torch.testing.assert_close(actual, before + want_delta)


def test_curve_adaln_proj_rejects_quantized_curve_weights() -> None:
    arch = _curve_arch()
    with pytest.raises(ValueError, match="curve AdaLN expects unquantized"):
        MiniMaxH3AdalnProj(
            arch,
            out_features=2 * arch.hidden_size,
            quant_config=object(),
            expand_ratio=2,
            modality_num=1,
            prefix="blocks.0.adaln_proj",
        )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real A5 kernels: MAGI-2 W8A8 INT8 grouped linears and MoE experts vs BF16."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [
    pytest.mark.advanced_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"npu": "A5"}, num_cards=1),
]

torch_npu = pytest.importorskip("torch_npu")

from vllm_omni.diffusion.models.magi2.common_layers import (  # noqa: E402
    Magi2GroupedLinear,
    ModalityDispatcher,
)
from vllm_omni.diffusion.models.magi2.layers import Magi2MultiHeadMoE  # noqa: E402
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import (  # noqa: E402
    Magi2MultiHeadMoEConfig,
)
from vllm_omni.quantization.int8_config import DiffusionInt8Config  # noqa: E402


def _cosine(output: torch.Tensor, reference: torch.Tensor) -> float:
    a = output.float().flatten()
    b = reference.float().flatten()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


@torch.inference_mode()
def test_grouped_linear_single_expert_int8_matches_bf16():
    torch.manual_seed(7)
    layer = Magi2GroupedLinear(
        64,
        128,
        dtype=torch.bfloat16,
        device="npu",
        quant_config=DiffusionInt8Config(),
        prefix="transformer.block.layers.0.mlp.split_linear",
    )
    layer.weight.copy_(torch.randn_like(layer.weight, dtype=torch.float32) * 0.05)
    x = (torch.randn(96, 64, device="npu", dtype=torch.float32) * 0.5).to(torch.bfloat16)
    reference = torch.nn.functional.linear(x, layer.weight)

    layer.process_quant_weights()
    assert layer.weight.dtype == torch.int8
    assert layer.weight.shape == (64, 128)
    assert layer.weight_scale.dtype == torch.float32
    output = layer(x)

    assert output.dtype == torch.bfloat16
    assert _cosine(output, reference) > 0.99


@torch.inference_mode()
def test_grouped_linear_modality_grouped_int8_matches_bf16_per_group():
    torch.manual_seed(11)
    weight = torch.randn(3 * 32, 64, device="npu", dtype=torch.float32) * 0.05

    def _build(quant_config) -> Magi2GroupedLinear:
        layer = Magi2GroupedLinear(
            64,
            32,
            num_experts=3,
            dtype=torch.bfloat16,
            device="npu",
            quant_config=quant_config,
            prefix="transformer.block.layers.0.attention.linear_qkv",
        )
        layer.weight.copy_(weight.to(torch.bfloat16))
        return layer

    mapping = torch.tensor([0] * 4 + [1] * 4 + [2] * 4, device="npu")
    dispatcher = ModalityDispatcher(mapping, 3)
    x = (torch.randn(12, 64, device="npu", dtype=torch.float32) * 0.5).to(torch.bfloat16)
    reference = _build(None)(x, dispatcher)

    layer = _build(DiffusionInt8Config())
    layer.process_quant_weights()
    assert layer.weight.dtype == torch.int8
    assert tuple(layer.weight.shape) == (3, 64, 32)
    assert tuple(layer.weight_scale.shape) == (3, 32)
    output = layer(x, dispatcher)

    assert output.shape == reference.shape
    assert _cosine(output, reference) > 0.98


@torch.inference_mode()
def test_mh_moe_int8_experts_match_bf16_path():
    torch.manual_seed(13)
    config = Magi2MultiHeadMoEConfig(
        hidden_size=128,
        num_heads=2,
        num_experts=4,
        top_k=2,
        expert_intermediate_size=128,
        params_dtype=torch.bfloat16,
    )

    gate = torch.randn(config.num_heads * config.num_experts, 64, dtype=torch.float32) * 0.05
    bias = torch.randn(config.num_heads * config.num_experts, dtype=torch.float32) * 0.05
    w_gate = torch.randn(8, 64, 128, dtype=torch.float32) * 0.05
    w_up = torch.randn(8, 64, 128, dtype=torch.float32) * 0.05
    w_down = torch.randn(8, 128, 64, dtype=torch.float32) * 0.05

    def _build(quant_config) -> Magi2MultiHeadMoE:
        module = Magi2MultiHeadMoE(
            config,
            quant_config=quant_config,
            prefix="transformer.block.layers.0.mlp.moe_mlp",
        ).npu()
        module.gate.copy_(gate.npu())
        module.router.expert_bias.copy_(bias.npu())
        module.router.expert_bias_ema.copy_(bias.npu())
        module.W_gate.copy_(w_gate.npu().to(torch.bfloat16))
        module.W_up.copy_(w_up.npu().to(torch.bfloat16))
        module.W_down.copy_(w_down.npu().to(torch.bfloat16))
        return module

    x = (torch.randn(32, 128, device="npu", dtype=torch.float32) * 0.5).to(torch.bfloat16)

    reference = _build(None)(x)

    quant_module = _build(DiffusionInt8Config())
    quant_module.process_quant_weights()
    assert quant_module.quant_format == "int8"
    assert quant_module.W_gate.dtype == torch.int8
    assert tuple(quant_module.W_gate.shape) == (8, 64, 128)
    assert quant_module.W_gate_scale.dtype == torch.float32
    output = quant_module(x)

    assert output.shape == reference.shape
    assert output.dtype == torch.bfloat16
    assert _cosine(output, reference) > 0.95

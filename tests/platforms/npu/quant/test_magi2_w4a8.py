# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real A5 kernels: MAGI-2 W4 (W4A8C8 preset) grouped linears and MoE experts vs BF16.

Covers the int4x8-packed weight path: online quantization via
``npu_convert_weight_to_int4pack`` and the fused
``npu_weight_quant_batchmatmul`` dequant GEMM with per-64 BF16 group
scales. Activations run BF16 — the SoC rejects the kernel's fused
activation-quant input — so thresholds are set against the observed
single-GEMM cosine (~0.994 at group 64), mirroring how the int8/mxfp8
suites calibrate to their kernels.
"""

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
from vllm_omni.quantization.w4a8_config import DiffusionW4A8Config  # noqa: E402


def _cosine(output: torch.Tensor, reference: torch.Tensor) -> float:
    a = output.float().flatten()
    b = reference.float().flatten()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


@torch.inference_mode()
def test_grouped_linear_single_expert_w4a8_matches_bf16():
    torch.manual_seed(7)
    layer = Magi2GroupedLinear(
        128,
        128,
        dtype=torch.bfloat16,
        device="npu",
        quant_config=DiffusionW4A8Config(),
        prefix="transformer.block.layers.0.mlp.split_linear",
    )
    layer.weight.copy_(torch.randn_like(layer.weight, dtype=torch.float32) * 0.05)
    x = (torch.randn(96, 128, device="npu", dtype=torch.float32) * 0.5).to(torch.bfloat16)
    reference = torch.nn.functional.linear(x, layer.weight)

    layer.process_quant_weights()
    # int4x8 packing: (N, K) -> (K, N // 8) int32; scales (K // 64, N) bf16.
    assert layer.weight.dtype == torch.int32
    assert tuple(layer.weight.shape) == (128, 16)
    assert layer.weight_scale.dtype == torch.bfloat16
    assert tuple(layer.weight_scale.shape) == (2, 128)
    output = layer(x)

    assert output.dtype == torch.bfloat16
    assert _cosine(output, reference) > 0.98


@torch.inference_mode()
def test_grouped_linear_modality_grouped_w4a8_matches_bf16_per_group():
    torch.manual_seed(11)
    weight = torch.randn(3 * 32, 128, device="npu", dtype=torch.float32) * 0.05

    def _build(quant_config) -> Magi2GroupedLinear:
        layer = Magi2GroupedLinear(
            128,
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
    x = (torch.randn(12, 128, device="npu", dtype=torch.float32) * 0.5).to(torch.bfloat16)
    reference = _build(None)(x, dispatcher)

    layer = _build(DiffusionW4A8Config())
    layer.process_quant_weights()
    assert layer.weight.dtype == torch.int32
    assert tuple(layer.weight.shape) == (3, 128, 4)
    assert tuple(layer.weight_scale.shape) == (3, 2, 32)
    output = layer(x, dispatcher)

    assert output.shape == reference.shape
    assert _cosine(output, reference) > 0.97


@torch.inference_mode()
def test_mh_moe_w4a8_experts_match_bf16_path():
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

    quant_module = _build(DiffusionW4A8Config())
    quant_module.process_quant_weights()
    assert quant_module.quant_format == "w4a8"
    assert quant_module.W_gate.dtype == torch.int32
    # (E, d_head, d_expert) bf16 -> (E, K, N // 8) int32 int4x8-packed; the
    # group is 32 here (K = d_head = 64 cannot use the preferred 64).
    assert tuple(quant_module.W_gate.shape) == (8, 64, 16)
    assert quant_module.W_gate_scale.dtype == torch.bfloat16
    assert tuple(quant_module.W_gate_scale.shape) == (8, 2, 128)
    output = quant_module(x)

    assert output.shape == reference.shape
    assert output.dtype == torch.bfloat16
    assert _cosine(output, reference) > 0.90


@torch.inference_mode()
def test_w4a8_shape_fallback_stays_bf16():
    torch.manual_seed(17)
    # K=32 is not divisible by the W4 group size: the config must route the
    # layer to the unquantized method instead of failing the load.
    layer = Magi2GroupedLinear(
        32,
        64,
        dtype=torch.bfloat16,
        device="npu",
        quant_config=DiffusionW4A8Config(),
        prefix="transformer.block.layers.0.attention.linear_g",
    )
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    assert isinstance(layer.quant_method, UnquantizedLinearMethod)
    layer.weight.copy_(torch.randn_like(layer.weight, dtype=torch.float32) * 0.05)
    x = (torch.randn(4, 32, device="npu", dtype=torch.float32) * 0.5).to(torch.bfloat16)
    assert torch.allclose(layer(x), torch.nn.functional.linear(x, layer.weight))

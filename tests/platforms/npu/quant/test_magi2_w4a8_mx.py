# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real A5 kernels: MAGI-2 MX W4A8 preset (``w4a8_mxfp4``) vs BF16.

Covers the MXFP4 weight path with FP8 activations: online weight
quantization via ``npu_dynamic_mx_quant`` (packed FP4 pairs + per-32 E8M0
scales, N-major) and the mixed ``npu_quant_matmul`` GEMM, for grouped
linears (single-expert and modality-grouped) and MoE experts. Also pins
the fused-attention INT8 k/v pseudo-quant route (``attention_kv_int8``) to
its documented hardware rejection (EZ0009: query S must be <= 16).

Packed-FP4 contract (validated on 950PR / CANN 9.2.1 / torch_npu
2.10.0.post4): ``npu_dynamic_mx_quant`` returns the packed data labeled
``uint8`` with one byte holding two FP4 values — byte-identical to
``float4_e2m1fn_x2`` storage, which the GEMM selects via ``x2_dtype`` — so
weight shapes are ``(N, K / 2)`` and both labelings are accepted below.

Thresholds are initial conservative values pending the first calibration
run on target hardware; tighten them once the observed cosines are known.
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
from vllm_omni.quantization.mxfp4_config import DiffusionMXFP4Config  # noqa: E402


def _cosine(output: torch.Tensor, reference: torch.Tensor) -> float:
    a = output.float().flatten()
    b = reference.float().flatten()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def _assert_packed_fp4(weight: torch.Tensor, expected_shape: tuple[int, ...]) -> None:
    """Assert the packed FP4 weight contract: (…, K/2) with either label."""
    assert weight.dtype in (torch.uint8, torch_npu.float4_e2m1fn_x2)
    assert tuple(weight.shape) == expected_shape


def _preset(**kwargs) -> DiffusionMXFP4Config:
    return DiffusionMXFP4Config(act_quant="fp8", **kwargs)


@torch.inference_mode()
def test_grouped_linear_single_expert_w4a8_mx_matches_bf16():
    torch.manual_seed(7)
    layer = Magi2GroupedLinear(
        128,
        128,
        dtype=torch.bfloat16,
        device="npu",
        quant_config=_preset(),
        prefix="transformer.block.layers.0.mlp.split_linear",
    )
    layer.weight.copy_(torch.randn_like(layer.weight, dtype=torch.float32) * 0.05)
    x = (torch.randn(96, 128, device="npu", dtype=torch.float32) * 0.5).to(torch.bfloat16)
    reference = torch.nn.functional.linear(x, layer.weight)

    layer.process_quant_weights()
    # MXFP4 online prep: (N, K/2) packed FP4 pairs + (N, K/32/2, 2) E8M0,
    # both N-major.
    _assert_packed_fp4(layer.weight, (128, 64))
    assert layer.weight_scale.dtype == torch.uint8
    assert tuple(layer.weight_scale.shape) == (128, 2, 2)
    output = layer(x)

    assert output.dtype == torch.bfloat16
    assert _cosine(output, reference) > 0.95


@torch.inference_mode()
def test_grouped_linear_modality_grouped_w4a8_mx_matches_bf16_per_group():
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

    layer = _build(_preset())
    layer.process_quant_weights()
    _assert_packed_fp4(layer.weight, (3, 32, 64))
    assert tuple(layer.weight_scale.shape) == (3, 32, 2, 2)
    output = layer(x, dispatcher)

    assert output.shape == reference.shape
    assert _cosine(output, reference) > 0.95


@torch.inference_mode()
def test_mh_moe_w4a8_mx_experts_match_bf16_path():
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

    quant_module = _build(_preset())
    quant_module.process_quant_weights()
    assert quant_module.quant_format == "mxfp4"
    # (E, d_head, d_expert) bf16 -> (E, N, K/2) packed FP4 N-major +
    # (E, N, K/32/2, 2) E8M0 scale; the W4A8 GEMM transposes per-expert
    # slices as views (compact-copied internally — see mx_ops).
    _assert_packed_fp4(quant_module.W_gate, (8, 128, 32))
    assert quant_module.W_gate_scale.dtype == torch.uint8
    assert tuple(quant_module.W_gate_scale.shape) == (8, 128, 1, 2)
    output = quant_module(x)

    assert output.shape == reference.shape
    assert output.dtype == torch.bfloat16
    assert _cosine(output, reference) > 0.90


@torch.inference_mode()
def test_varlen_attention_kv_int8_rejected_by_kernel():
    """C8 route pins its documented hardware rejection.

    The fused op enforces EZ0009 — INT8 k/v pseudo-quant requires the
    query's S axis <= 16 — which MAGI-2's packed diffusion sequences
    (thousands of tokens) can never satisfy, under any layout. The kwargs
    plumbing stays exercised by this call; if a future CANN lifts the
    bound, replace this with the numeric-vs-BF16 comparison.
    """
    from vllm_omni.diffusion.models.magi2.layers.npu.attention_ops import varlen_attention_with_sink

    torch.manual_seed(19)
    tokens, heads_q, heads_kv, head_dim = 64, 4, 2, 32
    q = (torch.randn(tokens, heads_q, head_dim, device="npu", dtype=torch.float32) * 0.3).to(torch.bfloat16)
    k = (torch.randn(tokens, heads_kv, head_dim, device="npu", dtype=torch.float32) * 0.3).to(torch.bfloat16)
    v = (torch.randn(tokens, heads_kv, head_dim, device="npu", dtype=torch.float32) * 0.3).to(torch.bfloat16)
    cu = torch.tensor([0, tokens], device="npu", dtype=torch.int32)

    reference = varlen_attention_with_sink(
        q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=tokens, max_seqlen_k=tokens
    )
    assert reference.shape == (tokens, heads_q, head_dim)

    with pytest.raises(RuntimeError, match="npu_fused_infer_attention_score_v2"):
        varlen_attention_with_sink(
            q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=tokens, max_seqlen_k=tokens, kv_int8=True
        )

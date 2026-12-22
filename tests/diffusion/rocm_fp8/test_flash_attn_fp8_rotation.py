# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Inspect the Q/K rotations and fused projection storage in real ROCm FP8 attention."""

import math

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _hadamard(width: int, device: torch.device) -> torch.Tensor:
    base = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=device, dtype=torch.float32)
    matrix = base
    while matrix.shape[0] < width:
        matrix = torch.kron(matrix, base)
    return matrix / math.sqrt(width)


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("seq", [1, 3, 5])
@pytest.mark.parametrize(
    "head_dim,dtype",
    [
        (128, torch.float16),
        (96, torch.float16),
        (96, torch.bfloat16),
        (192, torch.float16),
        (192, torch.bfloat16),
        (256, torch.float16),
        (256, torch.bfloat16),
    ],
)
@torch.inference_mode()
def test_fp8_hadamard_normalization_and_input_ownership_hip(
    mocker, seq: int, head_dim: int, dtype: torch.dtype
) -> None:
    from aiter import dtypes
    from aiter.ops import mha, mha_v4_quant

    torch.manual_seed(12)
    projected = torch.randn(1, seq, 3, 2, head_dim, device="cuda", dtype=dtype)
    original = projected.clone()
    query, key, value = projected.unbind(2)
    quantize = mocker.spy(mha_v4_quant, "quantize_fp8")
    if head_dim == 128:
        kernel = mocker.spy(mha, "flash_attn_fp8_pertensor_func")
    else:
        from aiter.ops.triton.attention import mha_v3

        kernel = mocker.spy(mha_v3, "flash_attn_func")
    impl = FlashAttentionImpl(num_heads=2, head_size=head_dim, softmax_scale=head_dim**-0.5)
    output = impl.forward_hip(query, key, value, AttentionMetadata(extra={"kv_cache_dtype": "fp8"}))

    kernel.assert_called_once()
    assert all(operand.dtype == dtypes.fp8 for operand in kernel.call_args.args[:3])
    assert kernel.call_args.kwargs["softmax_scale"] == head_dim**-0.5
    assert output.shape == query.shape and output.dtype == dtype and torch.isfinite(output).all()
    torch.testing.assert_close(projected, original, rtol=0, atol=0)

    assert quantize.call_count == 3
    operands = [call.args[0] for call in quantize.call_args_list]
    assert all(x.shape == query.shape for x in operands)
    rotated_q, rotated_k, unrotated_v = operands
    torch.testing.assert_close(unrotated_v, value, rtol=0, atol=0)
    block = {96: 32, 128: 128, 192: 64, 256: 256}[head_dim]
    matrix = _hadamard(block, query.device)
    for rotated, source in ((rotated_q, query), (rotated_k, key)):
        reference = (source.float().reshape(-1, block) @ matrix).reshape_as(source)
        error = (rotated.float() - reference).norm(dim=-1)
        assert (error < 0.005 * source.float().norm(dim=-1)).all()
        torch.testing.assert_close(rotated.float().norm(dim=-1), source.float().norm(dim=-1), rtol=0.005, atol=0)

    scores = torch.einsum("bqhd,bkhd->bhqk", rotated_q.float(), rotated_k.float())
    expected = torch.einsum("bqhd,bkhd->bhqk", query.float(), key.float())
    assert (scores - expected).norm() / (query.float().norm() * key.float().norm()) < 0.005

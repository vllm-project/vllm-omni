# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for the isolated fused K/V block-quantization prototype."""

import sys

import pytest
import torch

from vllm_omni.platforms.npu.attention import fused_kv_quant

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_fused_kv_quant_requires_c8v16_mode():
    with pytest.raises(ValueError, match="C8V16_TILING512"):
        fused_kv_quant._resolve_mode_spec("HIGH_PRECISION")
    with pytest.raises(ValueError, match="C8V16_TILING512"):
        fused_kv_quant._resolve_mode_spec(None)


def test_fused_gather_block_quant_rejects_non_npu_caches():
    key_cache = torch.randn(2, 16, 2, 128, dtype=torch.bfloat16)
    value_cache = torch.randn_like(key_cache)
    rotation = torch.eye(128, dtype=torch.bfloat16)
    ids = torch.tensor([1, 0], dtype=torch.long)
    with pytest.raises(ValueError, match="NPU caches"):
        fused_kv_quant.fused_gather_block_quant(key_cache, value_cache, ids, 16, rotation)


def test_fused_attention_rejects_bad_query_contract():
    query = torch.randn(3, 2, 128, dtype=torch.float32)
    cache = torch.randn(2, 16, 2, 128, dtype=torch.bfloat16)
    ids = torch.tensor([1, 0], dtype=torch.long)
    with pytest.raises(ValueError, match="rank-three BF16 query"):
        fused_kv_quant.run_fused_fp8_kv_attention(query, cache, cache, ids, 16, scale=0.125)
    query_bf16 = query.bfloat16()
    with pytest.raises(ValueError, match="NPU query"):
        fused_kv_quant.run_fused_fp8_kv_attention(query_bf16, cache, cache, ids, 16, scale=0.125)


def test_block_quant_public_requires_singleton_bnsd():
    with pytest.raises(ValueError, match="singleton BNSD"):
        fused_kv_quant._block_quant_public(torch.zeros(2, 2, 3, 128), block_size=128, col_block_size=128)


def test_prequantized_fia_requires_mindie_adapter(monkeypatch):
    for name in (
        "mindiesd",
        "mindiesd.layers",
        "mindiesd.layers.flash_attn",
        "mindiesd.layers.flash_attn.fused_infer_attention_score",
    ):
        monkeypatch.setitem(sys.modules, name, None)
    q = torch.zeros(1, 2, 3, 128, dtype=torch.float8_e4m3fn)
    s = torch.ones(1, 2, 1, 1)
    with pytest.raises(ImportError, match="pre-quantized FA adapter"):
        fused_kv_quant._prequantized_fp8_fia(q, q, q, s, s, s, scale=0.125, out_dtype=torch.bfloat16)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.rainfusion_attn import RainFusionAttentionImpl, RainFusionPlan

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize(
    "kv_dtype,expected",
    [(None, torch.float16), ("float", torch.float16), ("bf16", torch.bfloat16)],
)
def test_legacy_sparse_fp16_preserves_input_dtype(monkeypatch, kv_dtype, expected):
    impl = RainFusionAttentionImpl(
        num_heads=2,
        head_size=128,
        softmax_scale=0.125,
        qkv_layout="BSND",
        backend_kwargs={"sparsity": 0.8},
    )
    assert impl.rainfusion.parallel is None
    plan = RainFusionPlan(prefix_len=6, used_len=14, latent_shape=[2, 2, 2])
    monkeypatch.setattr(impl, "_resolve_plan", lambda metadata: plan)
    metadata = AttentionMetadata(extra={} if kv_dtype is None else {"kv_cache_dtype": kv_dtype})

    def sparse_attention(q, k, v, **kwargs):
        assert (q.dtype, k.dtype, v.dtype) == (expected, expected, expected)
        assert kwargs["precision"] == "bf16"
        return q.clone()

    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(sparse_attention=sparse_attention))
    q = torch.full((1, 14, 2, 128), 1.003, dtype=torch.float16)
    output = impl.forward_npu(q, q, q, metadata)
    assert output.dtype == q.dtype
    torch.testing.assert_close(output, q.to(expected).to(q.dtype), rtol=0, atol=0)

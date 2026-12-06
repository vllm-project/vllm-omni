# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.models.minimax_h3.attention import flash_h3
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A3"}, num_cards=1)]


@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="Requires native Ascend fused attention")
def test_native_prefix_bnsd_excludes_padding_and_preserves_inputs(monkeypatch):
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "fused_attn_score")
    torch.manual_seed(19)
    device = torch.device(current_omni_platform.device_type)
    query, key, value = [torch.randn(1, 4096, 2, 64, dtype=torch.bfloat16).to(device) for _ in range(3)]
    original = [tensor.clone() for tensor in (query, key, value)]
    used, scale = 4093, 0.17
    cu = torch.tensor([0, used, 4096], dtype=torch.int32, device=device)
    metadata = AttentionMetadata(
        extra={
            "npu_attn_varlen": True,
            "cu_seqlens_q": cu,
            "cu_seqlens_k": cu,
            "max_seqlen_q": used,
            "max_seqlen_k": used,
            "laser_input_scale": 256.0,
        }
    )
    impl = flash_h3.MiniMaxH3FlashAttentionImpl(num_heads=2, head_size=64, softmax_scale=scale, qkv_layout="BSND")
    with torch.inference_mode():
        output = impl.forward_fa_npu(query, key, value, metadata)
        dirty_key, dirty_value = key.clone(), value.clone()
        dirty_key[:, used:] = 1000
        dirty_value[:, used:] = -1000
        repeated = impl.forward_fa_npu(query, dirty_key, dirty_value, metadata)
    q, k, v = query[:, :used].float().cpu(), key[:, :used].float().cpu(), value[:, :used].float().cpu()
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * scale
    expected = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(dim=-1), v)
    assert output.is_contiguous() and output.dtype == torch.bfloat16
    assert output.shape == query.shape and torch.isfinite(output).all()
    torch.testing.assert_close(output[:, :used].float().cpu(), expected, rtol=1e-2, atol=2e-3)
    assert torch.equal(output[:, :used], repeated[:, :used])
    assert all(torch.equal(before, after) for before, after in zip(original, (query, key, value)))

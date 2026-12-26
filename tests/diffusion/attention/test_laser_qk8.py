# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize(
    "enabled,heads,dtype",
    [(True, 7, torch.bfloat16), (False, 7, torch.bfloat16), (True, 2, torch.bfloat16), (True, 7, torch.float16)],
)
@pytest.mark.parametrize("laser", [True, False])
def test_prefix_kv_slice_laser_qk8(monkeypatch, enabled, heads, dtype, laser):
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention" if laser else "fused_attn_score")
    fallback = Mock(side_effect=lambda q, k, v, **kwargs: q)
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(attention_forward=fallback))
    impl = FlashAttentionImpl(num_heads=heads, head_size=128, softmax_scale=128**-0.5, causal=False)
    q, k, v = torch.randn(1, 8, 3, heads, 128, dtype=dtype).unbind(2)
    cu = torch.tensor([0, 5, 8], dtype=torch.int32)
    extra = dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=5, max_seqlen_k=5, laser_input_scale=256.0)
    if enabled:
        extra["laser_qk8"] = True
    use_qk8 = laser and enabled and heads == 7 and dtype == torch.bfloat16
    if use_qk8:
        pack = Mock()
        pack.forward.return_value = torch.ones_like(q)
        monkeypatch.setitem(sys.modules, "mindiesd.layers.flash_attn.laser_pack", pack)
        monkeypatch.setattr(torch.ops, "mindiesd", SimpleNamespace(laser_pack=Mock(), laser_tuned=Mock()))

    out = impl._forward_prefix_kv_slice_npu(q, k, v, extra)

    if use_qk8:
        fallback.assert_not_called()
        pack.forward.assert_called_once()
        a, b, c, n = pack.forward.call_args.args
        assert n == 5 and all(x.is_contiguous() for x in (a, b, c))
        torch.testing.assert_close(a, q)
        torch.testing.assert_close(b, k[:, :5])
        torch.testing.assert_close(c, v[:, :5])
        assert out is pack.forward.return_value
    else:
        fallback.assert_called_once()
        torch.testing.assert_close(fallback.call_args.args[0], q / 256.0 if laser else q)


@pytest.mark.parametrize("missing", ["module", "laser_pack", "laser_tuned"])
def test_missing_qk8_extension(monkeypatch, missing):
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(attention_forward=Mock()))
    monkeypatch.setitem(sys.modules, "mindiesd.layers.flash_attn.laser_pack", None if missing == "module" else Mock())
    ops = {name: Mock() for name in ("laser_pack", "laser_tuned") if name != missing}
    monkeypatch.setattr(torch.ops, "mindiesd", SimpleNamespace(**ops))
    impl = FlashAttentionImpl(num_heads=7, head_size=128, softmax_scale=128**-0.5, causal=False)
    q = torch.zeros(1, 8, 7, 128, dtype=torch.bfloat16)
    cu = torch.tensor([0, 5, 8], dtype=torch.int32)
    extra = dict(
        cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=5, max_seqlen_k=5, laser_input_scale=256, laser_qk8=True
    )
    with pytest.raises(RuntimeError, match="VLLM_OMNI_MINIMAX_H3_LASER_QK8"):
        impl._forward_prefix_kv_slice_npu(q, q, q, extra)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bit-exact comparisons against the native 910B H3 operator chain."""

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_marks
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A2"}, num_cards=1)]


@pytest.fixture(autouse=True)
def require_910b(monkeypatch):
    if not current_omni_platform.is_npu():
        pytest.skip("requires Ascend 910B")
    pytest.importorskip("mindiesd")
    from vllm_omni.platforms.npu.layers.utils import is_910b

    if not is_910b(torch.device("npu:0")):
        pytest.skip("kernels are qualified on Ascend 910B")
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    torch.manual_seed(2101)


@pytest.mark.parametrize("tokens,heads", [(1, 1), (31, 7), (32, 8), (33, 56), (257, 64), (5016, 56)])
def test_partial_rope_matches_native_dispatch(tokens, heads, monkeypatch):
    from vllm_omni.diffusion.layers.fused_qk_norm_rope import _npu_qk_norm_rope
    from vllm_omni.platforms.npu.layers.partial_rotary import try_fused_partial_rope

    q, k = [torch.randn(tokens, heads, 128, dtype=torch.bfloat16, device="npu") for _ in range(2)]
    weights = torch.randn(128, dtype=torch.bfloat16, device="npu")
    theta = torch.randn(tokens, 48, device="npu")
    table = torch.cat((theta.cos(), theta.sin()), dim=-1).to(torch.bfloat16)
    assert try_fused_partial_rope(q, k, table, 96) is not None
    monkeypatch.setenv("VLLM_OMNI_NPU_FUSED_H3_LAYOUT", "0")
    expected = _npu_qk_norm_rope(q, k, weights, weights, table, 1e-5, 96)
    monkeypatch.setenv("VLLM_OMNI_NPU_FUSED_H3_LAYOUT", "1")
    actual = _npu_qk_norm_rope(q, k, weights, weights, table, 1e-5, 96)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


@pytest.mark.parametrize(
    "q_len,kv_len,heads",
    [(32, 31, 1), (255, 255, 7), (256, 256, 8), (257, 257, 7), (2048, 2048, 7), (2049, 2049, 7), (40128, 40111, 7)],
)
def test_scaled_laser_preparation_and_attention(q_len, kv_len, heads):
    from mindiesd import attention_forward
    from mindiesd.layers.flash_attn.attention_forward import ASCEND_LASER_ATTENTION_MIN_SEQLEN

    from vllm_omni.platforms.npu.layers.scaled_laser_attention import _prepare_scaled_qkv, try_scaled_laser_attention

    q = torch.randn(1, q_len, heads, 128, dtype=torch.bfloat16, device="npu")
    k, v = [torch.randn(1, kv_len, heads, 128, dtype=torch.bfloat16, device="npu") for _ in range(2)]
    q[:, 0] *= 16
    k[:, 0] *= 16
    padded = (q_len + 255) // 256 * 256
    shape = (1, heads, padded, 128)
    prepared = [
        torch.empty(shape, device="npu", dtype=dtype) for dtype in (torch.bfloat16, torch.bfloat16, torch.float16)
    ]
    _prepare_scaled_qkv[(40,)](q, k, v, *prepared, q_len, kv_len, padded, heads, 128, 32, 40, 256.0)
    for source, actual in zip((q, k, v), prepared, strict=True):
        expected = F.pad((source / 256).transpose(1, 2), (0, 0, 0, padded - source.shape[1])).to(actual.dtype)
        assert torch.equal(actual, expected)
    scale = 128**-0.5
    actual = try_scaled_laser_attention(q, k, v, scale, 256.0)
    if min(q_len, kv_len) < ASCEND_LASER_ATTENTION_MIN_SEQLEN:
        assert actual is None
        return
    expected = (
        attention_forward(
            q / 256,
            k / 256,
            v / 256,
            attn_mask=None,
            opt_mode="manual",
            op_type="fused_attn_score",
            layout="BNSD",
            scale=scale * 256**2,
        )
        * 256
    )
    assert actual is not None
    assert torch.isfinite(expected).all()
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_laser_output_preserves_cast_order(dtype):
    from mindiesd.layers.flash_attn.ascend_laser_attention import AscendLaserAttention

    from vllm_omni.platforms.npu.layers.scaled_laser_attention import _rescale_output

    query = torch.empty(1, 33, 7, 128, dtype=torch.bfloat16, device="npu")
    output = torch.randn(1, 7, 256, 128, dtype=dtype, device="npu")
    expected = AscendLaserAttention.la_postprocess_output(output, query.dtype, 33, 128).transpose(1, 2) * 256
    assert torch.equal(_rescale_output(output, query, 256), expected)


@pytest.mark.parametrize("case", ["batch", "dtype", "grad", "stride", "empty", "heads", "padding", "cpu"])
def test_laser_declines_unsupported_inputs(case):
    from vllm_omni.platforms.npu.layers.scaled_laser_attention import try_scaled_laser_attention

    q, k, v = [torch.randn(1, 32, 7, 128, dtype=torch.bfloat16, device="npu") for _ in range(3)]
    if case == "batch":
        q, k, v = [x.repeat(2, 1, 1, 1) for x in (q, k, v)]
    elif case == "dtype":
        q = q.float()
    elif case == "grad":
        q.requires_grad_(True)
    elif case == "stride":
        q = q.transpose(1, 2)
    elif case == "empty":
        q = q[:, :0]
    elif case == "heads":
        k = k[:, :, :3].contiguous()
    elif case == "padding":
        q = q.repeat(1, 9, 1, 1)
    else:
        q, k, v = [x.cpu() for x in (q, k, v)]
    assert try_scaled_laser_attention(q, k, v, 128**-0.5, 256.0) is None


@pytest.mark.parametrize("case", ["dtype", "grad", "stride", "empty", "heads", "rotary", "table", "device"])
def test_rope_declines_unsupported_inputs(case, monkeypatch):
    from vllm_omni.platforms.npu.layers import partial_rotary

    q = torch.randn(2, 7, 128, dtype=torch.bfloat16, device="npu")
    k = torch.randn_like(q)
    table = torch.randn(2, 96, dtype=torch.bfloat16, device="npu")
    rotary = 96
    if case == "dtype":
        table = table.float()
    elif case == "grad":
        q.requires_grad_(True)
    elif case == "stride":
        q, k = [x.transpose(0, 1) for x in (q, k)]
    elif case == "empty":
        q, k, table = [x[:0] for x in (q, k, table)]
    elif case == "heads":
        q, k = [x.repeat(1, 10, 1) for x in (q, k)]
    elif case == "rotary":
        rotary = 64
    elif case == "table":
        table = table[:, :48].contiguous()
    else:
        monkeypatch.setattr(partial_rotary, "is_910b", lambda _device: False)
    assert partial_rotary.try_fused_partial_rope(q, k, table, rotary) is None

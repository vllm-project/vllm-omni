# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.qwen_image_21 import npu_fused_ops as ops

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _require_available():
    pytest.importorskip("torch_npu")
    if not ops._available(0):
        pytest.skip("Requires Triton Ascend on an Atlas A2 (Ascend910B*) SoC")


def _reference_qk_norm_rope(qkv, weight_q, weight_k, freqs, num_heads, num_kv_heads, head_dim, eps):
    import torch_npu

    from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import (
        _apply_qwen_image21_rotary_emb_npu,
    )

    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    query, key, value = qkv.split([q_size, kv_size, kv_size], dim=-1)
    query = query.unflatten(-1, (num_heads, head_dim))
    key = key.unflatten(-1, (num_kv_heads, head_dim))
    value = value.unflatten(-1, (num_kv_heads, head_dim))
    query = torch_npu.npu_rms_norm(query, weight_q, epsilon=eps)[0]
    key = torch_npu.npu_rms_norm(key, weight_k, epsilon=eps)[0]
    query = _apply_qwen_image21_rotary_emb_npu(query, freqs)
    key = _apply_qwen_image21_rotary_emb_npu(key, freqs)
    return query, key, value


@pytest.fixture
def fake_npu(monkeypatch):
    npu = SimpleNamespace(is_available=lambda: True, current_device=lambda: 0, get_device_name=lambda _: "Ascend910B3")
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(ops, "HAS_TRITON", True)
    monkeypatch.setattr(ops, "triton", SimpleNamespace(backends=SimpleNamespace(backends={"ascend": object()})))
    ops._device_name.cache_clear()
    yield npu
    ops._device_name.cache_clear()


@pytest.mark.cpu
@pytest.mark.parametrize(
    "soc,expected",
    [
        ("Ascend910B1", True),
        ("Ascend910B2", True),
        ("Ascend910B3", True),
        ("Ascend910B4", True),
        ("Ascend310P", False),
        ("Ascend910_9391", False),
        ("Ascend910C", False),
        ("Ascend950", False),
    ],
)
def test_available_soc_gating(fake_npu, soc, expected):
    fake_npu.get_device_name = lambda _: soc
    assert ops._available(0) is expected


@pytest.mark.cpu
def test_available_requires_triton_ascend(monkeypatch, fake_npu):
    monkeypatch.setattr(ops, "HAS_TRITON", False)
    assert not ops._available(0)
    assert ops.is_atlas_a2()
    monkeypatch.setattr(ops, "HAS_TRITON", True)
    ops.triton.backends.backends.clear()
    assert not ops._available(0)


@pytest.mark.cpu
def test_device_probe_recovers(fake_npu):
    def unavailable(index):
        raise RuntimeError("device not initialized")

    fake_npu.get_device_name = unavailable
    assert not ops._available(0)
    fake_npu.get_device_name = lambda index: "Ascend910B3" if index == 0 else "Ascend910C"
    assert ops._available(0)
    assert not ops._available(1)


@pytest.mark.cpu
def test_pair_view_alignment():
    weight = torch.empty(130, dtype=torch.bfloat16)
    assert ops._can_view_as_pairs(weight[2:])
    assert not ops._can_view_as_pairs(weight[1:129])
    qkv = torch.empty_strided((1, 256, 384), (1, 384, 1), dtype=torch.bfloat16)
    assert qkv.is_contiguous()
    assert not ops._can_view_as_pairs(qkv)


@pytest.fixture
def transformer(monkeypatch):
    from vllm_omni.diffusion.models.qwen_image_21 import qwen_image_21_transformer as transformer

    monkeypatch.setattr(transformer, "QKVParallelLinear", lambda **kw: SimpleNamespace(num_heads=2, num_kv_heads=2))
    monkeypatch.setattr(transformer, "RowParallelLinear", lambda *args, **kw: torch.nn.Identity())
    return transformer


@pytest.mark.cpu
@pytest.mark.parametrize("case", ["a2", "other_soc", "laser", "quantized", "cpu"])
def test_attention_layout(monkeypatch, transformer, case):
    from vllm_omni import platforms

    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    if case == "laser":
        monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    monkeypatch.setattr(platforms, "current_omni_platform", SimpleNamespace(is_npu=lambda: case != "cpu"))
    monkeypatch.setattr(ops, "is_atlas_a2", lambda: case != "other_soc")
    monkeypatch.setattr(transformer, "Attention", lambda **kw: SimpleNamespace(use_ring=True, **kw))
    model = transformer.QwenImage21Attention(256, 2, 128, quant_config=object() if case == "quantized" else None)
    assert model.attn.qkv_layout == ("BSND" if case == "a2" else None)
    assert getattr(model.prefix_attn, "qkv_layout", None) is None
    assert model._npu_qk_fusion == (case not in ("quantized", "cpu"))


@pytest.mark.cpu
@pytest.mark.parametrize("atlas_a2,expected", [(True, "BSND"), (False, "BNSD")])
def test_attention_mindie_layout(monkeypatch, transformer, atlas_a2, expected):
    from vllm_omni import platforms
    from vllm_omni.diffusion.attention import layer
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend
    from vllm_omni.diffusion.attention.parallel.base import NoParallelAttention

    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    monkeypatch.setattr(platforms.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(ops, "is_atlas_a2", lambda: atlas_a2)
    monkeypatch.setattr(layer, "get_current_diffusion_config_or_none", lambda: None)
    monkeypatch.setattr(layer, "get_attn_backend_for_role", lambda **kw: (FlashAttentionBackend, None))
    monkeypatch.setattr(layer, "build_parallel_attention_strategy", lambda **kw: NoParallelAttention())
    forward = Mock()
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(attention_forward=forward))

    model = transformer.QwenImage21Attention(256, 2, 128)
    assert model.attn.qkv_layout == ("BSND" if atlas_a2 else None)
    q = torch.empty(1, 8, 2, 128, dtype=torch.bfloat16)
    model.attn.attention.forward_fa_npu(q, q, q)
    forward.assert_called_once()
    assert forward.call_args.kwargs["op_type"] == "fused_attn_score"
    assert forward.call_args.kwargs["layout"] == expected


@pytest.mark.cpu
def test_cpu_is_ineligible():
    with torch.inference_mode():
        assert not ops.can_fuse_swiglu(torch.empty(1, 4096, 4096, device="meta"))
        assert not ops.can_fuse_swiglu(torch.empty(1, 1, 4096))
        qkv = torch.empty(1, 256, 3 * 32 * 128, dtype=torch.bfloat16)
        weight = torch.empty(128, dtype=torch.bfloat16)
        freqs = torch.empty(256, 64, dtype=torch.complex64)
        assert not ops.can_fuse_qk_norm_rope(qkv, weight, weight, freqs, 32, 32, 128)
        assert ops.fused_qk_norm_rope(qkv, weight, weight, freqs, 32, 32, 128, 1e-6) is None


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_swiglu_seq_2048_eligible_and_fused(monkeypatch):
    _require_available()
    with torch.inference_mode():
        hidden_states = torch.empty(1, 2048, 4096, device="npu", dtype=torch.bfloat16)
        assert ops.can_fuse_swiglu(hidden_states)
        assert not ops.can_fuse_swiglu(torch.empty(1, 2047, 4096, device="npu", dtype=torch.bfloat16))

        torch.manual_seed(42)
        gate = torch.randn(1, 2048, 12288, device="npu", dtype=torch.bfloat16)
        up = torch.randn_like(gate)
        expected = torch.nn.functional.silu(gate) * up
        calls = []
        original = ops._swiglu_kernel

        class CountingKernel:
            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    calls.append(grid)
                    return original[grid](*args, **kwargs)

                return launch

        monkeypatch.setattr(ops, "_swiglu_kernel", CountingKernel())
        actual = ops.swiglu_inplace(gate.clone(), up)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert calls


@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.parametrize("rows", [1, 3, 4097])
def test_swiglu_rounding_and_ownership(rows):
    _require_available()
    with torch.inference_mode():
        torch.manual_seed(42)
        gate = torch.randn(rows, 12288, device="npu", dtype=torch.bfloat16)
        up = torch.randn_like(gate)
        original_up = up.clone()
        expected = torch.nn.functional.silu(gate) * up
        pointer = gate.data_ptr()
        actual = ops.swiglu_inplace(gate, up)
        assert actual.data_ptr() == pointer
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(up, original_up, rtol=0, atol=0)


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_all_bf16_gate_values():
    _require_available()
    with torch.inference_mode():
        bits = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        gate = bits.repeat(3).reshape(-1, 12288).to("npu")
        for seed in range(3):
            torch.manual_seed(seed)
            up = torch.randn_like(gate)
            expected = torch.nn.functional.silu(gate) * up
            actual = ops.swiglu_inplace(gate.clone(), up)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.parametrize("kind", ["width", "strided", "empty", "fp32"])
def test_unsupported_layout_falls_back(monkeypatch, kind):
    pytest.importorskip("torch_npu")
    with torch.inference_mode():
        shape = (2, 31) if kind == "width" else (2, 12288)
        gate = torch.randn(shape, device="npu", dtype=torch.bfloat16)
        if kind == "strided":
            gate = gate.t().contiguous().t()
        elif kind == "empty":
            gate = gate[:0]
        elif kind == "fp32":
            gate = gate.float()
        up = torch.randn_like(gate)
        expected = torch.nn.functional.silu(gate) * up
        monkeypatch.setattr(ops, "_swiglu_kernel", None)
        actual = ops.swiglu_inplace(gate, up)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.parametrize("eligible", [False, True])
def test_mlp_automatic_fusion_and_fallback(monkeypatch, eligible):
    from torch import nn

    from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import QwenImage21SwiGLUFeedForward

    pytest.importorskip("torch_npu")
    model = QwenImage21SwiGLUFeedForward.__new__(QwenImage21SwiGLUFeedForward)
    nn.Module.__init__(model)
    model._npu_inplace_mlp = True

    class Projection(nn.Module):
        def forward(self, x):
            return x.clone()

    model.gate_layer = Projection()
    model.proj = Projection()
    model.out = nn.Identity()
    calls = []

    def fused(gate, up):
        calls.append(True)
        return torch.nn.functional.silu(gate, inplace=True).mul_(up)

    monkeypatch.setattr(ops, "can_fuse_swiglu", lambda x: eligible)
    monkeypatch.setattr(ops, "swiglu_inplace", fused)
    with torch.inference_mode():
        x = torch.randn(1, 2, 4, device="npu", dtype=torch.bfloat16)
        original = x.clone()
        expected = torch.nn.functional.silu(x) * x
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
        torch.testing.assert_close(x, original, rtol=0, atol=0)
    assert bool(calls) == eligible


@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.parametrize(
    ("batch", "seq", "freq_ndim", "num_heads"),
    [
        (1, 2048, 2, 32),
        (1, 4096, 2, 32),
        (1, 6889, 2, 32),
        (2, 512, 3, 32),
        (2, 512, 2, 32),
        (1, 256, 2, 16),
        (1, 257, 2, 8),
        (1, 256, 2, 4),
        (1, 256, 2, 2),
        (1, 256, 2, 1),
    ],
)
def test_qk_norm_rope_matches_reference(batch, seq, freq_ndim, num_heads):
    _require_available()
    num_kv_heads = num_heads
    head_dim = 128
    eps = 1e-6
    with torch.inference_mode():
        torch.manual_seed(42)
        qkv = torch.randn(batch, seq, 3 * num_heads * head_dim, device="npu", dtype=torch.bfloat16)
        weight_q = 1 + 0.1 * torch.randn(head_dim, device="npu", dtype=torch.bfloat16)
        weight_k = 1 + 0.1 * torch.randn(head_dim, device="npu", dtype=torch.bfloat16)
        if freq_ndim == 2:
            real = torch.randn(seq, head_dim // 2, device="npu")
            imag = torch.randn(seq, head_dim // 2, device="npu")
        else:
            real = torch.randn(batch, seq, head_dim // 2, device="npu")
            imag = torch.randn(batch, seq, head_dim // 2, device="npu")
        freqs = torch.complex(real, imag)

        assert ops.can_fuse_qk_norm_rope(qkv, weight_q, weight_k, freqs, num_heads, num_kv_heads, head_dim)
        actual = ops.fused_qk_norm_rope(qkv, weight_q, weight_k, freqs, num_heads, num_kv_heads, head_dim, eps)
        assert actual is not None
        expected_q, expected_k, expected_v = _reference_qk_norm_rope(
            qkv, weight_q, weight_k, freqs, num_heads, num_kv_heads, head_dim, eps
        )
        actual_q, actual_k, actual_v = actual

        for out in (actual_q, actual_k, actual_v):
            assert out.shape == (batch, seq, num_heads, head_dim)
            assert out.dtype == torch.bfloat16
            assert out.is_contiguous()
        torch.testing.assert_close(actual_v, expected_v, rtol=0, atol=0)
        torch.testing.assert_close(actual_q, expected_q, rtol=0, atol=0)
        torch.testing.assert_close(actual_k, expected_k, rtol=0, atol=0)


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_qk_norm_rope_unsupported_inputs_fall_back(monkeypatch):
    _require_available()
    num_heads = 32
    head_dim = 128
    with torch.inference_mode():
        qkv = torch.randn(1, 2048, 3 * num_heads * head_dim, device="npu", dtype=torch.bfloat16)
        weight = torch.ones(head_dim, device="npu", dtype=torch.bfloat16)
        freqs = torch.complex(
            torch.randn(2048, head_dim // 2, device="npu"), torch.randn(2048, head_dim // 2, device="npu")
        )

        def eligible(t, w_q=weight, w_k=weight, f=freqs, h=num_heads, hk=num_heads, d=head_dim):
            return ops.can_fuse_qk_norm_rope(t, w_q, w_k, f, h, hk, d)

        assert eligible(qkv)
        assert not eligible(qkv, hk=16)
        assert not eligible(qkv, d=64)
        non_contiguous = torch.randn(1, 2048, 3 * num_heads * head_dim + 2, device="npu", dtype=torch.bfloat16)[
            ..., :-2
        ]
        assert not non_contiguous.is_contiguous()
        assert not eligible(non_contiguous)
        assert not eligible(qkv.float())
        assert not eligible(qkv, w_q=weight.float())
        assert not eligible(qkv[:, :255], f=freqs[:255])
        assert eligible(qkv[:, :256], f=freqs[:256])
        assert not eligible(qkv, w_q=None)
        assert not eligible(qkv, w_k=None)
        assert not eligible(qkv, f=freqs.conj())
        odd_weight = torch.empty(129, device="npu", dtype=torch.bfloat16)[1:]
        assert not eligible(qkv, w_k=odd_weight)
        odd_qkv = torch.empty(qkv.numel() + 1, device="npu", dtype=torch.bfloat16)[1:].view_as(qkv)
        assert not eligible(odd_qkv)
        invalid_heads = torch.empty(1, 2048, 3 * 24 * head_dim, device="npu", dtype=torch.bfloat16)
        assert not eligible(invalid_heads, h=24, hk=24)
        assert not eligible(qkv, f=freqs[:, :32])
        assert not eligible(qkv, f=torch.randn(2048, head_dim // 2, device="npu"))
        assert (
            ops.fused_qk_norm_rope(qkv[:, :17], weight, weight, freqs[:17], num_heads, num_heads, head_dim, 1e-6)
            is None
        )
        with torch.set_grad_enabled(True):
            assert not eligible(qkv)
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert not eligible(qkv)


@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.parametrize("fuse", [True, False])
def test_attention_qk_dispatch(monkeypatch, fuse):
    from torch import nn

    from vllm_omni.diffusion.models.qwen_image_21 import qwen_image_21_transformer as transformer

    _require_available()
    seq = 2048
    num_heads = 32
    head_dim = 128
    with torch.inference_mode():
        torch.manual_seed(7)
        qkv = torch.randn(1, seq, 3 * num_heads * head_dim, device="npu", dtype=torch.bfloat16)
        weight_q = 1 + 0.1 * torch.randn(head_dim, device="npu", dtype=torch.bfloat16)
        weight_k = 1 + 0.1 * torch.randn(head_dim, device="npu", dtype=torch.bfloat16)
        freqs = torch.complex(
            torch.randn(seq, head_dim // 2, device="npu"), torch.randn(seq, head_dim // 2, device="npu")
        )
        expected_q, expected_k, expected_v = _reference_qk_norm_rope(
            qkv, weight_q, weight_k, freqs, num_heads, num_heads, head_dim, 1e-6
        )

        attention = object.__new__(transformer.QwenImage21Attention)
        nn.Module.__init__(attention)
        attention.num_heads = attention.num_kv_heads = num_heads
        attention.head_dim = head_dim
        attention._npu_qk_fusion = True
        attention.norm_q = transformer.RMSNorm(head_dim, eps=1e-6).to("npu", torch.bfloat16)
        attention.norm_k = transformer.RMSNorm(head_dim, eps=1e-6).to("npu", torch.bfloat16)
        attention.norm_q.weight.copy_(weight_q)
        attention.norm_k.weight.copy_(weight_k)
        attention.to_qkv = lambda _: (qkv, None)
        attention.to_out = nn.Identity()
        observed = []
        calls = []

        def check_attention(query, key, value, metadata):
            observed.append((query, key, value))
            return value

        attention.attn = check_attention
        original = ops.fused_qk_norm_rope

        def counting_fused(*args, **kwargs):
            outputs = original(*args, **kwargs) if fuse else None
            calls.append(outputs)
            return outputs

        monkeypatch.setattr(ops, "fused_qk_norm_rope", counting_fused)
        result = attention(torch.empty(1, seq, num_heads * head_dim, device="npu", dtype=torch.bfloat16), freqs)
        assert len(calls) == 1
        if fuse:
            assert calls[0] is not None
            assert all(got is fused for got, fused in zip(observed[0], calls[0]))
        else:
            assert calls[0] is None
        assert len(observed) == 1
        got_q, got_k, got_v = observed[0]
        torch.testing.assert_close(got_v, expected_v, rtol=0, atol=0)
        for got, expected in ((got_q, expected_q), (got_k, expected_k)):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
        torch.testing.assert_close(result, expected_v.flatten(2, 3), rtol=0, atol=0)

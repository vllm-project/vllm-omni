# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import contextmanager
from unittest.mock import Mock

import pytest
import torch
from diffusers.models.normalization import RMSNorm

from tests.helpers.device import DEVICE_TYPE
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.layers import exact_bf16_pointwise as pointwise
from vllm_omni.diffusion.layers import exact_bf16_qk_norm_rope as fused_qk
from vllm_omni.diffusion.models.qwen_image_21 import qwen_image_21_transformer as transformer

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_npu_mixed_prompt_rotary_matches_single_requests():
    rope = transformer.QwenImage21Rope(theta=10000, axes_dim=[16, 56, 56])
    prepare = transformer.QwenImage21SequencePrepare(torch.nn.Identity(), rope)
    layout = [(1, 2, 2)]
    image_slots = torch.tensor([[False] * 6 + [True]] * 2, device="npu")
    text_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1] * 6], device="npu")
    device = text_mask.device
    mask = transformer._qwen_image21_rope_text_mask(text_mask, device, sp_active=False)
    _, _, _, target_freqs = prepare(
        torch.zeros(2, 4, 64, device=device), torch.zeros(2, 6, 64, device=device), layout, image_slots, False, mask
    )

    x = torch.randn(2, 4, 3, 128, dtype=torch.bfloat16, device=device)
    actual = transformer._apply_qwen_image21_rotary_emb_npu(x, target_freqs)
    for i, length in enumerate((4, 6)):
        image_mask = torch.tensor([False] * length + [True] * 4, device=device)
        single_freqs = rope(layout, image_mask, device)[-4:]
        expected = transformer._apply_qwen_image21_rotary_emb_npu(x[i : i + 1], single_freqs)
        torch.testing.assert_close(actual[i : i + 1], expected, rtol=0, atol=0)

    with pytest.raises(ValueError, match="without sequence parallelism"):
        transformer._qwen_image21_rope_text_mask(text_mask, device, sp_active=True)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "probe_result,hip,device,expected",
    [
        ((True, False), None, "cuda:1", True),
        ((True, True), None, "cuda:1", True),
        (None, None, "cuda:1", False),
        ((True, False), "7.0", "cuda:1", False),
        ((True, False), None, "cpu", False),
    ],
)
def test_exact_rope_stack_and_input_device(monkeypatch, probe_result, hip, device, expected):
    monkeypatch.setattr(pointwise, "_ROPE_FMA_MODE_CACHE", {})
    monkeypatch.setattr(pointwise, "HAS_TRITON", True)
    monkeypatch.setattr(torch.version, "hip", hip)
    probe = Mock(return_value=probe_result)
    monkeypatch.setattr(pointwise, "_probe_exact_rope_mode", probe)
    monkeypatch.setattr(pointwise, "_is_cuda_graph_capturing", lambda device: False)

    target = torch.device(device)
    assert pointwise.supports_exact_rope(target) is expected
    if target.type == "cuda" and hip is None:
        probe.assert_called_once_with(target)
        # Cached on the second call for the same device index.
        assert pointwise.supports_exact_rope(target) is expected
        probe.assert_called_once_with(target)
    else:
        probe.assert_not_called()


@pytest.mark.cpu
@pytest.mark.parametrize("path", ["rotary", "qk_rotary"])
@torch.no_grad()
def test_unqualified_device_declines_before_allocation(monkeypatch, path):
    device = torch.device("cuda", 1)

    def tensor(shape, dtype=torch.bfloat16):
        value = Mock(device=device, dtype=dtype, shape=shape, ndim=len(shape))
        value.stride.return_value = 1
        value.numel.return_value = 256
        value.is_contiguous.return_value = True
        return value

    q = tensor((1, 2, 1, 128))
    weight = tensor((128,))
    freqs = tensor((2, 64), torch.complex64)
    monkeypatch.setattr(pointwise, "_ROPE_FMA_MODE_CACHE", {})
    monkeypatch.setattr(fused_qk, "_QK_ROTARY_MODE_CACHE", {})
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(pointwise, "HAS_TRITON", True)
    monkeypatch.setattr(fused_qk, "HAS_TRITON", True)
    monkeypatch.setattr(pointwise, "_is_cuda_graph_capturing", lambda device: False)
    probe = Mock(return_value=None)
    monkeypatch.setattr(pointwise, "_probe_exact_rope_mode", probe)
    monkeypatch.setattr(torch, "empty", Mock(side_effect=AssertionError("unqualified kernel allocation")))

    if path == "rotary":
        assert pointwise.rotary(q, freqs) is None
    else:
        assert fused_qk.qk_rotary(q, q, weight, weight, freqs, 1e-6) is None
    probe.assert_called_once_with(device)


@pytest.mark.cpu
@pytest.mark.parametrize("op", ["residual", "silu_mul", "rotary", "qk_rotary"])
@torch.no_grad()
def test_exact_bf16_launches_under_input_device_context(monkeypatch, op):
    device = torch.device("cuda", 1)
    entered_devices: list[torch.device] = []

    @contextmanager
    def record_device(dev):
        entered_devices.append(dev)
        yield

    def fake_tensor(shape, dtype=torch.bfloat16):
        value = Mock(device=device, dtype=dtype, shape=shape, ndim=len(shape))
        if len(shape) == 4:
            s2 = shape[3]
            s1 = shape[2] * s2
            s0 = shape[1] * s1
            value.stride.side_effect = lambda dim=None: (s0, s1, s2, 1) if dim is None else (s0, s1, s2, 1)[dim]
        elif len(shape) == 3:
            s1 = shape[2]
            s0 = shape[1] * s1
            value.stride.side_effect = lambda dim=None: (s0, s1, 1) if dim is None else (s0, s1, 1)[dim]
        else:
            value.stride.return_value = 1
        numel = 1
        for d in shape:
            numel *= d
        value.numel.return_value = numel
        value.is_contiguous.return_value = True
        return value

    launcher = Mock()
    kernel = Mock()
    kernel.__getitem__ = Mock(return_value=launcher)

    monkeypatch.setattr(torch, "get_device_module", lambda dev: Mock(device=record_device))
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(pointwise, "HAS_TRITON", True)
    monkeypatch.setattr(fused_qk, "HAS_TRITON", True)
    monkeypatch.setattr(pointwise, "_ROPE_FMA_MODE_CACHE", {1: (True, False)})
    monkeypatch.setattr(fused_qk, "_QK_ROTARY_MODE_CACHE", {1: (True, False)})
    monkeypatch.setattr(pointwise, "_residual_kernel", kernel, raising=False)
    monkeypatch.setattr(pointwise, "_silu_mul_kernel", kernel, raising=False)
    monkeypatch.setattr(pointwise, "_rope_kernel", kernel, raising=False)
    monkeypatch.setattr(fused_qk, "_full", kernel, raising=False)
    monkeypatch.setattr(torch, "empty", lambda shape, **kw: fake_tensor(shape, kw.get("dtype", torch.bfloat16)))
    monkeypatch.setattr(torch, "empty_like", lambda t, **kw: fake_tensor(t.shape, kw.get("dtype", t.dtype)))
    monkeypatch.setattr(torch, "view_as_real", lambda t: fake_tensor((*t.shape, 2), torch.float32))

    if op == "residual":
        x, y, g = (fake_tensor((2, 16)) for _ in range(3))
        pointwise.residual(x, y, g)
    elif op == "silu_mul":
        g, u = (fake_tensor((2, 16)) for _ in range(2))
        pointwise.silu_mul(g, u)
    elif op == "rotary":
        x = fake_tensor((1, 4, 2, 128))
        freqs = fake_tensor((4, 64), torch.complex64)
        pointwise.rotary(x, freqs)
    else:
        q = fake_tensor((1, 4, 2, 128))
        k = fake_tensor((1, 4, 2, 128))
        w = fake_tensor((128,))
        freqs = fake_tensor((4, 64), torch.complex64)
        fused_qk.qk_rotary(q, k, w, w, freqs, 1e-6)

    assert entered_devices == [device]
    launcher.assert_called_once()


@pytest.mark.cpu
@torch.no_grad()
def test_validated_pointwise_declines_kernels_while_compiling(monkeypatch):
    forbidden = Mock()
    forbidden.__getitem__ = Mock(side_effect=AssertionError("user Triton kernel launched while compiling"))
    monkeypatch.setattr(pointwise, "_residual_kernel", forbidden, raising=False)
    monkeypatch.setattr(pointwise, "_silu_mul_kernel", forbidden, raising=False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    x, y, gate = (torch.randn(4, 8, dtype=torch.bfloat16) for _ in range(3))

    torch.testing.assert_close(pointwise.residual(x, y, gate, _validated=True), x + gate * y, rtol=0, atol=0)
    torch.testing.assert_close(
        pointwise.silu_mul(gate, y, _validated=True), torch.nn.functional.silu(gate) * y, rtol=0, atol=0
    )


@hardware_test(res={"cuda": "L4", "rocm": "MI325", "xpu": "B60"}, num_cards=1)
@torch.no_grad()
def test_validated_pointwise_compiles_with_inductor():
    """Eager callers may validate once and pass the flag into regionally compiled blocks."""
    torch.manual_seed(0)
    x, y, gate = (torch.randn(2, 1024, device=DEVICE_TYPE, dtype=torch.bfloat16) for _ in range(3))

    def block(x, y, gate):
        return pointwise.residual(x, pointwise.silu_mul(gate, y, _validated=True), gate, _validated=True)

    def reference(x, y, gate):
        return x + gate * (torch.nn.functional.silu(gate) * y)

    compiled = torch.compile(block, backend="inductor", fullgraph=True)
    expected = torch.compile(reference, backend="inductor", fullgraph=True)(x, y, gate)
    torch.testing.assert_close(compiled(x, y, gate), expected, rtol=0, atol=0)


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@torch.no_grad()
def test_unqualified_attention_uses_reference_norm_and_rope(monkeypatch):
    sequence = 17
    torch.manual_seed(sequence)
    projection = torch.randn(2, sequence, 3, 32, 128, device=DEVICE_TYPE, dtype=torch.bfloat16)
    freqs = torch.polar(torch.ones(sequence, 64, device=DEVICE_TYPE), torch.randn(sequence, 64, device=DEVICE_TYPE))
    attention = object.__new__(transformer.QwenImage21Attention)
    torch.nn.Module.__init__(attention)
    attention.num_heads = attention.num_kv_heads = 32
    attention.head_dim = 128
    attention.norm_q = RMSNorm(128, eps=1e-6).to("cuda", torch.bfloat16)
    attention.norm_k = RMSNorm(128, eps=1e-6).to("cuda", torch.bfloat16)
    for norm in (attention.norm_q, attention.norm_k):
        norm.weight.copy_(torch.randn_like(norm.weight) * 0.1 + 1)

    def reference(x):
        pairs = torch.view_as_complex(x.float().reshape(2, sequence, 32, 64, 2))
        return torch.view_as_real(pairs * freqs.unsqueeze(1)).flatten(3).to(x.dtype)

    expected_q = reference(attention.norm_q(projection[:, :, 0]))
    expected_k = reference(attention.norm_k(projection[:, :, 1]))
    attention.to_qkv = lambda _: (projection.flatten(2), None)
    observed = []

    def check_attention(q, k, v, metadata):
        torch.testing.assert_close(q, expected_q, rtol=0, atol=0)
        torch.testing.assert_close(k, expected_k, rtol=0, atol=0)
        observed.append(True)
        return v

    attention.attn = check_attention
    attention.to_out = torch.nn.Identity()
    # Exercise the real fallback chain on CUDA while simulating an unqualified stack.
    monkeypatch.setattr(pointwise, "_ROPE_FMA_MODE_CACHE", {})
    monkeypatch.setattr(fused_qk, "_QK_ROTARY_MODE_CACHE", {})
    monkeypatch.setattr(pointwise, "_probe_exact_rope_mode", lambda device: None)
    forbidden = Mock()
    forbidden.__getitem__ = Mock(side_effect=AssertionError("unqualified RoPE kernel launch"))
    monkeypatch.setattr(pointwise, "_rope_kernel", forbidden)
    monkeypatch.setattr(fused_qk, "_full", forbidden)

    raw = projection[:, :, 0]
    torch.testing.assert_close(transformer._apply_qwen_image21_rotary_emb(raw, freqs), reference(raw), rtol=0, atol=0)
    result = attention(torch.empty(2, sequence, 4096, device=DEVICE_TYPE, dtype=torch.bfloat16), freqs)
    assert observed == [True]
    torch.testing.assert_close(result, projection[:, :, 2].flatten(2), rtol=0, atol=0)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("per_request", [False, True])
@torch.no_grad()
def test_compiled_cuda_bf16_rope(monkeypatch, per_request):
    """Exercise interleaved pairs from a strided QKV projection with shared or per-request positions."""
    torch.manual_seed(42)
    batch, seq = (2 if per_request else 1), 37
    projection = torch.randn(batch, seq, 3, 4, 128, device=DEVICE_TYPE, dtype=torch.bfloat16)
    x = projection[:, :, 0]
    shape = (batch, seq, 64) if per_request else (seq, 64)
    angles = torch.randn(shape, device=DEVICE_TYPE)
    freqs = torch.polar(torch.ones_like(angles), angles)
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    expected = torch.view_as_real(pairs * freqs.unsqueeze(-2)).flatten(-2).to(x.dtype)

    def unexpected_fallback(*args):
        raise AssertionError("Compiled CUDA BF16 should use the real-valued rotation")

    monkeypatch.setattr(transformer, "rotary", unexpected_fallback)
    compiled = torch.compile(transformer._apply_qwen_image21_rotary_emb, fullgraph=True, dynamic=True)
    # FMA contraction may vary by compiler and GPU. Allow a BF16 rounding step.
    torch.testing.assert_close(compiled(x, freqs), expected, rtol=torch.finfo(x.dtype).eps, atol=1e-6)


@pytest.mark.cpu
def test_probe_exception_warns_without_caching_and_retries(monkeypatch):
    device = torch.device("cuda", 1)
    monkeypatch.setattr(pointwise, "_ROPE_FMA_MODE_CACHE", {})
    monkeypatch.setattr(fused_qk, "_QK_ROTARY_MODE_CACHE", {})
    monkeypatch.setattr(pointwise, "HAS_TRITON", True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(pointwise, "_is_cuda_graph_capturing", lambda _dev: False)
    monkeypatch.setattr(fused_qk, "_is_cuda_graph_capturing", lambda _dev: False)

    rope_warn = Mock()
    monkeypatch.setattr(pointwise.logger, "warning_once", rope_warn)
    rope_probe = Mock(side_effect=[RuntimeError("transient rope OOM"), (True, False)])
    monkeypatch.setattr(pointwise, "_probe_exact_rope_mode", rope_probe)

    assert pointwise.resolve_exact_rope_mode(device) is None
    assert 1 not in pointwise._ROPE_FMA_MODE_CACHE
    rope_warn.assert_called_once()
    assert pointwise.resolve_exact_rope_mode(device) == (True, False)
    assert pointwise._ROPE_FMA_MODE_CACHE[1] == (True, False)

    qk_warn = Mock()
    monkeypatch.setattr(fused_qk.logger, "warning_once", qk_warn)
    qk_probe = Mock(side_effect=[RuntimeError("transient qk OOM"), (True, False)])
    monkeypatch.setattr(fused_qk, "_probe_exact_qk_rotary_mode", qk_probe)

    assert fused_qk._resolve_exact_qk_rotary_mode(device) is None
    assert 1 not in fused_qk._QK_ROTARY_MODE_CACHE
    qk_warn.assert_called_once()
    assert fused_qk._resolve_exact_qk_rotary_mode(device) == (True, False)
    assert fused_qk._QK_ROTARY_MODE_CACHE[1] == (True, False)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.no_grad()
def test_exact_bf16_runtime_probe_bitexact_and_dynamic_shapes():
    """Verify probed bit-exactness across packed views and dynamic sequence lengths."""
    device = torch.device("cuda")
    pointwise._ROPE_FMA_MODE_CACHE.clear()
    fused_qk._QK_ROTARY_MODE_CACHE.clear()

    rope_supported = pointwise.supports_exact_rope(device)
    torch.manual_seed(42)

    # Pointwise residual and silu_mul bit-exactness across dynamic sizes.
    for size in (17, 1024, 65537):
        x = torch.randn(size, device=device, dtype=torch.bfloat16)
        y = torch.randn(size, device=device, dtype=torch.bfloat16)
        g = torch.randn(size, device=device, dtype=torch.bfloat16)
        assert torch.equal(pointwise.residual(x, y, g).view(torch.int16), (x + g * y).view(torch.int16))
        assert torch.equal(
            pointwise.silu_mul(g, y).view(torch.int16), (torch.nn.functional.silu(g) * y).view(torch.int16)
        )

    # rotary and qk_rotary across packed non-contiguous views, dynamic shapes, and varying exponents.
    wq = torch.randn(128, device=device, dtype=torch.bfloat16)
    wk = torch.randn(128, device=device, dtype=torch.bfloat16)
    for batch, seq, heads in ((1, 17, 24), (2, 131, 32), (1, 513, 48)):
        packed = torch.randn(batch, seq, 3, heads, 128, device=device, dtype=torch.bfloat16)
        exponents = torch.randint(-8, 8, packed.shape, device=device).float()
        packed.mul_(torch.exp2(exponents).to(torch.bfloat16))
        q, k = packed[:, :, 0], packed[:, :, 1]
        angles = torch.randn(seq, 64, device=device, dtype=torch.float32)
        freqs = torch.complex(angles.cos(), angles.sin())

        actual_rope = pointwise.rotary(q, freqs)
        if rope_supported:
            assert actual_rope is not None
            expected_rope = pointwise._eager_complex64_rope(q, freqs)
            assert torch.equal(actual_rope.view(torch.int16), expected_rope.view(torch.int16))
        else:
            assert actual_rope is None

        actual_qk = fused_qk.qk_rotary(q, k, wq, wk, freqs, 1e-6)
        if actual_qk is not None:
            expected_q, expected_k = fused_qk._eager_qk_rotary(q, k, wq, wk, freqs, 1e-6)
            assert torch.equal(actual_qk[0].view(torch.int16), expected_q.view(torch.int16))
            assert torch.equal(actual_qk[1].view(torch.int16), expected_k.view(torch.int16))

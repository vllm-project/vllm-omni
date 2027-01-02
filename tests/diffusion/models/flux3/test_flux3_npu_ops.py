# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ascend NPU operator tests for Flux3."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import vllm.model_executor.custom_op as vllm_custom_op
import vllm.model_executor.layers.activation as vllm_activation
from torch import nn
from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.activation import SiluAndMul as VllmSiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.layers.activation import SiluAndMul
from vllm_omni.diffusion.layers.adalayernorm import AdaLayerNorm
from vllm_omni.diffusion.layers.indexed_modulation import layernorm_scale_shift_indexed
from vllm_omni.diffusion.models.flux3 import (
    flux3_image_vae,
    flux3_kernel_adapter_factory,
    flux3_npu_ops,
    flux3_transformer,
)
from vllm_omni.diffusion.models.flux3.flux3_kernel_adapter import Flux3KernelAdapter
from vllm_omni.diffusion.models.flux3.flux3_kernel_adapter_factory import build_flux3_kernel_adapter
from vllm_omni.diffusion.models.flux3.flux3_npu_ops import (
    Flux3AscendKernelAdapter,
    apply_indexed_modulation_gate,
    can_fuse_eagle_qkv_qknorm_rope,
    can_fuse_group_norm_silu,
    can_fuse_indexed_modulation_gate,
    eagle_qkv_qknorm_rope,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_EPS = 1e-6
_HEAD_DIM = 128
_HEADS = 24


def _spy(real, calls):
    def wrapped(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    return wrapped


def _make_fake_block(
    qkv_out: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    eps: float = _EPS,
) -> SimpleNamespace:
    with set_current_vllm_config(VllmConfig()):
        query_norm = RMSNorm(head_dim, eps=eps).to(device=qkv_out.device, dtype=qkv_out.dtype)
        key_norm = RMSNorm(head_dim, eps=eps).to(device=qkv_out.device, dtype=qkv_out.dtype)
    return SimpleNamespace(
        qkv=lambda _x: (qkv_out, None),
        num_heads_local=num_heads,
        num_kv_heads_local=num_heads,
        head_dim=head_dim,
        norm=SimpleNamespace(query_norm=query_norm, key_norm=key_norm),
    )


def _make_single_stream_block(
    *,
    hidden: int,
    num_heads: int,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> flux3_transformer._SingleStreamBlock:
    head_dim = hidden // num_heads
    block = object.__new__(flux3_transformer._SingleStreamBlock)
    nn.Module.__init__(block)
    block.kernel_adapter = Flux3KernelAdapter(lambda q, k, _v, _norm, _rope: (q, k))
    block.head_dim = head_dim
    block.num_heads_local = num_heads
    block.num_kv_heads_local = num_heads
    with set_current_vllm_config(VllmConfig()):
        block.norm1 = AdaLayerNorm(hidden, elementwise_affine=False, eps=_EPS).to(device=device, dtype=dtype)
        block.mlp_act = SiluAndMul()
    qkv_linear = nn.Linear(hidden, 3 * hidden, bias=False).to(device=device, dtype=dtype)
    block.qkv = lambda x: (qkv_linear(x), None)
    block.norm = None
    block.attn = lambda q, k, v, _meta: F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)
    block.attn_out = nn.Linear(hidden, hidden, bias=False).to(device=device, dtype=dtype)
    block.mlp_in = nn.Linear(hidden, 2 * hidden, bias=False).to(device=device, dtype=dtype)
    block.mlp_out = nn.Linear(hidden, hidden, bias=False).to(device=device, dtype=dtype)
    return block


@pytest.mark.cpu
def test_flux3_mlp_act_preserves_vllm_custom_ops_on_cuda_and_uses_omni_on_npu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(flux3_transformer.current_omni_platform, "is_npu", lambda: True)
    npu_act = flux3_transformer._build_mlp_act()
    assert type(npu_act) is SiluAndMul

    monkeypatch.setattr(flux3_transformer.current_omni_platform, "is_npu", lambda: False)
    fake_cuda_platform = SimpleNamespace(
        is_cuda=lambda: True,
        is_cuda_alike=lambda: True,
        is_rocm=lambda: False,
        is_cpu=lambda: False,
        is_tpu=lambda: False,
        is_xpu=lambda: False,
        is_out_of_tree=lambda: False,
        simple_compile_backend="inductor",
    )
    monkeypatch.setattr(vllm_custom_op, "current_platform", fake_cuda_platform)
    monkeypatch.setattr(vllm_activation, "current_platform", fake_cuda_platform)

    cuda_calls: list[torch.Tensor] = []

    def _fake_cuda_silu_and_mul(out: torch.Tensor, x: torch.Tensor) -> None:
        cuda_calls.append(x)
        d = x.shape[-1] // 2
        out.copy_(F.silu(x[..., :d]) * x[..., d:])

    fake_ops = SimpleNamespace(_C=SimpleNamespace(silu_and_mul=_fake_cuda_silu_and_mul))
    monkeypatch.setattr(vllm_activation.torch, "ops", fake_ops)

    packed = torch.randn(2, 8, 16)
    expected = F.silu(packed[..., :8]) * packed[..., 8:]

    native_cfg = VllmConfig(compilation_config=CompilationConfig(backend="eager", custom_ops=["none"]))
    with set_current_vllm_config(native_cfg):
        native_act = flux3_transformer._build_mlp_act()
        assert type(native_act) is VllmSiluAndMul
        assert "silu_and_mul" in native_cfg.compilation_config.disabled_custom_ops
        assert native_act._forward_method == native_act.forward_native
        torch.testing.assert_close(native_act(packed), expected, rtol=0, atol=0)
    assert len(cuda_calls) == 0

    kernel_cfg = VllmConfig(compilation_config=CompilationConfig(backend="eager", custom_ops=["all"]))
    with set_current_vllm_config(kernel_cfg):
        kernel_act = flux3_transformer._build_mlp_act()
        assert type(kernel_act) is VllmSiluAndMul
        assert "silu_and_mul" in kernel_cfg.compilation_config.enabled_custom_ops
        assert kernel_act._forward_method == kernel_act.forward_cuda
        torch.testing.assert_close(kernel_act(packed), expected, rtol=0, atol=0)
    assert len(cuda_calls) == 1


@pytest.mark.cpu
def test_eagle_fusion_rejects_non_npu_inputs() -> None:
    qkv = torch.empty(1, 8, 3 * _HEADS, _HEAD_DIM, dtype=torch.bfloat16)
    rope = torch.empty(1, 8, _HEAD_DIM)
    weight = torch.ones(_HEAD_DIM, dtype=torch.bfloat16)

    assert not can_fuse_eagle_qkv_qknorm_rope(
        qkv,
        rope,
        weight,
        weight,
        head_counts=(_HEADS, _HEADS, _HEADS),
        head_dim=_HEAD_DIM,
    )


@pytest.mark.cpu
def test_indexed_modulation_gate_cpu_matches_reference() -> None:
    torch.manual_seed(0)
    batch, seq, hidden, table_rows = 2, 16, 32, 3
    x = torch.randn(batch, seq, hidden, dtype=torch.bfloat16)
    branch = torch.randn_like(x)
    gate = torch.randn(batch, table_rows, hidden, dtype=torch.bfloat16)
    mod_index = torch.arange(seq, dtype=torch.int64) % table_rows

    assert not can_fuse_indexed_modulation_gate(x, gate, branch, mod_index)
    actual = apply_indexed_modulation_gate(x, gate, branch, mod_index)
    expected = x + gate[:, mod_index] * branch

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.cpu
def test_adalayernorm_indexed_cpu_fires_hooks_and_matches_reference() -> None:
    torch.manual_seed(1)
    hidden = 32
    adaln = AdaLayerNorm(hidden, elementwise_affine=False, eps=_EPS)
    hook_calls: list[int] = []
    handle = adaln.register_forward_hook(lambda _mod, _inp, _out: hook_calls.append(1))
    x = torch.randn(2, 16, hidden)
    scale = torch.randn(2, 3, hidden)
    shift = torch.randn(2, 3, hidden)
    mod_index = torch.arange(16, dtype=torch.int64) % 3

    try:
        actual = adaln(x, scale, shift, mod_index=mod_index)
    finally:
        handle.remove()

    expected = adaln.layernorm(x) * (1 + scale[:, mod_index]) + shift[:, mod_index]
    assert len(hook_calls) == 1
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    neg_index = mod_index.clone()
    neg_index[0] = -1
    with pytest.raises(ValueError, match="mod_index values must be in"):
        adaln(x, scale, shift, mod_index=neg_index, validate_mod_index=True)


@pytest.mark.cpu
def test_group_norm_silu_fusion_rejects_cpu_inputs() -> None:
    x = torch.randn(1, 128, 8, 8)
    weight = torch.ones(128)
    bias = torch.zeros(128)

    assert not can_fuse_group_norm_silu(x, weight, bias, 32)


@pytest.mark.cpu
def test_nvtx_range_and_method_platform_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(flux3_transformer.current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(flux3_transformer.current_omni_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(flux3_transformer.current_omni_platform, "is_musa", lambda: False)

    def _raise_if_called(name: str):
        raise RuntimeError(f"unexpected nvtx.range({name})")

    monkeypatch.setattr(flux3_transformer.torch.cuda.nvtx, "range", _raise_if_called)

    @flux3_transformer._nvtx_method("flux3/test")
    def _fn(value: int) -> int:
        with flux3_transformer._nvtx_range("flux3/inner"):
            return value + 1

    assert _fn(41) == 42

    emitted: list[str] = []

    @contextlib.contextmanager
    def _record_range(name: str):
        emitted.append(name)
        yield

    monkeypatch.setattr(flux3_transformer.torch.cuda.nvtx, "range", _record_range)
    monkeypatch.setattr(flux3_transformer.current_omni_platform, "is_rocm", lambda: True)
    with flux3_transformer._nvtx_range("flux3/rocm"):
        pass

    monkeypatch.setattr(flux3_transformer.current_omni_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(flux3_transformer.current_omni_platform, "is_musa", lambda: True)
    with flux3_transformer._nvtx_range("flux3/musa"):
        pass

    assert emitted == ["flux3/rocm", "flux3/musa"]


@pytest.mark.cpu
def test_single_stream_block_forward_joint_npu_indexed_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(6)
    monkeypatch.setattr(flux3_transformer.current_omni_platform, "is_npu", lambda: False)
    batch, seq, hidden, num_heads, table_rows = 2, 12, 32, 4, 3
    block = _make_single_stream_block(hidden=hidden, num_heads=num_heads, device="cpu", dtype=torch.float32)
    joint_states = torch.randn(batch, seq, hidden)
    mod_shift = torch.randn(batch, table_rows, hidden) + 0.5
    mod_scale = torch.randn(batch, table_rows, hidden) - 0.5
    mod_gate = torch.randn(batch, table_rows, hidden) * 0.25
    mod = (mod_shift, mod_scale, mod_gate)
    pe = torch.zeros(batch, seq, hidden // num_heads)
    mod_index = torch.tensor([0, 1, 2, 0, 1, 2, 2, 1, 0, 1, 2, 0], dtype=torch.int64)

    norm_pre_calls: list[tuple[tuple, dict]] = []
    norm_hook_calls: list[int] = []
    gate_calls: list[tuple] = []

    pre_handle = block.norm1.register_forward_pre_hook(
        lambda _mod, args, kwargs: norm_pre_calls.append((args, dict(kwargs))),
        with_kwargs=True,
    )
    post_handle = block.norm1.register_forward_hook(lambda _mod, _inp, _out: norm_hook_calls.append(1))
    monkeypatch.setattr(
        flux3_transformer,
        "apply_indexed_modulation_gate",
        _spy(flux3_transformer.apply_indexed_modulation_gate, gate_calls),
    )

    try:
        expected = block._forward_joint(joint_states, mod, pe, mod_index=mod_index)
        assert len(norm_hook_calls) == 1
        assert len(gate_calls) == 0

        monkeypatch.setattr(flux3_transformer.current_omni_platform, "is_npu", lambda: True)
        actual = block._forward_joint(joint_states, mod, pe, mod_index=mod_index)
        assert len(norm_hook_calls) == 2
        assert len(gate_calls) == 1

        npu_args, npu_kwargs = norm_pre_calls[1]
        assert npu_args[0] is joint_states
        assert npu_args[1] is mod_scale
        assert npu_args[2] is mod_shift
        assert npu_kwargs == {"mod_index": mod_index, "validate_mod_index": False}

        gate_args, _ = gate_calls[0]
        assert gate_args[0] is joint_states
        assert gate_args[1] is mod_gate
        assert gate_args[3] is mod_index

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        expanded_mod = tuple(m[:, mod_index] for m in mod)
        actual_without_index = block._forward_joint(joint_states, expanded_mod, pe, mod_index=None)
        assert len(norm_hook_calls) == 3
        assert len(gate_calls) == 1
        torch.testing.assert_close(actual_without_index, expected, rtol=0, atol=0)
    finally:
        pre_handle.remove()
        post_handle.remove()


@pytest.mark.cpu
def test_build_flux3_kernel_adapter_selects_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    def _noop_rope(q, k, _v, _norm, _rope):
        return q, k

    monkeypatch.setattr(flux3_kernel_adapter_factory.current_omni_platform, "is_npu", lambda: False)
    assert type(build_flux3_kernel_adapter(qk_norm_rope=_noop_rope)) is Flux3KernelAdapter

    monkeypatch.setattr(flux3_kernel_adapter_factory.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(flux3_npu_ops, "eagle_qkv_qknorm_rope_available", lambda: False)
    assert type(build_flux3_kernel_adapter(qk_norm_rope=_noop_rope)) is Flux3KernelAdapter

    monkeypatch.setattr(flux3_npu_ops, "eagle_qkv_qknorm_rope_available", lambda: True)
    assert type(build_flux3_kernel_adapter(qk_norm_rope=_noop_rope)) is Flux3AscendKernelAdapter


@pytest.mark.cpu
def test_flux3_ascend_kernel_adapter_falls_back_on_cpu() -> None:
    fallback_calls: list[tuple] = []

    def _qk_norm_rope(q, k, v, norm, rope):
        fallback_calls.append((q.shape, k.shape, v.shape, rope.shape))
        return q, k

    qkv = torch.randn(1, 8, 3 * 4 * 64)
    rope = torch.randn(1, 8, 64)
    block = _make_fake_block(qkv, num_heads=4, head_dim=64)
    adapter = Flux3AscendKernelAdapter(_qk_norm_rope)

    q, k, v = adapter.qkv_qknorm_rope(block, qkv, rope)

    assert len(fallback_calls) == 1
    assert q.shape == k.shape == v.shape == (1, 8, 4, 64)


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_eagle_qkv_qknorm_rope_matches_native_apply_rope(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch_npu")
    fused_ops = pytest.importorskip("mindiesd.fused_ops")
    calls: list[tuple] = []
    monkeypatch.setattr(fused_ops, "eagle_split_norm_rope_concat", _spy(fused_ops.eagle_split_norm_rope_concat, calls))
    torch.manual_seed(2)
    batch, seq = 1, 64
    qkv = torch.randn(batch, seq, 3 * _HEADS, _HEAD_DIM, device="npu", dtype=torch.bfloat16)
    rope = torch.randn(batch, seq, _HEAD_DIM, device="npu", dtype=torch.float32) * 0.1
    q_weight = torch.randn(_HEAD_DIM, device="npu", dtype=torch.bfloat16)
    k_weight = torch.randn(_HEAD_DIM, device="npu", dtype=torch.bfloat16)

    with torch.inference_mode():
        assert not can_fuse_eagle_qkv_qknorm_rope(
            qkv,
            rope,
            q_weight,
            k_weight,
            head_counts=(_HEADS, _HEADS, _HEADS),
            head_dim=_HEAD_DIM,
            eps=0.0,
        )
        assert can_fuse_eagle_qkv_qknorm_rope(
            qkv,
            rope,
            q_weight,
            k_weight,
            head_counts=(_HEADS, _HEADS, _HEADS),
            head_dim=_HEAD_DIM,
            eps=_EPS,
        )
        actual = eagle_qkv_qknorm_rope(
            qkv,
            rope,
            q_weight,
            k_weight,
            head_counts=(_HEADS, _HEADS, _HEADS),
            head_dim=_HEAD_DIM,
            eps=_EPS,
        )

    assert len(calls) == 1
    assert calls[0][1] == {
        "norm_type": 3,
        "rope_mode": 0,
        "rotary_dim": _HEAD_DIM,
        "epsilon": _EPS,
        "output_bnsd": False,
    }
    q, k, v = (tensor.contiguous() for tensor in qkv.chunk(3, dim=2))
    q_norm = F.rms_norm(q, (_HEAD_DIM,), q_weight, _EPS).to(torch.bfloat16)
    k_norm = F.rms_norm(k, (_HEAD_DIM,), k_weight, _EPS).to(torch.bfloat16)
    expected_q, expected_k = flux3_transformer._apply_rope(q_norm, k_norm, rope)
    torch.testing.assert_close(actual[0], expected_q, rtol=0.02, atol=0.02)
    torch.testing.assert_close(actual[1], expected_k, rtol=0.02, atol=0.02)
    torch.testing.assert_close(actual[2], v, rtol=0, atol=0)


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_flux3_ascend_kernel_adapter_dispatches_and_falls_back_on_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch_npu")
    fused_ops = pytest.importorskip("mindiesd.fused_ops")
    eagle_calls: list[tuple] = []
    fallback_calls: list[tuple] = []
    monkeypatch.setattr(
        fused_ops, "eagle_split_norm_rope_concat", _spy(fused_ops.eagle_split_norm_rope_concat, eagle_calls)
    )

    def _fallback_rope(q, k, _v, _norm, _rope):
        fallback_calls.append((q.shape, k.shape))
        return q, k

    adapter = Flux3AscendKernelAdapter(_fallback_rope)
    torch.manual_seed(6)
    qkv = torch.randn(2, 32, 3 * _HEADS * _HEAD_DIM, device="npu", dtype=torch.bfloat16)
    rope = torch.randn(2, 32, _HEAD_DIM, device="npu", dtype=torch.float32) * 0.1
    block = _make_fake_block(qkv, num_heads=_HEADS, head_dim=_HEAD_DIM)

    with torch.inference_mode():
        q, k, v = adapter.qkv_qknorm_rope(block, qkv, rope)

    assert len(eagle_calls) == 1
    assert len(fallback_calls) == 0
    assert q.shape == k.shape == v.shape == (2, 32, _HEADS, _HEAD_DIM)
    q_ref, k_ref, v_ref = (t.unflatten(-1, (_HEADS, _HEAD_DIM)).contiguous() for t in qkv.chunk(3, dim=-1))
    q_ref = F.rms_norm(q_ref, (_HEAD_DIM,), block.norm.query_norm.weight, _EPS).to(torch.bfloat16)
    k_ref = F.rms_norm(k_ref, (_HEAD_DIM,), block.norm.key_norm.weight, _EPS).to(torch.bfloat16)
    expected_q, expected_k = flux3_transformer._apply_rope(q_ref, k_ref, rope)
    torch.testing.assert_close(q, expected_q, rtol=0.02, atol=0.02)
    torch.testing.assert_close(k, expected_k, rtol=0.02, atol=0.02)
    torch.testing.assert_close(v, v_ref, rtol=0, atol=0)

    qkv_small = torch.randn(1, 16, 3 * 4 * 64, device="npu", dtype=torch.bfloat16)
    rope_small = torch.randn(1, 16, 64, device="npu", dtype=torch.float32)
    small_block = _make_fake_block(qkv_small, num_heads=4, head_dim=64)

    with torch.inference_mode():
        q2, k2, v2 = adapter.qkv_qknorm_rope(small_block, qkv_small, rope_small)

    assert len(eagle_calls) == 1
    assert len(fallback_calls) == 1
    assert q2.shape == k2.shape == v2.shape == (1, 16, 4, 64)


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_adalayernorm_indexed_dispatches_fires_hooks_and_guards_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch_npu")
    indexed_adaln = pytest.importorskip("mindiesd.layers.indexed_adaln")
    calls: list[tuple] = []
    real = indexed_adaln.layernorm_scale_shift_indexed
    monkeypatch.setattr(indexed_adaln, "layernorm_scale_shift_indexed", _spy(real, calls))
    torch.manual_seed(3)
    hidden, table_rows, seq = 3072, 2, 124
    adaln = AdaLayerNorm(hidden, elementwise_affine=False, eps=_EPS).to(device="npu", dtype=torch.bfloat16)
    hook_calls: list[int] = []
    handle = adaln.register_forward_hook(lambda _mod, _inp, _out: hook_calls.append(1))
    x = torch.randn(1, seq, hidden, device="npu", dtype=torch.bfloat16)
    scale = (torch.randn(1, table_rows, hidden, device="npu", dtype=torch.float32) * 0.1).to(torch.bfloat16)
    shift = (torch.randn(1, table_rows, hidden, device="npu", dtype=torch.float32) * 0.1).to(torch.bfloat16)
    mod_index = torch.zeros(seq, dtype=torch.int64, device="npu")
    mod_index[seq // 2 :] = 1

    try:
        with torch.inference_mode():
            actual = adaln(x, scale, shift, mod_index=mod_index, validate_mod_index=False)
    finally:
        handle.remove()

    assert len(hook_calls) == 1
    assert len(calls) == 1
    expected = adaln.layernorm(x) * (1 + scale[:, mod_index]) + shift[:, mod_index]
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)

    bad_index = mod_index.clone()
    bad_index[0] = table_rows
    with torch.inference_mode(), pytest.raises(ValueError, match="mod_index values must be in"):
        layernorm_scale_shift_indexed(adaln.layernorm, x, scale, shift, bad_index, validate_mod_index=True)
    assert len(calls) == 1

    strided_x = torch.randn(1, seq * 2, hidden, device="npu", dtype=torch.bfloat16)[:, ::2, :]
    assert not strided_x.is_contiguous()
    with torch.inference_mode():
        strided_actual = layernorm_scale_shift_indexed(adaln.layernorm, strided_x, scale, shift, mod_index)

    assert len(calls) == 1
    strided_expected = adaln.layernorm(strided_x) * (1 + scale[:, mod_index]) + shift[:, mod_index]
    torch.testing.assert_close(strided_actual, strided_expected, rtol=0, atol=0)

    neg_index = mod_index.clone()
    neg_index[0] = -1
    with torch.inference_mode(), pytest.raises(ValueError, match="mod_index values must be in"):
        adaln(strided_x, scale, shift, mod_index=neg_index, validate_mod_index=True)
    assert len(calls) == 1

    tiny_hidden = 128
    tiny_adaln = AdaLayerNorm(tiny_hidden, elementwise_affine=False, eps=_EPS).to(device="npu", dtype=torch.bfloat16)
    tiny_x = torch.randn(1, 16, tiny_hidden, device="npu", dtype=torch.bfloat16)
    tiny_scale = torch.randn(1, 2, tiny_hidden, device="npu", dtype=torch.bfloat16) * 0.1
    tiny_shift = torch.randn(1, 2, tiny_hidden, device="npu", dtype=torch.bfloat16) * 0.1
    tiny_index = torch.arange(16, dtype=torch.int64, device="npu") % 2
    with torch.inference_mode():
        tiny_actual = tiny_adaln(tiny_x, tiny_scale, tiny_shift, mod_index=tiny_index, validate_mod_index=False)
    assert len(calls) == 1
    tiny_expected = tiny_adaln.layernorm(tiny_x) * (1 + tiny_scale[:, tiny_index]) + tiny_shift[:, tiny_index]
    torch.testing.assert_close(tiny_actual, tiny_expected, rtol=0, atol=0)


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_apply_indexed_modulation_gate_dispatches_bf16_and_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch_npu")
    sdk = pytest.importorskip("mindiesd.layers.index_modulation")
    calls: list[tuple] = []
    real = sdk.indexed_gate
    monkeypatch.setattr(sdk, "indexed_gate", _spy(real, calls))
    torch.manual_seed(4)
    batch, seq, hidden, table_rows = 2, 64, 3072, 3
    x = torch.randn(batch, seq, hidden, device="npu", dtype=torch.bfloat16)
    branch = torch.randn_like(x)
    gate = torch.randn(batch, table_rows, hidden, device="npu", dtype=torch.bfloat16) * 0.1
    mod_index = torch.arange(seq, dtype=torch.int64, device="npu") % table_rows

    with torch.inference_mode():
        actual = apply_indexed_modulation_gate(x, gate, branch, mod_index)

    assert len(calls) == 1
    expected = x + gate[:, mod_index] * branch
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)

    for dtype in (torch.float16, torch.float32):
        x_other = x.to(dtype)
        branch_other = branch.to(dtype)
        gate_other = gate.to(dtype)
        with torch.inference_mode():
            assert not can_fuse_indexed_modulation_gate(x_other, gate_other, branch_other, mod_index)
            fallback_actual = apply_indexed_modulation_gate(x_other, gate_other, branch_other, mod_index)
        assert len(calls) == 1
        fallback_expected = x_other + gate_other[:, mod_index] * branch_other
        torch.testing.assert_close(fallback_actual, fallback_expected, rtol=0, atol=0)


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_group_norm_silu_fusion_dispatches_and_guards_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch_npu")
    mindiesd = pytest.importorskip("mindiesd")
    calls: list[tuple] = []
    monkeypatch.setattr(mindiesd, "group_norm_silu", _spy(mindiesd.group_norm_silu, calls))
    torch.manual_seed(5)
    norm = nn.GroupNorm(32, 128, eps=_EPS).to(device="npu", dtype=torch.float32)
    x = torch.randn(1, 128, 32, 32, device="npu", dtype=torch.float32)

    with torch.inference_mode():
        actual = flux3_image_vae.group_norm_silu(x, norm)

    assert len(calls) == 1
    expected = F.silu(norm(x))
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    empty_channels = torch.empty(1, 0, 4, 4, device="npu", dtype=torch.float32)
    empty_batch = torch.empty(0, 128, 4, 4, device="npu", dtype=torch.float32)
    with torch.inference_mode():
        assert not can_fuse_group_norm_silu(empty_channels, None, None, 32, eps=_EPS)
        assert not can_fuse_group_norm_silu(empty_batch, norm.weight, norm.bias, 32, eps=_EPS)
        assert not can_fuse_group_norm_silu(x, norm.weight, norm.bias, 32, eps=0.0)

    monkeypatch.setattr(flux3_npu_ops, "_group_norm_silu_module", lambda: None)
    with torch.inference_mode():
        assert not can_fuse_group_norm_silu(x, norm.weight, norm.bias, 32, eps=_EPS)
        fallback = flux3_image_vae.group_norm_silu(x, norm)

    assert len(calls) == 1
    torch.testing.assert_close(fallback, expected, rtol=1e-5, atol=1e-5)


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_single_stream_block_forward_joint_dispatches_indexed_ops_on_npu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch_npu")
    adaln_sdk = pytest.importorskip("mindiesd.layers.indexed_adaln")
    gate_sdk = pytest.importorskip("mindiesd.layers.index_modulation")
    adaln_calls: list[tuple] = []
    gate_calls: list[tuple] = []
    monkeypatch.setattr(
        adaln_sdk, "layernorm_scale_shift_indexed", _spy(adaln_sdk.layernorm_scale_shift_indexed, adaln_calls)
    )
    monkeypatch.setattr(gate_sdk, "indexed_gate", _spy(gate_sdk.indexed_gate, gate_calls))
    torch.manual_seed(7)
    batch, seq, hidden, num_heads, table_rows = 2, 32, 512, 4, 3
    block = _make_single_stream_block(hidden=hidden, num_heads=num_heads, device="npu", dtype=torch.bfloat16)
    joint_states = torch.randn(batch, seq, hidden, device="npu", dtype=torch.bfloat16)
    mod_shift = torch.randn(batch, table_rows, hidden, device="npu", dtype=torch.bfloat16) * 0.1
    mod_scale = torch.randn(batch, table_rows, hidden, device="npu", dtype=torch.bfloat16) * 0.1
    mod_gate = torch.randn(batch, table_rows, hidden, device="npu", dtype=torch.bfloat16) * 0.1
    mod = (mod_shift, mod_scale, mod_gate)
    pe = torch.zeros(batch, seq, hidden // num_heads, device="npu", dtype=torch.float32)
    mod_index = torch.arange(seq, dtype=torch.int64, device="npu") % table_rows

    hook_calls: list[int] = []
    handle = block.norm1.register_forward_hook(lambda _mod, _inp, _out: hook_calls.append(1))
    try:
        with torch.inference_mode():
            actual = block._forward_joint(joint_states, mod, pe, mod_index=mod_index)
            monkeypatch.setattr(flux3_transformer.current_omni_platform, "is_npu", lambda: False)
            expected = block._forward_joint(joint_states, mod, pe, mod_index=mod_index)
    finally:
        handle.remove()

    assert len(hook_calls) == 2
    assert len(adaln_calls) == 1
    assert len(gate_calls) == 1
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for NPU QK-RoPE cos/sin cache, Ulysses wire fallback, and maskless modulation gate."""

from __future__ import annotations

import logging
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused
from vllm_omni.diffusion.layers import indexed_modulation as idx_mod
from vllm_omni.diffusion.layers.indexed_modulation import _npu_maskless_enabled

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _FakeNpuTensor:
    """Lightweight CPU-backed stand-in exposing ``device.type == 'npu'`` for dispatch tests."""

    is_cpu = False
    device = types.SimpleNamespace(type="npu")

    def __init__(self, t: torch.Tensor) -> None:
        self._t = t

    def __getitem__(self, item):
        return self._t[item]

    def squeeze(self, *args, **kwargs):
        return _FakeNpuTensor(self._t.squeeze(*args, **kwargs))

    def __getattr__(self, name: str):
        return getattr(self._t, name)


def _install_fake_torch_npu(monkeypatch: pytest.MonkeyPatch, head_dim: int = 128, rotary_dim: int = 96):
    half = rotary_dim // 2
    calls = {"rms_norm": 0, "rotary_mul": 0}

    def fake_rms_norm(x: torch.Tensor, gamma: torch.Tensor, epsilon: float):
        calls["rms_norm"] += 1
        x_t = x._t if isinstance(x, _FakeNpuTensor) else x
        g_t = gamma._t if isinstance(gamma, _FakeNpuTensor) else gamma
        return (F.rms_norm(x_t, (head_dim,), g_t, epsilon),)

    def fake_rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        calls["rotary_mul"] += 1
        x_t = x._t if isinstance(x, _FakeNpuTensor) else x
        c_t = cos._t if isinstance(cos, _FakeNpuTensor) else cos
        s_t = sin._t if isinstance(sin, _FakeNpuTensor) else sin
        return torch.cat(
            (
                x_t[..., :half] * c_t[..., :half] - x_t[..., half:] * s_t[..., :half],
                x_t[..., half:] * c_t[..., half:] + x_t[..., :half] * s_t[..., half:],
            ),
            dim=-1,
        )

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        types.SimpleNamespace(npu_rms_norm=fake_rms_norm, npu_rotary_mul=fake_rotary_mul),
    )
    return calls


def test_npu_expanded_cos_sin_cache_handles_inference_mode_and_mutation() -> None:
    rotary_dim = 96
    with torch.inference_mode():
        rope_inf = torch.randn(16, rotary_dim, dtype=torch.bfloat16)
        cos1, sin1 = fused._npu_get_expanded_cos_sin(rope_inf, rotary_dim)
        cos2, sin2 = fused._npu_get_expanded_cos_sin(rope_inf, rotary_dim)
        assert cos1 is cos2 and sin1 is sin2
        assert cos1.shape == (1, 16, 1, rotary_dim)
        assert torch.equal(cos1[..., :48], cos1[..., 48:])
        assert torch.equal(sin1[..., :48], sin1[..., 48:])

    rope = torch.randn(8, rotary_dim, dtype=torch.bfloat16)
    c1, s1 = fused._npu_get_expanded_cos_sin(rope, rotary_dim)
    c2, s2 = fused._npu_get_expanded_cos_sin(rope, rotary_dim)
    assert c1 is c2 and s1 is s2
    rope.add_(1.0)
    c3, s3 = fused._npu_get_expanded_cos_sin(rope, rotary_dim)
    assert c3 is not c1 and s3 is not s1


@pytest.mark.parametrize("wire_ndim", [4, 5])
def test_npu_fused_rms_norm_rope_single_direct_wire_layout(
    monkeypatch: pytest.MonkeyPatch,
    wire_ndim: int,
) -> None:
    tokens, heads, head_dim, rotary_dim, n_shards = 12, 8, 128, 96, 2
    half = rotary_dim // 2

    def fake_rms_norm(x: torch.Tensor, gamma: torch.Tensor, epsilon: float):
        return (F.rms_norm(x, (head_dim,), gamma, epsilon),)

    def fake_rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        return torch.cat(
            (
                x[..., :half] * cos[..., :half] - x[..., half:] * sin[..., :half],
                x[..., half:] * cos[..., half:] + x[..., :half] * sin[..., half:],
            ),
            dim=-1,
        )

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        types.SimpleNamespace(npu_rms_norm=fake_rms_norm, npu_rotary_mul=fake_rotary_mul),
    )

    torch.manual_seed(0)
    x = torch.randn(tokens, heads, head_dim, dtype=torch.bfloat16)
    w = torch.randn(head_dim, dtype=torch.bfloat16)
    rope = torch.randn(tokens, rotary_dim, dtype=torch.bfloat16)

    ref = fused.npu_fused_rms_norm_rope_single(x, w, rope, 1e-5, rotary_dim=rotary_dim)
    h_shard = heads // n_shards
    wire_shape = (n_shards, tokens, 1, h_shard, head_dim) if wire_ndim == 5 else (n_shards, tokens, h_shard, head_dim)
    wire = torch.empty(wire_shape, dtype=torch.bfloat16)
    out = fused.npu_fused_rms_norm_rope_single(x, w, rope, 1e-5, rotary_dim=rotary_dim, out_ulysses=wire)

    assert out is wire
    expected_wire = (
        ref.view(tokens, n_shards, h_shard, head_dim).unsqueeze(0).permute(2, 1, 0, 3, 4)
        if wire_ndim == 5
        else ref.view(tokens, n_shards, h_shard, head_dim).permute(1, 0, 2, 3)
    )
    assert torch.equal(wire, expected_wire)


def test_npu_maskless_modulation_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_OMNI_NPU_MOD_MASKLESS", raising=False)
    t_ok = torch.empty(4, 3584, dtype=torch.bfloat16)
    t_strided = t_ok.transpose(0, 1)

    assert _npu_maskless_enabled("cpu", 3584, t_ok) is False
    assert _npu_maskless_enabled("cuda", 3584, t_ok) is False
    assert _npu_maskless_enabled("npu", 3584, t_ok) is True
    assert _npu_maskless_enabled("npu", 3584, t_ok, t_strided) is False
    assert _npu_maskless_enabled("npu", 3585, t_ok) is False
    assert _npu_maskless_enabled("npu", 8208, t_ok) is False

    monkeypatch.setenv("VLLM_OMNI_NPU_MOD_MASKLESS", "0")
    assert _npu_maskless_enabled("npu", 3584, t_ok) is False


def test_npu_maskless_non_pow2_compile_error_falls_back_to_masked_kernel(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify strict-pow2 Triton compile errors log once, cache the width, and fall back to masked."""
    monkeypatch.delenv("VLLM_OMNI_NPU_MOD_MASKLESS", raising=False)
    monkeypatch.setattr(idx_mod, "_NPU_MASKLESS_UNSUPPORTED_SIZES", set())

    rows, hidden_size = 4, 3072
    x = _FakeNpuTensor(torch.zeros(rows, hidden_size, dtype=torch.bfloat16))
    w = _FakeNpuTensor(torch.ones(hidden_size, dtype=torch.bfloat16))
    shift = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16))
    scale = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16))
    indices = _FakeNpuTensor(torch.zeros(rows, dtype=torch.int64))
    out_buf = _FakeNpuTensor(torch.empty(rows, hidden_size, dtype=torch.bfloat16))

    monkeypatch.setattr(torch, "empty_like", lambda _t: out_buf)

    launched: list[object] = []

    def fake_launch_single_chunk(kernel, chunk_rows, row_offset, *args, **kwargs):
        launched.append((kernel, row_offset, chunk_rows))
        raise ValueError("arange2 must be a power of 2")

    def fake_launch_row_chunks(kernel, *args, **kwargs):
        launched.append(kernel)

    monkeypatch.setattr(idx_mod, "_launch_single_chunk", fake_launch_single_chunk)
    monkeypatch.setattr(idx_mod, "_launch_row_chunks", fake_launch_row_chunks)

    # First call: chunk-0 compile rejection logs a warning, caches width 3072, and runs masked fallback.
    with caplog.at_level(logging.WARNING, logger=idx_mod.__name__):
        res1 = idx_mod._rms_norm_indexed_scale_shift_impl(x, w, shift, scale, indices, 1e-6)
    assert res1 is out_buf
    assert 3072 in idx_mod._NPU_MASKLESS_UNSUPPORTED_SIZES
    assert any("falling back to masked kernel" in rec.message for rec in caplog.records)
    assert launched == [
        (idx_mod._rms_norm_indexed_scale_shift_maskless_kernel, 0, rows),
        idx_mod._rms_norm_indexed_scale_shift_kernel,
    ]

    # Second call: bypasses maskless directly to the masked kernel with zero exception overhead.
    launched.clear()
    res2 = idx_mod._rms_norm_indexed_scale_shift_impl(x, w, shift, scale, indices, 1e-6)
    assert res2 is out_buf
    assert launched == [idx_mod._rms_norm_indexed_scale_shift_kernel]


def test_npu_maskless_multichunk_later_chunk_error_does_not_retry_inplace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-chunk in-place ops never re-run chunk 0 when a subsequent chunk fails."""
    monkeypatch.delenv("VLLM_OMNI_NPU_MOD_MASKLESS", raising=False)
    monkeypatch.setattr(idx_mod, "_NPU_MASKLESS_UNSUPPORTED_SIZES", set())

    rows = idx_mod._MAX_1D_GRID_SIZE + 8
    hidden_size = 16
    x_raw = torch.zeros(rows, hidden_size, dtype=torch.bfloat16)
    x = _FakeNpuTensor(x_raw)
    shift = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16))
    scale = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16))
    indices = _FakeNpuTensor(torch.zeros(rows, dtype=torch.int64))

    seen_offsets: list[int] = []
    masked_called = False

    def fake_launch_single_chunk(kernel, chunk_rows, row_offset, *args, **kwargs):
        seen_offsets.append(row_offset)
        if row_offset == 0:
            x_raw[:1].add_(1.0)
            return
        raise ValueError("arange2 must be a power of 2")

    def fake_launch_row_chunks(kernel, *args, **kwargs):
        nonlocal masked_called
        masked_called = True

    monkeypatch.setattr(idx_mod, "_launch_single_chunk", fake_launch_single_chunk)
    monkeypatch.setattr(idx_mod, "_launch_row_chunks", fake_launch_row_chunks)

    with pytest.raises(ValueError, match="power of 2"):
        idx_mod.indexed_scale_shift_(x, shift, scale, indices)

    assert seen_offsets == [0, idx_mod._MAX_1D_GRID_SIZE]
    assert masked_called is False
    assert hidden_size not in idx_mod._NPU_MASKLESS_UNSUPPORTED_SIZES
    assert float(x_raw[0, 0]) == 1.0


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: RuntimeError("NPU device error"),
        lambda: MemoryError("host OOM"),
    ],
    ids=["npu-runtime-error", "memory-error"],
)
def test_npu_maskless_non_compile_errors_propagate(
    monkeypatch: pytest.MonkeyPatch,
    exc_factory,
) -> None:
    """Verify non-compile errors on chunk 0 are never swallowed or blacklisted."""
    monkeypatch.delenv("VLLM_OMNI_NPU_MOD_MASKLESS", raising=False)
    monkeypatch.setattr(idx_mod, "_NPU_MASKLESS_UNSUPPORTED_SIZES", set())

    rows, hidden_size = 4, 3072
    x = _FakeNpuTensor(torch.zeros(rows, hidden_size, dtype=torch.bfloat16))
    w = _FakeNpuTensor(torch.ones(hidden_size, dtype=torch.bfloat16))
    shift = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16))
    scale = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16))
    indices = _FakeNpuTensor(torch.zeros(rows, dtype=torch.int64))
    out_buf = _FakeNpuTensor(torch.empty(rows, hidden_size, dtype=torch.bfloat16))

    monkeypatch.setattr(torch, "empty_like", lambda _t: out_buf)

    masked_called = False

    def fake_launch_single_chunk(kernel, chunk_rows, row_offset, *args, **kwargs):
        raise exc_factory()

    def fake_launch_row_chunks(kernel, *args, **kwargs):
        nonlocal masked_called
        masked_called = True

    monkeypatch.setattr(idx_mod, "_launch_single_chunk", fake_launch_single_chunk)
    monkeypatch.setattr(idx_mod, "_launch_row_chunks", fake_launch_row_chunks)

    exc_type = type(exc_factory())
    with pytest.raises(exc_type):
        idx_mod._rms_norm_indexed_scale_shift_impl(x, w, shift, scale, indices, 1e-6)

    assert masked_called is False
    assert hidden_size not in idx_mod._NPU_MASKLESS_UNSUPPORTED_SIZES


def test_npu_triton_rope96_opt_in_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify VLLM_OMNI_NPU_TRITON_QK_ROPE defaults to off and _npu_qk_norm_rope keeps torch_npu."""
    monkeypatch.setattr(fused, "HAS_TRITON", True)
    monkeypatch.setattr(fused, "_NPU_TRITON_ROPE96_UNSUPPORTED", False)

    monkeypatch.delenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", raising=False)
    assert fused._npu_triton_rope96_enabled() is False

    for disabled_val in ("", "0", "false", "False", "no", "off"):
        monkeypatch.setenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", disabled_val)
        assert fused._npu_triton_rope96_enabled() is False

    for enabled_val in ("1", "2", "true"):
        monkeypatch.setenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", enabled_val)
        assert fused._npu_triton_rope96_enabled() is True

    # With env unset, _npu_qk_norm_rope uses torch_npu primitives directly.
    monkeypatch.delenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", raising=False)
    calls = _install_fake_torch_npu(monkeypatch)
    monkeypatch.setattr(
        fused,
        "npu_fused_rms_norm_rope_single",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected Triton path")),
    )
    q = _FakeNpuTensor(torch.randn(8, 8, 128, dtype=torch.bfloat16))
    k = _FakeNpuTensor(torch.randn(8, 8, 128, dtype=torch.bfloat16))
    qw = _FakeNpuTensor(torch.randn(128, dtype=torch.bfloat16))
    kw = _FakeNpuTensor(torch.randn(128, dtype=torch.bfloat16))
    rope = _FakeNpuTensor(torch.randn(8, 96, dtype=torch.bfloat16))

    q_out, k_out = fused._npu_qk_norm_rope(q, k, qw, kw, rope, 1e-5, 96)
    assert q_out.shape == (8, 8, 128) and k_out.shape == (8, 8, 128)
    assert calls == {"rms_norm": 2, "rotary_mul": 2}


@pytest.mark.parametrize(
    ("heads", "use_wire", "kernel_attr"),
    [
        (8, False, "_npu_rms_norm_rope96_3chunk48_bt_kernel"),
        (28, True, "_npu_rms_norm_rope96_to_wire_2shard_bt_kernel"),
        (16, True, "_npu_rms_norm_rope96_to_wire_nshard_bt_kernel"),
    ],
    ids=["non-wire", "wire-2shard", "wire-nshard"],
)
def test_npu_triton_rope96_compile_error_falls_back_to_torch_npu(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    heads: int,
    use_wire: bool,
    kernel_attr: str,
) -> None:
    """Verify Triton RoPE96 compile rejections log once, disable Triton, and fall back to torch_npu."""
    monkeypatch.setenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", "2")
    monkeypatch.delenv("VLLM_OMNI_NPU_TRITON_QK_ROPE_WIRE_MODE", raising=False)
    monkeypatch.setattr(fused, "HAS_TRITON", True)
    monkeypatch.setattr(fused, "_NPU_TRITON_ROPE96_UNSUPPORTED", False)

    calls = _install_fake_torch_npu(monkeypatch)
    triton_attempts = 0

    class _FailingKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                nonlocal triton_attempts
                triton_attempts += 1
                raise ValueError("arange must be a power of 2")

            return _launch

    monkeypatch.setattr(fused, kernel_attr, _FailingKernel(), raising=False)

    orig_empty = torch.empty

    def fake_empty(shape, *, dtype=None, device=None, **kwargs):
        if device is _FakeNpuTensor.device:
            return _FakeNpuTensor(orig_empty(shape, dtype=dtype))
        return orig_empty(shape, dtype=dtype, device=device, **kwargs)

    monkeypatch.setattr(torch, "empty", fake_empty)

    tokens, head_dim, rotary_dim, n_shards = 12, 128, 96, 2
    torch.manual_seed(3)
    x_raw = torch.randn(tokens, heads, head_dim, dtype=torch.bfloat16)
    w_raw = torch.randn(head_dim, dtype=torch.bfloat16)
    rope_raw = torch.randn(tokens, rotary_dim, dtype=torch.bfloat16)
    ref = fused.npu_fused_rms_norm_rope_single(x_raw, w_raw, rope_raw, 1e-5, rotary_dim=rotary_dim)
    calls["rms_norm"] = 0
    calls["rotary_mul"] = 0

    x = _FakeNpuTensor(x_raw)
    w = _FakeNpuTensor(w_raw)
    rope = _FakeNpuTensor(rope_raw)
    wire = (
        _FakeNpuTensor(torch.empty((n_shards, tokens, heads // n_shards, head_dim), dtype=torch.bfloat16))
        if use_wire
        else None
    )

    with caplog.at_level(logging.WARNING, logger=fused.__name__):
        out = fused.npu_fused_rms_norm_rope_single(x, w, rope, 1e-5, rotary_dim=rotary_dim, out_ulysses=wire)

    assert triton_attempts == 1
    assert fused._NPU_TRITON_ROPE96_UNSUPPORTED is True
    assert fused._npu_triton_rope96_enabled() is False
    assert any("falling back to torch_npu primitives" in rec.message for rec in caplog.records)
    assert calls == {"rms_norm": 1, "rotary_mul": 1}

    if use_wire:
        assert out is wire
        expected_wire = ref.view(tokens, n_shards, heads // n_shards, head_dim).permute(1, 0, 2, 3)
        assert torch.equal(wire._t, expected_wire)
    else:
        assert torch.equal(out, ref)

    # Subsequent call skips Triton completely and uses torch_npu directly.
    out2 = fused.npu_fused_rms_norm_rope_single(x, w, rope, 1e-5, rotary_dim=rotary_dim, out_ulysses=wire)
    assert triton_attempts == 1
    assert calls == {"rms_norm": 2, "rotary_mul": 2}
    if use_wire:
        assert out2 is wire
    else:
        assert torch.equal(out2, ref)


def test_npu_triton_rope96_non_compile_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify non-compile Triton RoPE96 runtime errors propagate without disabling Triton."""
    monkeypatch.setenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", "2")
    monkeypatch.setattr(fused, "HAS_TRITON", True)
    monkeypatch.setattr(fused, "_NPU_TRITON_ROPE96_UNSUPPORTED", False)

    calls = _install_fake_torch_npu(monkeypatch)

    class _RuntimeErrorKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                raise RuntimeError("NPU device error")

            return _launch

    monkeypatch.setattr(fused, "_npu_rms_norm_rope96_to_wire_2shard_bt_kernel", _RuntimeErrorKernel(), raising=False)

    tokens, heads, head_dim, rotary_dim = 12, 28, 128, 96
    x = _FakeNpuTensor(torch.randn(tokens, heads, head_dim, dtype=torch.bfloat16))
    w = _FakeNpuTensor(torch.randn(head_dim, dtype=torch.bfloat16))
    rope = _FakeNpuTensor(torch.randn(tokens, rotary_dim, dtype=torch.bfloat16))
    wire = _FakeNpuTensor(torch.empty((2, tokens, 14, head_dim), dtype=torch.bfloat16))

    with pytest.raises(RuntimeError, match="NPU device error"):
        fused.npu_fused_rms_norm_rope_single(x, w, rope, 1e-5, rotary_dim=rotary_dim, out_ulysses=wire)

    assert fused._NPU_TRITON_ROPE96_UNSUPPORTED is False
    assert calls == {"rms_norm": 0, "rotary_mul": 0}

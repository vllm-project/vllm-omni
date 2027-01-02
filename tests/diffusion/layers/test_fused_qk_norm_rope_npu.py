# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import logging
import sys
import types
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_HEAD_DIM = 128
_ROTARY_DIM = 96
_EPS = 1e-5
_HEAD_COUNTS = (4, 2, 2)


def _reference(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = _ROTARY_DIM // 2

    def apply(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x = F.rms_norm(x, (_HEAD_DIM,), weight, _EPS)
        cos = rope_table[..., :half].unsqueeze(1)
        sin = rope_table[..., half:].unsqueeze(1)
        return torch.cat(
            (
                x[..., :half] * cos - x[..., half:_ROTARY_DIM] * sin,
                x[..., half:_ROTARY_DIM] * cos + x[..., :half] * sin,
                x[..., _ROTARY_DIM:],
            ),
            dim=-1,
        )

    return apply(q, q_weight), apply(k, k_weight)


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(7)
    tokens, heads = 11, 4
    q = torch.randn(tokens, heads, _HEAD_DIM, dtype=torch.bfloat16)
    k = torch.randn(tokens, heads, _HEAD_DIM, dtype=torch.bfloat16)
    q_weight = torch.randn(_HEAD_DIM, dtype=torch.bfloat16)
    k_weight = torch.randn(_HEAD_DIM, dtype=torch.bfloat16)
    freqs = torch.randn(tokens, _ROTARY_DIM // 2)
    rope_table = torch.cat((torch.cos(freqs), torch.sin(freqs)), dim=-1).to(torch.bfloat16)
    return q, k, q_weight, k_weight, rope_table


def _packed_inputs(device: str = "cpu"):
    q, k, q_weight, k_weight, rope_table = (tensor.to(device) for tensor in _inputs())
    k = k[:, : _HEAD_COUNTS[1]]
    v = -k
    qkv = torch.cat((q, k, v), dim=1).flatten(1)
    return qkv, q_weight, k_weight, rope_table


def _run_packed(qkv, q_weight, k_weight, rope_table, eps=_EPS):
    from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qkv_split_norm_rope

    return fused_qkv_split_norm_rope(
        qkv,
        q_weight,
        k_weight,
        rope_table,
        eps,
        num_heads=_HEAD_COUNTS[0],
        num_kv_heads=_HEAD_COUNTS[1],
        head_dim=q_weight.shape[0],
    )


@pytest.mark.cpu
def test_npu_qk_norm_rope_uses_torch_npu_fused_primitives_without_mindiesd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    calls: dict[str, int] = {"rms_norm": 0, "rotary_mul": 0}

    def npu_rms_norm(x: torch.Tensor, gamma: torch.Tensor, epsilon: float):
        calls["rms_norm"] += 1
        return (F.rms_norm(x, (_HEAD_DIM,), gamma, epsilon),)

    def npu_rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        calls["rotary_mul"] += 1
        assert x.shape[-1] == _ROTARY_DIM
        assert cos.shape == (1, x.shape[1], 1, _ROTARY_DIM)
        assert sin.shape == cos.shape
        half = _ROTARY_DIM // 2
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
        types.SimpleNamespace(npu_rms_norm=npu_rms_norm, npu_rotary_mul=npu_rotary_mul),
    )
    q, k, q_weight, k_weight, rope_table = _inputs()

    actual_q, actual_k = fused._npu_qk_norm_rope(
        q,
        k,
        q_weight,
        k_weight,
        rope_table,
        _EPS,
        _ROTARY_DIM,
    )
    expected_q, expected_k = _reference(q, k, q_weight, k_weight, rope_table)

    assert calls == {"rms_norm": 2, "rotary_mul": 2}
    torch.testing.assert_close(actual_q, expected_q, atol=0, rtol=0)
    torch.testing.assert_close(actual_k, expected_k, atol=0, rtol=0)


@pytest.mark.cpu
def test_npu_qk_norm_rope_ignores_installed_mindiesd(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the #4042 contract: MindIE-SD stays unused even when importable.

    The NPU path always composes torch_npu's own fused primitives; a
    mindiesd install must never route ``_npu_apply_rope_table`` back to
    ``mindiesd.rotary_position_embedding``.
    """
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    calls: dict[str, int] = {"rms_norm": 0, "rotary_mul": 0, "mindiesd_rope": 0}

    def npu_rms_norm(x: torch.Tensor, gamma: torch.Tensor, epsilon: float):
        calls["rms_norm"] += 1
        return (F.rms_norm(x, (_HEAD_DIM,), gamma, epsilon),)

    def npu_rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        calls["rotary_mul"] += 1
        assert x.shape[-1] == _ROTARY_DIM
        assert cos.shape == (1, x.shape[1], 1, _ROTARY_DIM)
        assert sin.shape == cos.shape
        half = _ROTARY_DIM // 2
        return torch.cat(
            (
                x[..., :half] * cos[..., :half] - x[..., half:] * sin[..., :half],
                x[..., half:] * cos[..., half:] + x[..., :half] * sin[..., half:],
            ),
            dim=-1,
        )

    def rotary_position_embedding(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, **kwargs):
        calls["mindiesd_rope"] += 1
        return x

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        types.SimpleNamespace(npu_rms_norm=npu_rms_norm, npu_rotary_mul=npu_rotary_mul),
    )
    monkeypatch.setitem(
        sys.modules,
        "mindiesd",
        types.SimpleNamespace(rotary_position_embedding=rotary_position_embedding),
    )
    q, k, q_weight, k_weight, rope_table = _inputs()

    actual_q, actual_k = fused._npu_qk_norm_rope(
        q,
        k,
        q_weight,
        k_weight,
        rope_table,
        _EPS,
        _ROTARY_DIM,
    )
    expected_q, expected_k = _reference(q, k, q_weight, k_weight, rope_table)

    assert calls == {"rms_norm": 2, "rotary_mul": 2, "mindiesd_rope": 0}
    torch.testing.assert_close(actual_q, expected_q, atol=0, rtol=0)
    torch.testing.assert_close(actual_k, expected_k, atol=0, rtol=0)


@pytest.mark.cpu
def test_npu_eagle_receives_original_packed_qkv(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    qkv, expected_q_weight, expected_k_weight, rope_table = _packed_inputs()
    packed = qkv.unflatten(-1, (sum(_HEAD_COUNTS), _HEAD_DIM))
    q, k, v = packed.split(_HEAD_COUNTS, dim=1)
    outputs = (q.neg(), k.neg(), v.clone())
    eps = 1e-6

    def eagle(
        qkv, q_weight, k_weight, rope_cos, rope_sin, split_sizes, norm_type, rope_mode, rotary_dim, epsilon, output_bnsd
    ):
        assert qkv.data_ptr() == packed.data_ptr()
        torch.testing.assert_close(qkv, packed, check_stride=True)
        assert q_weight is expected_q_weight and k_weight is expected_k_weight
        cos, sin = rope_table.chunk(2, dim=-1)
        torch.testing.assert_close(rope_cos, cos)
        torch.testing.assert_close(rope_sin, sin)
        assert rope_cos.is_contiguous() and rope_sin.is_contiguous()
        assert tuple(split_sizes) == _HEAD_COUNTS
        assert (norm_type, rope_mode, rotary_dim, epsilon, output_bnsd) == (3, 1, _ROTARY_DIM, eps, False)
        return outputs

    monkeypatch.setattr(fused.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(fused, "fused_qk_norm_rope", Mock(side_effect=AssertionError("unexpected fallback")))
    monkeypatch.setitem(sys.modules, "mindiesd.fused_ops", types.SimpleNamespace(eagle_split_norm_rope_concat=eagle))

    q_out, k_out, v_out, q_raw, k_raw = _run_packed(qkv, expected_q_weight, expected_k_weight, rope_table, eps)

    assert q_out is outputs[0] and k_out is outputs[1] and v_out is outputs[2]
    assert q_raw is None and k_raw is None


@pytest.mark.cpu
@pytest.mark.parametrize("is_npu", [True, False], ids=["npu-without-eagle", "non-npu-with-eagle"])
def test_packed_qkv_fallback(monkeypatch: pytest.MonkeyPatch, is_npu: bool) -> None:
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    qkv, q_weight, k_weight, rope_table = _packed_inputs()
    q, k, v = qkv.unflatten(-1, (sum(_HEAD_COUNTS), _HEAD_DIM)).split(_HEAD_COUNTS, dim=1)
    monkeypatch.setattr(fused.current_omni_platform, "is_npu", lambda: is_npu)
    eagle = Mock(side_effect=AssertionError("unexpected Eagle invocation"))
    module = None if is_npu else types.SimpleNamespace(eagle_split_norm_rope_concat=eagle)
    monkeypatch.setitem(sys.modules, "mindiesd.fused_ops", module)

    q_out, k_out, v_out, q_raw, k_raw = _run_packed(qkv, q_weight, k_weight, rope_table)

    expected_q, expected_k = _reference(q, k, q_weight, k_weight, rope_table)
    torch.testing.assert_close(q_out, expected_q, atol=0, rtol=0)
    torch.testing.assert_close(k_out, expected_k, atol=0, rtol=0)
    torch.testing.assert_close(v_out, v, atol=0, rtol=0)
    assert q_raw is not None and k_raw is not None
    assert q_raw.data_ptr() == qkv.data_ptr()
    torch.testing.assert_close(q_raw, q, atol=0, rtol=0)
    torch.testing.assert_close(k_raw, k, atol=0, rtol=0)


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_fused_qk_norm_rope_npu_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the split-Q/K entry point with real torch_npu primitives."""
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    q, k, q_weight, k_weight, rope_table = (tensor.to("npu") for tensor in _inputs())
    calls = 0
    original_npu_impl = fused._npu_qk_norm_rope

    def capture_npu_impl(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_npu_impl(*args, **kwargs)

    monkeypatch.setattr(fused, "_npu_qk_norm_rope", capture_npu_impl)
    actual_q, actual_k = fused.fused_qk_norm_rope(
        q,
        k,
        q_weight,
        k_weight,
        rope_table,
        _EPS,
        head_dim=_HEAD_DIM,
        rotary_dim=_ROTARY_DIM,
    )
    expected_q, expected_k = _reference(q, k, q_weight, k_weight, rope_table)

    assert calls == 1
    torch.testing.assert_close(actual_q, expected_q, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual_k, expected_k, atol=2e-2, rtol=2e-2)


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_packed_qkv_eagle_npu_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    torch_npu = pytest.importorskip("torch_npu")
    from vllm_ascend.device.hardware import AscendDeviceType, device_type_from_runtime_soc

    if device_type_from_runtime_soc(torch_npu.npu.get_soc_version()) is AscendDeviceType.A3:
        pytest.skip("MindIE-SD EagleSplitNormRopeConcat is not registered for ascend910_93 (A3)")

    ops = pytest.importorskip("mindiesd.fused_ops")
    if not hasattr(ops, "eagle_split_norm_rope_concat"):
        pytest.skip("MindIE-SD Eagle is unavailable")
    eagle = Mock(wraps=ops.eagle_split_norm_rope_concat)
    monkeypatch.setattr(ops, "eagle_split_norm_rope_concat", eagle)
    qkv, q_weight, k_weight, rope_table = _packed_inputs("npu")
    q, k, v = qkv.unflatten(-1, (sum(_HEAD_COUNTS), _HEAD_DIM)).split(_HEAD_COUNTS, dim=1)

    q_out, k_out, v_out, q_raw, k_raw = _run_packed(qkv, q_weight, k_weight, rope_table)

    eagle.assert_called_once()
    expected_q, expected_k = _reference(q, k, q_weight, k_weight, rope_table)
    torch.testing.assert_close(q_out, expected_q, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_out, expected_k, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v_out, v, atol=0, rtol=0)
    assert q_raw is None and k_raw is None


@pytest.mark.parametrize(("tokens", "partitions"), [(9440, 4), (4720, 8)])
@hardware_test(res={"npu": "A5"}, num_cards=1)
def test_eagle_head_partitions_match_ulysses_send_buffer(tokens, partitions):
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    if not fused.supports_eagle_head_partitions():
        pytest.skip("MindIE-SD does not support head-partitioned Eagle outputs")

    heads = 56
    generator = torch.Generator().manual_seed(42)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, generator=generator).to("npu")

    args = (
        sample(tokens, 3 * heads * _HEAD_DIM),
        sample(_HEAD_DIM),
        sample(_HEAD_DIM),
        sample(tokens, _ROTARY_DIM),
        _EPS,
    )
    kwargs = dict(num_heads=heads, num_kv_heads=heads, head_dim=_HEAD_DIM)
    original = fused.fused_qkv_split_norm_rope(*args, **kwargs)
    grouped = fused.fused_qkv_split_norm_rope(*args, **kwargs, num_head_partitions=partitions)
    for snd, send in zip(original[:3], grouped[:3], strict=True):
        expected = snd.view(tokens, partitions, heads // partitions, _HEAD_DIM).transpose(0, 1).contiguous()
        assert send.is_contiguous()
        assert torch.equal(send.view(torch.int16), expected.view(torch.int16))


class _FakeNpuDevice:
    type = "npu"


class _FakeNpuTensor:
    is_cpu = False
    device = _FakeNpuDevice()

    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    def __getitem__(self, item):
        return self._tensor[item]

    def squeeze(self, *args, **kwargs):
        return _FakeNpuTensor(self._tensor.squeeze(*args, **kwargs))

    def __getattr__(self, name: str):
        return getattr(self._tensor, name)


def _install_fake_torch_npu(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    half = _ROTARY_DIM // 2
    calls = {"rms_norm": 0, "rotary_mul": 0}

    def fake_rms_norm(x: torch.Tensor, gamma: torch.Tensor, epsilon: float):
        calls["rms_norm"] += 1
        x_t = x._tensor if isinstance(x, _FakeNpuTensor) else x
        g_t = gamma._tensor if isinstance(gamma, _FakeNpuTensor) else gamma
        return (F.rms_norm(x_t, (_HEAD_DIM,), g_t, epsilon),)

    def fake_rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        calls["rotary_mul"] += 1
        x_t = x._tensor if isinstance(x, _FakeNpuTensor) else x
        c_t = cos._tensor if isinstance(cos, _FakeNpuTensor) else cos
        s_t = sin._tensor if isinstance(sin, _FakeNpuTensor) else sin
        return torch.cat(
            (
                x_t[..., :half] * c_t[..., :half] - x_t[..., half:] * s_t[..., :half],
                x_t[..., half:] * c_t[..., half:] + x_t[..., :half] * s_t[..., half:],
            ),
            dim=-1,
        )

    fake_torch_npu = types.ModuleType("torch_npu")
    setattr(fake_torch_npu, "npu_rms_norm", fake_rms_norm)
    setattr(fake_torch_npu, "npu_rotary_mul", fake_rotary_mul)
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)
    return calls


def _patch_fake_npu_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_empty = torch.empty

    def fake_empty(shape, *, dtype=None, device=None, **kwargs):
        if device is _FakeNpuTensor.device:
            return _FakeNpuTensor(orig_empty(shape, dtype=dtype))
        return orig_empty(shape, dtype=dtype, device=device, **kwargs)

    monkeypatch.setattr(torch, "empty", fake_empty)


@pytest.mark.cpu
def test_npu_triton_rope96_opt_in_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    monkeypatch.setattr(fused, "HAS_TRITON", True)
    monkeypatch.delenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", raising=False)
    assert fused._npu_triton_rope96_enabled() is False

    for disabled_val in ("", "0", "false", "False", "no", "off", " off "):
        monkeypatch.setenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", disabled_val)
        assert fused._npu_triton_rope96_enabled() is False

    for enabled_val in ("1", "true", "True", "yes", "on", " TRUE "):
        monkeypatch.setenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", enabled_val)
        assert fused._npu_triton_rope96_enabled() is True

    monkeypatch.setattr(fused, "HAS_TRITON", False)
    monkeypatch.setenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", "1")
    assert fused._npu_triton_rope96_enabled() is False

    monkeypatch.setattr(fused, "HAS_TRITON", True)
    monkeypatch.delenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", raising=False)
    calls = _install_fake_torch_npu(monkeypatch)
    monkeypatch.setattr(
        fused,
        "npu_fused_rms_norm_rope_single",
        Mock(side_effect=AssertionError("unexpected Triton path")),
    )
    q = _FakeNpuTensor(torch.randn(8, 8, _HEAD_DIM, dtype=torch.bfloat16))
    k = _FakeNpuTensor(torch.randn(8, 8, _HEAD_DIM, dtype=torch.bfloat16))
    qw = _FakeNpuTensor(torch.randn(_HEAD_DIM, dtype=torch.bfloat16))
    kw = _FakeNpuTensor(torch.randn(_HEAD_DIM, dtype=torch.bfloat16))
    rope = _FakeNpuTensor(torch.randn(8, _ROTARY_DIM, dtype=torch.bfloat16))

    q_out, k_out = fused._npu_qk_norm_rope(q, k, qw, kw, rope, _EPS, _ROTARY_DIM)
    assert q_out.shape == (8, 8, _HEAD_DIM) and k_out.shape == (8, 8, _HEAD_DIM)
    assert calls == {"rms_norm": 2, "rotary_mul": 2}


def _torch_oom_type(monkeypatch: pytest.MonkeyPatch) -> type[Exception]:
    oom_cls = getattr(torch, "OutOfMemoryError", None)
    if isinstance(oom_cls, type) and issubclass(oom_cls, Exception):
        return oom_cls

    class _FakeOutOfMemoryError(RuntimeError):
        pass

    monkeypatch.setattr(torch, "OutOfMemoryError", _FakeOutOfMemoryError, raising=False)
    return _FakeOutOfMemoryError


@pytest.mark.cpu
def test_select_npu_rope96_head_block() -> None:
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    expected = {
        1: (1, True),
        3: (4, True),
        4: (4, False),
        8: (8, False),
        12: (16, True),
        14: (14, False),
        16: (16, False),
        24: (32, True),
        28: (28, False),
        32: (32, False),
        40: (64, True),
        56: (56, False),
        64: (32, False),
        70: (64, True),
        84: (28, False),
        112: (56, False),
    }
    for heads, pair in expected.items():
        assert fused._select_npu_rope96_head_block(heads) == pair


@pytest.mark.cpu
def test_is_triton_compile_rejection_classifier(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    class _FakeCompilationError(Exception):
        pass

    class _FakeCompileTimeAssertionError(Exception):
        pass

    class _FakeOutOfResourcesError(Exception):
        pass

    class _FakeInterpreterError(Exception):
        pass

    compiler_errors = types.ModuleType("triton.compiler.errors")
    setattr(compiler_errors, "CompilationError", _FakeCompilationError)
    setattr(compiler_errors, "CompileTimeAssertionFailure", _FakeCompileTimeAssertionError)
    runtime_errors = types.ModuleType("triton.runtime.errors")
    setattr(runtime_errors, "OutOfResources", _FakeOutOfResourcesError)
    setattr(runtime_errors, "InterpreterError", _FakeInterpreterError)
    monkeypatch.setitem(sys.modules, "triton.compiler.errors", compiler_errors)
    monkeypatch.setitem(sys.modules, "triton.runtime.errors", runtime_errors)

    for exc in (
        _FakeCompilationError("unsupported op"),
        _FakeCompileTimeAssertionError("assert failed"),
        _FakeOutOfResourcesError("shared memory exceeded"),
        _FakeInterpreterError("interpreter failure"),
        ValueError("arange's range must be a power of 2"),
        ValueError("range must be power of two"),
        RuntimeError("tt.make_range requires power-of-2"),
    ):
        assert fused._is_triton_compile_rejection(exc) is True

    oom_cls = _torch_oom_type(monkeypatch)
    for non_compile_exc in (
        MemoryError("power of 2"),
        oom_cls("power of 2"),
        RuntimeError("NPU device error"),
        RuntimeError("triton runtime ACL launch failure"),
        RuntimeError("mlir runtime error"),
        ValueError("arange out of bounds"),
        ZeroDivisionError("power of 2"),
    ):
        assert fused._is_triton_compile_rejection(non_compile_exc) is False


@pytest.mark.cpu
def test_npu_triton_rope96_compile_error_falls_back_to_torch_npu(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    monkeypatch.setenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", "1")
    monkeypatch.setattr(fused, "HAS_TRITON", True)
    monkeypatch.setattr(fused, "_NPU_TRITON_ROPE96_UNSUPPORTED_SHAPES", set())

    calls = _install_fake_torch_npu(monkeypatch)
    attempted_shapes: list[tuple[int, bool]] = []

    class _SelectiveFailingKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                shape_key = (kwargs["bh"], kwargs["has_h_mask"])
                attempted_shapes.append(shape_key)
                if shape_key == (8, False):
                    raise ValueError("arange's range must be a power of 2")

            return _launch

    monkeypatch.setattr(fused, "_npu_rms_norm_rope96_3chunk48_bt_kernel", _SelectiveFailingKernel(), raising=False)
    _patch_fake_npu_empty(monkeypatch)

    tokens, heads = 12, 8
    torch.manual_seed(3)
    x_raw = torch.randn(tokens, heads, _HEAD_DIM, dtype=torch.bfloat16)
    w_raw = torch.randn(_HEAD_DIM, dtype=torch.bfloat16)
    rope_raw = torch.randn(tokens, _ROTARY_DIM, dtype=torch.bfloat16)
    ref = fused.npu_fused_rms_norm_rope_single(x_raw, w_raw, rope_raw, _EPS, rotary_dim=_ROTARY_DIM)
    calls["rms_norm"] = 0
    calls["rotary_mul"] = 0

    x = _FakeNpuTensor(x_raw)
    w = _FakeNpuTensor(w_raw)
    rope = _FakeNpuTensor(rope_raw)

    with caplog.at_level(logging.WARNING, logger=fused.__name__):
        out = fused.npu_fused_rms_norm_rope_single(x, w, rope, _EPS, rotary_dim=_ROTARY_DIM)

    assert attempted_shapes == [(8, False)]
    assert fused._NPU_TRITON_ROPE96_UNSUPPORTED_SHAPES == {(8, False)}
    assert any("falling back to torch_npu primitives" in rec.message for rec in caplog.records)
    assert calls == {"rms_norm": 1, "rotary_mul": 1}
    assert torch.equal(out, ref)

    out2 = fused.npu_fused_rms_norm_rope_single(x, w, rope, _EPS, rotary_dim=_ROTARY_DIM)
    assert attempted_shapes == [(8, False)]
    assert calls == {"rms_norm": 2, "rotary_mul": 2}
    assert torch.equal(out2, ref)

    x_other = _FakeNpuTensor(torch.randn(tokens, 12, _HEAD_DIM, dtype=torch.bfloat16))
    out_other = fused.npu_fused_rms_norm_rope_single(x_other, w, rope, _EPS, rotary_dim=_ROTARY_DIM)
    assert out_other.shape == (tokens, 12, _HEAD_DIM)
    assert attempted_shapes == [(8, False), (16, True)]
    assert fused._NPU_TRITON_ROPE96_UNSUPPORTED_SHAPES == {(8, False)}
    assert calls == {"rms_norm": 2, "rotary_mul": 2}


@pytest.mark.cpu
def test_npu_triton_rope96_later_chunk_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    monkeypatch.setenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", "1")
    monkeypatch.setattr(fused, "HAS_TRITON", True)
    monkeypatch.setattr(fused, "_NPU_ROPE96_MAX_GRID_T", 2)
    monkeypatch.setattr(fused, "_NPU_TRITON_ROPE96_UNSUPPORTED_SHAPES", set())

    calls = _install_fake_torch_npu(monkeypatch)
    seen_offsets: list[int] = []

    class _TailFailingKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                tok_off = args[5]
                seen_offsets.append(tok_off)
                if tok_off > 0:
                    raise ValueError("arange's range must be a power of 2")

            return _launch

    monkeypatch.setattr(fused, "_npu_rms_norm_rope96_3chunk48_bt_kernel", _TailFailingKernel(), raising=False)
    _patch_fake_npu_empty(monkeypatch)

    x = _FakeNpuTensor(torch.randn(12, 8, _HEAD_DIM, dtype=torch.bfloat16))
    w = _FakeNpuTensor(torch.randn(_HEAD_DIM, dtype=torch.bfloat16))
    rope = _FakeNpuTensor(torch.randn(12, _ROTARY_DIM, dtype=torch.bfloat16))

    with pytest.raises(ValueError, match="power of 2"):
        fused.npu_fused_rms_norm_rope_single(x, w, rope, _EPS, rotary_dim=_ROTARY_DIM)

    assert seen_offsets == [0, 8]
    assert not fused._NPU_TRITON_ROPE96_UNSUPPORTED_SHAPES
    assert calls == {"rms_norm": 0, "rotary_mul": 0}


@pytest.mark.cpu
@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("NPU device error"),
        RuntimeError("triton runtime ACL launch failure"),
        RuntimeError("mlir runtime error"),
        ValueError("arange out of bounds"),
        MemoryError("host OOM"),
        "torch-oom",
    ],
    ids=["npu-runtime", "triton-acl", "mlir-runtime", "arange-value", "memory-error", "torch-oom"],
)
def test_npu_triton_rope96_non_compile_error_propagates(
    monkeypatch: pytest.MonkeyPatch,
    exc: BaseException | str,
) -> None:
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    monkeypatch.setenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", "1")
    monkeypatch.setattr(fused, "HAS_TRITON", True)
    monkeypatch.setattr(fused, "_NPU_TRITON_ROPE96_UNSUPPORTED_SHAPES", set())

    raised: BaseException = (
        _torch_oom_type(monkeypatch)("NPU out of memory (power of 2)") if isinstance(exc, str) else exc
    )
    calls = _install_fake_torch_npu(monkeypatch)

    class _RuntimeErrorKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                raise raised

            return _launch

    monkeypatch.setattr(fused, "_npu_rms_norm_rope96_3chunk48_bt_kernel", _RuntimeErrorKernel(), raising=False)
    _patch_fake_npu_empty(monkeypatch)

    x = _FakeNpuTensor(torch.randn(12, 28, _HEAD_DIM, dtype=torch.bfloat16))
    w = _FakeNpuTensor(torch.randn(_HEAD_DIM, dtype=torch.bfloat16))
    rope = _FakeNpuTensor(torch.randn(12, _ROTARY_DIM, dtype=torch.bfloat16))

    with pytest.raises(type(raised)):
        fused.npu_fused_rms_norm_rope_single(x, w, rope, _EPS, rotary_dim=_ROTARY_DIM)

    assert not fused._NPU_TRITON_ROPE96_UNSUPPORTED_SHAPES
    assert calls == {"rms_norm": 0, "rotary_mul": 0}


@hardware_test(res={"npu": "A3"}, num_cards=1)
@pytest.mark.parametrize("heads", [4, 12, 28, 56])
def test_fused_qk_norm_rope_npu_triton_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    heads: int,
) -> None:
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    monkeypatch.setenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", "1")
    monkeypatch.setattr(fused, "_NPU_TRITON_ROPE96_UNSUPPORTED_SHAPES", set())

    torch.manual_seed(11 + heads)
    tokens = 17
    q = torch.randn(tokens, heads, _HEAD_DIM, dtype=torch.bfloat16, device="npu")
    k = torch.randn(tokens, heads, _HEAD_DIM, dtype=torch.bfloat16, device="npu")
    q_weight = torch.randn(_HEAD_DIM, dtype=torch.bfloat16, device="npu")
    k_weight = torch.randn(_HEAD_DIM, dtype=torch.bfloat16, device="npu")
    freqs = torch.randn(tokens, _ROTARY_DIM // 2, device="npu")
    rope_table = torch.cat((torch.cos(freqs), torch.sin(freqs)), dim=-1).to(torch.bfloat16)

    actual_q, actual_k = fused.fused_qk_norm_rope(
        q,
        k,
        q_weight,
        k_weight,
        rope_table,
        _EPS,
        head_dim=_HEAD_DIM,
        rotary_dim=_ROTARY_DIM,
    )
    expected_q, expected_k = _reference(q, k, q_weight, k_weight, rope_table)

    assert not fused._NPU_TRITON_ROPE96_UNSUPPORTED_SHAPES
    torch.testing.assert_close(actual_q, expected_q, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual_k, expected_k, atol=2e-2, rtol=2e-2)

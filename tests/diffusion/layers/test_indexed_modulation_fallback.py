# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for PyTorch reference fallback in indexed_modulation."""

import sys
import types
from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch

from vllm_omni.diffusion.layers import indexed_modulation as im

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_EPS = 1e-6


@dataclass(frozen=True)
class _StubDevice:
    """Typed device stand-in for backends rejected by ``torch.device`` on CPU builds."""

    type: str
    index: int = 0


class _FakeOmniOps:
    """Typed stand-in for ``torch.ops.vllm_omni`` indexed modulation custom ops."""

    def __init__(
        self,
        *,
        indexed_gate: Callable[..., torch.Tensor],
        rms_norm_indexed_scale_shift: Callable[..., torch.Tensor],
        indexed_gate_rms_norm_scale_shift: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        self.indexed_gate = indexed_gate
        self.rms_norm_indexed_scale_shift = rms_norm_indexed_scale_shift
        self.indexed_gate_rms_norm_scale_shift = indexed_gate_rms_norm_scale_shift


class _DeviceStubTensor(torch.Tensor):
    """CPU-backed tensor reporting a custom ``device.type`` for dispatch tests."""

    _stub_device: _StubDevice

    @staticmethod
    def __new__(cls, data: torch.Tensor, device_type: str) -> "_DeviceStubTensor":
        obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
        obj._stub_device = _StubDevice(type=device_type, index=0)
        return obj

    @property
    def device(self):  # type: ignore[override]
        return self._stub_device

    @property
    def is_cpu(self) -> bool:
        return self._stub_device.type == "cpu"

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        def _unwrap(value):
            if isinstance(value, cls):
                return value.as_subclass(torch.Tensor)
            if isinstance(value, tuple):
                return tuple(_unwrap(v) for v in value)
            if isinstance(value, list):
                return [_unwrap(v) for v in value]
            return value

        unwrapped_args = _unwrap(args)
        unwrapped_kwargs = {k: _unwrap(v) for k, v in (kwargs or {}).items()}
        return func(*unwrapped_args, **unwrapped_kwargs)


def _sample_inputs(rows: int, hidden: int, dtype: torch.dtype):
    generator = torch.Generator().manual_seed(17)
    x = torch.randn(rows, hidden, generator=generator, dtype=dtype)
    residual = torch.randn(rows, hidden, generator=generator, dtype=dtype)
    branch = torch.randn(rows, hidden, generator=generator, dtype=dtype)
    weight = torch.randn(hidden, generator=generator, dtype=dtype)
    shift = torch.randn(4, hidden, generator=generator, dtype=dtype)
    scale = torch.randn(4, hidden, generator=generator, dtype=dtype)
    gate = torch.randn(4, hidden, generator=generator, dtype=dtype)
    indices = torch.arange(rows, dtype=torch.int64) % 4
    return x, residual, branch, weight, shift, scale, gate, indices


def _forbid_triton(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*args, **kwargs):
        raise AssertionError("Triton kernel must not be invoked on fallback or MindIE-SD path")

    monkeypatch.setattr(im, "_launch_row_chunks", _fail)
    monkeypatch.setattr(im.triton, "next_power_of_2", _fail, raising=False)
    monkeypatch.setattr(im.triton, "cdiv", _fail, raising=False)


def _forbid_triton_and_custom_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*args, **kwargs):
        raise AssertionError("Triton kernel or custom op must not be invoked on fallback path")

    _forbid_triton(monkeypatch)
    monkeypatch.setattr(
        im.torch.ops,
        "vllm_omni",
        _FakeOmniOps(
            indexed_gate=_fail,
            rms_norm_indexed_scale_shift=_fail,
            indexed_gate_rms_norm_scale_shift=_fail,
        ),
    )


@pytest.mark.parametrize(
    ("has_triton", "device_type", "expected"),
    [
        (False, "cpu", True),
        (False, "cuda", True),
        (False, "xpu", True),
        (False, "npu", True),
        (False, "musa", True),
        (False, "privateuseone", True),
        (False, "meta", True),
        (True, "cpu", True),
        (True, "privateuseone", True),
        (True, "meta", True),
        (True, "cuda", False),
        (True, "xpu", False),
        (True, "npu", False),
        (True, "musa", False),
    ],
)
def test_use_pytorch_reference_matrix(monkeypatch, has_triton, device_type, expected):
    monkeypatch.setattr(im, "HAS_TRITON", has_triton)
    tensor = _DeviceStubTensor(torch.zeros(2, 4), device_type)
    assert im._use_pytorch_reference(tensor) is expected


@pytest.mark.parametrize(
    ("has_triton", "device_type"),
    [
        (False, "cuda"),
        (False, "xpu"),
        (False, "musa"),
        (True, "privateuseone"),
        (False, "privateuseone"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows", [0, 7])
def test_all_wrappers_fall_back_to_reference_without_triton_calls(monkeypatch, has_triton, device_type, dtype, rows):
    monkeypatch.setattr(im, "HAS_TRITON", has_triton)
    monkeypatch.setattr(im.current_omni_platform, "is_npu", lambda: False)
    _forbid_triton_and_custom_ops(monkeypatch)

    x, residual, branch, weight, shift, scale, gate, indices = _sample_inputs(rows, 16, dtype)
    expected_scale_shift = im.indexed_scale_shift_(x.clone(), shift, scale, indices)
    expected_gate = im.indexed_gate(x, gate, branch, indices)
    expected_rms = im.rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, _EPS)
    expected_res, expected_mod = im.indexed_gate_rms_norm_scale_shift(
        residual, gate, branch, weight, shift, scale, indices, _EPS
    )

    stub_x = _DeviceStubTensor(x.clone(), device_type)
    stub_x_ref = _DeviceStubTensor(x.clone(), device_type)
    stub_residual = _DeviceStubTensor(residual.clone(), device_type)
    stub_branch = _DeviceStubTensor(branch.clone(), device_type)
    stub_weight = _DeviceStubTensor(weight.clone(), device_type)
    stub_shift = _DeviceStubTensor(shift.clone(), device_type)
    stub_scale = _DeviceStubTensor(scale.clone(), device_type)
    stub_gate = _DeviceStubTensor(gate.clone(), device_type)
    stub_indices = _DeviceStubTensor(indices.clone(), device_type)

    actual_scale_shift = im.indexed_scale_shift_(stub_x, stub_shift, stub_scale, stub_indices)
    assert actual_scale_shift is stub_x
    assert torch.equal(actual_scale_shift, expected_scale_shift)

    actual_gate = im.indexed_gate(stub_x_ref, stub_gate, stub_branch, stub_indices)
    assert torch.equal(actual_gate, expected_gate)
    assert torch.equal(im._indexed_gate_impl(stub_x_ref, stub_gate, stub_branch, stub_indices), expected_gate)

    actual_rms = im.rms_norm_indexed_scale_shift(stub_x_ref, stub_weight, stub_shift, stub_scale, stub_indices, _EPS)
    assert torch.equal(actual_rms, expected_rms)
    assert torch.equal(
        im._rms_norm_indexed_scale_shift_impl(stub_x_ref, stub_weight, stub_shift, stub_scale, stub_indices, _EPS),
        expected_rms,
    )

    actual_res, actual_mod = im.indexed_gate_rms_norm_scale_shift(
        stub_residual, stub_gate, stub_branch, stub_weight, stub_shift, stub_scale, stub_indices, _EPS
    )
    assert torch.equal(actual_res, expected_res)
    assert torch.equal(actual_mod, expected_mod)
    impl_res, impl_mod = im._indexed_gate_rms_norm_scale_shift_impl(
        stub_residual, stub_gate, stub_branch, stub_weight, stub_shift, stub_scale, stub_indices, _EPS
    )
    assert torch.equal(impl_res, expected_res)
    assert torch.equal(impl_mod, expected_mod)


@pytest.mark.parametrize("has_triton", [False, True])
def test_meta_tensors_use_pytorch_reference_without_triton(monkeypatch, has_triton):
    monkeypatch.setattr(im, "HAS_TRITON", has_triton)
    monkeypatch.setattr(im.current_omni_platform, "is_npu", lambda: False)
    _forbid_triton_and_custom_ops(monkeypatch)

    x = torch.empty(5, 16, device="meta", dtype=torch.bfloat16)
    residual = torch.empty_like(x)
    branch = torch.empty_like(x)
    weight = torch.empty(16, device="meta", dtype=torch.bfloat16)
    shift = torch.empty(4, 16, device="meta", dtype=torch.bfloat16)
    scale = torch.empty_like(shift)
    gate = torch.empty_like(shift)
    indices = torch.empty(5, device="meta", dtype=torch.int64)

    out_ss = im.indexed_scale_shift_(x, shift, scale, indices)
    assert out_ss is x
    assert out_ss.device.type == "meta" and out_ss.shape == (5, 16)

    out_gate = im.indexed_gate(x, gate, branch, indices)
    assert out_gate.device.type == "meta" and out_gate.shape == (5, 16) and out_gate.dtype == torch.bfloat16

    out_rms = im.rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, _EPS)
    assert out_rms.device.type == "meta" and out_rms.shape == (5, 16) and out_rms.dtype == torch.bfloat16

    out_res, out_mod = im.indexed_gate_rms_norm_scale_shift(residual, gate, branch, weight, shift, scale, indices, _EPS)
    assert out_res.device.type == "meta" and out_res.shape == (5, 16) and out_res.dtype == torch.bfloat16
    assert out_mod.device.type == "meta" and out_mod.shape == (5, 16) and out_mod.dtype == torch.bfloat16


@pytest.mark.parametrize("device_type", ["cuda", "xpu", "npu", "musa"])
def test_triton_devices_keep_kernel_and_custom_op_dispatch(monkeypatch, device_type):
    monkeypatch.setattr(im, "HAS_TRITON", True)
    launches: list[tuple[str, int]] = []
    op_calls: list[str] = []

    def _record_launch(kernel, rows, dev_type, *args, **kwargs):
        launches.append((dev_type, rows))

    def _record_gate(*args: torch.Tensor) -> torch.Tensor:
        op_calls.append("indexed_gate")
        return args[0]

    def _record_rms(*args) -> torch.Tensor:
        op_calls.append("rms_norm_indexed_scale_shift")
        return args[0]

    def _record_fused(*args) -> tuple[torch.Tensor, torch.Tensor]:
        op_calls.append("indexed_gate_rms_norm_scale_shift")
        return args[0], args[0]

    monkeypatch.setattr(im, "_launch_row_chunks", _record_launch)
    monkeypatch.setattr(im.triton, "next_power_of_2", lambda _n: 16, raising=False)
    monkeypatch.setattr(
        im.torch.ops,
        "vllm_omni",
        _FakeOmniOps(
            indexed_gate=_record_gate,
            rms_norm_indexed_scale_shift=_record_rms,
            indexed_gate_rms_norm_scale_shift=_record_fused,
        ),
    )

    x, residual, branch, weight, shift, scale, gate, indices = (
        _DeviceStubTensor(t, device_type) for t in _sample_inputs(3, 16, torch.bfloat16)
    )
    im.indexed_scale_shift_(x, shift, scale, indices)
    im.indexed_gate(x, gate, branch, indices)
    im.rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, _EPS)
    im.indexed_gate_rms_norm_scale_shift(residual, gate, branch, weight, shift, scale, indices, _EPS)

    assert launches == [(device_type, 3)]
    assert op_calls == [
        "indexed_gate",
        "rms_norm_indexed_scale_shift",
        "indexed_gate_rms_norm_scale_shift",
    ]


def test_npu_mindiesd_dispatch_runs_when_triton_unavailable(monkeypatch):
    monkeypatch.setattr(im, "HAS_TRITON", False)
    monkeypatch.setattr(im.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(im.current_omni_platform, "get_device_name", lambda _index=0: "Ascend910B")
    _forbid_triton(monkeypatch)

    x, residual, branch, weight, shift, scale, gate, indices = (
        _DeviceStubTensor(t, "npu") for t in _sample_inputs(4, 16, torch.bfloat16)
    )
    gate_sentinel = torch.full((4, 16), 1.5, dtype=torch.bfloat16)
    rms_sentinel = torch.full((4, 16), 2.5, dtype=torch.bfloat16)
    fused_sentinels = (
        torch.full((4, 16), 3.5, dtype=torch.bfloat16),
        torch.full((4, 16), 4.5, dtype=torch.bfloat16),
    )
    mindiesd_calls: list[str] = []
    op_calls: list[str] = []

    def _mindiesd_indexed_gate(*args):
        mindiesd_calls.append("indexed_gate")
        return gate_sentinel

    def _mindiesd_rms_norm(*args):
        mindiesd_calls.append("rms_norm_indexed_scale_shift")
        return rms_sentinel

    def _mindiesd_fused(*args, **kwargs):
        mindiesd_calls.append("eagle_indexed_gate_norm_modulate")
        assert kwargs["weight"] is weight
        assert kwargs["norm_type"] == 0
        assert kwargs["epsilon"] == _EPS
        return fused_sentinels

    mindiesd_pkg = types.ModuleType("mindiesd")
    mindiesd_layers = types.ModuleType("mindiesd.layers")
    mindiesd_index_mod = types.ModuleType("mindiesd.layers.index_modulation")
    mindiesd_fused_ops = types.ModuleType("mindiesd.fused_ops")
    setattr(mindiesd_index_mod, "indexed_gate", _mindiesd_indexed_gate)
    setattr(mindiesd_index_mod, "rms_norm_indexed_scale_shift", _mindiesd_rms_norm)
    setattr(mindiesd_fused_ops, "eagle_indexed_gate_norm_modulate", _mindiesd_fused)
    monkeypatch.setitem(sys.modules, "mindiesd", mindiesd_pkg)
    monkeypatch.setitem(sys.modules, "mindiesd.layers", mindiesd_layers)
    monkeypatch.setitem(sys.modules, "mindiesd.layers.index_modulation", mindiesd_index_mod)
    monkeypatch.setitem(sys.modules, "mindiesd.fused_ops", mindiesd_fused_ops)

    def _op_gate(*args):
        op_calls.append("indexed_gate")
        return im._indexed_gate_impl(*args)

    def _op_rms(*args):
        op_calls.append("rms_norm_indexed_scale_shift")
        return im._rms_norm_indexed_scale_shift_impl(*args)

    def _op_fused(*args):
        op_calls.append("indexed_gate_rms_norm_scale_shift")
        return im._indexed_gate_rms_norm_scale_shift_impl(*args)

    monkeypatch.setattr(
        im.torch.ops,
        "vllm_omni",
        _FakeOmniOps(
            indexed_gate=_op_gate,
            rms_norm_indexed_scale_shift=_op_rms,
            indexed_gate_rms_norm_scale_shift=_op_fused,
        ),
    )

    assert im.indexed_gate(x, gate, branch, indices) is gate_sentinel
    assert im.rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, _EPS) is rms_sentinel
    assert (
        im.indexed_gate_rms_norm_scale_shift(residual, gate, branch, weight, shift, scale, indices, _EPS)
        is fused_sentinels
    )
    assert op_calls == [
        "indexed_gate",
        "rms_norm_indexed_scale_shift",
        "indexed_gate_rms_norm_scale_shift",
    ]
    assert mindiesd_calls == [
        "indexed_gate",
        "rms_norm_indexed_scale_shift",
        "eagle_indexed_gate_norm_modulate",
    ]


def test_npu_falls_back_to_reference_when_mindiesd_and_triton_unavailable(monkeypatch):
    monkeypatch.setattr(im, "HAS_TRITON", False)
    monkeypatch.setattr(im.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(im.current_omni_platform, "get_device_name", lambda _index=0: "Ascend910B")
    _forbid_triton(monkeypatch)
    for mod_name in ("mindiesd", "mindiesd.layers", "mindiesd.layers.index_modulation", "mindiesd.fused_ops"):
        monkeypatch.setitem(sys.modules, mod_name, None)

    x, residual, branch, weight, shift, scale, gate, indices = _sample_inputs(5, 16, torch.bfloat16)
    expected_scale_shift = im.indexed_scale_shift_(x.clone(), shift, scale, indices)
    expected_gate = im.indexed_gate(x, gate, branch, indices)
    expected_rms = im.rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, _EPS)
    expected_res, expected_mod = im.indexed_gate_rms_norm_scale_shift(
        residual, gate, branch, weight, shift, scale, indices, _EPS
    )

    stub_x = _DeviceStubTensor(x.clone(), "npu")
    stub_x_ref = _DeviceStubTensor(x.clone(), "npu")
    stub_residual = _DeviceStubTensor(residual.clone(), "npu")
    stub_branch = _DeviceStubTensor(branch.clone(), "npu")
    stub_weight = _DeviceStubTensor(weight.clone(), "npu")
    stub_shift = _DeviceStubTensor(shift.clone(), "npu")
    stub_scale = _DeviceStubTensor(scale.clone(), "npu")
    stub_gate = _DeviceStubTensor(gate.clone(), "npu")
    stub_indices = _DeviceStubTensor(indices.clone(), "npu")

    assert torch.equal(im.indexed_scale_shift_(stub_x, stub_shift, stub_scale, stub_indices), expected_scale_shift)
    assert torch.equal(im._indexed_gate_impl(stub_x_ref, stub_gate, stub_branch, stub_indices), expected_gate)
    assert torch.equal(
        im._rms_norm_indexed_scale_shift_impl(stub_x_ref, stub_weight, stub_shift, stub_scale, stub_indices, _EPS),
        expected_rms,
    )
    res_out, mod_out = im._indexed_gate_rms_norm_scale_shift_impl(
        stub_residual, stub_gate, stub_branch, stub_weight, stub_shift, stub_scale, stub_indices, _EPS
    )
    assert torch.equal(res_out, expected_res)
    assert torch.equal(mod_out, expected_mod)

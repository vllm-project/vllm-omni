# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import logging
import sys
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.helpers.device import DEVICE_MODULE, DEVICE_TYPE, NVIDIA_CUDA_OR_XPU
from tests.helpers.mark import hardware_marks, hardware_test
from vllm_omni.diffusion.layers import indexed_modulation
from vllm_omni.diffusion.layers.indexed_modulation import (
    _MAX_1D_GRID_SIZE,
    _indexed_gate_impl,
    _indexed_gate_rms_norm_scale_shift_impl,
    _iter_row_chunks,
    _launch_row_chunks,
    _rms_norm_indexed_scale_shift_impl,
    indexed_gate,
    indexed_gate_rms_norm_scale_shift,
    indexed_scale_shift_,
    rms_norm_indexed_scale_shift,
)
from vllm_omni.platforms import current_omni_platform

if current_omni_platform.is_npu() and find_spec("mindiesd") is not None:
    import mindiesd  # noqa: F401

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (0, []),
        (_MAX_1D_GRID_SIZE, [(0, _MAX_1D_GRID_SIZE)]),
        (_MAX_1D_GRID_SIZE + 1, [(0, _MAX_1D_GRID_SIZE), (_MAX_1D_GRID_SIZE, 1)]),
        (69888, [(0, _MAX_1D_GRID_SIZE), (_MAX_1D_GRID_SIZE, 4353)]),
    ],
)
def test_row_chunks_respect_ascend_grid_limit(rows, expected):
    assert list(_iter_row_chunks(rows)) == expected


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("device_type", "expected_grids_and_offsets"),
    [
        ("npu", [(_MAX_1D_GRID_SIZE, 0), (4353, _MAX_1D_GRID_SIZE)]),
        ("cuda", [(69888, 0)]),
    ],
)
def test_launch_row_chunks_is_npu_only(device_type, expected_grids_and_offsets):
    class RecordingKernel:
        def __init__(self):
            self.calls = []

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                self.calls.append((grid, args, kwargs))

            return launch

    kernel = RecordingKernel()
    first_arg = object()
    second_arg = object()

    _launch_row_chunks(kernel, 69888, device_type, first_arg, second_arg, block_n=16)

    assert kernel.calls == [
        ((grid,), (first_arg, second_arg, row_offset), {"block_n": 16})
        for grid, row_offset in expected_grids_and_offsets
    ]


@pytest.mark.cpu
def test_indexed_gate_empty_input_skips_mindiesd(monkeypatch):
    monkeypatch.setattr(current_omni_platform, "is_npu", Mock(return_value=True))
    x = torch.empty((0, 5376), device="meta", dtype=torch.bfloat16)
    other = torch.empty_like(x)
    gate = x.new_empty((1, x.shape[1]))
    indices = torch.empty(0, device=x.device, dtype=torch.int64)
    sdk_gate = Mock(return_value=x)
    monkeypatch.setitem(sys.modules, "mindiesd.layers.index_modulation", SimpleNamespace(indexed_gate=sdk_gate))

    output = _indexed_gate_impl(x, gate, other, indices)

    assert output.shape == x.shape
    assert output.dtype == x.dtype
    assert output.device == x.device
    sdk_gate.assert_not_called()


@pytest.mark.cpu
@pytest.mark.parametrize("fused_gate", [False, True], ids=["standalone", "fused"])
def test_rms_norm_empty_input_skips_mindiesd(monkeypatch, fused_gate):
    monkeypatch.setattr(current_omni_platform, "is_npu", Mock(return_value=True))
    monkeypatch.setattr(current_omni_platform, "get_device_name", Mock(return_value="Ascend910B"))
    x = torch.empty((0, 5376), device="meta", dtype=torch.bfloat16)
    table = x.new_empty((1, x.shape[1]))
    weight = x.new_empty((x.shape[1],))
    indices = x.new_empty((0,), dtype=torch.int64)

    outputs: tuple[torch.Tensor, ...]
    if fused_gate:
        sdk = Mock(return_value=(x, x))
        monkeypatch.setitem(sys.modules, "mindiesd.fused_ops", SimpleNamespace(eagle_indexed_gate_norm_modulate=sdk))
        residual, modulated = _indexed_gate_rms_norm_scale_shift_impl(x, table, x, weight, table, table, indices, 1e-5)
        outputs = (residual, modulated)
    else:
        sdk = Mock(return_value=x)
        monkeypatch.setitem(
            sys.modules, "mindiesd.layers.index_modulation", SimpleNamespace(rms_norm_indexed_scale_shift=sdk)
        )
        outputs = (_rms_norm_indexed_scale_shift_impl(x, weight, table, table, indices, 1e-5),)

    sdk.assert_not_called()
    for output in outputs:
        assert output is not x
        assert (output.shape, output.dtype, output.device) == (x.shape, x.dtype, x.device)


@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize(
    "device",
    [pytest.param("npu", marks=hardware_marks(res={"npu": "A3"}, num_cards=1))],
)
def test_modulation_wrappers_match_reference_above_grid_limit(device):
    rows = 69888
    hidden_size = 16
    num_conditions = 7
    eps = 1e-6
    dtype = torch.bfloat16

    torch.manual_seed(0)
    x = torch.randn(rows, hidden_size, dtype=dtype)
    residual = torch.randn_like(x)
    branch = torch.randn_like(x)
    weight = torch.randn(hidden_size, dtype=dtype)
    shift = torch.randn(num_conditions, hidden_size, dtype=dtype)
    scale = torch.randn_like(shift)
    gate = torch.randn_like(shift)
    indices = torch.arange(rows) % num_conditions

    indexed_shift = shift.index_select(0, indices)
    indexed_scale = scale.index_select(0, indices)
    indexed_gate_values = gate.index_select(0, indices)

    x_float = x.float()
    branch_float = branch.float()
    indexed_shift_float = indexed_shift.float()
    indexed_scale_float = indexed_scale.float()
    indexed_gate_float = indexed_gate_values.float()

    expected_scale_shift = (x_float * (1.0 + indexed_scale_float) + indexed_shift_float).to(dtype)
    expected_gate = (x_float + indexed_gate_float * branch_float).to(dtype)

    normalized = x_float
    normalized = normalized * torch.rsqrt(normalized.pow(2).mean(-1, keepdim=True) + eps)
    normalized = normalized * weight.float()
    expected_rms = (normalized * (1.0 + indexed_scale_float) + indexed_shift_float).to(dtype)

    updated_residual = residual.float() + indexed_gate_float * branch_float
    expected_residual = updated_residual.to(dtype)
    normalized_residual = updated_residual
    normalized_residual = normalized_residual * torch.rsqrt(normalized_residual.pow(2).mean(-1, keepdim=True) + eps)
    normalized_residual = normalized_residual * weight.float()
    expected_modulated = (normalized_residual * (1.0 + indexed_scale_float) + indexed_shift_float).to(dtype)

    npu_x = x.to(device)
    npu_residual = residual.to(device)
    npu_branch = branch.to(device)
    npu_weight = weight.to(device)
    npu_shift = shift.to(device)
    npu_scale = scale.to(device)
    npu_gate = gate.to(device)
    npu_indices = indices.to(device)

    actual_scale_shift = indexed_scale_shift_(npu_x.clone(), npu_shift, npu_scale, npu_indices)
    actual_gate = indexed_gate(npu_x, npu_gate, npu_branch, npu_indices)
    actual_rms = rms_norm_indexed_scale_shift(
        npu_x,
        npu_weight,
        npu_shift,
        npu_scale,
        npu_indices,
        eps,
    )
    actual_residual, actual_modulated = indexed_gate_rms_norm_scale_shift(
        npu_residual,
        npu_gate,
        npu_branch,
        npu_weight,
        npu_shift,
        npu_scale,
        npu_indices,
        eps,
    )

    for actual, expected in (
        (actual_scale_shift, expected_scale_shift),
        (actual_gate, expected_gate),
        (actual_rms, expected_rms),
        (actual_residual, expected_residual),
        (actual_modulated, expected_modulated),
    ):
        torch.testing.assert_close(actual.cpu(), expected, atol=2e-2, rtol=2e-2)


@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires Ascend NPU")
def test_indexed_gate_returns_mindiesd_output(mocker):
    sdk = pytest.importorskip("mindiesd.layers.index_modulation", exc_type=ImportError)
    sdk_gate = mocker.spy(sdk, "indexed_gate")
    device = current_omni_platform.get_torch_device()
    hidden_size = 5376
    x = torch.ones(3, hidden_size, device=device, dtype=torch.bfloat16)
    other = torch.full_like(x, 2)
    table = torch.zeros(2, 6 * hidden_size, device=device, dtype=x.dtype)
    gate = table.chunk(6, dim=-1)[-1]
    gate[0].fill_(0.5)
    gate[1].fill_(-1)
    indices = torch.tensor([1, 0, 1], device=device)

    actual = indexed_gate(x, gate, other, indices)

    sdk_gate.assert_called_once_with(x, gate, other, indices)
    assert actual is not x
    expected = torch.tensor([[-1], [2], [-1]], dtype=x.dtype).expand(3, hidden_size)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@hardware_test(res={"npu": "A2"}, num_cards=1)
@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize(("hidden_size", "expect_eagle"), [(5376, True), (7168, True), (8192, False)])
def test_indexed_gate_rms_norm_scale_shift_dispatches_eagle(mocker, hidden_size, expect_eagle):
    soc = current_omni_platform.get_device_name(torch.npu.current_device()).lower()
    if not soc.startswith(("ascend910b", "ascend950")):
        pytest.skip("Eagle indexed modulation requires Ascend A2 or A5")

    fused_ops = pytest.importorskip("mindiesd.fused_ops", exc_type=ImportError)
    sdk_eagle = mocker.spy(fused_ops, "eagle_indexed_gate_norm_modulate")
    triton_launch = mocker.spy(indexed_modulation, "_launch_row_chunks")
    device = current_omni_platform.get_torch_device()
    eps = 1e-5
    torch.manual_seed(0)
    residual = torch.randn(3, hidden_size, device=device, dtype=torch.bfloat16)
    branch = torch.randn_like(residual)
    weight = torch.randn(hidden_size, device=device, dtype=torch.bfloat16)
    table = torch.randn(2, 6 * hidden_size, device=device, dtype=torch.bfloat16)
    _, _, gate, shift, scale, _ = table.chunk(6, dim=-1)
    indices = torch.tensor([1, 0, 1], device=device, dtype=torch.int64)

    residual_out, modulated_out = indexed_gate_rms_norm_scale_shift(
        residual, gate, branch, weight, shift, scale, indices, eps
    )

    if expect_eagle:
        sdk_eagle.assert_called_once()
        assert sdk_eagle.call_args.kwargs == {"weight": weight, "norm_type": 0, "epsilon": eps}
        triton_launch.assert_not_called()
    else:
        sdk_eagle.assert_not_called()
        triton_launch.assert_called_once()
        assert triton_launch.call_args.args[0] is indexed_modulation._indexed_gate_rms_norm_scale_shift_kernel

    idx_cpu = indices.cpu()
    updated = residual.cpu().float() + gate.cpu().index_select(0, idx_cpu).float() * branch.cpu().float()
    expected_residual = updated.to(torch.bfloat16)
    normalized = (
        expected_residual.float()
        * torch.rsqrt(expected_residual.float().pow(2).mean(-1, keepdim=True) + eps)
        * weight.cpu().float()
    )
    expected_modulated = (
        normalized * (1.0 + scale.cpu().index_select(0, idx_cpu).float()) + shift.cpu().index_select(0, idx_cpu).float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(residual_out.cpu(), expected_residual, atol=0, rtol=0)
    torch.testing.assert_close(modulated_out.cpu(), expected_modulated, atol=2e-2, rtol=2e-2)


@hardware_test(res={"cuda": "L4", "rocm": "MI325", "xpu": "B60"}, num_cards=1)
@pytest.mark.skipif(not DEVICE_MODULE.is_available(), reason="GPU required")
@pytest.mark.skipif(not HAS_TRITON, reason="Triton required")
def test_fused_modulation_preserves_bf16_residual_boundary() -> None:
    torch.manual_seed(17)
    rows, hidden_size, conditions = 11, 3072, 4
    tensors = [
        torch.randn(rows, hidden_size, device=DEVICE_TYPE, dtype=torch.bfloat16),
        torch.randn(conditions, hidden_size, device=DEVICE_TYPE, dtype=torch.bfloat16),
        torch.randn(rows, hidden_size, device=DEVICE_TYPE, dtype=torch.bfloat16),
        torch.randn(hidden_size, device=DEVICE_TYPE, dtype=torch.bfloat16),
        torch.randn(conditions, hidden_size, device=DEVICE_TYPE, dtype=torch.bfloat16),
        torch.randn(conditions, hidden_size, device=DEVICE_TYPE, dtype=torch.bfloat16),
    ]
    residual, gate, branch, weight, shift, scale = tensors
    indices = torch.arange(rows, device=DEVICE_TYPE) % conditions
    eps = 1e-6

    residual_out, modulated_out = indexed_gate_rms_norm_scale_shift(
        residual,
        gate,
        branch,
        weight,
        shift,
        scale,
        indices,
        eps,
    )
    expected = rms_norm_indexed_scale_shift(
        residual_out,
        weight,
        shift,
        scale,
        indices,
        eps,
    )

    assert torch.equal(modulated_out, expected)


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "L4", "xpu": "B60"}, num_cards=1)
@hardware_test(res={"npu": "A2"}, num_cards=1)
@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(
    not (NVIDIA_CUDA_OR_XPU or current_omni_platform.is_npu()), reason="NVIDIA CUDA, XPU or NPU required"
)
@pytest.mark.skipif(not HAS_TRITON, reason="Triton required")
@pytest.mark.parametrize("fused_gate", [False, True])
def test_fused_modulation_keeps_fp32_affine_intermediates(fused_gate: bool) -> None:
    device = current_omni_platform.get_torch_device()
    rows, hidden_size = 2, 5376
    x = torch.ones(rows, hidden_size, device=device, dtype=torch.bfloat16)
    weight = torch.full((hidden_size,), 1.125, device=device, dtype=x.dtype)
    shift = torch.zeros(1, hidden_size, device=device, dtype=x.dtype)
    scale = torch.full_like(shift, 0.09375)
    indices = torch.zeros(rows, device=device, dtype=torch.int64)
    eps = 1e-6
    if fused_gate:
        residual, actual = indexed_gate_rms_norm_scale_shift(
            x, torch.zeros_like(shift), x, weight, shift, scale, indices, eps
        )
        assert torch.equal(residual, x)
    else:
        actual = rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, eps)

    # Without the RMS epsilon, 1.125 * 1.09375 = 1.23046875 is exactly
    # halfway between two BF16 values. FP32 normalization keeps the epsilon
    # and rounds down to 1.2265625. Premature BF16 rounding drops the epsilon
    # and instead rounds the tie up to 1.234375, changing every output row.
    assert torch.equal(actual, torch.full_like(x, 1.2265625))


class _FakeNpuDevice:
    def __init__(self, device_type: str = "npu", index: int | None = 0) -> None:
        self.type = device_type
        self.index = index

    def __str__(self) -> str:
        return f"{self.type}:{self.index}" if self.index is not None else self.type


class _FakeNpuTensor:
    is_cpu = False

    def __init__(self, tensor: torch.Tensor, device_index: int = 0) -> None:
        self._tensor = tensor
        self.device = _FakeNpuDevice("npu", device_index)

    def __getattr__(self, name: str):
        return getattr(self._tensor, name)


@pytest.mark.cpu
def test_npu_maskless_modulation_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_OMNI_NPU_MOD_MASKLESS", raising=False)
    monkeypatch.setattr(indexed_modulation, "_NPU_MASKLESS_UNSUPPORTED_KEYS", set())
    kernel_rms = indexed_modulation._rms_norm_indexed_scale_shift_kernel
    kernel_ss = indexed_modulation._indexed_scale_shift_kernel
    npu0 = _FakeNpuDevice("npu", 0)
    npu1 = _FakeNpuDevice("npu", 1)
    cpu_dev = torch.device("cpu")
    cuda_dev = torch.device("cuda:0")
    t_ok = torch.empty(4, 3584, dtype=torch.bfloat16)
    t_strided = t_ok.transpose(0, 1)

    assert indexed_modulation._npu_maskless_enabled(kernel_rms, npu0, torch.bfloat16, 3584, t_ok) is False

    for disabled_val in ("", "0", "false", "False", "no", "off", " 0 ", "invalid"):
        monkeypatch.setenv("VLLM_OMNI_NPU_MOD_MASKLESS", disabled_val)
        assert indexed_modulation._npu_maskless_enabled(kernel_rms, npu0, torch.bfloat16, 3584, t_ok) is False

    for enabled_val in ("1", "true", "True", "yes", "YES", "on", " ON "):
        monkeypatch.setenv("VLLM_OMNI_NPU_MOD_MASKLESS", enabled_val)
        assert indexed_modulation._npu_maskless_enabled(kernel_rms, npu0, torch.bfloat16, 3584, t_ok) is True

    monkeypatch.setenv("VLLM_OMNI_NPU_MOD_MASKLESS", "1")
    assert indexed_modulation._npu_maskless_enabled(kernel_rms, cpu_dev, torch.bfloat16, 3584, t_ok) is False
    assert indexed_modulation._npu_maskless_enabled(kernel_rms, cuda_dev, torch.bfloat16, 3584, t_ok) is False
    assert indexed_modulation._npu_maskless_enabled(kernel_rms, npu0, torch.bfloat16, 3584, t_ok, t_strided) is False
    assert indexed_modulation._npu_maskless_enabled(kernel_rms, npu0, torch.bfloat16, 0, t_ok) is False
    assert indexed_modulation._npu_maskless_enabled(kernel_rms, npu0, torch.bfloat16, 3585, t_ok) is False
    assert indexed_modulation._npu_maskless_enabled(kernel_rms, npu0, torch.bfloat16, 8208, t_ok) is False
    assert indexed_modulation._npu_maskless_enabled(kernel_rms, npu0, torch.bfloat16, 16, t_ok) is True
    assert indexed_modulation._npu_maskless_enabled(kernel_rms, npu0, torch.bfloat16, 8192, t_ok) is True

    blocked_key = indexed_modulation._npu_maskless_cache_key(kernel_rms, 3584, npu0, torch.bfloat16)
    indexed_modulation._NPU_MASKLESS_UNSUPPORTED_KEYS.add(blocked_key)
    assert indexed_modulation._npu_maskless_enabled(kernel_rms, npu0, torch.bfloat16, 3584, t_ok) is False
    assert indexed_modulation._npu_maskless_enabled(kernel_ss, npu0, torch.bfloat16, 3584, t_ok) is True
    assert indexed_modulation._npu_maskless_enabled(kernel_rms, npu1, torch.bfloat16, 3584, t_ok) is True
    assert indexed_modulation._npu_maskless_enabled(kernel_rms, npu0, torch.float16, 3584, t_ok) is True


@pytest.mark.cpu
def test_npu_maskless_respects_mindiesd_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_OMNI_NPU_MOD_MASKLESS", "1")
    monkeypatch.setattr(indexed_modulation, "_NPU_MASKLESS_UNSUPPORTED_KEYS", set())
    monkeypatch.setattr(current_omni_platform, "is_npu", Mock(return_value=True))
    monkeypatch.setattr(current_omni_platform, "get_device_name", Mock(return_value="Ascend910B"))

    rows, hidden_size = 4, 3584
    x = _FakeNpuTensor(torch.zeros(rows, hidden_size, dtype=torch.bfloat16))
    branch = _FakeNpuTensor(torch.zeros(rows, hidden_size, dtype=torch.bfloat16))
    weight = _FakeNpuTensor(torch.ones(hidden_size, dtype=torch.bfloat16))
    table = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16))
    indices = _FakeNpuTensor(torch.zeros(rows, dtype=torch.int64))

    sdk_gate = Mock(return_value=x)
    sdk_rms = Mock(return_value=x)
    sdk_eagle = Mock(return_value=(x, x))
    monkeypatch.setitem(
        sys.modules,
        "mindiesd.layers.index_modulation",
        SimpleNamespace(indexed_gate=sdk_gate, rms_norm_indexed_scale_shift=sdk_rms),
    )
    monkeypatch.setitem(
        sys.modules,
        "mindiesd.fused_ops",
        SimpleNamespace(eagle_indexed_gate_norm_modulate=sdk_eagle),
    )

    maskless_calls: list[object] = []

    def fake_try_launch(kernel, *_args, **_kwargs):
        maskless_calls.append(kernel)
        return True

    monkeypatch.setattr(indexed_modulation, "_try_launch_npu_maskless", fake_try_launch)

    assert _indexed_gate_impl(x, table, branch, indices) is x
    assert _rms_norm_indexed_scale_shift_impl(x, weight, table, table, indices, 1e-6) is x
    assert _indexed_gate_rms_norm_scale_shift_impl(x, table, branch, weight, table, table, indices, 1e-6) == (x, x)
    sdk_gate.assert_called_once()
    sdk_rms.assert_called_once()
    sdk_eagle.assert_called_once()
    assert maskless_calls == []

    assert indexed_scale_shift_(x, table, table, indices) is x
    assert maskless_calls == [indexed_modulation._indexed_scale_shift_kernel]


@pytest.mark.cpu
def test_npu_maskless_respects_tiled_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_OMNI_NPU_MOD_MASKLESS", "1")
    monkeypatch.setattr(indexed_modulation, "_NPU_MASKLESS_UNSUPPORTED_KEYS", set())
    monkeypatch.setitem(sys.modules, "mindiesd.fused_ops", None)
    monkeypatch.setattr(indexed_modulation, "_npu_tiled_soc_verified", Mock(return_value=True))

    tiled_calls: list[object] = []
    maskless_calls: list[object] = []

    def fake_launch_row_chunks(kernel, *_args, **_kwargs):
        tiled_calls.append(kernel)

    def fake_try_launch(kernel, *_args, **_kwargs):
        maskless_calls.append(kernel)
        return True

    monkeypatch.setattr(indexed_modulation, "_launch_row_chunks", fake_launch_row_chunks)
    monkeypatch.setattr(indexed_modulation, "_try_launch_npu_maskless", fake_try_launch)

    for hidden_size in (3 * indexed_modulation._NPU_TILED_BLOCK, 3584):
        rows = 4
        x = _FakeNpuTensor(torch.zeros(rows, hidden_size, dtype=torch.bfloat16))
        branch = _FakeNpuTensor(torch.zeros(rows, hidden_size, dtype=torch.bfloat16))
        weight = _FakeNpuTensor(torch.ones(hidden_size, dtype=torch.bfloat16))
        table = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16))
        indices = _FakeNpuTensor(torch.zeros(rows, dtype=torch.int64))
        monkeypatch.setattr(
            torch,
            "empty_like",
            lambda _t, r=rows, h=hidden_size: _FakeNpuTensor(torch.empty(r, h, dtype=torch.bfloat16)),
        )
        _indexed_gate_rms_norm_scale_shift_impl(x, table, branch, weight, table, table, indices, 1e-6)

    assert tiled_calls == [indexed_modulation._indexed_gate_rms_norm_scale_shift_npu_kernel]
    assert maskless_calls == [indexed_modulation._indexed_gate_rms_norm_scale_shift_kernel]


@pytest.mark.cpu
def test_npu_maskless_non_pow2_compile_error_falls_back_to_masked_kernel(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("VLLM_OMNI_NPU_MOD_MASKLESS", "1")
    monkeypatch.setattr(indexed_modulation, "_NPU_MASKLESS_UNSUPPORTED_KEYS", set())
    monkeypatch.setitem(sys.modules, "mindiesd.layers.index_modulation", None)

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
        launched.append((kernel, row_offset, chunk_rows, kwargs.get("block_n"), kwargs.get("use_mask")))
        raise ValueError("arange's range must be a power of 2")

    def fake_launch_row_chunks(kernel, *args, **kwargs):
        launched.append((kernel, kwargs.get("block_n"), kwargs.get("use_mask", True)))

    monkeypatch.setattr(indexed_modulation, "_launch_single_chunk", fake_launch_single_chunk)
    monkeypatch.setattr(indexed_modulation, "_launch_row_chunks", fake_launch_row_chunks)

    with caplog.at_level(logging.WARNING, logger=indexed_modulation.__name__):
        res1 = _rms_norm_indexed_scale_shift_impl(x, w, shift, scale, indices, 1e-6)
    assert res1 is out_buf
    expected_key = ("_rms_norm_indexed_scale_shift_kernel", 3072, "npu:0", torch.bfloat16)
    assert indexed_modulation._NPU_MASKLESS_UNSUPPORTED_KEYS == {expected_key}
    assert any("falling back to masked kernel" in rec.message for rec in caplog.records)
    assert launched == [
        (indexed_modulation._rms_norm_indexed_scale_shift_kernel, 0, rows, 3072, False),
        (indexed_modulation._rms_norm_indexed_scale_shift_kernel, 4096, True),
    ]

    launched.clear()
    res2 = _rms_norm_indexed_scale_shift_impl(x, w, shift, scale, indices, 1e-6)
    assert res2 is out_buf
    assert launched == [(indexed_modulation._rms_norm_indexed_scale_shift_kernel, 4096, True)]


@pytest.mark.cpu
def test_npu_maskless_out_of_resources_scoped_per_kernel_and_specialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeOutOfResourcesError(Exception):
        pass

    monkeypatch.setenv("VLLM_OMNI_NPU_MOD_MASKLESS", "1")
    monkeypatch.setattr(indexed_modulation, "_NPU_MASKLESS_UNSUPPORTED_KEYS", set())
    monkeypatch.setitem(sys.modules, "mindiesd.layers.index_modulation", None)
    monkeypatch.setitem(
        sys.modules,
        "triton.runtime.errors",
        SimpleNamespace(OutOfResources=_FakeOutOfResourcesError),
    )

    rows, hidden_size = 4, 3584
    x = _FakeNpuTensor(torch.zeros(rows, hidden_size, dtype=torch.bfloat16), device_index=0)
    w = _FakeNpuTensor(torch.ones(hidden_size, dtype=torch.bfloat16), device_index=0)
    shift = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16), device_index=0)
    scale = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16), device_index=0)
    indices = _FakeNpuTensor(torch.zeros(rows, dtype=torch.int64), device_index=0)

    monkeypatch.setattr(
        torch,
        "empty_like",
        lambda t: _FakeNpuTensor(torch.empty(t.shape, dtype=t.dtype), device_index=t.device.index),
    )

    maskless_launched: list[tuple[object, int | None, bool | None]] = []
    masked_launched: list[tuple[object, int | None]] = []

    def fake_launch_single_chunk(kernel, chunk_rows, row_offset, *args, **kwargs):
        if (
            kernel is indexed_modulation._rms_norm_indexed_scale_shift_kernel
            and str(args[1].device) == "npu:0"
            and args[1].dtype == torch.bfloat16
        ):
            raise _FakeOutOfResourcesError("out of ub memory")
        maskless_launched.append((kernel, kwargs.get("block_n"), kwargs.get("use_mask")))

    def fake_launch_row_chunks(kernel, *args, **kwargs):
        masked_launched.append((kernel, kwargs.get("block_n")))

    monkeypatch.setattr(indexed_modulation, "_launch_single_chunk", fake_launch_single_chunk)
    monkeypatch.setattr(indexed_modulation, "_launch_row_chunks", fake_launch_row_chunks)

    _rms_norm_indexed_scale_shift_impl(x, w, shift, scale, indices, 1e-6)
    expected_key = ("_rms_norm_indexed_scale_shift_kernel", hidden_size, "npu:0", torch.bfloat16)
    assert indexed_modulation._NPU_MASKLESS_UNSUPPORTED_KEYS == {expected_key}
    assert masked_launched == [(indexed_modulation._rms_norm_indexed_scale_shift_kernel, 4096)]
    assert maskless_launched == []

    indexed_scale_shift_(x, shift, scale, indices)
    assert maskless_launched == [(indexed_modulation._indexed_scale_shift_kernel, hidden_size, False)]
    assert masked_launched == [(indexed_modulation._rms_norm_indexed_scale_shift_kernel, 4096)]

    x_fp16 = _FakeNpuTensor(torch.zeros(rows, hidden_size, dtype=torch.float16), device_index=0)
    w_fp16 = _FakeNpuTensor(torch.ones(hidden_size, dtype=torch.float16), device_index=0)
    shift_fp16 = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.float16), device_index=0)
    scale_fp16 = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.float16), device_index=0)
    _rms_norm_indexed_scale_shift_impl(x_fp16, w_fp16, shift_fp16, scale_fp16, indices, 1e-6)

    x_npu1 = _FakeNpuTensor(torch.zeros(rows, hidden_size, dtype=torch.bfloat16), device_index=1)
    w_npu1 = _FakeNpuTensor(torch.ones(hidden_size, dtype=torch.bfloat16), device_index=1)
    shift_npu1 = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16), device_index=1)
    scale_npu1 = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16), device_index=1)
    indices_npu1 = _FakeNpuTensor(torch.zeros(rows, dtype=torch.int64), device_index=1)
    _rms_norm_indexed_scale_shift_impl(x_npu1, w_npu1, shift_npu1, scale_npu1, indices_npu1, 1e-6)

    assert maskless_launched == [
        (indexed_modulation._indexed_scale_shift_kernel, hidden_size, False),
        (indexed_modulation._rms_norm_indexed_scale_shift_kernel, hidden_size, False),
        (indexed_modulation._rms_norm_indexed_scale_shift_kernel, hidden_size, False),
    ]
    assert masked_launched == [(indexed_modulation._rms_norm_indexed_scale_shift_kernel, 4096)]


@pytest.mark.cpu
@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("device power of two check failed"),
        RuntimeError("unexpected power of two error"),
        RuntimeError("power of 2 alignment mismatch"),
    ],
    ids=["device-pow2", "unexpected-pow2", "numeric-pow2"],
)
def test_npu_maskless_inplace_chunk0_unrelated_pow2_runtime_error_does_not_fallback(
    monkeypatch: pytest.MonkeyPatch,
    exc: RuntimeError,
) -> None:
    monkeypatch.setenv("VLLM_OMNI_NPU_MOD_MASKLESS", "1")
    monkeypatch.setattr(indexed_modulation, "_NPU_MASKLESS_UNSUPPORTED_KEYS", set())

    rows, hidden_size = 4, 3584
    x = _FakeNpuTensor(torch.zeros(rows, hidden_size, dtype=torch.bfloat16))
    shift = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16))
    scale = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16))
    indices = _FakeNpuTensor(torch.zeros(rows, dtype=torch.int64))

    chunk_calls = 0
    masked_called = False

    def fake_launch_single_chunk(kernel, chunk_rows, row_offset, *args, **kwargs):
        nonlocal chunk_calls
        chunk_calls += 1
        raise exc

    def fake_launch_row_chunks(kernel, *args, **kwargs):
        nonlocal masked_called
        masked_called = True

    monkeypatch.setattr(indexed_modulation, "_launch_single_chunk", fake_launch_single_chunk)
    monkeypatch.setattr(indexed_modulation, "_launch_row_chunks", fake_launch_row_chunks)

    with pytest.raises(RuntimeError) as exc_info:
        indexed_scale_shift_(x, shift, scale, indices)

    assert exc_info.value is exc
    assert chunk_calls == 1
    assert masked_called is False
    assert indexed_modulation._NPU_MASKLESS_UNSUPPORTED_KEYS == set()


@pytest.mark.cpu
def test_npu_maskless_multichunk_later_chunk_error_does_not_retry_inplace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_OMNI_NPU_MOD_MASKLESS", "1")
    monkeypatch.setattr(indexed_modulation, "_NPU_MASKLESS_UNSUPPORTED_KEYS", set())

    rows = _MAX_1D_GRID_SIZE + 8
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
        raise ValueError("arange's range must be a power of 2")

    def fake_launch_row_chunks(kernel, *args, **kwargs):
        nonlocal masked_called
        masked_called = True

    monkeypatch.setattr(indexed_modulation, "_launch_single_chunk", fake_launch_single_chunk)
    monkeypatch.setattr(indexed_modulation, "_launch_row_chunks", fake_launch_row_chunks)

    with pytest.raises(ValueError, match="power of 2"):
        indexed_scale_shift_(x, shift, scale, indices)

    assert seen_offsets == [0, _MAX_1D_GRID_SIZE]
    assert masked_called is False
    assert indexed_modulation._NPU_MASKLESS_UNSUPPORTED_KEYS == set()
    assert float(x_raw[0, 0]) == 1.0


@pytest.mark.cpu
@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("NPU device error"),
        RuntimeError("triton runtime ACL launch failure"),
        RuntimeError("mlir runtime error"),
        RuntimeError("device power of two check failed"),
        ValueError("arange out of bounds"),
        MemoryError("host OOM"),
    ],
    ids=["npu-runtime", "triton-acl", "mlir-runtime", "bare-pow2", "arange-value", "memory-error"],
)
def test_npu_maskless_non_compile_errors_propagate(
    monkeypatch: pytest.MonkeyPatch,
    exc: BaseException,
) -> None:
    monkeypatch.setenv("VLLM_OMNI_NPU_MOD_MASKLESS", "1")
    monkeypatch.setattr(indexed_modulation, "_NPU_MASKLESS_UNSUPPORTED_KEYS", set())
    monkeypatch.setitem(sys.modules, "mindiesd.layers.index_modulation", None)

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
        raise exc

    def fake_launch_row_chunks(kernel, *args, **kwargs):
        nonlocal masked_called
        masked_called = True

    monkeypatch.setattr(indexed_modulation, "_launch_single_chunk", fake_launch_single_chunk)
    monkeypatch.setattr(indexed_modulation, "_launch_row_chunks", fake_launch_row_chunks)

    with pytest.raises(type(exc)):
        _rms_norm_indexed_scale_shift_impl(x, w, shift, scale, indices, 1e-6)

    assert masked_called is False
    assert indexed_modulation._NPU_MASKLESS_UNSUPPORTED_KEYS == set()


@pytest.mark.cpu
def test_is_triton_compile_rejection_classifier(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeCompilationError(Exception):
        pass

    class _FakeOutOfResourcesError(Exception):
        pass

    monkeypatch.setitem(
        sys.modules,
        "triton.compiler.errors",
        SimpleNamespace(CompilationError=_FakeCompilationError),
    )
    monkeypatch.setitem(
        sys.modules,
        "triton.runtime.errors",
        SimpleNamespace(OutOfResources=_FakeOutOfResourcesError),
    )

    assert indexed_modulation._is_triton_compile_rejection(_FakeCompilationError("failed")) is True
    assert indexed_modulation._is_triton_compile_rejection(_FakeOutOfResourcesError("out of ub")) is True
    assert indexed_modulation._is_triton_compile_rejection(ValueError("arange's range must be a power of 2")) is True
    assert indexed_modulation._is_triton_compile_rejection(TypeError("tl.arange range must be a power of two")) is True
    assert (
        indexed_modulation._is_triton_compile_rejection(RuntimeError("tt.make_range requires power-of-2 size")) is True
    )
    assert indexed_modulation._is_triton_compile_rejection(RuntimeError("make_range must be power-of-two")) is True

    assert indexed_modulation._is_triton_compile_rejection(MemoryError("host OOM")) is False
    oom_type = getattr(torch, "OutOfMemoryError", None)
    if oom_type is not None:
        assert indexed_modulation._is_triton_compile_rejection(oom_type("device OOM")) is False
    assert indexed_modulation._is_triton_compile_rejection(RuntimeError("device power of two check failed")) is False
    assert indexed_modulation._is_triton_compile_rejection(RuntimeError("unexpected power of 2 error")) is False
    assert indexed_modulation._is_triton_compile_rejection(TypeError("range must be power of two")) is False
    assert indexed_modulation._is_triton_compile_rejection(ValueError("power-of-two required")) is False
    assert indexed_modulation._is_triton_compile_rejection(RuntimeError("tt.make_range failed")) is False
    assert indexed_modulation._is_triton_compile_rejection(ValueError("arange out of bounds")) is False
    assert indexed_modulation._is_triton_compile_rejection(RuntimeError("NPU device error")) is False
    assert indexed_modulation._is_triton_compile_rejection(RuntimeError("triton ACL launch failure")) is False
    assert indexed_modulation._is_triton_compile_rejection(KeyError("arange power of 2")) is False


@hardware_test(res={"npu": "A3"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize("hidden_size", [3072, 3584, 5376])
def test_npu_maskless_modulation_matches_masked(
    monkeypatch: pytest.MonkeyPatch,
    mocker,
    hidden_size: int,
) -> None:
    monkeypatch.setitem(sys.modules, "mindiesd.layers.index_modulation", None)
    monkeypatch.setitem(sys.modules, "mindiesd.fused_ops", None)
    device = current_omni_platform.get_torch_device()
    rows, num_conditions, eps = 37, 5, 1e-6
    dtype = torch.bfloat16

    torch.manual_seed(hidden_size)
    x = torch.randn(rows, hidden_size, dtype=dtype, device=device)
    residual = torch.randn_like(x)
    branch = torch.randn_like(x)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)
    shift = torch.randn(num_conditions, hidden_size, dtype=dtype, device=device)
    scale = torch.randn_like(shift)
    gate = torch.randn_like(shift)
    indices = torch.arange(rows, device=device) % num_conditions

    monkeypatch.setattr(indexed_modulation, "_NPU_MASKLESS_UNSUPPORTED_KEYS", set())
    maskless_spy = mocker.spy(indexed_modulation, "_try_launch_npu_maskless")
    monkeypatch.setenv("VLLM_OMNI_NPU_MOD_MASKLESS", "1")
    maskless_scale_shift = indexed_scale_shift_(x.clone(), shift, scale, indices)
    maskless_gate = indexed_gate(x, gate, branch, indices)
    maskless_rms = rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, eps)
    maskless_res, maskless_mod = indexed_gate_rms_norm_scale_shift(
        residual, gate, branch, weight, shift, scale, indices, eps
    )
    is_tiled_width = hidden_size == 3 * indexed_modulation._NPU_TILED_BLOCK
    uses_tiled = is_tiled_width and indexed_modulation._npu_tiled_soc_verified(x.device)
    expected_maskless_calls = 3 if uses_tiled else 4
    assert maskless_spy.call_count == expected_maskless_calls
    assert indexed_modulation._NPU_MASKLESS_UNSUPPORTED_KEYS == set()

    monkeypatch.setenv("VLLM_OMNI_NPU_MOD_MASKLESS", "0")
    masked_scale_shift = indexed_scale_shift_(x.clone(), shift, scale, indices)
    masked_gate = indexed_gate(x, gate, branch, indices)
    masked_rms = rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, eps)
    masked_res, masked_mod = indexed_gate_rms_norm_scale_shift(
        residual, gate, branch, weight, shift, scale, indices, eps
    )

    assert torch.equal(maskless_scale_shift, masked_scale_shift)
    assert torch.equal(maskless_gate, masked_gate)
    assert torch.equal(maskless_res, masked_res)
    torch.testing.assert_close(maskless_rms, masked_rms, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(maskless_mod, masked_mod, atol=1e-2, rtol=1e-2)

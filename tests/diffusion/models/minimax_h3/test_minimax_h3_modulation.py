# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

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


class _CompactFakeNpuTensor(torch.Tensor):
    @property
    def is_cpu(self):
        return False

    @property
    def device(self):
        from types import SimpleNamespace

        return SimpleNamespace(type="npu", index=0)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "opt_in,part,expected",
    [
        (None, "Ascend910_9382", "tiled"),
        ("0", "Ascend910_9382", "tiled"),
        ("true", "Ascend910_9382", "tiled"),
        ("1", "Ascend910_9382", "compact"),
        ("1", "Ascend910C", "whole_row"),
    ],
)
def test_compact_dispatch_requires_explicit_opt_in_and_supported_part(monkeypatch, opt_in, part, expected):
    mod = indexed_modulation
    if opt_in is None:
        monkeypatch.delenv("VLLM_OMNI_NPU_COMPACT_MODULATION", raising=False)
    else:
        monkeypatch.setenv("VLLM_OMNI_NPU_COMPACT_MODULATION", opt_in)
    monkeypatch.setattr(mod, "_NPU_COMPACT_DISABLED", False)
    monkeypatch.setattr(mod, "_NPU_TILED_SOC_VERIFIED", {})
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda index: part), raising=False)
    monkeypatch.setattr(mod, "_supports_eagle_indexed_gate_norm_modulate", lambda *args: False)
    launch = Mock()
    monkeypatch.setattr(mod, "_launch_row_chunks", launch)
    x = torch.zeros(2, 5376, dtype=torch.bfloat16).as_subclass(_CompactFakeNpuTensor)
    indices = torch.zeros(2, dtype=torch.long).as_subclass(_CompactFakeNpuTensor)
    _indexed_gate_rms_norm_scale_shift_impl(x, x, x, x[0], x, x, indices, 1e-6)
    kernels = {
        "tiled": mod._indexed_gate_rms_norm_scale_shift_npu_kernel,
        "compact": mod._indexed_gate_rms_norm_scale_shift_compact_npu_kernel,
        "whole_row": mod._indexed_gate_rms_norm_scale_shift_kernel,
    }
    launch.assert_called_once()
    assert launch.call_args.args[0] is kernels[expected]


@pytest.mark.cpu
def test_compact_npu_guard_accepts_strided_chunk6_adaln_and_rejects_bad_layout(monkeypatch):
    from vllm_omni.diffusion.layers import indexed_modulation as mod

    monkeypatch.setenv("VLLM_OMNI_NPU_COMPACT_MODULATION", "1")
    monkeypatch.setattr(mod, "_NPU_COMPACT_DISABLED", False)
    monkeypatch.setattr(mod, "_npu_tiled_soc_verified", lambda device: True)
    h = 5376
    residual = torch.empty((4, h), dtype=torch.bfloat16).as_subclass(_CompactFakeNpuTensor)
    branch = torch.empty((4, h), dtype=torch.bfloat16).as_subclass(_CompactFakeNpuTensor)
    weight = torch.empty((h,), dtype=torch.bfloat16).as_subclass(_CompactFakeNpuTensor)
    adaln_packed = torch.empty((2, 6 * h), dtype=torch.bfloat16)
    _, _, gate, shift, scale, _ = (c.as_subclass(_CompactFakeNpuTensor) for c in adaln_packed.chunk(6, dim=-1))
    assert gate.stride(0) == 6 * h and gate.stride(1) == 1
    assert mod._can_use_npu_compact_gate_rms_mod(residual, gate, branch, weight, shift, scale, h)

    assert not mod._can_use_npu_compact_gate_rms_mod(residual, gate, branch, weight, shift, scale, 4096)
    fp32_res = torch.empty((4, h), dtype=torch.float32).as_subclass(_CompactFakeNpuTensor)
    assert not mod._can_use_npu_compact_gate_rms_mod(fp32_res, gate, branch, weight, shift, scale, h)
    non_unit_inner = torch.empty((h, 4), dtype=torch.bfloat16).t().as_subclass(_CompactFakeNpuTensor)
    assert not mod._can_use_npu_compact_gate_rms_mod(non_unit_inner, gate, branch, weight, shift, scale, h)
    monkeypatch.setattr(mod, "_npu_tiled_soc_verified", lambda device: False)
    assert not mod._can_use_npu_compact_gate_rms_mod(residual, gate, branch, weight, shift, scale, h)


@pytest.mark.cpu
def test_compact_npu_dispatch_and_launch_failure_fallback(monkeypatch):
    from vllm_omni.diffusion.layers import indexed_modulation as mod

    monkeypatch.setenv("VLLM_OMNI_NPU_COMPACT_MODULATION", "1")
    monkeypatch.setattr(mod, "_NPU_COMPACT_DISABLED", False)
    monkeypatch.setattr(mod, "_supports_eagle_indexed_gate_norm_modulate", lambda dev, h: False)
    monkeypatch.setattr(mod, "_npu_tiled_soc_verified", lambda dev: True)
    launched = []

    def fake_launch(kernel, rows, device_type, *args, **kwargs):
        launched.append((kernel, rows, device_type, args, kwargs))
        if kernel is mod._indexed_gate_rms_norm_scale_shift_compact_npu_kernel and len(launched) == 2:
            raise RuntimeError("simulated non-pow2 triton compile rejection")

    monkeypatch.setattr(mod, "_launch_row_chunks", fake_launch)
    h = 5376
    residual = torch.zeros((8, h), dtype=torch.bfloat16).as_subclass(_CompactFakeNpuTensor)
    branch = torch.zeros((8, h), dtype=torch.bfloat16).as_subclass(_CompactFakeNpuTensor)
    weight = torch.ones((h,), dtype=torch.bfloat16).as_subclass(_CompactFakeNpuTensor)
    adaln_packed = torch.zeros((2, 6 * h), dtype=torch.bfloat16)
    _, _, gate, shift, scale, _ = (c.as_subclass(_CompactFakeNpuTensor) for c in adaln_packed.chunk(6, dim=-1))
    indices = torch.zeros((8,), dtype=torch.int64).as_subclass(_CompactFakeNpuTensor)

    res_out, mod_out = mod._indexed_gate_rms_norm_scale_shift_impl(
        residual, gate, branch, weight, shift, scale, indices, 1e-6
    )
    assert res_out.shape == (8, h) and mod_out.shape == (8, h)
    assert launched[0][0] is mod._indexed_gate_rms_norm_scale_shift_compact_npu_kernel
    assert launched[0][3][11:16] == (h, 6 * h, h, 6 * h, 6 * h)

    mod._indexed_gate_rms_norm_scale_shift_impl(residual, gate, branch, weight, shift, scale, indices, 1e-6)
    assert launched[1][0] is mod._indexed_gate_rms_norm_scale_shift_compact_npu_kernel
    assert launched[2][0] is mod._indexed_gate_rms_norm_scale_shift_npu_kernel
    assert mod._NPU_COMPACT_DISABLED is True

    mod._indexed_gate_rms_norm_scale_shift_impl(residual, gate, branch, weight, shift, scale, indices, 1e-6)
    assert launched[3][0] is mod._indexed_gate_rms_norm_scale_shift_npu_kernel


@pytest.mark.cpu
def test_compact_npu_retries_all_rows_after_a_late_chunk_failure(monkeypatch):
    mod = indexed_modulation
    monkeypatch.setattr(mod, "_MAX_1D_GRID_SIZE", 3)
    monkeypatch.setenv("VLLM_OMNI_NPU_COMPACT_MODULATION", "1")
    monkeypatch.setattr(mod, "_NPU_COMPACT_DISABLED", False)
    monkeypatch.setattr(mod, "_supports_eagle_indexed_gate_norm_modulate", lambda *args: False)
    monkeypatch.setattr(mod, "_npu_tiled_soc_verified", lambda device: True)
    launches = []

    class RecordingKernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(res_out, mod_out, *args, **kwargs):
                offset = args[-1]
                launches.append((self.name, offset, grid[0]))
                if self.name == "compact" and offset:
                    raise RuntimeError("simulated second chunk failure")
                for out in (res_out, mod_out):
                    out.narrow(0, offset, grid[0]).fill_(1 if self.name == "compact" else 2)

            return launch

    monkeypatch.setattr(mod, "_indexed_gate_rms_norm_scale_shift_compact_npu_kernel", RecordingKernel("compact"))
    monkeypatch.setattr(mod, "_indexed_gate_rms_norm_scale_shift_npu_kernel", RecordingKernel("tiled"))
    x = torch.zeros(7, 5376, dtype=torch.bfloat16).as_subclass(_CompactFakeNpuTensor)
    table = x[:1]
    indices = torch.zeros(7, dtype=torch.long).as_subclass(_CompactFakeNpuTensor)
    outputs = _indexed_gate_rms_norm_scale_shift_impl(x, table, x, x[0], table, table, indices, 1e-6)
    assert launches == [("compact", 0, 3), ("compact", 3, 3), ("tiled", 0, 3), ("tiled", 3, 3), ("tiled", 6, 1)]
    for output in outputs:
        assert torch.equal(output, torch.full_like(output, 2))


@pytest.mark.parametrize("_hw", [pytest.param(None, marks=hardware_marks(res={"npu": "A3"}, num_cards=1))])
@pytest.mark.skipif(not (hasattr(torch, "npu") and torch.npu.is_available()), reason="Requires Ascend NPU")
def test_compact_npu_kernel_executes_with_tiled_parity_on_npu(_hw, monkeypatch):
    from vllm_omni.diffusion.layers import indexed_modulation as mod

    torch.manual_seed(42)
    monkeypatch.setattr(mod, "_MAX_1D_GRID_SIZE", 7)
    h, rows = 5376, 16
    dev = torch.device("npu:0")
    residual = torch.randn((rows, h), dtype=torch.bfloat16, device=dev)
    branch = torch.randn((rows, h), dtype=torch.bfloat16, device=dev)
    weight = torch.randn((h,), dtype=torch.bfloat16, device=dev)
    adaln = torch.randn((2, 6 * h), dtype=torch.bfloat16, device=dev)
    _, _, gate, shift, scale, _ = adaln.chunk(6, dim=-1)
    index_storage = torch.zeros(rows, 2, dtype=torch.int64)
    index_storage[1::2, 0] = 1
    indices = index_storage.to(dev)[:, 0]
    assert indices.stride(0) == 2

    res_compact = torch.empty_like(residual)
    mod_compact = torch.empty_like(residual)
    res_tiled = torch.empty_like(residual)
    mod_tiled = torch.empty_like(residual)
    common_args = (
        residual,
        gate,
        branch,
        weight,
        shift,
        scale,
        indices,
        h,
        1e-6,
        residual.stride(0),
        gate.stride(0),
        branch.stride(0),
        shift.stride(0),
        scale.stride(0),
        indices.stride(0),
    )
    mod._launch_row_chunks(
        mod._indexed_gate_rms_norm_scale_shift_compact_npu_kernel, rows, "npu", res_compact, mod_compact, *common_args
    )
    mod._launch_row_chunks(
        mod._indexed_gate_rms_norm_scale_shift_npu_kernel,
        rows,
        "npu",
        res_tiled,
        mod_tiled,
        *common_args,
        block_n=8192,
        tile=mod._NPU_TILED_BLOCK,
        num_warps=4,
        num_stages=1,
    )
    expected = (residual.float() + gate.index_select(0, indices).float() * branch.float()).bfloat16()
    assert torch.equal(res_compact, expected)
    assert torch.equal(res_compact, res_tiled)
    assert torch.allclose(mod_compact.float(), mod_tiled.float(), atol=2e-2, rtol=1e-2)

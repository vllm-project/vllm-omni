# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The Ascend NPU kernel of the fused gated residual, RMSNorm and AdaLN affine."""

import pytest
import torch
from vllm.triton_utils import triton

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.layers import indexed_modulation as im

torch_npu = pytest.importorskip("torch_npu")

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"npu": "A3"}, num_cards=1),
]

_EPS = 1e-5
Inputs = tuple[torch.Tensor, ...]
_TILED_HIDDEN = 3 * im._NPU_TILED_BLOCK


def _inputs(rows: int, hidden: int) -> Inputs:
    torch.manual_seed(0)
    residual = torch.randn(rows, hidden, device="npu", dtype=torch.bfloat16)
    branch = torch.randn(rows, hidden, device="npu", dtype=torch.bfloat16)
    tables = (0.3 * torch.randn(6, 3 * hidden, device="npu")).to(torch.bfloat16)
    gate, shift, scale = tables[:, :hidden], tables[:, hidden : 2 * hidden], tables[:, 2 * hidden :]
    weight = (1 + 0.1 * torch.randn(hidden, device="npu")).to(torch.bfloat16)
    indices = torch.randint(0, 6, (rows,), device="npu")
    return residual, branch, gate, shift, scale, weight, indices


def _launch(
    kernel: object, inputs: Inputs, num_warps: int, *, block_n: int | None = None, tile: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``kernel`` on ``inputs``, which are residual, branch, gate, shift, scale, weight, indices."""
    residual, branch, gate, shift, scale, weight, indices = inputs
    residual_out, modulated_out = torch.empty_like(residual), torch.empty_like(residual)
    rows, hidden = residual.shape
    kernel[(rows,)](  # type: ignore[index,operator]
        residual_out,
        modulated_out,
        residual,
        gate,
        branch,
        weight,
        shift,
        scale,
        indices,
        hidden,
        _EPS,
        residual.stride(0),
        gate.stride(0),
        branch.stride(0),
        shift.stride(0),
        scale.stride(0),
        indices.stride(0),
        0,
        num_warps=num_warps,
        **({"block_n": block_n} if block_n is not None else {}),
        **({"tile": tile} if tile is not None else {}),
    )
    torch_npu.npu.synchronize()
    return residual_out, modulated_out


def _whole_row(inputs: Inputs) -> tuple[torch.Tensor, torch.Tensor]:
    block_n = triton.next_power_of_2(inputs[0].shape[1])
    return _launch(im._indexed_gate_rms_norm_scale_shift_kernel, inputs, 8, block_n=block_n)


def _tiled(inputs: Inputs) -> tuple[torch.Tensor, torch.Tensor]:
    block_n = triton.next_power_of_2(inputs[0].shape[1])
    return _launch(
        im._indexed_gate_rms_norm_scale_shift_npu_kernel, inputs, 4, block_n=block_n, tile=im._NPU_TILED_BLOCK
    )


def _op(inputs: Inputs) -> tuple[torch.Tensor, torch.Tensor]:
    residual, branch, gate, shift, scale, weight, indices = inputs
    return im.indexed_gate_rms_norm_scale_shift(residual, gate, branch, weight, shift, scale, indices, _EPS)


@pytest.mark.parametrize("rows", [1, 777, 3000])
def test_tiled_kernel_matches_the_whole_row_kernel(rows: int) -> None:
    """The tiled kernel returns the tensors of the whole-row kernel."""
    inputs = _inputs(rows, _TILED_HIDDEN)
    expected_residual, expected_modulated = _whole_row(inputs)
    residual_out, modulated_out = _tiled(inputs)
    assert torch.equal(residual_out, expected_residual)
    assert torch.equal(modulated_out, expected_modulated)


def test_op_matches_the_whole_row_kernel_for_the_tiled_hidden_size() -> None:
    """The op runs the tiled kernel with its production launch arguments."""
    inputs = _inputs(777, _TILED_HIDDEN)
    expected_residual, expected_modulated = _whole_row(inputs)
    residual_out, modulated_out = _op(inputs)
    torch_npu.npu.synchronize()
    assert torch.equal(residual_out, expected_residual)
    assert torch.equal(modulated_out, expected_modulated)


def test_op_matches_the_whole_row_kernel_across_row_chunks(monkeypatch) -> None:
    """Rows past the first launch chunk keep the whole-row result."""
    monkeypatch.setattr(im, "_MAX_1D_GRID_SIZE", 4)
    inputs = _inputs(10, _TILED_HIDDEN)
    expected_residual, expected_modulated = _whole_row(inputs)
    residual_out, modulated_out = _op(inputs)
    torch_npu.npu.synchronize()
    assert torch.equal(residual_out, expected_residual)
    assert torch.equal(modulated_out, expected_modulated)


@pytest.mark.parametrize(
    ("hidden", "tiled_calls", "whole_row_calls"),
    [(_TILED_HIDDEN, 1, 0), (2 * im._NPU_TILED_BLOCK, 0, 1), (1536, 0, 1)],
)
def test_op_dispatches_the_tiled_kernel_only_for_three_tiles(
    mocker, hidden: int, tiled_calls: int, whole_row_calls: int
) -> None:
    """Only a hidden size of three tiles launches the tiled kernel, whose tile loads carry no mask."""
    whole_row = mocker.patch.object(im, "_indexed_gate_rms_norm_scale_shift_kernel")
    tiled = mocker.patch.object(im, "_indexed_gate_rms_norm_scale_shift_npu_kernel")
    _op(_inputs(37, hidden))
    assert tiled.__getitem__.call_count == tiled_calls
    assert whole_row.__getitem__.call_count == whole_row_calls


def test_other_hidden_sizes_match_the_whole_row_kernel() -> None:
    """A hidden size that is not three tiles keeps the whole-row kernel."""
    inputs = _inputs(37, 1536)
    expected_residual, expected_modulated = _whole_row(inputs)
    residual_out, modulated_out = _op(inputs)
    torch_npu.npu.synchronize()
    assert torch.equal(residual_out, expected_residual)
    assert torch.equal(modulated_out, expected_modulated)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check MiniMax-H3 RGB transfer ownership without requiring an NPU."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as h3i

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _npu_input(data: torch.Tensor) -> MagicMock:
    # Keep real CPU tensors for the packing result, copy and postprocessing.
    pixels = MagicMock(spec=torch.Tensor)
    pixels.device = MagicMock(type="npu")
    pixels.cpu.return_value = data
    pixels.permute.side_effect = data.permute
    return pixels


@pytest.fixture
def npu(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VLLM_OMNI_MINIMAX_H3_PIN_RGB", raising=False)
    platform = MagicMock()
    platform.is_npu.return_value = True
    monkeypatch.setattr(h3i, "current_omni_platform", platform)
    empty = torch.empty

    def allocate(shape, *, dtype, device, pin_memory):
        assert pin_memory and device == "cpu"
        return empty(shape, dtype=dtype, device=device)

    with patch.object(torch, "empty", side_effect=allocate) as alloc:
        yield alloc


def test_numpy_result_survives_next_request(npu) -> None:
    postprocess = h3i.get_minimax_h3_image_post_process_func(None)
    data = torch.zeros((1, 3, 8, 8), dtype=torch.uint8)
    # Keep only the NumPy array. Its detached tensor still owns the storage.
    first = postprocess(h3i._transfer_rgb_to_host(_npu_input(data)), output_type="np")
    second = postprocess(h3i._transfer_rgb_to_host(_npu_input(data + 1)), output_type="np")
    assert first.shape == (1, 8, 8, 3)
    assert not np.shares_memory(first, second)
    assert not first.any()
    assert (second == 1).all()
    assert npu.call_count == 2


def test_retained_view_and_shape_changes(npu) -> None:
    data = torch.arange(2 * 3 * 8 * 12, dtype=torch.uint8).reshape(2, 3, 8, 12)
    first = h3i._transfer_rgb_to_host(_npu_input(data)).detach()[:, ::2]
    for batch in (data + 1, data[:, :, :4, :6], data + 2):
        out = h3i._transfer_rgb_to_host(_npu_input(batch))
        assert out.is_contiguous() and out.device.type == "cpu"
        assert torch.equal(out, batch.permute(0, 2, 3, 1))
    assert torch.equal(first, data.permute(0, 2, 3, 1)[:, ::2])


def test_pageable_fallback(npu) -> None:
    npu.side_effect = RuntimeError("pinned allocation unavailable")
    data = torch.arange(60, dtype=torch.uint8).reshape(1, 3, 4, 5)
    out = h3i._transfer_rgb_to_host(_npu_input(data))
    assert torch.equal(out, data.permute(0, 2, 3, 1))
    assert out.is_contiguous()
    npu.assert_called_once()


@pytest.mark.parametrize("disabled", [True, False])
def test_host_packing_for_opt_out_or_other_platforms(npu, monkeypatch, disabled) -> None:
    data = torch.arange(60, dtype=torch.uint8).reshape(1, 3, 4, 5)
    pixels = _npu_input(data)
    if disabled:
        monkeypatch.setenv("VLLM_OMNI_MINIMAX_H3_PIN_RGB", "0")
    else:
        h3i.current_omni_platform.is_npu.return_value = False
    assert torch.equal(h3i._transfer_rgb_to_host(pixels), data.permute(0, 2, 3, 1))
    pixels.permute.assert_not_called()
    npu.assert_not_called()


def test_cpu_tensor_skips_pinned_allocation(npu) -> None:
    data = torch.arange(60, dtype=torch.uint8).reshape(1, 3, 4, 5)
    assert torch.equal(h3i._transfer_rgb_to_host(data), data.permute(0, 2, 3, 1))
    npu.assert_not_called()

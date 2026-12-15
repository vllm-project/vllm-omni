# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the NPU pre-touched pinned RGB output transfer buffer."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as h3i

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _FakeNpuTensor:
    """Minimal stand-in mimicking an NPU uint8 NCHW tensor for host unit tests."""

    def __init__(self, data: torch.Tensor) -> None:
        self._data = data
        self.device = MagicMock(type="npu")
        self.dtype = data.dtype
        self.ndim = data.ndim
        self.shape = data.shape

    def permute(self, *dims: int) -> _FakeNpuTensor:
        return _FakeNpuTensor(self._data.permute(*dims))

    def contiguous(self) -> _FakeNpuTensor:
        return _FakeNpuTensor(self._data.contiguous())

    def cpu(self) -> torch.Tensor:
        return self._data.clone()


def _install_fake_copy(monkeypatch: pytest.MonkeyPatch, calls: list[bool]) -> None:
    real_copy = torch.Tensor.copy_

    def _copy(self: torch.Tensor, src, non_blocking: bool = False):
        if isinstance(src, _FakeNpuTensor):
            calls.append(bool(non_blocking))
            return real_copy(self, src._data, non_blocking=False)
        return real_copy(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", _copy)


def test_pinned_transfer_bitwise_equal_and_reuses_released_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []
    _install_fake_copy(monkeypatch, calls)

    sync_mock = MagicMock()
    fake_platform = MagicMock()
    fake_platform.is_npu.return_value = True
    fake_platform.synchronize = sync_mock

    real_empty = torch.empty

    def _fake_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(h3i, "current_omni_platform", fake_platform)
    monkeypatch.setattr(torch, "empty", _fake_empty)

    transfer = h3i._NpuPinnedPixelTransfer(max_slots=2, enabled=True)
    x1 = torch.randint(0, 256, (1, 3, 16, 20), dtype=torch.uint8)
    out1 = transfer.transfer(_FakeNpuTensor(x1))
    assert torch.equal(out1, x1.permute(0, 2, 3, 1).contiguous())
    ptr1 = out1.data_ptr()
    del out1

    # Once caller releases out1, slot 0 is reused without allocating a second slot.
    x2 = torch.randint(0, 256, (1, 3, 16, 20), dtype=torch.uint8)
    out2 = transfer.transfer(_FakeNpuTensor(x2))
    assert torch.equal(out2, x2.permute(0, 2, 3, 1).contiguous())
    assert out2.data_ptr() == ptr1
    assert len(transfer._slots) == 1
    assert calls == [True, True]
    assert sync_mock.call_count == 2


def test_pinned_transfer_is_alias_safe_when_caller_retains_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []
    _install_fake_copy(monkeypatch, calls)

    fake_platform = MagicMock()
    fake_platform.is_npu.return_value = True
    real_empty = torch.empty

    def _fake_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(h3i, "current_omni_platform", fake_platform)
    monkeypatch.setattr(torch, "empty", _fake_empty)

    transfer = h3i._NpuPinnedPixelTransfer(max_slots=2, enabled=True)
    inputs = [torch.full((1, 3, 8, 8), fill_value=v, dtype=torch.uint8) for v in (11, 22, 33)]
    outputs = [transfer.transfer(_FakeNpuTensor(x)) for x in inputs]

    # All three retained outputs remain distinct and uncorrupted.
    for x, out in zip(inputs, outputs):
        assert torch.equal(out, x.permute(0, 2, 3, 1).contiguous())
    assert len({out.data_ptr() for out in outputs}) == 3
    assert len(transfer._slots) == 2


def test_pinned_transfer_falls_back_when_pin_memory_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []
    _install_fake_copy(monkeypatch, calls)

    fake_platform = MagicMock()
    fake_platform.is_npu.return_value = True
    real_empty = torch.empty

    def _failing_pin_empty(*args, **kwargs):
        if kwargs.get("pin_memory"):
            raise RuntimeError("pin_memory unavailable in container")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(h3i, "current_omni_platform", fake_platform)
    monkeypatch.setattr(torch, "empty", _failing_pin_empty)

    transfer = h3i._NpuPinnedPixelTransfer(max_slots=2, enabled=True)
    x = torch.randint(0, 256, (1, 3, 8, 12), dtype=torch.uint8)
    out = transfer.transfer(_FakeNpuTensor(x))
    assert torch.equal(out, x.permute(0, 2, 3, 1).contiguous())
    assert transfer._pinned is False
    assert calls == [False]


def test_pinned_transfer_replaces_cache_on_shape_change(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []
    _install_fake_copy(monkeypatch, calls)

    fake_platform = MagicMock()
    fake_platform.is_npu.return_value = True
    real_empty = torch.empty

    def _fake_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(h3i, "current_omni_platform", fake_platform)
    monkeypatch.setattr(torch, "empty", _fake_empty)

    transfer = h3i._NpuPinnedPixelTransfer(max_slots=2, enabled=True)
    x1 = torch.randint(0, 256, (1, 3, 8, 8), dtype=torch.uint8)
    out1 = transfer.transfer(_FakeNpuTensor(x1))
    assert tuple(out1.shape) == (1, 8, 8, 3)

    x2 = torch.randint(0, 256, (1, 3, 16, 12), dtype=torch.uint8)
    out2 = transfer.transfer(_FakeNpuTensor(x2))
    assert tuple(out2.shape) == (1, 16, 12, 3)
    assert len(transfer._slots) == 1
    assert transfer._shape == (1, 16, 12, 3)


def test_pinned_transfer_bypassed_on_non_npu_or_when_disabled() -> None:
    x = torch.randint(0, 256, (1, 3, 8, 8), dtype=torch.uint8)
    with patch.object(h3i.current_omni_platform, "is_npu", return_value=False):
        transfer = h3i._NpuPinnedPixelTransfer(enabled=True)
        out = transfer.transfer(x)
        assert torch.equal(out, x.permute(0, 2, 3, 1).contiguous())
        assert transfer._slots == []

    with patch.object(h3i.current_omni_platform, "is_npu", return_value=True):
        disabled = h3i._NpuPinnedPixelTransfer(enabled=False)
        out = disabled.transfer(x)
        assert torch.equal(out, x.permute(0, 2, 3, 1).contiguous())
        assert disabled._slots == []

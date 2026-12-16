# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Device-copy contracts without allocating accelerator memory."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.core.prefix_cache.manager import _snapshot_leftover_mm_cpu

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _NPUTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, index):
        tensor = torch.Tensor._make_subclass(cls, torch.zeros(1, 1, 8))
        tensor.device_index = index
        return tensor

    @property
    def device(self):
        return SimpleNamespace(type="npu", index=self.device_index)

    def detach(self):
        return self

    def cpu(self):
        return torch.full(self.shape, 42.0)


def test_npu_leftover_event_covers_only_its_own_device(monkeypatch):
    calls: list[tuple[int | str, SimpleNamespace | None]] = []
    first, other, last = _NPUTensor(1), _NPUTensor(0), _NPUTensor(1)

    active_device = None

    @contextmanager
    def device_context(device):
        nonlocal active_device
        active_device = device
        try:
            yield
        finally:
            active_device = None

    completion = SimpleNamespace(record=lambda: calls.append(("record", active_device)))
    backend = SimpleNamespace(device=device_context, Event=lambda: completion)
    monkeypatch.setattr(torch, "get_device_module", lambda device: backend)

    def empty(shape, *, dtype, device, pin_memory):
        assert tuple(shape) == (1, 1, 8) and device == "cpu" and pin_memory

        def copy(source, *, non_blocking):
            assert non_blocking
            calls.append((id(source), active_device))

        return SimpleNamespace(copy_=copy)

    monkeypatch.setattr(torch, "empty", empty)
    output, event = _snapshot_leftover_mm_cpu({"embed.tts_bos": [first, other, last]}, set(), 32)
    snapshots = output["embed.tts_bos"]
    assert snapshots[0] is not first and snapshots[2] is not last
    assert torch.equal(snapshots[1], torch.full((1, 1, 8), 42.0))
    assert event is completion
    assert calls == [(id(first), first.device), (id(last), first.device), ("record", first.device)]


def test_cpu_leftover_snapshot_owns_values_without_device_queries(monkeypatch):
    tensor = torch.arange(8).reshape(1, 1, 8)

    def unexpected_backend(_device):
        raise AssertionError("CPU needs no backend")

    monkeypatch.setattr(torch, "get_device_module", unexpected_backend)
    output, event = _snapshot_leftover_mm_cpu({"embed.tts_bos": [tensor]}, set(), 32)
    tensor.fill_(99)
    assert event is None
    assert torch.equal(output["embed.tts_bos"][0], torch.arange(8).reshape(1, 1, 8))

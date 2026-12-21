# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.worker.device_ops import CpuDeviceOps, DeviceOps, device_ops_for, is_cpu_execution

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _ExplodingPlatform:
    """Any accelerator call from a CPU worker is a bug."""

    def __getattr__(self, name):
        raise AssertionError(f"CPU execution must not call current_omni_platform.{name}")


def test_resolution():
    assert is_cpu_execution(SimpleNamespace(execution_device="cpu"))
    assert is_cpu_execution(None, torch.device("cpu"))
    assert not is_cpu_execution(SimpleNamespace(execution_device=None))
    assert isinstance(device_ops_for(SimpleNamespace(execution_device="cpu")), CpuDeviceOps)
    ops = device_ops_for(SimpleNamespace(execution_device=None))
    assert type(ops) is DeviceOps and not ops.is_cpu and ops.dist_backend is None


def test_cpu_ops_never_touch_platform():
    ops = device_ops_for(SimpleNamespace(execution_device="cpu"), platform=_ExplodingPlatform())
    assert ops.is_cpu and ops.dist_backend == "gloo"
    device = ops.torch_device(3)
    assert device == torch.device("cpu")
    ops.set_device(device)
    ops.synchronize()
    ops.empty_cache()
    assert ops.record_event() is None
    assert ops.current_device_index() == 0
    assert ops.make_side_stream(device) is None


def test_accelerator_ops_delegate_to_platform():
    calls = []

    class _Platform:
        def __getattr__(self, name):
            return lambda *args, **kwargs: calls.append(name)

    ops = device_ops_for(SimpleNamespace(execution_device=None), platform=_Platform())
    ops.set_device(torch.device("cpu"))
    ops.synchronize()
    ops.empty_cache()
    ops.record_event()
    assert calls == ["set_device", "synchronize", "empty_cache", "record_device_event"]

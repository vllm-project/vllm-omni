# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A ``devices: "cpu"`` stage runs its workers on the host-CPU OmniPlatform."""

import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.platforms import OMNI_PLATFORM_ENV, resolve_current_omni_platform_cls_qualname
from vllm_omni.platforms.cpu import CPUOmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CPU_PLATFORM = "vllm_omni.platforms.cpu.platform.CPUOmniPlatform"


@pytest.mark.parametrize("value", ["cpu", "CPU", " cpu "])
def test_env_forces_cpu_platform(monkeypatch, value):
    monkeypatch.setenv(OMNI_PLATFORM_ENV, value)
    assert resolve_current_omni_platform_cls_qualname() == CPU_PLATFORM


def test_cpu_platform_device_ops_are_noops():
    platform = CPUOmniPlatform()
    assert platform.is_cpu() and not platform.is_unspecified()
    device = platform.get_torch_device(3)
    assert device == torch.device("cpu")
    assert platform.device_name == "cpu"
    assert platform.get_device_name() == "cpu"
    assert platform.get_current_memory_usage() == 0.0
    platform.reset_peak_memory_stats()
    assert platform.max_memory_reserved() == 0
    assert platform.max_memory_allocated() == 0
    assert platform.supports_torch_inductor() is False
    assert platform.get_omni_ar_worker_cls() == "vllm_omni.worker.gpu_ar_worker.GPUARWorker"
    assert platform.get_omni_generation_worker_cls() == "vllm_omni.worker.gpu_generation_worker.GPUGenerationWorker"
    assert platform.get_diffusion_attn_backend_cls(None, 64).endswith(".SDPABackend")
    assert platform.get_diffusion_attn_backend_cls("torch_sdpa", 64).endswith(".SDPABackend")
    assert platform.dist_backend == "gloo"
    assert platform.current_device() == 0
    platform.set_device(device)
    platform.synchronize()
    platform.empty_cache()
    assert platform.record_device_event() is None


def test_sdpa_impl_dispatches_forward_on_cpu_platform(monkeypatch):
    from vllm_omni.diffusion.attention.backends import abstract as attn_abstract
    from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl

    monkeypatch.setattr(attn_abstract, "current_omni_platform", CPUOmniPlatform())
    impl = SDPAImpl(num_heads=2, head_size=8, softmax_scale=8**-0.5)
    q = torch.randn(1, 4, 2, 8)
    out = impl.forward(q, q, q)
    assert out.shape == q.shape and out.device.type == "cpu"


def test_ensure_vllm_cpu_platform_only_acts_when_opted_in_and_unspecified(monkeypatch):
    import vllm.platforms as vllm_platforms
    from vllm.platforms.cpu import CpuPlatform
    from vllm.platforms.interface import UnspecifiedPlatform

    from vllm_omni.platforms import ensure_vllm_cpu_platform

    monkeypatch.delenv(OMNI_PLATFORM_ENV, raising=False)
    monkeypatch.delitem(vllm_platforms.__dict__, "current_platform", raising=False)
    monkeypatch.setattr(vllm_platforms, "_current_platform", UnspecifiedPlatform())
    assert ensure_vllm_cpu_platform() is False
    assert vllm_platforms.current_platform.is_unspecified()

    monkeypatch.setenv(OMNI_PLATFORM_ENV, "cpu")
    assert ensure_vllm_cpu_platform() is True
    assert isinstance(vllm_platforms.current_platform, CpuPlatform)

    # Must not override an already-resolved non-unspecified platform.
    assert ensure_vllm_cpu_platform() is False


@pytest.mark.parametrize("previous", [None, "xpu"])
def test_executor_sets_platform_env_only_around_cpu_worker_spawn(monkeypatch, previous):
    from vllm_omni.diffusion.executor import multiproc_executor as mp_exec

    if previous is None:
        monkeypatch.delenv(OMNI_PLATFORM_ENV, raising=False)
    else:
        monkeypatch.setenv(OMNI_PLATFORM_ENV, previous)

    with mp_exec._worker_platform_env(SimpleNamespace(execution_device="cpu")):
        assert os.environ[OMNI_PLATFORM_ENV] == "cpu"
    assert os.environ.get(OMNI_PLATFORM_ENV) == previous

    with mp_exec._worker_platform_env(SimpleNamespace(execution_device=None)):
        assert os.environ.get(OMNI_PLATFORM_ENV) == previous


def test_worker_init_device_on_cpu_platform(monkeypatch):
    """The unmodified worker init path is CPU-correct once the platform is CPU."""
    from vllm_omni.diffusion.worker import diffusion_worker as worker_module
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    class ReachedRendezvousError(Exception):
        pass

    worker = object.__new__(DiffusionWorker)
    worker.rank = 0
    worker.local_rank = 0
    worker.distributed_init_method = "tcp://127.0.0.1:23456"
    worker.od_config = SimpleNamespace(num_gpus=1, execution_device="cpu", master_port=12345, moe_backend="auto")
    rendezvous = Mock(side_effect=ReachedRendezvousError)
    monkeypatch.setattr(worker_module, "current_omni_platform", CPUOmniPlatform())
    monkeypatch.setattr(
        worker_module,
        "create_diffusion_vllm_config",
        Mock(return_value=SimpleNamespace(kernel_config=SimpleNamespace(ir_op_priority=None))),
    )
    monkeypatch.setattr(worker_module, "_resolve_ir_op_priority", Mock(return_value=[]))
    monkeypatch.setattr(worker_module, "set_forward_context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(worker_module, "set_current_vllm_config", lambda config: nullcontext())
    monkeypatch.setattr(worker_module, "init_distributed_environment", rendezvous)

    with pytest.raises(ReachedRendezvousError):
        worker.init_device()

    assert worker.device == torch.device("cpu")
    rendezvous.assert_called_once()

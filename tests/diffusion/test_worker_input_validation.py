# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regressions for worker configuration and lifecycle input boundaries."""

from unittest.mock import Mock

import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.lora.manager import LoRABackend
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_cpu_model_runner() -> DiffusionModelRunner:
    """Construct a real CPU runner without loading a diffusion model."""
    return DiffusionModelRunner(
        VllmConfig(device_config=DeviceConfig(device="cpu")),
        OmniDiffusionConfig(model="test"),
        torch.device("cpu"),
    )


@pytest.mark.parametrize("method", ["handle_sleep_task", "handle_wake_task"])
def test_malformed_lifecycle_task_returns_error_with_original_id(method, mocker):
    mocker.patch("torch.distributed.is_initialized", return_value=False)
    worker = object.__new__(DiffusionWorker)
    worker.rank = 0
    ack = getattr(worker, method)({"task_id": "bad-task", "unexpected": True})
    assert ack.status == "ERROR"
    assert ack.task_id == "bad-task"
    assert "unexpected" in ack.error_msg


@pytest.mark.parametrize("path,scale", [("adapter", 0.5), (["adapter"], [0.5])])
def test_peft_single_adapter_normalizes_scalar_and_list_config(path, scale, mocker):
    manager = mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.DiffusionLoRAManager")
    worker = object.__new__(DiffusionWorker)
    worker.od_config = OmniDiffusionConfig(lora_backend=LoRABackend.PEFT, lora_path=path, lora_scale=scale)
    worker.lora_manager = None
    worker.model_runner = Mock()
    worker.model_runner.pipeline.lora_is_fused = False
    worker.device = "cpu"
    worker.init_lora_manager()
    assert manager.call_args.kwargs["lora_path"] == "adapter"
    assert manager.call_args.kwargs["lora_scale"] == 0.5
    assert manager.call_args.kwargs["max_cached_adapters"] == 1


@pytest.mark.parametrize("path,scale", [(["a", "b"], 1.0), ("a", [0.5, 1.0])])
def test_dynamic_peft_rejects_multiple_static_adapters(path, scale, mocker):
    manager = mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.DiffusionLoRAManager")
    worker = object.__new__(DiffusionWorker)
    worker.od_config = OmniDiffusionConfig(lora_backend=LoRABackend.PEFT, lora_path=path, lora_scale=scale)
    worker.lora_manager = None
    worker.model_runner = Mock()
    worker.model_runner.pipeline.lora_is_fused = False
    worker.device = "cpu"
    with pytest.raises(ValueError, match="single adapter"):
        worker.init_lora_manager()
    manager.assert_not_called()


def test_worker_initializes_seeded_generator_on_requested_device():
    worker = _make_cpu_model_runner()
    params = OmniDiffusionSamplingParams(seed=123, generator_device="cpu")

    worker._initialize_generator(params)

    assert params.generator is not None
    assert params.generator.device.type == "cpu"
    assert params.generator.initial_seed() == 123


def test_worker_preserves_explicit_generator_and_seedless_request():
    worker = _make_cpu_model_runner()
    explicit = torch.Generator(device="cpu").manual_seed(456)
    supplied = OmniDiffusionSamplingParams(seed=123, generator=explicit, generator_device="cpu")
    seedless = OmniDiffusionSamplingParams(generator_device="cpu")

    worker._initialize_generator(supplied)
    worker._initialize_generator(seedless)

    assert supplied.generator is explicit
    assert seedless.generator is None

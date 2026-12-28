# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage transfers across realtime Vidu windows, without checkpoint files."""

import pytest
import torch
from torch import nn

from tests.diffusion.models.vidu_s3.test_pipeline import _config_for
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion import module_residency
from vllm_omni.diffusion.data import DiffusionParallelConfig
from vllm_omni.diffusion.models.vidu_s3 import pipeline_vidu_s3 as vidu
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


class _Stage(nn.Module):
    def __init__(self, size, device):
        super().__init__()
        self.weight = nn.Parameter(torch.arange(size, dtype=torch.float32, device=device), requires_grad=False)
        self.register_buffer("scale", torch.arange(size, dtype=torch.int8, device=device), persistent=False)

    def reset(self):
        pass


def _pipeline(
    tmp_path,
    monkeypatch,
    device,
    *,
    residency="cpu_offload",
    world_size=1,
    sm90=False,
    fp8="off",
    pin_cpu_memory=None,
    pin_realtime_offload_memory=None,
):
    config = _config_for(tmp_path, "editing-mini", DiffusionParallelConfig(ulysses_degree=world_size))
    config.engine_backend = vidu.AR_ENGINE
    config.step_execution = config.streaming_output = True
    config.model_config.update(
        stage_residency=residency,
        sm90_int8_kernel=sm90,
        fp8_linear=fp8,
    )
    if pin_realtime_offload_memory is not None:
        config.model_config["pin_realtime_offload_memory"] = pin_realtime_offload_memory
    config.pin_cpu_memory = device.type == "cuda" if pin_cpu_memory is None else pin_cpu_memory
    monkeypatch.setattr(vidu, "get_local_device", lambda: device)
    pipe = vidu.ViduS3Pipeline(od_config=config)
    monkeypatch.setattr(pipe, "ensure_loaded", lambda: None)
    monkeypatch.setattr(pipe, "load_vae", lambda: None)
    monkeypatch.setattr(pipe, "load_backbone", lambda: _Stage(8, device))
    monkeypatch.setattr(pipe, "load_refiner", lambda: _Stage(4, device))
    return pipe


@pytest.mark.parametrize(
    "device_type",
    [pytest.param("cpu", marks=pytest.mark.cpu), pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4"}))],
)
@torch.inference_mode()
def test_realtime_offload_reuses_host_storage(tmp_path, monkeypatch, mocker, device_type):
    if device_type == "cpu":
        platform = mocker.MagicMock()
        platform.is_cuda.return_value = True
        platform.is_npu.return_value = False
        platform.get_device_memory.return_value = (20 << 30, 24 << 30)
        monkeypatch.setattr(vidu, "current_omni_platform", platform)
        monkeypatch.setattr(module_residency, "current_omni_platform", platform)
    elif not vidu.current_omni_platform.is_cuda():
        pytest.skip("requires NVIDIA CUDA")
    device = torch.device(device_type)
    pipe = _pipeline(tmp_path, monkeypatch, device, residency="auto" if device_type == "cpu" else "cpu_offload")
    pipe.load_weights(())
    assert pipe._offloaded_stage_bytes == 8 * (4 + 1)
    stages = (pipe.backbone, pipe.refiner)
    masters = {stage: (stage.weight.data_ptr(), stage.scale.data_ptr()) for stage in stages}
    for stage in stages:
        assert stage.weight.device.type == stage.scale.device.type == "cpu"
        assert stage.weight.is_pinned() == stage.scale.is_pinned() == (device_type == "cuda")
        monkeypatch.setattr(stage, "to", lambda *_: pytest.fail("unexpected stage.to() during a window"))

    def check_residency(active):
        for stage in stages:
            for tensor, master in zip((stage.weight, stage.scale), masters[stage], strict=True):
                assert (tensor.data_ptr() == master) == (stage is not active)
                assert tensor.device.type == (device_type if stage is active else "cpu")
                assert torch.equal(tensor.cpu(), torch.arange(tensor.numel(), dtype=tensor.dtype))

    pipe._bound_ar_kv = mocker.sentinel.kv
    denoise = mocker.patch.object(pipe, "_denoise_window", return_value=torch.zeros(1))
    mocker.patch.object(pipe, "_refine_window", side_effect=[torch.zeros(1, 3, n, 1, 1) for n in (1, 4)])
    for request_id in ("abort", "complete"):
        pipe._active_session = request_id
        state = StepRequestState(request_id, OmniDiffusionSamplingParams(num_frames=5))
        state.total_chunks = 2
        state.extra["vidu_s3"] = vidu._ViduS3Rollout(0, 5, 5 / 24, torch.zeros(1), [], [], [], True)
        if request_id == "abort":
            denoise.side_effect = RuntimeError("interrupted")
            with pytest.raises(RuntimeError, match="interrupted"):
                pipe.denoise_step(mocker.sentinel.batch, states=[state])
            check_residency(pipe.backbone)
            pipe.reset_ar_diffusion_session(request_id)
            denoise.side_effect = None
        else:
            for _ in range(state.total_chunks):
                pipe.denoise_step(mocker.sentinel.batch, states=[state])
                check_residency(pipe.backbone)
                pipe.post_decode(state)
                check_residency(pipe.refiner)
            pipe.close_ar_diffusion_session(request_id)
        check_residency(None)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("residency", "cuda", "world_size", "sm90", "fp8"),
    [
        ("resident", True, 1, False, "off"),
        ("cpu_offload", False, 1, False, "off"),
        ("cpu_offload", True, 2, False, "off"),
        ("cpu_offload", True, 1, True, "off"),
        ("cpu_offload", True, 1, False, "refiner"),
        ("cpu_offload", True, 1, False, "all"),
    ],
)
def test_realtime_offload_preserves_other_paths(tmp_path, monkeypatch, mocker, residency, cuda, world_size, sm90, fp8):
    monkeypatch.setattr(vidu.current_omni_platform, "is_cuda", lambda: cuda)
    monkeypatch.setattr("vllm_omni.diffusion.models.vidu_s3.kernels.int8_sm90.fp8_linear_supported", lambda _: True)
    monkeypatch.setattr("vllm_omni.diffusion.models.vidu_s3.kernels.int8_sm90.sm90_int8_supported", lambda _: sm90)
    pipe = _pipeline(
        tmp_path, monkeypatch, torch.device("cpu"), residency=residency, world_size=world_size, sm90=sm90, fp8=fp8
    )
    mocker.patch.object(vidu, "PinnedModuleStager", side_effect=AssertionError("unexpected stager"))
    pipe.load_weights(())
    move = mocker.spy(pipe.backbone, "to")
    pipe._activate_realtime_stage(pipe.backbone)
    pipe._activate_realtime_stage(pipe.refiner)
    if residency == "resident":
        move.assert_not_called()
    else:
        assert move.call_args_list == [mocker.call(pipe.device), mocker.call("cpu")]


@pytest.mark.parametrize(
    "device_type",
    [pytest.param("cpu", marks=pytest.mark.cpu), pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4"}))],
)
@torch.inference_mode()
def test_realtime_offload_falls_back_to_pageable_when_second_stage_pinning_fails(
    tmp_path, monkeypatch, mocker, device_type
):
    if device_type == "cpu":
        platform = mocker.MagicMock()
        platform.is_cuda.return_value = True
        platform.is_npu.return_value = False
        platform.is_rocm.return_value = False
        platform.get_device_memory.return_value = (20 << 30, 24 << 30)
        monkeypatch.setattr(vidu, "current_omni_platform", platform)
        monkeypatch.setattr(module_residency, "current_omni_platform", platform)
    elif not vidu.current_omni_platform.is_cuda():
        pytest.skip("requires NVIDIA CUDA")

    device = torch.device(device_type)
    pipe = _pipeline(
        tmp_path,
        monkeypatch,
        device,
        residency="auto" if device_type == "cpu" else "cpu_offload",
        pin_cpu_memory=True,
    )

    original_pin = torch.Tensor.pin_memory
    pinned_backings: list[torch.Tensor] = []
    pinned_ptrs: set[int] = set()
    pin_calls = 0

    def fail_on_second_stage(tensor: torch.Tensor, pin_device=None) -> torch.Tensor:
        nonlocal pin_calls
        pin_calls += 1
        if pin_calls == 4:
            raise RuntimeError("CUDA error: out of memory")
        if device_type == "cpu":
            pinned = tensor.detach().clone()
            pinned_backings.append(pinned)
            pinned_ptrs.add(pinned.untyped_storage().data_ptr())
            return pinned
        return original_pin(tensor) if pin_device is None else original_pin(tensor, pin_device)

    monkeypatch.setattr(torch.Tensor, "pin_memory", fail_on_second_stage)
    if device_type == "cpu":
        monkeypatch.setattr(
            torch.Tensor, "is_pinned", lambda t, pin_device=None: t.untyped_storage().data_ptr() in pinned_ptrs
        )

    pipe.load_weights(())

    assert pin_calls == 4
    assert pipe._pin_realtime_masters is False
    assert pipe._offloaded_stage_bytes == 8 * (4 + 1)
    stages = (pipe.backbone, pipe.refiner)
    masters = {stage: (stage.weight.data_ptr(), stage.scale.data_ptr()) for stage in stages}
    for stage in stages:
        assert stage.weight.device.type == stage.scale.device.type == "cpu"
        assert not stage.weight.is_pinned()
        assert not stage.scale.is_pinned()
        monkeypatch.setattr(stage, "to", lambda *_: pytest.fail("unexpected stage.to() during a window"))

    def check_residency(active):
        for stage in stages:
            for tensor, master in zip((stage.weight, stage.scale), masters[stage], strict=True):
                assert (tensor.data_ptr() == master) == (stage is not active)
                assert tensor.device.type == (device_type if stage is active else "cpu")
                assert not tensor.is_pinned()
                assert torch.equal(tensor.cpu(), torch.arange(tensor.numel(), dtype=tensor.dtype))

    pipe._bound_ar_kv = mocker.sentinel.kv
    mocker.patch.object(pipe, "_denoise_window", return_value=torch.zeros(1))
    mocker.patch.object(pipe, "_refine_window", return_value=torch.zeros(1, 3, 1, 1, 1))
    pipe._active_session = "fallback-session"
    state = StepRequestState("fallback-session", OmniDiffusionSamplingParams(num_frames=5))
    state.total_chunks = 1
    state.extra["vidu_s3"] = vidu._ViduS3Rollout(0, 5, 5 / 24, torch.zeros(1), [], [], [], True)

    pipe.denoise_step(mocker.sentinel.batch, states=[state])
    check_residency(pipe.backbone)
    pipe.post_decode(state)
    check_residency(pipe.refiner)
    pipe.close_ar_diffusion_session("fallback-session")
    check_residency(None)


@pytest.mark.cpu
@pytest.mark.parametrize("failure_point", ["pin_memory", "d2h_copy"])
def test_realtime_offload_propagates_unrelated_cuda_errors(tmp_path, monkeypatch, mocker, failure_point):
    platform = mocker.MagicMock()
    platform.is_cuda.return_value = True
    platform.is_npu.return_value = False
    platform.is_rocm.return_value = False
    platform.get_device_memory.return_value = (20 << 30, 24 << 30)
    monkeypatch.setattr(vidu, "current_omni_platform", platform)
    monkeypatch.setattr(module_residency, "current_omni_platform", platform)

    pipe = _pipeline(
        tmp_path,
        monkeypatch,
        torch.device("cpu"),
        residency="auto",
        pin_cpu_memory=True,
    )

    if failure_point == "pin_memory":
        calls = 0

        def fail_unrelated_pin(tensor: torch.Tensor, pin_device=None) -> torch.Tensor:
            nonlocal calls
            del pin_device
            calls += 1
            if calls == 3:
                raise RuntimeError("CUDA error: an illegal memory access was encountered")
            return tensor.detach().clone()

        monkeypatch.setattr(torch.Tensor, "pin_memory", fail_unrelated_pin)
        with pytest.raises(RuntimeError, match="illegal memory access"):
            pipe.load_weights(())
    else:

        class _FailingDeviceView:
            device = torch.device("cuda", 0)

            def to(self, *_args, **_kwargs):
                raise RuntimeError("CUDA error: out of memory")

        monkeypatch.setattr(module_residency, "_physical_storage_view", lambda _source: _FailingDeviceView())
        with pytest.raises(RuntimeError, match="CUDA error: out of memory"):
            pipe.load_weights(())


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("pin_cpu_memory", "model_override", "expected_pin"),
    [
        (False, None, False),
        (True, None, True),
        (False, True, True),
        (True, False, False),
    ],
)
def test_realtime_offload_pin_memory_inheritance_and_override_precedence(
    tmp_path, monkeypatch, mocker, pin_cpu_memory, model_override, expected_pin
):
    platform = mocker.MagicMock()
    platform.is_cuda.return_value = True
    platform.is_npu.return_value = False
    platform.is_rocm.return_value = False
    platform.get_device_memory.return_value = (20 << 30, 24 << 30)
    monkeypatch.setattr(vidu, "current_omni_platform", platform)
    monkeypatch.setattr(module_residency, "current_omni_platform", platform)

    pin_calls = 0

    def fake_pin(tensor: torch.Tensor, pin_device=None) -> torch.Tensor:
        nonlocal pin_calls
        del pin_device
        pin_calls += 1
        return tensor.detach().clone()

    monkeypatch.setattr(torch.Tensor, "pin_memory", fake_pin)

    pipe = _pipeline(
        tmp_path,
        monkeypatch,
        torch.device("cpu"),
        residency="auto",
        pin_cpu_memory=pin_cpu_memory,
        pin_realtime_offload_memory=model_override,
    )
    assert pipe._pin_realtime_masters is expected_pin
    pipe.load_weights(())
    assert pipe._pin_realtime_masters is expected_pin
    assert (pin_calls > 0) is expected_pin


@pytest.mark.cpu
@pytest.mark.parametrize("bad_value", ["false", 0, 1])
def test_realtime_offload_validates_pin_realtime_offload_memory_flag(tmp_path, monkeypatch, bad_value):
    config = _config_for(tmp_path, "editing-mini", DiffusionParallelConfig(ulysses_degree=1))
    config.engine_backend = vidu.AR_ENGINE
    config.step_execution = config.streaming_output = True
    config.model_config["pin_realtime_offload_memory"] = bad_value
    monkeypatch.setattr(vidu, "get_local_device", lambda: torch.device("cpu"))
    with pytest.raises(ValueError, match="model_config.pin_realtime_offload_memory must be a boolean"):
        vidu.ViduS3Pipeline(od_config=config)

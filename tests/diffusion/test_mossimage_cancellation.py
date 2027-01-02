# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from multiprocessing.shared_memory import SharedMemory

import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig

from tests.diffusion.test_mossimage_slg import pipeline, request, sampling
from vllm_omni.diffusion.cancellation import RequestCancellationRegistry, request_cancellation_scope
from vllm_omni.diffusion.data import DiffusionRequestAbortedError, OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, supports_request_cancellation
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _make_step_engine(monkeypatch, model) -> DiffusionEngine:
    def init_cpu(worker):
        worker.device = torch.device("cpu")
        worker.vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))

    def load_pipeline(worker, **kwargs):
        worker.model_runner.pipeline = model
        worker.model_runner.kv_transfer_manager = None

    monkeypatch.setattr(DiffusionWorker, "init_device", init_cpu)
    monkeypatch.setattr(DiffusionWorker, "load_model", load_pipeline)
    for method in (
        "is_available",
        "max_memory_reserved",
        "max_memory_allocated",
        "reset_peak_memory_stats",
        "synchronize",
    ):
        monkeypatch.setattr(current_omni_platform, method, lambda *args, **kwargs: 0, raising=False)
    return DiffusionEngine(
        OmniDiffusionConfig(
            model="test",
            model_class_name="MOSSImagePipeline",
            step_execution=True,
            distributed_executor_backend="uni",
            max_num_seqs=2,
        )
    )


@pytest.mark.parametrize("step_execution", [False, True])
def test_supports_request_cancellation_is_pipeline_scoped(step_execution):
    config = OmniDiffusionConfig(model="test", model_class_name="MOSSImagePipeline", step_execution=step_execution)
    assert supports_request_cancellation(config) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_ids", [("cancelled",), ("cancelled", "live")])
async def test_step_execution_uses_scheduler_cancellation(monkeypatch, cancel_ids):
    model = pipeline()
    engine = _make_step_engine(monkeypatch, model)
    batches = []
    denoise_step = model.denoise_step

    def abort_during_step(batch, **kwargs):
        batches.append(list(batch.request_ids))
        result = denoise_step(batch, **kwargs)
        engine.abort(cancel_ids)
        return result

    monkeypatch.setattr(model, "denoise_step", abort_during_step)

    async def collect(request_id):
        return [output async for output in engine.get_output_stream(request_id)]

    try:
        assert engine._request_cancellations is not None
        for request_id in ("cancelled", "live"):
            params = sampling()
            params.num_inference_steps = 2
            req = request(params, request_id)
            engine.add_request(req)
            assert req.cancellation_signal is None
        await engine._check_and_start_background_loop()
        cancelled, live = await asyncio.wait_for(asyncio.gather(collect("cancelled"), collect("live")), timeout=10)
        assert len(cancelled) == len(live) == 1
        assert cancelled[0].finished and cancelled[0].aborted
        assert live[0].finished and live[0].aborted == ("live" in cancel_ids)
        assert live[0].error is None
        if "live" in cancel_ids:
            assert batches == [["cancelled", "live"]]
        else:
            assert live[0].output is not None
            assert batches == [["cancelled", "live"], ["live"]]
    finally:
        engine.close()


@pytest.mark.asyncio
async def test_step_engine_cancels_non_step_fallback_request(monkeypatch):
    model = pipeline()
    engine = _make_step_engine(monkeypatch, model)
    forward_steps = 0
    decode_calls = 0
    original_step = model.scheduler_step_maybe_with_cfg
    original_decode = model._vae_decode

    def step(*args, **kwargs):
        nonlocal forward_steps
        result = original_step(*args, **kwargs)
        if kwargs.get("per_request_scheduler") is None:
            forward_steps += 1
            if forward_steps == 1:
                engine.abort("fallback")
        return result

    def decode(*args, **kwargs):
        nonlocal decode_calls
        decode_calls += 1
        return original_decode(*args, **kwargs)

    monkeypatch.setattr(model, "scheduler_step_maybe_with_cfg", step)
    monkeypatch.setattr(model, "_vae_decode", decode)

    async def collect(request_id):
        return [output async for output in engine.get_output_stream(request_id)]

    try:
        assert engine._request_cancellations is not None
        fallback_params = sampling()
        fallback_params.num_inference_steps = 2
        fallback_req = request(fallback_params, "fallback")
        fallback_req.use_step_execution = False

        step_params = sampling()
        step_params.num_inference_steps = 2
        step_req = request(step_params, "step")

        engine.add_request(fallback_req)
        engine.add_request(step_req)
        assert fallback_req.cancellation_signal is not None
        assert step_req.cancellation_signal is None

        await engine._check_and_start_background_loop()
        fallback_out, step_out = await asyncio.wait_for(
            asyncio.gather(collect("fallback"), collect("step")),
            timeout=10,
        )
        assert len(fallback_out) == len(step_out) == 1
        assert fallback_out[0].finished and fallback_out[0].aborted
        assert forward_steps == 1
        assert step_out[0].finished and not step_out[0].aborted
        assert step_out[0].error is None and step_out[0].output is not None
        assert decode_calls == 1
    finally:
        engine.close()


@pytest.mark.asyncio
async def test_rejected_duplicate_step_request_preserves_active_fallback_signal(monkeypatch, mocker):
    model = pipeline()
    engine = _make_step_engine(monkeypatch, model)
    forward_steps = 0
    decode = mocker.Mock()
    original_step = model.scheduler_step_maybe_with_cfg

    def step(*args, **kwargs):
        nonlocal forward_steps
        result = original_step(*args, **kwargs)
        if kwargs.get("per_request_scheduler") is None:
            forward_steps += 1
            if forward_steps == 1:
                engine.abort("active")
        return result

    monkeypatch.setattr(model, "scheduler_step_maybe_with_cfg", step)
    monkeypatch.setattr(model, "_vae_decode", decode)

    async def collect(request_id):
        return [output async for output in engine.get_output_stream(request_id)]

    try:
        fallback_params = sampling()
        fallback_params.num_inference_steps = 2
        fallback_req = request(fallback_params, "active")
        fallback_req.use_step_execution = False
        engine.add_request(fallback_req)
        signal_name = fallback_req.cancellation_signal
        assert signal_name is not None

        duplicate_step_req = request(sampling(), "active")
        duplicate_step_req.cancellation_signal = "stale"
        with pytest.raises(ValueError, match="already active"):
            engine.add_request(duplicate_step_req)
        assert duplicate_step_req.cancellation_signal is None
        assert fallback_req.cancellation_signal == signal_name

        reader = SharedMemory(name=signal_name)
        try:
            assert reader.buf[0] == 0
        finally:
            reader.close()

        await engine._check_and_start_background_loop()
        outputs = await asyncio.wait_for(collect("active"), timeout=10)
        assert len(outputs) == 1
        assert outputs[0].finished and outputs[0].aborted
        assert forward_steps == 1
        decode.assert_not_called()
    finally:
        engine.close()


@pytest.mark.parametrize("cancel_after_step", [0, 1, 2])
def test_cancelled_forward_stops_before_more_steps_or_decode(monkeypatch, mocker, cancel_after_step):
    model = pipeline()
    params = sampling()
    params.num_inference_steps = 2
    registry = RequestCancellationRegistry()
    signal = registry.create("req")
    synchronize = mocker.Mock()
    monkeypatch.setattr(current_omni_platform, "synchronize", synchronize)
    decode = mocker.Mock()
    model._vae_decode = decode
    original_step = model.scheduler_step_maybe_with_cfg
    steps = 0

    def step(*args):
        nonlocal steps
        result = original_step(*args)
        steps += 1
        if steps == cancel_after_step:
            registry.cancel(["req"])
        return result

    model.scheduler_step_maybe_with_cfg = step
    try:
        if cancel_after_step == 0:
            registry.cancel(["req"])
        with request_cancellation_scope([signal]), pytest.raises(DiffusionRequestAbortedError):
            model(DiffusionRequestBatch([request(params)]))
        assert steps == cancel_after_step
        decode.assert_not_called()
        synchronize.assert_called_once_with()
        assert model.supports_request_cancellation
    finally:
        registry.close()


def test_cancelled_request_does_not_interrupt_live_batch_peer(monkeypatch, mocker):
    model = pipeline()
    registry = RequestCancellationRegistry()
    signals = [registry.create(request_id) for request_id in ("cancelled", "live")]
    synchronize = mocker.Mock()
    monkeypatch.setattr(current_omni_platform, "synchronize", synchronize)
    try:
        registry.cancel(["cancelled"])
        with request_cancellation_scope(signals):
            outputs = model(DiffusionRequestBatch([request(sampling(), "cancelled"), request(sampling(), "live")]))
        assert len(outputs) == 2
        assert all(output.output is not None for output in outputs)
        synchronize.assert_not_called()
    finally:
        registry.close()

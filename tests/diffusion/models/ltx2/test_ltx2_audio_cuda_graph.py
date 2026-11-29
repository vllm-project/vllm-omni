# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import threading
import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import vllm.distributed.parallel_state as vllm_parallel_state
from torch import nn
from vllm.lora.request import LoRARequest

import vllm_omni.diffusion.models.ltx2.ltx2_audio_cuda_graph as cuda_graph_module
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.distributed.group_coordinator import GroupCoordinator
from vllm_omni.diffusion.lora.manager import DiffusionLoRAManager
from vllm_omni.diffusion.models.ltx2.ltx2_audio_cuda_graph import (
    LTX2AudioCUDAGraphConfig,
    LTX2AudioCUDAGraphRunner,
    _copy_repeated_batch_,
    make_ltx2_audio_graph_key,
)
from vllm_omni.diffusion.models.ltx2.ltx2_audio_transformer import LTX2AudioStaticConditioning
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import NewRequestData
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.cpu
def test_config_defaults_and_preserves_unrelated_additional_config():
    assert LTX2AudioCUDAGraphConfig.from_additional_config(None) == LTX2AudioCUDAGraphConfig()
    assert LTX2AudioCUDAGraphConfig.from_additional_config({"unrelated": {"enabled": True}}) == (
        LTX2AudioCUDAGraphConfig()
    )
    assert LTX2AudioCUDAGraphConfig.from_additional_config(
        {
            "unrelated": {"enabled": True},
            "ltx2_audio_cuda_graph": {"enabled": True, "max_entries": 8},
        }
    ) == LTX2AudioCUDAGraphConfig(enabled=True, max_entries=8)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("additional_config", "error", "message"),
    [
        (True, TypeError, "additional_config must be a mapping"),
        ({"ltx2_audio_cuda_graph": None}, TypeError, "must be a mapping"),
        ({"ltx2_audio_cuda_graph": True}, TypeError, "must be a mapping"),
        ({"ltx2_audio_cuda_graph": {"enable": True}}, ValueError, "Unknown"),
        ({"ltx2_audio_cuda_graph": {"enabled": 1}}, TypeError, "enabled must be a bool"),
        ({"ltx2_audio_cuda_graph": {"max_entries": True}}, ValueError, "positive integer"),
        ({"ltx2_audio_cuda_graph": {"max_entries": 0}}, ValueError, "positive integer"),
        ({"ltx2_audio_cuda_graph": {"max_entries": "4"}}, ValueError, "positive integer"),
        ({"ltx2_audio_cuda_graph": {"audio_length_buckets": [1.0]}}, ValueError, "Unknown"),
    ],
)
def test_config_rejects_invalid_model_options(additional_config, error, message):
    with pytest.raises(error, match=message):
        LTX2AudioCUDAGraphConfig.from_additional_config(additional_config)


def _cpu_inputs(*, tokens: int = 3, context_tokens: int = 2, mask: bool = False, perturb: bool = False):
    batch = 2
    return {
        "audio_hidden_states": torch.randn(batch, tokens, 4, dtype=torch.bfloat16),
        "audio_encoder_hidden_states": torch.randn(batch, context_tokens, 4, dtype=torch.bfloat16),
        "audio_timestep": torch.randn(batch, tokens),
        "audio_sigma": torch.randn(batch),
        "audio_coords": torch.randn(batch, 1, tokens, 2),
        "audio_attention_mask": torch.ones(batch, tokens, dtype=torch.bool) if mask else None,
        "perturbation_mask": torch.ones(batch, 1, 1, dtype=torch.bfloat16) if perturb else None,
        "stg_blocks": [28] if perturb else None,
    }


def _key(inputs):
    return make_ltx2_audio_graph_key(
        inputs["audio_hidden_states"],
        inputs["audio_encoder_hidden_states"],
        inputs["audio_attention_mask"],
        inputs["perturbation_mask"],
        inputs["stg_blocks"],
    )


@pytest.mark.cpu
def test_graph_key_uses_structure_not_values():
    first = _cpu_inputs(mask=True, perturb=True)
    second = _cpu_inputs(mask=True, perturb=True)
    assert _key(first) == _key(second)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("change", "value"),
    [
        ("tokens", 4),
        ("context_tokens", 3),
        ("mask", True),
        ("perturb", True),
    ],
)
def test_graph_key_changes_for_structural_fields(change, value):
    base = _cpu_inputs()
    changed = _cpu_inputs(**{change: value})
    assert _key(base) != _key(changed)


@pytest.mark.cpu
def test_graph_key_canonicalizes_stg_blocks():
    inputs = _cpu_inputs(perturb=True)
    inputs["stg_blocks"] = [28, 4, 28]
    first = _key(inputs)
    inputs["stg_blocks"] = [4, 28]
    assert first == _key(inputs)
    assert first.stg_blocks == (4, 28)


@pytest.mark.cpu
def test_graph_key_and_static_copy_expand_hidden_batch_without_repeat_tensor():
    inputs = _cpu_inputs()
    source = inputs["audio_hidden_states"]
    destination = torch.empty(6, *source.shape[1:], dtype=source.dtype)

    _copy_repeated_batch_(destination, source, 3)
    key = make_ltx2_audio_graph_key(
        source,
        torch.empty(6, *inputs["audio_encoder_hidden_states"].shape[1:]),
        None,
        None,
        None,
        hidden_batch_repeats=3,
    )

    torch.testing.assert_close(destination, source.repeat(3, 1, 1))
    assert key.hidden_shape == (6, 3, 4)


class _EagerTransformer:
    def __call__(self, **kwargs):
        return kwargs["audio_hidden_states"] + 1


def _audio_graph_worker(graph_runner, *, with_lora_manager=True):
    worker = object.__new__(DiffusionWorker)
    worker.od_config = SimpleNamespace(diffusion_flashinfer_autotune=False)
    worker.model_runner = Mock(spec=DiffusionModelRunner)
    worker.model_runner.pipeline = nn.Module()
    worker.model_runner.pipeline.audio_graph_runner = graph_runner
    worker.model_runner.execute_model.return_value = DiffusionOutput(output=None)
    worker.lora_manager = Mock(spec=DiffusionLoRAManager) if with_lora_manager else None
    return worker


@pytest.mark.cpu
@pytest.mark.parametrize("graph_enabled", [False, True])
@pytest.mark.parametrize("with_lora_manager", [False, True])
@pytest.mark.parametrize("dp_envelope", [False, True])
def test_worker_rejects_audio_graph_lora_before_activation(monkeypatch, graph_enabled, with_lora_manager, dp_envelope):
    runner = LTX2AudioCUDAGraphRunner(_EagerTransformer(), device="cpu") if graph_enabled else None
    worker = _audio_graph_worker(runner, with_lora_manager=with_lora_manager)
    request = OmniDiffusionRequest(
        prompt="A piano melody",
        sampling_params=OmniDiffusionSamplingParams(
            lora_request=LoRARequest("audio", 1, "/unused/adapter"),
        ),
        request_id="audio-lora",
    )
    req = request
    if dp_envelope:
        monkeypatch.setattr("vllm_omni.diffusion.distributed.parallel_state.get_data_parallel_rank", lambda: 0)
        req = [NewRequestData(request_id=request.request_id, req=request)]
    if graph_enabled:
        with pytest.raises(ValueError, match="LoRA.*LTX2 audio CUDA Graph"):
            worker.execute_model(req, worker.od_config)
        worker.model_runner.execute_model.assert_not_called()
        if worker.lora_manager is not None:
            worker.lora_manager.set_request_adapters.assert_not_called()
    else:
        worker.execute_model(req, worker.od_config)
        worker.model_runner.execute_model.assert_called_once()
        if worker.lora_manager is not None:
            worker.lora_manager.set_request_adapters.assert_called_once_with(request.sampling_params.lora_request, 1.0)


@pytest.mark.cpu
def test_incompatible_inputs_fall_back_without_failed_key():
    runner = LTX2AudioCUDAGraphRunner(_EagerTransformer(), device="cpu")
    inputs = _cpu_inputs()
    output = runner(**inputs)
    torch.testing.assert_close(output, inputs["audio_hidden_states"] + 1)
    assert output.shape == (2, 3, 4)
    assert runner.last_call_info["reason"] == "incompatible_inputs"
    assert runner.stats_snapshot()["eager"] == 1
    assert runner.stats_snapshot()["eager_incompatible_inputs"] == 1
    assert runner.stats_snapshot()["failed_key_count"] == 0


@pytest.mark.cpu
def test_incompatible_inputs_expand_hidden_batch_for_eager_fallback():
    runner = LTX2AudioCUDAGraphRunner(_EagerTransformer(), device="cpu")
    inputs = _cpu_inputs()
    repeats = 3
    for name in (
        "audio_encoder_hidden_states",
        "audio_timestep",
        "audio_sigma",
        "audio_coords",
    ):
        value = inputs[name]
        inputs[name] = value.repeat((repeats,) + (1,) * (value.ndim - 1))

    output = runner(**inputs, audio_hidden_states_repeats=repeats)

    torch.testing.assert_close(output, inputs["audio_hidden_states"].repeat(repeats, 1, 1) + 1)
    assert output.shape == (6, 3, 4)
    assert runner.last_call_info["reason"] == "incompatible_inputs"


@pytest.mark.cpu
@pytest.mark.parametrize("tp_size", [1, 2])
def test_capture_uses_distributed_context_and_runner_pool(monkeypatch, tp_size):
    runner = LTX2AudioCUDAGraphRunner(_EagerTransformer(), device="cuda")
    inputs = _cpu_inputs()
    capture_inputs = {
        "hidden_states": inputs["audio_hidden_states"],
        "context": inputs["audio_encoder_hidden_states"],
        "timestep": inputs["audio_timestep"],
        "sigma": inputs["audio_sigma"],
        "coords": inputs["audio_coords"],
        "rotary_cos": None,
        "rotary_sin": None,
        "attention_mask": None,
        "perturbation_mask": None,
        "stg_blocks": None,
    }
    events: list[tuple[object, ...]] = []
    outputs = [inputs["audio_hidden_states"] + 1, inputs["audio_hidden_states"] + 2]
    pool = object()
    graph = object()
    capture_stream = object()
    caller_stream = SimpleNamespace(wait_stream=lambda stream: events.append(("caller_wait", stream)))
    created_streams = []

    class CaptureGroup:
        def __init__(self, name, world_size):
            self.name = name
            self.world_size = world_size

        @contextmanager
        def graph_capture(self, context):
            events.append((f"{self.name}_enter", self.world_size, context.stream))
            try:
                yield context
            finally:
                events.append((f"{self.name}_exit", self.world_size, context.stream))

    @contextmanager
    def cuda_capture(actual_graph, *, pool, stream, capture_error_mode):
        events.append(("cuda_enter", actual_graph, pool, stream, capture_error_mode))
        try:
            yield
        finally:
            events.append(("cuda_exit", actual_graph))

    def call_transformer(**_kwargs):
        events.append(("forward", len(outputs)))
        return outputs.pop(0)

    def make_stream(*, device):
        created_streams.append(device)
        return capture_stream

    monkeypatch.setattr(vllm_parallel_state, "get_tp_group", lambda: CaptureGroup("tp", tp_size))
    monkeypatch.setattr(vllm_parallel_state, "get_pp_group", lambda: CaptureGroup("pp", 1))
    monkeypatch.setattr(vllm_parallel_state, "get_dp_group", lambda: CaptureGroup("dp", 1))
    monkeypatch.setattr(cuda_graph_module, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(cuda_graph_module, "graph_capture", vllm_parallel_state.graph_capture)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: caller_stream)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    monkeypatch.setattr(torch.cuda, "graph", cuda_capture)
    monkeypatch.setattr(
        torch.accelerator,
        "synchronize",
        lambda *_args, **_kwargs: pytest.fail("warmup must not add a device-wide synchronization"),
    )
    monkeypatch.setattr(torch.cuda, "Stream", make_stream)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: pool)
    monkeypatch.setattr(runner, "_call_transformer", call_transformer)

    entry, initial_output = runner._capture(**capture_inputs)

    assert initial_output is not entry.static_output
    torch.testing.assert_close(initial_output, inputs["audio_hidden_states"] + 1)
    torch.testing.assert_close(entry.static_output, inputs["audio_hidden_states"] + 2)
    assert created_streams == [torch.device("cuda")]
    assert events == [
        ("tp_enter", tp_size, capture_stream),
        ("pp_enter", 1, capture_stream),
        ("dp_enter", 1, capture_stream),
        ("forward", 2),
        ("cuda_enter", graph, pool, capture_stream, "thread_local"),
        ("forward", 1),
        ("cuda_exit", graph),
        ("dp_exit", 1, capture_stream),
        ("pp_exit", 1, capture_stream),
        ("tp_exit", tp_size, capture_stream),
        ("caller_wait", capture_stream),
    ]


@pytest.mark.cpu
def test_capture_context_exits_when_capture_raises(monkeypatch):
    runner = LTX2AudioCUDAGraphRunner(_EagerTransformer(), device="cuda")
    inputs = _cpu_inputs()
    events = []
    capture_stream = object()
    caller_stream = SimpleNamespace(wait_stream=lambda stream: events.append(("caller_wait", stream)))

    @contextmanager
    def distributed_capture(*, device):
        events.append("distributed_enter")
        try:
            yield SimpleNamespace(stream=capture_stream)
        finally:
            events.append("distributed_exit")

    @contextmanager
    def cuda_capture(*_args, **_kwargs):
        events.append("cuda_enter")
        try:
            yield
        finally:
            events.append("cuda_exit")

    calls = 0

    def call_transformer(**_kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("capture failed")
        return inputs["audio_hidden_states"]

    monkeypatch.setattr(cuda_graph_module, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(cuda_graph_module, "graph_capture", distributed_capture)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: caller_stream)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(torch.cuda, "graph", cuda_capture)
    monkeypatch.setattr(runner, "_call_transformer", call_transformer)

    with pytest.raises(RuntimeError, match="capture failed"):
        runner._capture(
            hidden_states=inputs["audio_hidden_states"],
            context=inputs["audio_encoder_hidden_states"],
            timestep=inputs["audio_timestep"],
            sigma=inputs["audio_sigma"],
            coords=inputs["audio_coords"],
            rotary_cos=None,
            rotary_sin=None,
            attention_mask=None,
            perturbation_mask=None,
            stg_blocks=None,
        )

    assert events == [
        "distributed_enter",
        "cuda_enter",
        "cuda_exit",
        "distributed_exit",
        ("caller_wait", capture_stream),
    ]


@pytest.mark.cpu
def test_diffusion_group_capture_hook_uses_shared_context_stream(monkeypatch):
    coordinator = object.__new__(GroupCoordinator)
    coordinator.device = torch.device("cuda")
    current_stream = object()
    capture_stream = SimpleNamespace(wait_stream_calls=[])
    capture_stream.wait_stream = capture_stream.wait_stream_calls.append
    context = SimpleNamespace(stream=capture_stream)
    entered_streams = []

    @contextmanager
    def use_stream(stream):
        entered_streams.append(stream)
        yield

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: current_stream)
    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    monkeypatch.setattr(
        torch.cuda,
        "Stream",
        lambda **_kwargs: pytest.fail("the shared graph capture context already owns the stream"),
    )

    with coordinator.graph_capture(context) as returned_context:
        assert returned_context is context

    assert entered_streams == [capture_stream]
    assert capture_stream.wait_stream_calls == [current_stream]


@pytest.mark.cpu
def test_mock_cache_hit_lru_and_eviction(monkeypatch):
    runner = LTX2AudioCUDAGraphRunner(_EagerTransformer(), max_graphs=2, device="cuda")
    monkeypatch.setattr(runner, "_inputs_are_compatible", lambda **_kwargs: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    captures = []

    def capture(**kwargs):
        captures.append(tuple(kwargs["hidden_states"].shape))
        tensor = kwargs["hidden_states"].clone()
        return (
            SimpleNamespace(
                graph=SimpleNamespace(replay=lambda: None),
                static_hidden_states=tensor,
                static_context=kwargs["context"].clone(),
                static_timestep=kwargs["timestep"].clone(),
                static_sigma=kwargs["sigma"].clone(),
                static_coords=kwargs["coords"].clone(),
                static_rotary_cos=None,
                static_rotary_sin=None,
                static_attention_mask=None,
                static_perturbation_mask=None,
                static_output=tensor,
            ),
            tensor,
        )

    monkeypatch.setattr(runner, "_capture", capture)
    one = _cpu_inputs(tokens=3)
    two = _cpu_inputs(tokens=4)
    three = _cpu_inputs(tokens=5)
    runner(**one)
    runner(**two)
    runner(**one)
    runner(**three)
    assert captures == [(2, 3, 4), (2, 4, 4), (2, 5, 4)]
    stats = runner.stats_snapshot()
    assert stats["hits"] == 1
    assert stats["captures"] == 3
    assert stats["evictions"] == 1
    assert list(runner._cache)[0] == _key(one)


@pytest.mark.cpu
def test_cache_miss_returns_warmup_output_without_replay(monkeypatch):
    runner = LTX2AudioCUDAGraphRunner(_EagerTransformer(), device="cuda")
    monkeypatch.setattr(runner, "_inputs_are_compatible", lambda **_kwargs: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    inputs = _cpu_inputs()
    replay = Mock()
    captured_output = inputs["audio_hidden_states"] + 1

    def capture(**kwargs):
        return (
            SimpleNamespace(
                graph=SimpleNamespace(replay=replay),
                static_hidden_states=kwargs["hidden_states"].clone(),
                static_context=kwargs["context"].clone(),
                static_timestep=kwargs["timestep"].clone(),
                static_sigma=kwargs["sigma"].clone(),
                static_coords=kwargs["coords"].clone(),
                static_rotary_cos=None,
                static_rotary_sin=None,
                static_attention_mask=None,
                static_perturbation_mask=None,
                static_output=torch.empty_like(captured_output),
            ),
            captured_output,
        )

    monkeypatch.setattr(runner, "_capture", capture)

    before = runner.stats_snapshot()
    output = runner(**inputs)

    replay.assert_not_called()
    torch.testing.assert_close(output, captured_output)
    assert output.data_ptr() == captured_output.data_ptr()
    assert runner.last_call_info["mode"] == "capture"

    runner(**inputs)

    replay.assert_called_once_with()
    delta = runner.record_request_stats(before)
    assert delta["calls"] == 2
    assert delta["captures"] == 1
    assert delta["hits"] == 1
    assert delta["eager"] == 0
    assert delta["cache_size"] == 1
    assert runner.last_request_stats == delta


@pytest.mark.cpu
def test_request_scope_copies_static_conditioning_once_per_request(monkeypatch):
    runner = LTX2AudioCUDAGraphRunner(_EagerTransformer(), device="cuda")
    monkeypatch.setattr(runner, "_inputs_are_compatible", lambda **_kwargs: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def capture(**kwargs):
        tensor = kwargs["hidden_states"].clone()
        return (
            SimpleNamespace(
                graph=SimpleNamespace(replay=lambda: None),
                static_hidden_states=tensor,
                static_context=kwargs["context"].clone(),
                static_timestep=kwargs["timestep"].clone(),
                static_sigma=kwargs["sigma"].clone(),
                static_coords=kwargs["coords"].clone(),
                static_rotary_cos=None,
                static_rotary_sin=None,
                static_attention_mask=None,
                static_perturbation_mask=None,
                static_output=tensor,
                request_generation=None,
            ),
            tensor,
        )

    monkeypatch.setattr(runner, "_capture", capture)
    first = _cpu_inputs()
    changed = {**first, "audio_encoder_hidden_states": first["audio_encoder_hidden_states"] + 5}

    with runner.request_scope():
        runner(**first)
        runner(**changed)
        entry = runner._cache[_key(first)]
        torch.testing.assert_close(entry.static_context, first["audio_encoder_hidden_states"])

    assert runner.last_request_stats["calls"] == 2
    assert runner.last_request_stats["captures"] == 1
    assert runner.last_request_stats["hits"] == 1

    with runner.request_scope():
        runner(**changed)
        torch.testing.assert_close(entry.static_context, changed["audio_encoder_hidden_states"])

    assert runner.last_request_stats["calls"] == 1
    assert runner.last_request_stats["captures"] == 0
    assert runner.last_request_stats["hits"] == 1


@pytest.mark.cpu
def test_capture_failure_is_bounded_and_not_retried(monkeypatch):
    runner = LTX2AudioCUDAGraphRunner(_EagerTransformer(), max_graphs=1, device="cuda")
    restore_eager = Mock()
    runner.restore_eager = restore_eager
    monkeypatch.setattr(runner, "_inputs_are_compatible", lambda **_kwargs: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    attempts = 0

    def fail(**_kwargs):
        nonlocal attempts
        attempts += 1
        raise RuntimeError("capture failed")

    monkeypatch.setattr(runner, "_capture", fail)
    first = _cpu_inputs(tokens=3)
    second = _cpu_inputs(tokens=4)
    runner(**first)
    runner(**first)
    runner(**second)
    assert attempts == 2
    stats = runner.stats_snapshot()
    assert stats["capture_failures"] == 2
    assert stats["eager_capture_failure"] == 2
    assert stats["eager_previous_capture_failure"] == 1
    assert stats["failed_key_count"] == 1
    restore_eager.assert_not_called()


@pytest.mark.cpu
def test_capture_oom_releases_tensors_before_eager_retry(monkeypatch):
    runner = LTX2AudioCUDAGraphRunner(_EagerTransformer(), device="cpu")
    monkeypatch.setattr(runner, "_inputs_are_compatible", lambda **_kwargs: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    capture_tensors = []

    def fail_capture(**_kwargs):
        temporary = torch.empty(1)
        capture_tensors.append(weakref.ref(temporary))
        raise torch.OutOfMemoryError("capture OOM")

    def eager_forward(**inputs):
        assert capture_tensors[0]() is None
        return inputs["audio_hidden_states"] + 1

    monkeypatch.setattr(runner, "_capture", fail_capture)
    runner.transformer = eager_forward
    inputs = _cpu_inputs()
    torch.testing.assert_close(runner(**inputs), inputs["audio_hidden_states"] + 1)


@pytest.mark.cpu
def test_peer_capture_failure_prevents_local_cache_insertion(monkeypatch):
    runner = LTX2AudioCUDAGraphRunner(_EagerTransformer(), device="cuda")
    inputs = _cpu_inputs()
    key = _key(inputs)
    tp_group = SimpleNamespace(world_size=2, cpu_group=object())

    monkeypatch.setattr(runner, "_inputs_are_compatible", lambda **_kwargs: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        runner,
        "_capture",
        lambda **_kwargs: (SimpleNamespace(request_generation=None), inputs["audio_hidden_states"] + 2),
    )
    monkeypatch.setattr(cuda_graph_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(cuda_graph_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(cuda_graph_module, "get_tp_group", lambda: tp_group)

    def gather(statuses, local_status, *, group):
        assert group is tp_group.cpu_group
        statuses[:] = [local_status, (key, "RuntimeError: peer capture failed")]

    monkeypatch.setattr(cuda_graph_module.dist, "all_gather_object", gather)

    output = runner(**inputs)

    torch.testing.assert_close(output, inputs["audio_hidden_states"] + 1)
    assert runner.last_call_info["reason"] == "capture_failure"
    assert runner.stats_snapshot()["cache_size"] == 0
    assert runner.stats_snapshot()["failed_key_count"] == 1


@pytest.mark.cpu
def test_capture_result_rejects_different_tp_graph_keys(monkeypatch):
    runner = LTX2AudioCUDAGraphRunner(_EagerTransformer(), device="cuda")
    key = _key(_cpu_inputs(tokens=3))
    peer_key = _key(_cpu_inputs(tokens=4))
    tp_group = SimpleNamespace(world_size=2, cpu_group=object())

    monkeypatch.setattr(cuda_graph_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(cuda_graph_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(cuda_graph_module, "get_tp_group", lambda: tp_group)

    def gather(statuses, local_status, *, group):
        assert group is tp_group.cpu_group
        statuses[:] = [local_status, (peer_key, None)]

    monkeypatch.setattr(cuda_graph_module.dist, "all_gather_object", gather)

    with pytest.raises(RuntimeError, match="keys differ across TP ranks"):
        runner._synchronize_capture_result(key, None)


@pytest.mark.cpu
def test_clear_resets_lifecycle():
    runner = LTX2AudioCUDAGraphRunner(_EagerTransformer(), device="cpu")
    runner._stats["calls"] = 2
    runner._failed_keys[_key(_cpu_inputs())] = None
    runner._graph_pool = object()
    runner.clear()
    assert runner._graph_pool is None
    assert runner.stats_snapshot()["calls"] == 0
    assert runner.stats_snapshot()["failed_key_count"] == 0
    assert runner.last_request_stats == {}


@pytest.mark.cpu
def test_active_outer_capture_uses_eager_without_mutating_cache(monkeypatch):
    runner = LTX2AudioCUDAGraphRunner(_EagerTransformer(), device="cuda")
    monkeypatch.setattr(runner, "_inputs_are_compatible", lambda **_kwargs: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    capture = Mock(side_effect=AssertionError("must not capture"))
    monkeypatch.setattr(runner, "_capture", capture)
    inputs = _cpu_inputs()

    output = runner(**inputs)

    torch.testing.assert_close(output, inputs["audio_hidden_states"] + 1)
    assert runner.last_call_info == {"mode": "eager", "reason": "active_capture"}
    assert runner.stats_snapshot()["captures"] == 0
    assert runner.stats_snapshot()["cache_size"] == 0
    assert runner.stats_snapshot()["eager_active_capture"] == 1
    capture.assert_not_called()


class _TinyAudioTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16, device="cuda")

    def forward(
        self,
        audio_hidden_states,
        audio_encoder_hidden_states,
        audio_timestep,
        *,
        audio_sigma,
        audio_coords,
        audio_attention_mask=None,
        audio_static_conditioning=None,
        attention_kwargs=None,
    ):
        if audio_static_conditioning is not None:
            audio_encoder_hidden_states = audio_static_conditioning.encoder_hidden_states
        out = self.proj(audio_hidden_states)
        out = out + audio_encoder_hidden_states.mean(dim=1, keepdim=True)
        out = out + audio_timestep.unsqueeze(-1).to(out.dtype) * 0.01
        out = out + audio_sigma[:, None, None].to(out.dtype) * 0.02
        if audio_static_conditioning is None:
            position = audio_coords[:, 0, :, :1]
        else:
            position = audio_static_conditioning.rotary_emb[0][:, 0, :, :1]
        out = out + position.to(out.dtype) * 0.03
        if audio_attention_mask is not None:
            out = out * audio_attention_mask.unsqueeze(-1)
        perturbation = (attention_kwargs or {}).get("ltx_perturbation_kwargs", {})
        if perturbation:
            out = out + perturbation["audio_self_attention_mask"] * 0.04
        return out


def _cuda_inputs(*, tokens=3, value=1.0, mask=True, perturb=True):
    batch = 2
    return {
        "audio_hidden_states": torch.full((batch, tokens, 4), value, dtype=torch.bfloat16, device="cuda"),
        "audio_encoder_hidden_states": torch.full((batch, 2, 4), value + 1, dtype=torch.bfloat16, device="cuda"),
        "audio_timestep": torch.full((batch, tokens), value + 2, dtype=torch.float32, device="cuda"),
        "audio_sigma": torch.full((batch,), value + 3, dtype=torch.float32, device="cuda"),
        "audio_coords": torch.full((batch, 1, tokens, 2), value + 4, dtype=torch.float32, device="cuda"),
        "audio_attention_mask": torch.ones(batch, tokens, dtype=torch.bool, device="cuda") if mask else None,
        "perturbation_mask": (
            torch.full((batch, 1, 1), value + 5, dtype=torch.bfloat16, device="cuda") if perturb else None
        ),
        "stg_blocks": [28] if perturb else None,
    }


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_worker_rejects_same_shape_lora_after_base_graph_warmup():
    runner = LTX2AudioCUDAGraphRunner(_TinyAudioTransformer().eval())
    inputs = _cuda_inputs(value=1)
    worker = _audio_graph_worker(runner)
    worker.model_runner.execute_model.side_effect = lambda req, **kwargs: DiffusionOutput(output=runner(**inputs))
    request = OmniDiffusionRequest(
        prompt="A piano melody",
        sampling_params=OmniDiffusionSamplingParams(),
        request_id="base-audio",
    )

    with torch.inference_mode():
        base_output = worker.execute_model(request, worker.od_config).output.clone()
        assert runner.stats_snapshot()["captures"] == 1
        worker.lora_manager.set_request_adapters.reset_mock()
        request.sampling_params.lora_request = LoRARequest("audio", 1, "/unused/adapter")
        with pytest.raises(ValueError, match="LoRA.*LTX2 audio CUDA Graph"):
            worker.execute_model(request, worker.od_config)
        worker.lora_manager.set_request_adapters.assert_not_called()
        assert runner.stats_snapshot()["calls"] == 1
        assert runner.stats_snapshot()["hits"] == 0

        request.sampling_params.lora_request = None
        next_output = worker.execute_model(request, worker.od_config).output
    torch.testing.assert_close(next_output, base_output, rtol=0, atol=0)
    assert runner.stats_snapshot()["captures"] == 1
    assert runner.stats_snapshot()["hits"] == 1


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_graph_matches_eager_and_replay_uses_static_output():
    torch.manual_seed(7)
    transformer = _TinyAudioTransformer().eval()
    runner = LTX2AudioCUDAGraphRunner(transformer, max_graphs=2)
    first_inputs = _cuda_inputs(value=1)
    second_inputs = _cuda_inputs(value=2)
    with torch.inference_mode():
        first_eager = runner._call_transformer(
            hidden_states=first_inputs["audio_hidden_states"],
            context=first_inputs["audio_encoder_hidden_states"],
            timestep=first_inputs["audio_timestep"],
            sigma=first_inputs["audio_sigma"],
            coords=first_inputs["audio_coords"],
            attention_mask=first_inputs["audio_attention_mask"],
            perturbation_mask=first_inputs["perturbation_mask"],
            stg_blocks=(28,),
        ).clone()
        first_graph = runner(**first_inputs)
        preserved = first_graph.clone()
        second_eager = runner._call_transformer(
            hidden_states=second_inputs["audio_hidden_states"],
            context=second_inputs["audio_encoder_hidden_states"],
            timestep=second_inputs["audio_timestep"],
            sigma=second_inputs["audio_sigma"],
            coords=second_inputs["audio_coords"],
            attention_mask=second_inputs["audio_attention_mask"],
            perturbation_mask=second_inputs["perturbation_mask"],
            stg_blocks=(28,),
        ).clone()
        second_graph = runner(**second_inputs)
    torch.accelerator.synchronize("cuda")
    torch.testing.assert_close(first_graph, first_eager, rtol=0, atol=0)
    torch.testing.assert_close(second_graph, second_eager, rtol=0, atol=0)
    torch.testing.assert_close(first_graph, preserved, rtol=0, atol=0)
    assert first_graph.data_ptr() != runner._cache[_key(first_inputs)].static_output.data_ptr()
    assert second_graph.data_ptr() == runner._cache[_key(second_inputs)].static_output.data_ptr()
    assert runner.stats_snapshot()["captures"] == 1
    assert runner.stats_snapshot()["hits"] == 1


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_graph_replays_request_scoped_static_conditioning():
    transformer = _TinyAudioTransformer().eval()
    runner = LTX2AudioCUDAGraphRunner(transformer, max_graphs=1)
    first_inputs = _cuda_inputs(value=1)
    second_inputs = _cuda_inputs(value=2)

    def conditioning(inputs, value):
        batch, tokens, _ = inputs["audio_hidden_states"].shape
        rotary = torch.full((batch, 1, tokens, 2), value, dtype=torch.bfloat16, device="cuda")
        return LTX2AudioStaticConditioning(
            encoder_hidden_states=inputs["audio_encoder_hidden_states"],
            rotary_emb=(rotary, rotary + 1),
        )

    first_conditioning = conditioning(first_inputs, 6)
    second_conditioning = conditioning(second_inputs, 7)
    with torch.inference_mode():
        first_expected = runner._call_transformer(
            hidden_states=first_inputs["audio_hidden_states"],
            context=first_conditioning.encoder_hidden_states,
            timestep=first_inputs["audio_timestep"],
            sigma=first_inputs["audio_sigma"],
            coords=None,
            attention_mask=first_inputs["audio_attention_mask"],
            perturbation_mask=first_inputs["perturbation_mask"],
            stg_blocks=(28,),
            rotary_cos=first_conditioning.rotary_emb[0],
            rotary_sin=first_conditioning.rotary_emb[1],
        ).clone()
        first_actual = runner(**first_inputs, audio_static_conditioning=first_conditioning)
        second_expected = runner._call_transformer(
            hidden_states=second_inputs["audio_hidden_states"],
            context=second_conditioning.encoder_hidden_states,
            timestep=second_inputs["audio_timestep"],
            sigma=second_inputs["audio_sigma"],
            coords=None,
            attention_mask=second_inputs["audio_attention_mask"],
            perturbation_mask=second_inputs["perturbation_mask"],
            stg_blocks=(28,),
            rotary_cos=second_conditioning.rotary_emb[0],
            rotary_sin=second_conditioning.rotary_emb[1],
        ).clone()
        second_actual = runner(**second_inputs, audio_static_conditioning=second_conditioning)
    torch.accelerator.synchronize("cuda")

    torch.testing.assert_close(first_actual, first_expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(second_actual, second_expected, rtol=0.0, atol=0.0)
    assert runner.stats_snapshot()["captures"] == 1
    assert runner.stats_snapshot()["hits"] == 1


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_graph_expands_cfg_hidden_batch_inside_static_buffer():
    transformer = _TinyAudioTransformer().eval()
    runner = LTX2AudioCUDAGraphRunner(transformer, max_graphs=1)
    inputs = _cuda_inputs(value=1)
    inputs["audio_hidden_states"] = inputs["audio_hidden_states"][:1]
    repeated_hidden_states = inputs["audio_hidden_states"].repeat(2, 1, 1)

    with torch.inference_mode():
        expected = runner._call_transformer(
            hidden_states=repeated_hidden_states,
            context=inputs["audio_encoder_hidden_states"],
            timestep=inputs["audio_timestep"],
            sigma=inputs["audio_sigma"],
            coords=inputs["audio_coords"],
            attention_mask=inputs["audio_attention_mask"],
            perturbation_mask=inputs["perturbation_mask"],
            stg_blocks=(28,),
        ).clone()
        first = runner(**inputs, audio_hidden_states_repeats=2)
        second = runner(**inputs, audio_hidden_states_repeats=2)
    torch.accelerator.synchronize("cuda")

    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)
    entry = next(iter(runner._cache.values()))
    torch.testing.assert_close(entry.static_hidden_states, repeated_hidden_states, rtol=0, atol=0)
    assert second.data_ptr() == entry.static_output.data_ptr()


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_runner_pool_supports_two_serial_signatures():
    transformer = _TinyAudioTransformer().eval()
    runner = LTX2AudioCUDAGraphRunner(transformer, max_graphs=2)
    short = _cuda_inputs(tokens=3, value=1, mask=False, perturb=False)
    long = _cuda_inputs(tokens=5, value=2, mask=False, perturb=False)
    with torch.inference_mode():
        short_first = runner(**short)
        long_first = runner(**long)
        short_second = runner(**short)
    torch.accelerator.synchronize("cuda")
    torch.testing.assert_close(short_first, short_second, rtol=0, atol=0)
    assert long_first.shape == (2, 5, 4)
    assert runner.stats_snapshot()["captures"] == 2
    assert runner.stats_snapshot()["hits"] == 1


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_graph_recaptures_after_clear():
    transformer = _TinyAudioTransformer().eval()
    runner = LTX2AudioCUDAGraphRunner(transformer, max_graphs=2)
    inputs = _cuda_inputs(value=1)
    with torch.inference_mode():
        expected = runner(**inputs).clone()
        for _ in range(2):
            runner.clear()
            runner(**inputs)
            actual = runner(**inputs).clone()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert runner.stats_snapshot()["captures"] == 1
    assert runner.stats_snapshot()["hits"] == 1
    assert runner.stats_snapshot()["capture_failures"] == 0


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_graph_runners_with_disjoint_lifetimes_capture_independently():
    for _ in range(2):
        runner = LTX2AudioCUDAGraphRunner(_TinyAudioTransformer().eval(), max_graphs=1)
        with torch.inference_mode():
            runner(**_cuda_inputs(value=1))
            runner(**_cuda_inputs(value=2))
        torch.accelerator.synchronize("cuda")
        assert runner.stats_snapshot()["captures"] == 1
        assert runner.stats_snapshot()["capture_failures"] == 0
        del runner


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_graph_can_capture_and_replay_from_sequential_python_threads():
    transformer = _TinyAudioTransformer().eval()
    runner = LTX2AudioCUDAGraphRunner(transformer, max_graphs=1)
    inputs = [_cuda_inputs(value=1), _cuda_inputs(value=2)]
    outputs: list[torch.Tensor | None] = [None, None]
    errors: list[BaseException] = []

    def run(index: int) -> None:
        try:
            with torch.inference_mode():
                outputs[index] = runner(**inputs[index])
            torch.accelerator.synchronize("cuda")
        except BaseException as exc:  # noqa: BLE001 - propagate thread failures
            errors.append(exc)

    first = threading.Thread(target=run, args=(0,))
    first.start()
    first.join()
    second = threading.Thread(target=run, args=(1,))
    second.start()
    second.join()

    assert not errors
    with torch.inference_mode():
        expected = [
            runner._call_transformer(
                hidden_states=value["audio_hidden_states"],
                context=value["audio_encoder_hidden_states"],
                timestep=value["audio_timestep"],
                sigma=value["audio_sigma"],
                coords=value["audio_coords"],
                attention_mask=value["audio_attention_mask"],
                perturbation_mask=value["perturbation_mask"],
                stg_blocks=(28,),
            )
            for value in inputs
        ]
    torch.accelerator.synchronize("cuda")
    assert outputs[0] is not None and outputs[1] is not None
    torch.testing.assert_close(outputs[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(outputs[1], expected[1], rtol=0, atol=0)
    assert runner.stats_snapshot()["captures"] == 1
    assert runner.stats_snapshot()["hits"] == 1
    assert runner.stats_snapshot()["eager"] == 0


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("compatible_inputs", [True, False])
def test_lazy_compile_failure_restores_eager_forward(monkeypatch, compatible_inputs):
    from vllm_omni.diffusion.models.ltx2.ltx2_audio_runtime import LTXAudioRuntime

    class Block(nn.Module):
        def forward(self, x):
            return x.sin() + 1

    class Transformer(nn.Module):
        _repeated_blocks = ["Block"]

        def __init__(self):
            super().__init__()
            self.block = Block()

        def prepare_regional_compile(self):
            pass

        def forward(self, audio_hidden_states, **kwargs):
            return self.block(audio_hidden_states)

    backend_calls = []

    def failing_backend(gm, example_inputs, **kwargs):
        backend_calls.append(1)
        raise RuntimeError("injected lazy compilation failure")

    real_compile = torch.compile

    def compile_with_failure(model, *args, **kwargs):
        return real_compile(model, *args, backend=failing_backend, **kwargs)

    transformer = Transformer().eval()
    runner = LTX2AudioCUDAGraphRunner(
        transformer, device=torch.device("cuda", torch.accelerator.current_device_index())
    )
    pipeline = SimpleNamespace(
        transformer=transformer,
        audio_graph_runner=runner,
        od_config=SimpleNamespace(diffusion_compile_dynamic=True),
        _audio_cuda_graph_config=LTX2AudioCUDAGraphConfig(enabled=True),
    )
    inputs = _cuda_inputs()
    if not compatible_inputs:
        inputs["audio_hidden_states"] = inputs["audio_hidden_states"].float()
    original_forward = transformer.block.forward
    monkeypatch.setattr(torch, "compile", compile_with_failure)
    with torch.inference_mode(), torch._dynamo.config.patch(suppress_errors=False):
        expected = transformer(**inputs)
        LTXAudioRuntime.setup_audio_cuda_graph_compile(pipeline)
        assert not backend_calls  # torch.compile only installed lazy wrappers.
        first = runner(**inputs).clone()
        second = runner(**inputs).clone()
        torch.testing.assert_close(first, expected, rtol=0, atol=0)
        torch.testing.assert_close(second, expected, rtol=0, atol=0)
        assert transformer.block.forward == original_forward
        assert len(backend_calls) == 1
        if compatible_inputs:
            assert runner.stats_snapshot()["capture_failures"] == 1
            assert runner.stats_snapshot()["eager_previous_capture_failure"] == 1
        runner.clear()
        runner(**inputs)
        actual = runner(**inputs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert len(backend_calls) == 1
        if compatible_inputs:
            assert runner.stats_snapshot()["captures"] == 1
            assert runner.stats_snapshot()["hits"] == 1
        runner.clear()

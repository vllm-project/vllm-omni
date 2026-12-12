# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import inspect
import queue
import threading
from contextlib import contextmanager
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
from vllm.utils.mem_utils import GiB_bytes

import vllm_omni.diffusion.diffusion_engine as diffusion_engine_module
import vllm_omni.diffusion.torch_tweak as torch_tweak_module
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, _RpcTask
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.forward_context import get_forward_context
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID
from vllm_omni.diffusion.torch_tweak import TorchTweakModules, TorchTweakSettings, tune_with_torch_tweak
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

CPU = torch.device("cpu")

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _Vae(nn.Linear):
    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return 2 * self(x)


class _Pipeline(nn.Module):
    _torch_tweak_modules: tuple[str, ...] = ("transformer",)

    def __init__(self) -> None:
        super().__init__()
        self.transformer = nn.Linear(2, 1)
        self.text_encoder = nn.Linear(2, 1)
        self.vae = _Vae(2, 1)


class _FakeTunedModule:
    def __init__(self, pending_shapes: int = 0, error: Exception | None = None) -> None:
        self.pending_shapes = pending_shapes
        self.untuned_depth = 0
        self.resets = 0
        self._error = error

    def tune_pending(self, max_shapes: int) -> int:
        assert max_shapes == 1
        if self._error is not None:
            raise self._error
        self.pending_shapes -= 1
        return 1

    def reset(self) -> None:
        self.resets += 1
        self.pending_shapes = 0

    @contextmanager
    def untuned(self):
        self.untuned_depth += 1
        try:
            yield
        finally:
            self.untuned_depth -= 1


@pytest.fixture(autouse=True)
def free_memory(monkeypatch) -> list[int]:
    """The free device memory in bytes that each later read returns, the last value repeating."""
    readings = [64 * GiB_bytes]
    platform = torch_tweak_module.current_omni_platform
    monkeypatch.setattr(platform, "empty_cache", lambda: None)
    monkeypatch.setattr(
        platform, "get_free_memory", lambda device=None: readings.pop(0) if len(readings) > 1 else readings[0]
    )
    return readings


@pytest.fixture
def on_xpu(monkeypatch):
    monkeypatch.setattr(torch_tweak_module.current_omni_platform, "is_xpu", lambda: True)


@pytest.fixture
def eager_torch_tweak(monkeypatch, tmp_path):
    online_tuned_module = pytest.importorskip("torch_tweak.torch.module.online_tuned_module")
    if "tune_on_call" not in online_tuned_module.OnlineTunedModule.__init__.__code__.co_varnames:
        pytest.skip("Torch Tweak older than 0.5.2")
    import torch_tweak.torch as tt
    from torch_tweak.torch.backend import TorchEagerBackend

    monkeypatch.setenv("TORCH_TWEAK_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        online_tuned_module,
        "borrowed_module_strategy",
        lambda device, **kwargs: tt.OneBackendStrategy(TorchEagerBackend()),
    )
    return tmp_path


def _config(**torch_tweak) -> OmniDiffusionConfig:
    return OmniDiffusionConfig(model="org/model", additional_config={"torch_tweak": torch_tweak})


def _tune(pipeline: nn.Module, **torch_tweak) -> TorchTweakModules:
    tuned = tune_with_torch_tweak(pipeline, _config(**torch_tweak), torch.device("cpu"))
    assert tuned is not None
    return tuned


def test_stage_without_torch_tweak_is_not_tuned():
    tuned = tune_with_torch_tweak(_Pipeline(), OmniDiffusionConfig(model="org/model"), torch.device("cpu"))

    assert tuned is None


def test_eager_stage_has_no_torch_tweak_settings():
    od_config = OmniDiffusionConfig(model="org/model", enforce_eager=True, additional_config={"torch_tweak": {}})

    assert TorchTweakSettings.from_config(od_config) is None


def test_torch_tweak_outside_xpu_is_rejected(monkeypatch):
    monkeypatch.setattr(torch_tweak_module.current_omni_platform, "is_xpu", lambda: False)

    with pytest.raises(ValueError, match="requires an Intel XPU"):
        _tune(_Pipeline())


def test_attention_schedule_is_rejected(on_xpu):
    od_config = _config()
    od_config.diffusion_attention_schedule = object()

    with pytest.raises(ValueError, match="diffusion_attention_schedule"):
        tune_with_torch_tweak(_Pipeline(), od_config, CPU)


@pytest.mark.parametrize(
    ("od_config_kwargs", "message"),
    [
        ({"parallel_config": DiffusionParallelConfig(tensor_parallel_size=2)}, "single-GPU"),
        ({"enable_cpu_offload": True}, "CPU offloading"),
        ({"enable_sleep_mode": True}, "sleep mode"),
        ({"weight_transfer_config": {}}, "weight transfer"),
        ({"enable_mixfusion": True}, "MixFusion"),
        ({"cache_backend": "cache_dit"}, "cache_backend='none'"),
        ({"diffusion_use_graph": True}, "diffusion_use_graph=False"),
        (
            {"diffusion_kv_mode": DiffusionKVCacheMode.PAGED_SCHEDULER, "diffusion_kv_max_rows_per_request": 1},
            "paged_scheduler",
        ),
    ],
)
def test_conflicting_stage_features_are_rejected(on_xpu, od_config_kwargs, message):
    od_config = OmniDiffusionConfig(model="org/model", additional_config={"torch_tweak": {}}, **od_config_kwargs)

    with pytest.raises(ValueError, match=message):
        tune_with_torch_tweak(_Pipeline(), od_config, torch.device("cpu"))


@pytest.mark.parametrize(
    ("torch_tweak", "message"),
    [
        ({"max_active_shape": 2}, "Unknown Torch Tweak settings"),
        ({"max_active_shapes": 0}, "max_active_shapes"),
        ({"max_active_weight_copies": True}, "max_active_weight_copies"),
        ({"max_pending_shapes": "4"}, "max_pending_shapes"),
        ({"idle_seconds": 0}, "idle_seconds"),
        ({"idle_seconds": float("inf")}, "idle_seconds"),
        ({"tune_on_call": "yes"}, "tune_on_call"),
        ({"modules": [1]}, "modules"),
        ({"modules": "transformer"}, "modules"),
        ({"modules": []}, "modules"),
        ({"min_free_memory_gib": -1}, "min_free_memory_gib"),
        ({"min_free_memory_gib": 4, "tune_on_call": True}, "min_free_memory_gib"),
    ],
)
def test_invalid_settings_are_rejected(torch_tweak, message):
    with pytest.raises(ValueError, match=message):
        TorchTweakSettings.from_config(_config(**torch_tweak))


def test_only_the_set_limits_reach_torch_tweak(on_xpu, monkeypatch):
    tt = pytest.importorskip("torch_tweak.torch")
    created = []

    def online_tuned_module(module, name, **kwargs):
        created.append(kwargs)
        return Mock()

    monkeypatch.setattr(tt, "OnlineTunedModule", online_tuned_module)

    _tune(_Pipeline(), max_active_weight_copies=2)

    assert created == [{"device": torch.device("cpu"), "tune_on_call": False, "max_active_weight_copies": 2}]


def test_declared_modules_are_tuned_by_default(on_xpu, eager_torch_tweak):
    pipeline = _Pipeline()
    tuned = _tune(pipeline)

    pipeline.transformer(torch.ones(1, 2))
    pipeline.text_encoder(torch.ones(1, 2))

    assert tuned.pending_shapes == 1


def test_a_waiting_shape_is_tuned_by_tune_one(on_xpu, eager_torch_tweak):
    pipeline = _Pipeline()
    tuned = _tune(pipeline)
    pipeline.transformer(torch.ones(1, 2))

    assert tuned.tune_one() == 0
    assert sorted(path.name for path in eager_torch_tweak.iterdir()) == ["transformer"]
    assert len(pipeline.transformer.forward.backends) == 1


def test_tune_on_call_tunes_inside_the_call(on_xpu, eager_torch_tweak):
    pipeline = _Pipeline()
    tuned = _tune(pipeline, tune_on_call=True)

    pipeline.transformer(torch.ones(1, 2))

    assert tuned.pending_shapes == 0
    assert len(pipeline.transformer.forward.backends) == 1


def test_modules_setting_tunes_a_method(on_xpu, eager_torch_tweak):
    pipeline = _Pipeline()
    x = torch.ones(1, 2)
    expected = pipeline.vae.decode(x)
    tuned = _tune(pipeline, modules=["vae.decode"])

    outputs = [pipeline.vae.decode(x)]
    tuned.tune_one()
    outputs.append(pipeline.vae.decode(x))
    pipeline.transformer(x)

    assert [path.name for path in eager_torch_tweak.iterdir()] == ["vae.decode"]
    torch.testing.assert_close(outputs, [expected, expected])


class _Wrapper(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Linear(2, 1)


class _NestedPipeline(nn.Module):
    _torch_tweak_modules: tuple[str, ...] = ("language_model.model",)

    def __init__(self) -> None:
        super().__init__()
        self.language_model = _Wrapper()


def test_dotted_dit_module_tunes_its_forward(on_xpu, eager_torch_tweak):
    pipeline = _NestedPipeline()
    tuned = _tune(pipeline)

    pipeline.language_model.model(torch.ones(1, 2))

    assert tuned.pending_shapes == 1


def test_missing_configured_module_is_rejected(on_xpu, eager_torch_tweak):
    with pytest.raises(ValueError, match="cannot find the module 'denoiser'"):
        _tune(_Pipeline(), modules=["denoiser"])


@pytest.mark.parametrize(
    "modules", [["transformer", "transformer"], ["transformer", "transformer.forward"], ["vae", "vae.decode"]]
)
def test_overlapping_modules_are_rejected(on_xpu, eager_torch_tweak, modules):
    with pytest.raises(ValueError, match="overlap"):
        _tune(_Pipeline(), modules=modules)


def test_overlapping_declared_modules_are_rejected(on_xpu, eager_torch_tweak):
    pipeline = _NestedPipeline()
    pipeline._torch_tweak_modules = ("language_model", "language_model.model")

    with pytest.raises(ValueError, match="overlap"):
        _tune(pipeline)


def test_torch_tweak_keeps_mixfusion_requests_dense():
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    worker = object.__new__(DiffusionWorker)
    worker.model_runner = _runner(TorchTweakModules({}, CPU))
    worker.model_runner.pipeline = _Pipeline()

    [capability] = worker.get_mixfusion_capabilities()

    assert capability.request_config is None
    assert "Torch Tweak" in capability.reason


def test_pipeline_without_declared_modules_needs_the_modules_setting(on_xpu, eager_torch_tweak):
    pipeline = _Pipeline()
    pipeline._torch_tweak_modules = ()

    with pytest.raises(ValueError, match="declares no Torch Tweak modules"):
        tune_with_torch_tweak(pipeline, _config(), CPU)


def test_tuned_forward_keeps_the_signature(on_xpu, eager_torch_tweak):
    pipeline = _Pipeline()
    expected = inspect.signature(pipeline.transformer.forward)
    _tune(pipeline)

    assert inspect.signature(pipeline.transformer.forward) == expected


def test_tuned_forward_keeps_the_module_hooks(on_xpu, eager_torch_tweak):
    pipeline = _Pipeline()
    calls = []
    pipeline.transformer.register_forward_hook(lambda module, args, output: calls.append(output))
    tuned = _tune(pipeline)

    outputs = [pipeline.transformer(torch.ones(1, 2))]
    tuned.tune_one()
    outputs.append(pipeline.transformer(torch.ones(1, 2)))

    torch.testing.assert_close(calls, outputs)


def test_tune_one_tunes_the_first_module_with_a_waiting_shape():
    unet, vae = _FakeTunedModule(pending_shapes=1), _FakeTunedModule(pending_shapes=1)
    tuned = TorchTweakModules({"unet": unet, "vae.decode": vae}, CPU)

    assert tuned.tune_one() == 1
    assert (unet.pending_shapes, vae.pending_shapes) == (0, 1)
    assert tuned.tune_one() == 0


def test_a_module_whose_tuning_fails_is_stopped():
    broken, vae = _FakeTunedModule(pending_shapes=1, error=RuntimeError("boom")), _FakeTunedModule(pending_shapes=1)
    tuned = TorchTweakModules({"unet": broken, "vae.decode": vae}, CPU)

    assert tuned.tune_one() == 1
    assert tuned.tune_one() == 0
    assert vae.pending_shapes == 0
    assert (broken.untuned_depth, vae.untuned_depth) == (1, 0)


def test_tuning_stops_below_the_free_memory_floor(free_memory):
    unet = _FakeTunedModule(pending_shapes=2)
    tuned = TorchTweakModules({"unet": unet}, CPU, min_free_bytes=4 * GiB_bytes)
    free_memory[:] = [3 * GiB_bytes]

    assert tuned.tune_one() == 0
    assert unet.pending_shapes == 2
    assert unet.untuned_depth == 1


def test_a_tune_that_leaves_too_little_memory_resets_the_module(free_memory):
    unet, vae = _FakeTunedModule(pending_shapes=2), _FakeTunedModule(pending_shapes=1)
    tuned = TorchTweakModules({"unet": unet, "vae.decode": vae}, CPU, min_free_bytes=4 * GiB_bytes)
    free_memory[:] = [10 * GiB_bytes, 3 * GiB_bytes, 10 * GiB_bytes]

    assert tuned.tune_one() == 1
    assert unet.resets == 1
    assert tuned.tune_one() == 0
    assert vae.pending_shapes == 0


def test_the_free_memory_floor_reaches_the_modules(on_xpu, monkeypatch):
    tt = pytest.importorskip("torch_tweak.torch")
    monkeypatch.setattr(tt, "OnlineTunedModule", lambda module, name, **kwargs: _FakeTunedModule(pending_shapes=1))
    tuned = _tune(_Pipeline(), min_free_memory_gib=100)

    assert tuned.tune_one() == 0


def _runner(torch_tweak: TorchTweakModules | None) -> DiffusionModelRunner:
    runner = object.__new__(DiffusionModelRunner)
    runner.torch_tweak = torch_tweak
    runner.vllm_config = None
    runner.od_config = OmniDiffusionConfig(model="org/model")
    return runner


@pytest.mark.parametrize(
    ("request_ids", "untuned"),
    [
        ([DUMMY_DIFFUSION_REQUEST_ID], True),
        ([f"{DUMMY_DIFFUSION_REQUEST_ID}/kv-profile-0"], True),
        ([DUMMY_DIFFUSION_REQUEST_ID, "client-request"], False),
    ],
)
def test_warmup_requests_run_untuned(request_ids, untuned):
    module = _FakeTunedModule()
    runner = _runner(TorchTweakModules({"transformer": module}, CPU))

    with runner._untuned_for_warmup(request_ids):
        assert module.untuned_depth == int(untuned)


def test_runner_tunes_inside_a_forward_context():
    seen = []

    class _Module(_FakeTunedModule):
        def tune_pending(self, max_shapes: int) -> int:
            seen.append(get_forward_context().omni_diffusion_config)
            return super().tune_pending(max_shapes)

    runner = _runner(TorchTweakModules({"transformer": _Module(pending_shapes=1)}, CPU))

    assert runner.tune_torch_tweak() == 0
    assert seen == [runner.od_config]
    assert _runner(None).tune_torch_tweak() == 0


def _idle_engine(
    monkeypatch, pending: list[int | Exception], idle_seconds: float = 5.0
) -> tuple[DiffusionEngine, list[float]]:
    clock = [100.0]
    monkeypatch.setattr(diffusion_engine_module.time, "monotonic", lambda: clock[0])
    engine = object.__new__(DiffusionEngine)
    engine._torch_tweak_idle_seconds = idle_seconds
    engine._torch_tweak_idle_since = clock[0]
    engine.scheduler = Mock(has_requests=Mock(return_value=False))
    engine._rpc_queue = queue.Queue()
    engine.abort_queue = queue.Queue()
    engine._cv = threading.Condition()
    engine.stop_event = threading.Event()
    engine.executor = Mock(collective_rpc=Mock(side_effect=pending))
    return engine, clock


def test_rpc_work_restarts_the_idle_window(monkeypatch):
    engine, clock = _idle_engine(monkeypatch, pending=[0])
    engine._run_rpc_task = lambda task: clock.__setitem__(0, clock[0] + 4.0)
    engine._rpc_queue.put(_RpcTask("stop_profile", (), None, None, None))

    clock[0] += 4.0
    engine._process_rpc_queue()
    engine._tune_torch_tweak_when_idle()

    engine.executor.collective_rpc.assert_not_called()


def test_abort_work_restarts_the_idle_window(monkeypatch):
    engine, clock = _idle_engine(monkeypatch, pending=[0])
    engine._abort_requests = lambda request_ids: clock.__setitem__(0, clock[0] + 4.0)
    engine.abort_queue.put("request")

    clock[0] += 4.0
    engine._drain_abort_queue()
    engine._tune_torch_tweak_when_idle()

    engine.executor.collective_rpc.assert_not_called()


def test_terminal_cleanup_restarts_the_idle_window(monkeypatch):
    engine, clock = _idle_engine(monkeypatch, pending=[0])
    engine.scheduler.pending_finished_request_ids.return_value = {"request"}
    engine._emit_finished_outputs = lambda request_ids, output: clock.__setitem__(0, clock[0] + 4.0)

    clock[0] += 4.0
    engine._emit_pending_finished_outputs()
    engine._tune_torch_tweak_when_idle()

    engine.executor.collective_rpc.assert_not_called()


def test_closing_engine_does_not_tune(monkeypatch):
    engine, clock = _idle_engine(monkeypatch, pending=[1])
    engine.stop_event.set()

    clock[0] += 5.0
    engine._tune_torch_tweak_when_idle()

    engine.executor.collective_rpc.assert_not_called()


def test_idle_engine_tunes_one_shape_per_idle_window(monkeypatch):
    engine, clock = _idle_engine(monkeypatch, pending=[1, 0])

    clock[0] += 4.9
    engine._tune_torch_tweak_when_idle()
    assert engine.executor.collective_rpc.call_count == 0

    clock[0] += 0.1
    engine._tune_torch_tweak_when_idle()
    engine._tune_torch_tweak_when_idle()
    assert engine.executor.collective_rpc.call_count == 1

    clock[0] += 5.0
    engine._tune_torch_tweak_when_idle()
    clock[0] += 5.0
    engine._tune_torch_tweak_when_idle()
    engine.executor.collective_rpc.assert_called_with("tune_torch_tweak", unique_reply_rank=0)
    assert engine.executor.collective_rpc.call_count == 2


def test_busy_engine_restarts_the_idle_window(monkeypatch):
    engine, clock = _idle_engine(monkeypatch, pending=[0])
    engine.scheduler.has_requests.return_value = True

    clock[0] += 10.0
    engine._tune_torch_tweak_when_idle()
    engine.scheduler.has_requests.return_value = False
    clock[0] += 4.0
    engine._tune_torch_tweak_when_idle()

    engine.executor.collective_rpc.assert_not_called()


def test_failed_idle_tuning_waits_for_the_next_wave(monkeypatch):
    engine, clock = _idle_engine(monkeypatch, pending=[RuntimeError("worker failed")])

    clock[0] += 5.0
    engine._tune_torch_tweak_when_idle()

    assert engine._torch_tweak_idle_since is None


def test_torch_tweak_stage_rejects_per_request_lora():
    engine = object.__new__(DiffusionEngine)
    engine._torch_tweak_enabled = True
    request = Mock()
    request.sampling_params.lora_request = object()

    with pytest.raises(ValueError, match="per-request LoRA"):
        engine._prepare_request_for_admission(request)

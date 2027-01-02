# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import queue
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from pytest_mock import MockerFixture

import vllm_omni.diffusion.diffusion_engine as diffusion_engine_module
import vllm_omni.diffusion.utils.pipeline_utils as pipeline_utils_module
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.data import (
    DIFFUSION_REQUEST_LIFECYCLE_KEY,
    DIFFUSION_REQUEST_STARTED,
    DiffusionOutput,
    DiffusionParallelConfig,
    OmniDiffusionConfig,
)
from vllm_omni.diffusion.diffusion_engine import (
    DiffusionEngine,
    DiffusionExecutionMode,
    _move_tensor_tree_to_cpu,
)
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.media import (
    DiffusionMediaOutput,
    VideoMediaOutput,
    VideoTensorEncoding,
    VideoTensorLayout,
    VideoTensorSpec,
    VideoValueRange,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.request_streaming import RequestStreamState
from vllm_omni.diffusion.sched.interface import (
    CachedRequestData,
    NewRequestData,
    _AdmissionWaitDecision,
)
from vllm_omni.diffusion.sched.interface import (
    DiffusionSchedulerOutput as RealDiffusionSchedulerOutput,
)
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@dataclass
class DiffusionSchedulerOutput:
    step_id: int
    scheduled_new_reqs: list = field(default_factory=list)
    scheduled_cached_reqs: Any = None
    finished_req_ids: set = field(default_factory=set)
    num_running_reqs: int = 0
    num_waiting_reqs: int = 0

    @property
    def scheduled_request_ids(self):
        ids = [req.request_id for req in self.scheduled_new_reqs]
        if self.scheduled_cached_reqs:
            ids.extend(self.scheduled_cached_reqs.request_ids)
        return ids

    @property
    def is_empty(self):
        return len(self.scheduled_request_ids) == 0


class MockScheduler:
    def __init__(self):
        self._waiting_queue = []
        self._step_id = 0
        # Match RequestScheduler API used by request-batch admission wait.
        self.max_num_running_reqs = 5

    def add_request(self, request):
        self._waiting_queue.append(request)
        return request.request_id

    def has_requests(self):
        return len(self._waiting_queue) > 0

    def get_execution_wait_timeout(self, now):
        return 0.0

    def pending_finished_request_ids(self):
        return set()

    def num_waiting_requests(self) -> int:
        return len(self._waiting_queue)

    def num_running_requests(self) -> int:
        return 0

    def get_admission_wait_decision(
        self,
        *,
        now: float,
        dp_concurrent: bool = False,
    ) -> _AdmissionWaitDecision:
        del dp_concurrent
        return _AdmissionWaitDecision(
            should_wait=True,
            deadline=now + 0.5,
            stable_window_s=0.05,
            max_batch=self.max_num_running_reqs,
        )

    def should_end_admission_wait(
        self,
        decision: _AdmissionWaitDecision,
        *,
        now: float,
        stable_since: float,
    ) -> bool:
        waiting = self.num_waiting_requests()
        return (
            waiting >= decision.max_batch
            or (waiting > 0 and now - stable_since >= decision.stable_window_s)
            or (decision.deadline is not None and now >= decision.deadline)
        )

    def schedule(self) -> DiffusionSchedulerOutput:
        if not self._waiting_queue:
            return DiffusionSchedulerOutput(step_id=self._step_id)

        batch = []
        while self._waiting_queue:
            req = self._waiting_queue.pop(0)
            batch.append(SimpleNamespace(request_id=req.request_id))

        output = DiffusionSchedulerOutput(step_id=self._step_id, scheduled_new_reqs=batch)
        self._step_id += 1
        return output

    def update_from_output(self, sched_output, runner_output):
        # assume all new req finished
        return [req.request_id for req in sched_output.scheduled_new_reqs]

    def get_request_state(self, request_id):
        return None

    def pop_request_state(self, request_id):
        return None

    def finish_requests(self, request_id, status):
        pass

    def close(self):
        pass

    def initialize(self, od_config):
        pass


def _make_admission_engine(pre_process_func) -> DiffusionEngine:
    engine = object.__new__(DiffusionEngine)
    engine._request_chunk_states = {}
    engine.od_config = SimpleNamespace(streaming_output=False)
    engine.scheduler = MockScheduler()
    engine.pre_process_func = pre_process_func
    engine._out_streams = {}
    engine._rpc_lock = threading.RLock()
    engine._cv = threading.Condition(engine._rpc_lock)
    engine._closed = False
    return engine


class _BatchCapablePipeline:
    supports_request_batch = True


class _SingleRequestPipeline:
    pass


class _ValidCustomPipeline:
    def __init__(self, *, od_config):
        self.od_config = od_config


class _InheritedModuleInitPipeline(torch.nn.Module):
    def forward(self):
        return None


class _ModuleWithoutConfigMixin(torch.nn.Module):
    call_super_init = True


class _IncompatibleConfigMixin:
    def __init__(self, *, other):
        self.other = other


class _ModuleWithIncompatibleMixin(torch.nn.Module, _IncompatibleConfigMixin):
    call_super_init = True


class _KeywordOnlyExtensionHook:
    def re_init_pipeline(self, *, custom_pipeline_args):
        pass


class _AsyncExtensionHook:
    async def re_init_pipeline(self, custom_pipeline_args):
        pass


class _AsyncGeneratorExtensionHook:
    async def re_init_pipeline(self, custom_pipeline_args):
        yield custom_pipeline_args


class _GeneratorExtensionHook:
    def re_init_pipeline(self, custom_pipeline_args):
        yield custom_pipeline_args


class _AsyncCallableExtensionHook:
    async def __call__(self, custom_pipeline_args):
        return custom_pipeline_args


class _AsyncCallableExtension:
    re_init_pipeline = _AsyncCallableExtensionHook()


class _GeneratorCallableExtensionHook:
    def __call__(self, custom_pipeline_args):
        yield custom_pipeline_args


class _GeneratorCallableExtension:
    re_init_pipeline = _GeneratorCallableExtensionHook()


class _SingleRequestOverridePipeline(_BatchCapablePipeline):
    def forward(self, req, prompt_ids=None):
        return DiffusionOutput(output=None)


def _make_request_mode_sched_output(*request_ids: str) -> RealDiffusionSchedulerOutput:
    new_reqs = [
        NewRequestData(
            request_id=request_id,
            req=OmniDiffusionRequest(
                prompt=f"prompt_{request_id}",
                sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
                request_id=request_id,
            ),
        )
        for request_id in request_ids
    ]
    return RealDiffusionSchedulerOutput(
        step_id=0,
        scheduled_new_reqs=new_reqs,
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        finished_req_ids=set(),
        num_running_reqs=len(new_reqs),
        num_waiting_reqs=0,
    )


@pytest.mark.cpu
def test_request_started_output_is_emitted_only_for_opted_in_requests() -> None:
    sched_output = _make_request_mode_sched_output("tracked", "untracked")
    sched_output.scheduled_new_reqs[0].req.sampling_params.emit_request_lifecycle = True
    engine = object.__new__(DiffusionEngine)
    engine._request_chunk_states = {}
    emitted = []
    engine._put_output = lambda request_id, output: emitted.append((request_id, output))

    engine._emit_request_started_outputs(sched_output)

    assert len(emitted) == 1
    request_id, output = emitted[0]
    assert request_id == "tracked"
    assert output.request_started is True
    assert output.finished is False
    [formatted] = engine.postprocess_output(sched_output.scheduled_new_reqs[0].req, output)
    assert formatted.custom_output == {
        DIFFUSION_REQUEST_LIFECYCLE_KEY: DIFFUSION_REQUEST_STARTED,
    }
    assert formatted.finished is False


class TestCustomPipelineStartupValidation:
    pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

    def test_engine_validates_custom_pipeline_before_executor(self, mocker: MockerFixture) -> None:
        class _InvalidPipeline:
            def __init__(self, *od_config):
                self.od_config = od_config

        od_config = OmniDiffusionConfig(custom_pipeline_args={"pipeline_class": _InvalidPipeline})
        init_executor = mocker.patch.object(DiffusionEngine, "_init_executor")

        with pytest.raises(pipeline_utils_module.CustomPipelineConfigError, match="constructor.od_config"):
            DiffusionEngine(od_config)

        init_executor.assert_not_called()

    @pytest.mark.parametrize(
        "pipeline_cls", [_InheritedModuleInitPipeline, _ModuleWithoutConfigMixin, _ModuleWithIncompatibleMixin]
    )
    def test_inherited_module_initializer_fails_before_executor(self, mocker: MockerFixture, pipeline_cls) -> None:
        od_config = OmniDiffusionConfig(custom_pipeline_args={"pipeline_class": pipeline_cls})
        init_executor = mocker.patch.object(DiffusionEngine, "_init_executor")

        with pytest.raises(pipeline_utils_module.CustomPipelineConfigError, match="constructor.od_config"):
            DiffusionEngine(od_config)

        init_executor.assert_not_called()

    def test_inherited_module_initializer_forwards_config(self) -> None:
        class CooperativePipeline(torch.nn.Module, _ValidCustomPipeline):
            call_super_init = True

        od_config = OmniDiffusionConfig(custom_pipeline_args={"pipeline_class": CooperativePipeline})
        pipeline_utils_module.validate_custom_pipeline_config(od_config.custom_pipeline_args)

        assert CooperativePipeline(od_config=od_config).od_config is od_config

    @pytest.mark.parametrize(
        "extension_cls",
        [
            _KeywordOnlyExtensionHook,
            _AsyncExtensionHook,
            _AsyncGeneratorExtensionHook,
            _AsyncCallableExtension,
            _GeneratorExtensionHook,
            _GeneratorCallableExtension,
        ],
        ids=[
            "keyword-only-hook",
            "async-hook",
            "async-generator-hook",
            "async-callable-hook",
            "generator-hook",
            "generator-callable-hook",
        ],
    )
    def test_unusable_extension_fails_before_executor(self, extension_cls, mocker: MockerFixture) -> None:
        od_config = OmniDiffusionConfig(
            custom_pipeline_args={"pipeline_class": _ValidCustomPipeline},
            worker_extension_cls=f"{__name__}.{extension_cls.__name__}",
        )
        init_executor = mocker.patch.object(DiffusionEngine, "_init_executor")

        with pytest.raises(pipeline_utils_module.CustomPipelineConfigError, match="worker_extension.re_init_pipeline"):
            DiffusionEngine(od_config)

        init_executor.assert_not_called()

    def test_registry_uses_shared_custom_pipeline_resolver(self, mocker: MockerFixture) -> None:
        import vllm_omni.diffusion.registry as registry_module

        class _Pipeline:
            pass

        custom_args = {"pipeline_class": "tests.example.Pipeline"}
        resolve_custom = mocker.patch.object(
            pipeline_utils_module,
            "resolve_custom_pipeline_cls",
            return_value=_Pipeline,
        )

        od_config = mocker.Mock(spec=OmniDiffusionConfig, custom_pipeline_args=custom_args)
        result = registry_module.resolve_diffusion_pipeline_cls(od_config)

        assert result is _Pipeline
        resolve_custom.assert_called_once_with(custom_args)

    def test_request_cancellation_uses_resolved_pipeline(
        self, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
    ) -> None:
        class _Pipeline:
            supports_request_cancellation = True

        monkeypatch.setattr(diffusion_engine_module, "resolve_pipeline_cls", lambda _config: _Pipeline)

        assert diffusion_engine_module.supports_request_cancellation(mocker.Mock(spec=OmniDiffusionConfig)) is True


class TestRequestBatchCapability:
    pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

    @pytest.mark.parametrize("custom_pipeline_args", [None, {}, {"components_path": "/tmp/anima-components"}])
    def test_supports_request_batch_uses_registered_model_class(
        self, monkeypatch: pytest.MonkeyPatch, custom_pipeline_args: dict[str, Any] | None
    ) -> None:
        od_config = SimpleNamespace(model_class_name="BatchPipeline", custom_pipeline_args=custom_pipeline_args)

        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            lambda model_class_name: _BatchCapablePipeline if model_class_name == "BatchPipeline" else None,
        )

        assert diffusion_engine_module.supports_request_batch(od_config) is True

    def test_engine_rejects_multi_seq_diffusers_using_adapter_capability(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mocker: MockerFixture,
    ) -> None:
        od_config = SimpleNamespace(
            model_class_name="QwenImagePipeline",
            custom_pipeline_args=None,
            diffusion_load_format="diffusers",
            streaming_output=False,
            max_num_seqs=2,
        )
        registry_load = mocker.Mock(
            side_effect=lambda model_class_name: (
                _SingleRequestPipeline if model_class_name == "DiffusersAdapterPipeline" else _BatchCapablePipeline
            )
        )
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            registry_load,
        )

        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        with pytest.raises(ValueError, match="max_num_seqs=1"):
            engine._resolve_execution_mode(od_config)

        registry_load.assert_called_once_with("DiffusersAdapterPipeline")

    def test_engine_prefers_batch_capable_custom_pipeline_over_diffusers_adapter(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mocker: MockerFixture,
    ) -> None:
        od_config = SimpleNamespace(
            model_class_name="QwenImagePipeline",
            custom_pipeline_args={"pipeline_class": _BatchCapablePipeline},
            diffusion_load_format="diffusers",
            streaming_output=False,
            max_num_seqs=2,
        )
        registry_load = mocker.Mock(return_value=_SingleRequestPipeline)
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            registry_load,
        )

        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}

        assert engine._resolve_execution_mode(od_config) is DiffusionExecutionMode.REQUEST_BATCH
        registry_load.assert_not_called()

    def test_supports_request_batch_uses_custom_pipeline_class(self, monkeypatch: pytest.MonkeyPatch) -> None:
        od_config = SimpleNamespace(
            model_class_name="SinglePipeline",
            custom_pipeline_args={"pipeline_class": _BatchCapablePipeline},
        )

        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            lambda model_class_name: _SingleRequestPipeline,
        )

        assert diffusion_engine_module.supports_request_batch(od_config) is True

    def test_supports_request_batch_uses_custom_pipeline_class_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        od_config = SimpleNamespace(
            model_class_name="SinglePipeline",
            custom_pipeline_args={"pipeline_class": "test.module.BatchPipeline"},
        )

        monkeypatch.setattr(
            pipeline_utils_module,
            "resolve_obj_by_qualname",
            lambda qualname: _BatchCapablePipeline if qualname == "test.module.BatchPipeline" else None,
        )
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            lambda model_class_name: _SingleRequestPipeline,
        )

        assert diffusion_engine_module.supports_request_batch(od_config) is True

    def test_supports_request_batch_uses_only_explicit_pipeline_attribute_for_custom_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        od_config = SimpleNamespace(
            model_class_name="BatchPipeline",
            custom_pipeline_args={"pipeline_class": _SingleRequestOverridePipeline},
        )
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            lambda model_class_name: None,
        )

        assert diffusion_engine_module.supports_request_batch(od_config) is True

    def test_supports_request_batch_honors_explicit_false_on_custom_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _ExplicitlyUnsupportedOverride(_BatchCapablePipeline):
            supports_request_batch = False

            def forward(self, req, prompt_ids=None):
                return DiffusionOutput(output=None)

        od_config = SimpleNamespace(
            model_class_name="BatchPipeline",
            custom_pipeline_args={"pipeline_class": _ExplicitlyUnsupportedOverride},
        )
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            lambda model_class_name: None,
        )

        assert diffusion_engine_module.supports_request_batch(od_config) is False

    def test_supports_request_batch_rejects_invalid_custom_pipeline_class_name(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mocker: MockerFixture,
    ) -> None:
        od_config = SimpleNamespace(
            model_class_name="BatchPipeline",
            custom_pipeline_args={"pipeline_class": "test.module.MissingPipeline"},
        )

        def fail_resolve(qualname):
            raise ImportError(qualname)

        monkeypatch.setattr(pipeline_utils_module, "resolve_obj_by_qualname", fail_resolve)
        registry_load = mocker.Mock(return_value=_BatchCapablePipeline)
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            registry_load,
        )

        with pytest.raises(pipeline_utils_module.CustomPipelineConfigError, match="missing_fields=import"):
            diffusion_engine_module.supports_request_batch(od_config)
        registry_load.assert_not_called()

    @pytest.mark.parametrize("custom_pipeline_args", [None, {}, {"components_path": "/tmp/anima-components"}])
    def test_engine_uses_request_batch_mode_for_single_request_pipeline(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mocker: MockerFixture,
        custom_pipeline_args: dict[str, Any] | None,
    ) -> None:
        od_config = SimpleNamespace(
            model_class_name="SinglePipeline",
            custom_pipeline_args=custom_pipeline_args,
            streaming_output=False,
            max_num_seqs=1,
            stage_role=None,
            model_stage=None,
            omni_kv_config=None,
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
        )
        fake_executor = SimpleNamespace(
            execute_request=mocker.Mock(return_value="per-request"),
            execute_batch=mocker.Mock(return_value="batch"),
            execute_step=mocker.Mock(return_value="step"),
        )
        fake_executor_cls = mocker.Mock(return_value=fake_executor)

        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_post_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_pre_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.DiffusionExecutor.get_class",
            lambda *args, **kwargs: fake_executor_cls,
        )
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            lambda model_class_name: _SingleRequestPipeline,
        )

        engine = DiffusionEngine(od_config)
        output = engine.execute_fn(_make_request_mode_sched_output("req-a"))

        assert engine.execution_mode == DiffusionExecutionMode.REQUEST_BATCH
        assert engine.supports_request_batch is False
        assert output == "batch"
        fake_executor.execute_batch.assert_called_once()
        fake_executor.execute_request.assert_not_called()

    def test_engine_rejects_multi_seq_request_batch_for_single_request_pipeline(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mocker: MockerFixture,
    ) -> None:
        od_config = SimpleNamespace(
            model_class_name="SinglePipeline",
            custom_pipeline_args=None,
            streaming_output=False,
            max_num_seqs=2,
        )
        fake_executor_cls = mocker.Mock()

        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_post_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_pre_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.DiffusionExecutor.get_class",
            lambda *args, **kwargs: fake_executor_cls,
        )
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            lambda model_class_name: _SingleRequestPipeline,
        )

        with pytest.raises(ValueError, match="max_num_seqs=1"):
            DiffusionEngine(od_config)
        fake_executor_cls.assert_not_called()

    def test_engine_allows_independent_dlo_dp_requests_for_single_request_pipeline(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mocker: MockerFixture,
    ) -> None:
        od_config = SimpleNamespace(
            model_class_name="SinglePipeline",
            custom_pipeline_args=None,
            streaming_output=False,
            max_num_seqs=2,
            stage_role=None,
            model_stage=None,
            omni_kv_config=None,
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
            request_batch_max_wait_ms=0,
            parallel_config=SimpleNamespace(data_parallel_size=2),
            enable_distributed_layerwise_offload=True,
            dlo_use_allgather=True,
        )
        fake_executor = SimpleNamespace(
            execute_request=mocker.Mock(return_value="per-request"),
            execute_batch=mocker.Mock(return_value="batch"),
            execute_step=mocker.Mock(return_value="step"),
        )
        fake_executor_cls = mocker.Mock(return_value=fake_executor)

        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_post_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_pre_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.DiffusionExecutor.get_class",
            lambda *args, **kwargs: fake_executor_cls,
        )
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            lambda model_class_name: _SingleRequestPipeline,
        )

        engine = DiffusionEngine(od_config)

        assert engine.execution_mode == DiffusionExecutionMode.REQUEST_BATCH
        assert engine.supports_request_batch is False
        assert engine.dp_concurrent is True
        assert engine.scheduler.max_num_running_reqs == 2
        assert od_config.request_batch_max_wait_ms == 0
        fake_executor_cls.assert_called_once_with(od_config)

    def test_engine_allows_independent_hsdp_rank_requests_for_single_request_pipeline(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mocker: MockerFixture,
    ) -> None:
        od_config = OmniDiffusionConfig(
            model_class_name="SinglePipeline",
            max_num_seqs=1,
            request_batch_max_wait_ms=0,
            parallel_config=DiffusionParallelConfig(
                use_hsdp=True,
                hsdp_shard_size=8,
                hsdp_data_parallel=True,
            ),
        )
        fake_executor = SimpleNamespace(
            execute_request=mocker.Mock(return_value="per-request"),
            execute_batch=mocker.Mock(return_value="batch"),
            execute_step=mocker.Mock(return_value="step"),
        )
        fake_executor_cls = mocker.Mock(return_value=fake_executor)

        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_post_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_pre_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.DiffusionExecutor.get_class",
            lambda *args, **kwargs: fake_executor_cls,
        )
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            lambda model_class_name: _SingleRequestPipeline,
        )

        engine = DiffusionEngine(od_config)

        assert engine.dp_concurrent is True
        assert engine.scheduler.max_num_running_reqs == 8
        fake_executor_cls.assert_called_once_with(od_config)

    @pytest.mark.parametrize("model_class_name", ["MiniMaxH3Pipeline", "MiniMaxH3ModularPipeline"])
    @pytest.mark.parametrize("max_num_seqs", [1, 2])
    def test_engine_rejects_h3_hsdp_rank_requests_before_starting_workers(
        self, model_class_name, max_num_seqs, monkeypatch, mocker
    ):
        od_config = SimpleNamespace(
            model_class_name=model_class_name,
            streaming_output=False,
            max_num_seqs=max_num_seqs,
            parallel_config=SimpleNamespace(data_parallel_size=2, use_hsdp=True, hsdp_data_parallel=True),
        )
        monkeypatch.setattr(DiffusionEngine, "_init_process_hooks", lambda *args: None)
        init_executor = mocker.patch.object(DiffusionEngine, "_init_executor")

        with pytest.raises(ValueError, match="hsdp_data_parallel is unsupported for MiniMax-H3"):
            DiffusionEngine(od_config)

        init_executor.assert_not_called()

    @pytest.mark.parametrize("model_class_name", ["MiniMaxH3Pipeline", "MiniMaxH3ModularPipeline"])
    def test_engine_allows_h3_serial_hsdp(self, model_class_name, monkeypatch):
        engine = DiffusionEngine.__new__(DiffusionEngine)
        od_config = SimpleNamespace(
            model_class_name=model_class_name,
            streaming_output=False,
            max_num_seqs=1,
            parallel_config=SimpleNamespace(data_parallel_size=1, use_hsdp=True, hsdp_data_parallel=False),
        )
        monkeypatch.setattr(diffusion_engine_module, "supports_request_batch", lambda _: False)

        assert engine._resolve_execution_mode(od_config) == DiffusionExecutionMode.REQUEST_BATCH

    def test_engine_rejects_hsdp_rank_requests_with_step_execution(self):
        engine = DiffusionEngine.__new__(DiffusionEngine)
        od_config = SimpleNamespace(
            streaming_output=False,
            step_execution=True,
            parallel_config=SimpleNamespace(hsdp_data_parallel=True),
        )

        with pytest.raises(ValueError, match="request execution only"):
            engine._resolve_execution_mode(od_config)

    @pytest.mark.parametrize("request_ids", [("req-a",), ("req-a", "req-b")])
    def test_engine_enables_batch_dispatch_for_request_batch_pipeline(
        self,
        request_ids: tuple[str, ...],
        monkeypatch: pytest.MonkeyPatch,
        mocker: MockerFixture,
    ) -> None:
        od_config = SimpleNamespace(
            model_class_name="BatchPipeline",
            custom_pipeline_args=None,
            streaming_output=False,
            max_num_seqs=2,
            stage_role=None,
            model_stage=None,
            omni_kv_config=None,
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
        )
        fake_executor = SimpleNamespace(
            execute_request=mocker.Mock(return_value="per-request"),
            execute_batch=mocker.Mock(return_value="batch"),
            execute_step=mocker.Mock(return_value="step"),
        )
        fake_executor_cls = mocker.Mock(return_value=fake_executor)

        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_post_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_pre_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.DiffusionExecutor.get_class",
            lambda *args, **kwargs: fake_executor_cls,
        )
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            lambda model_class_name: _BatchCapablePipeline,
        )

        engine = DiffusionEngine(od_config)
        output = engine.execute_fn(_make_request_mode_sched_output(*request_ids))

        assert engine.execution_mode == DiffusionExecutionMode.REQUEST_BATCH
        assert engine.supports_request_batch is True
        assert output == "batch"
        fake_executor.execute_batch.assert_called_once()
        fake_executor.execute_request.assert_not_called()

    def test_make_engine_runs_startup_warmup(self, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> None:
        od_config = SimpleNamespace(
            model_class_name="SinglePipeline",
            custom_pipeline_args=None,
            engine_backend="default",
            streaming_output=False,
            max_num_seqs=1,
            stage_role=None,
            model_stage=None,
            omni_kv_config=None,
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
        )
        fake_executor = SimpleNamespace(
            execute_request=mocker.Mock(),
            execute_batch=mocker.Mock(),
            execute_step=mocker.Mock(),
        )
        fake_executor_cls = mocker.Mock(return_value=fake_executor)
        warmup = mocker.Mock()

        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_post_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_pre_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.DiffusionExecutor.get_class",
            lambda *args, **kwargs: fake_executor_cls,
        )
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            lambda model_class_name: _SingleRequestPipeline,
        )
        monkeypatch.setattr(DiffusionEngine, "run_startup_warmup", warmup)

        engine = DiffusionEngine.make_engine(od_config)

        assert isinstance(engine, DiffusionEngine)
        warmup.assert_called_once_with()


class _MixfusionCapablePipeline:
    supports_mixfusion = True


class TestMixFusionCapability:
    pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

    @staticmethod
    def _resolve(monkeypatch: pytest.MonkeyPatch, pipeline_cls: type, **config: object):
        od_config = SimpleNamespace(
            model_class_name="StubPipeline",
            custom_pipeline_args=None,
            streaming_output=False,
            max_num_seqs=1,
            **config,
        )
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            lambda model_class_name: pipeline_cls,
        )
        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        return engine, od_config, engine._resolve_execution_mode(od_config)

    def test_engine_rejects_server_level_mixfusion_on_unsupported_pipeline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ValueError, match="does not support MixFusion"):
            self._resolve(monkeypatch, _SingleRequestPipeline, enable_mixfusion=True)

    @pytest.mark.parametrize("step_execution", [False, True])
    def test_server_level_mixfusion_runs_step_execution(
        self, monkeypatch: pytest.MonkeyPatch, step_execution: bool
    ) -> None:
        # Request-mode batching keys on height/width, so MixFusion without step
        # execution would silently never fuse.
        engine, od_config, mode = self._resolve(
            monkeypatch, _MixfusionCapablePipeline, enable_mixfusion=True, step_execution=step_execution
        )
        assert mode is DiffusionExecutionMode.STEP_BATCH
        assert od_config.step_execution is True
        assert engine.step_execution is True

    def test_engine_ignores_mixfusion_check_when_flag_is_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, _, mode = self._resolve(monkeypatch, _SingleRequestPipeline)
        assert mode is DiffusionExecutionMode.REQUEST_BATCH


class TestDiffusionCompileConfig:
    pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

    def test_config_defaults_to_dynamic_regional_compile(self) -> None:
        config = OmniDiffusionConfig(model="test")

        assert config.diffusion_compile_granularity == "regional"
        assert config.diffusion_compile_dynamic is True

    def test_from_kwargs_preserves_compile_controls(self) -> None:
        config = OmniDiffusionConfig.from_kwargs(
            model="test",
            diffusion_compile_granularity="full",
            diffusion_compile_dynamic=False,
        )

        assert config.diffusion_compile_granularity == "full"
        assert config.diffusion_compile_dynamic is False

    def test_config_rejects_invalid_compile_granularity(self) -> None:
        with pytest.raises(ValueError, match="diffusion_compile_granularity"):
            OmniDiffusionConfig(model="test", diffusion_compile_granularity="block")

    def test_config_rejects_non_boolean_compile_dynamic(self) -> None:
        with pytest.raises(TypeError, match="diffusion_compile_dynamic"):
            OmniDiffusionConfig(model="test", diffusion_compile_dynamic="false")

    @pytest.mark.parametrize(
        "kwargs, feature",
        [
            ({"parallel_config": {"ulysses_degree": 2}, "num_gpus": 2}, "sequence parallelism"),
            (
                {
                    "parallel_config": {"use_hsdp": True, "hsdp_shard_size": 2},
                    "num_gpus": 2,
                },
                "HSDP",
            ),
            ({"enable_cpu_offload": True}, "CPU offload"),
            ({"enable_layerwise_offload": True}, "layerwise offload"),
            (
                {
                    "diffusion_offload_config": {
                        "mode": "module",
                        "components": ["dit"],
                    }
                },
                "CPU offload",
            ),
            (
                {
                    "diffusion_offload_config": {
                        "mode": "layer",
                        "components": ["dit"],
                    }
                },
                "layerwise offload",
            ),
            (
                {
                    "diffusion_offload_config": {
                        "mode": "layer",
                        "components": ["dit"],
                        "layer_options": {"dit": {"weight_transfer": "allgather"}},
                    }
                },
                "distributed layerwise offload",
            ),
        ],
    )
    def test_full_compile_rejects_incompatible_features(self, kwargs, feature) -> None:
        with pytest.raises(ValueError, match=feature):
            OmniDiffusionConfig(
                model="test",
                diffusion_compile_granularity="full",
                **kwargs,
            )

    def test_raw_parallel_mapping_is_normalized_before_allgather_cache_validation(self) -> None:
        with pytest.raises(ValueError, match="rank-local cache decisions"):
            OmniDiffusionConfig(
                model="test",
                num_gpus=2,
                parallel_config={"data_parallel_size": 2},
                cache_backend="tea_cache",
                diffusion_offload_config={
                    "mode": "layer",
                    "components": ["dit"],
                    "layer_options": {"dit": {"weight_transfer": "allgather"}},
                },
            )

    def test_auto_dp_is_resolved_before_encoder_prompt_cache_validation(self) -> None:
        with pytest.raises(ValueError, match="rank-local cache hits"):
            OmniDiffusionConfig(
                model="test",
                num_gpus=2,
                parallel_config={"data_parallel_size": None},
                enable_prompt_embed_cache=True,
                diffusion_offload_config={
                    "mode": "layer",
                    "components": ["text_encoder"],
                    "layer_options": {"text_encoder": {"weight_transfer": "allgather"}},
                },
            )


class TestRequestBatchAdmission:
    pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

    def test_config_rejects_negative_request_batch_max_wait_ms(self) -> None:
        with pytest.raises(ValueError, match="request_batch_max_wait_ms"):
            OmniDiffusionConfig(model="test", request_batch_max_wait_ms=-1.0)

    @pytest.mark.parametrize("bad_wait", [float("nan"), float("inf"), float("-inf")])
    def test_config_rejects_nonfinite_request_batch_max_wait_ms(self, bad_wait: float) -> None:
        with pytest.raises(ValueError, match="request_batch_max_wait_ms"):
            OmniDiffusionConfig(model="test", request_batch_max_wait_ms=bad_wait)

    @pytest.mark.parametrize("bad_shift", [float("nan"), float("inf"), float("-inf"), 0.0, -2.0, True, False])
    def test_config_rejects_invalid_flow_shift(self, bad_shift: float) -> None:
        with pytest.raises(ValueError, match=r"^flow_shift must be "):
            OmniDiffusionConfig(model="test", flow_shift=bad_shift)

    @pytest.mark.parametrize("shift", [None, 3.0, 12.0])
    def test_config_keeps_finite_flow_shift(self, shift: float | None) -> None:
        assert OmniDiffusionConfig(flow_shift=shift).flow_shift == shift

    def test_config_normalizes_request_batch_max_wait_ms_to_float(self) -> None:
        config = OmniDiffusionConfig(model="test", request_batch_max_wait_ms=5)

        assert config.request_batch_max_wait_ms == 5.0
        assert isinstance(config.request_batch_max_wait_ms, float)

    def test_scheduler_exposes_waiting_and_running_counts(self) -> None:
        from vllm_omni.diffusion.sched import RequestScheduler

        od_config = OmniDiffusionConfig(max_num_seqs=4, diffusion_attention_schedule=None)
        scheduler = RequestScheduler()
        scheduler.initialize(od_config)

        assert scheduler.num_waiting_requests() == 0
        assert scheduler.num_running_requests() == 0

        scheduler.add_request(
            OmniDiffusionRequest(
                prompt="prompt_a",
                sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
                request_id="req-a",
            )
        )
        scheduler.add_request(
            OmniDiffusionRequest(
                prompt="prompt_b",
                sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
                request_id="req-b",
            )
        )
        assert scheduler.num_waiting_requests() == 2
        assert scheduler.num_running_requests() == 0

        scheduler.schedule()
        assert scheduler.num_waiting_requests() == 0
        assert scheduler.num_running_requests() == 2

    def test_request_batch_admission_exits_early_when_waiting_queue_stable(self) -> None:
        from vllm_omni.diffusion.sched import RequestScheduler

        od_config = OmniDiffusionConfig(
            max_num_seqs=32,
            request_batch_max_wait_ms=1000.0,
            step_execution=False,
            diffusion_attention_schedule=None,
        )
        scheduler = RequestScheduler()
        scheduler.initialize(od_config)
        for idx in range(2):
            scheduler.add_request(
                OmniDiffusionRequest(
                    prompt=f"prompt_{idx}",
                    sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
                    request_id=f"req-{idx}",
                )
            )

        engine = object.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        engine.od_config = od_config
        engine.scheduler = scheduler
        engine.step_execution = False
        engine.supports_request_batch = True
        engine.stop_event = threading.Event()
        engine._rpc_lock = threading.RLock()
        engine._cv = threading.Condition(engine._rpc_lock)

        start = time.monotonic()
        with engine._cv:
            engine._wait_for_admission_if_needed_locked()
        waited_s = time.monotonic() - start

        # Stable-window exit (~50ms), not the full 1000ms deadline.
        assert waited_s < 0.5
        assert waited_s >= 0.04
        assert scheduler.num_waiting_requests() == 2
        assert scheduler.num_running_requests() == 0


@pytest.mark.core_model
@pytest.mark.diffusion
@pytest.mark.cpu
def test_move_tensor_tree_keeps_cpu_tensor_identity() -> None:
    tensor = torch.arange(8, dtype=torch.float32)

    moved = _move_tensor_tree_to_cpu(tensor)

    assert moved is tensor


@pytest.mark.core_model
@pytest.mark.diffusion
@pytest.mark.cpu
def test_move_tensor_tree_preserves_nested_structure_without_mutating_input() -> None:
    tensor = torch.arange(4, dtype=torch.float32)
    nested_tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    sentinel = object()
    payload = {
        "tensor": tensor,
        "list": [nested_tensor, sentinel],
        "tuple": ({"inner": tensor}, "metadata"),
        "scalar": 3,
    }

    moved = _move_tensor_tree_to_cpu(payload)

    assert moved is not payload
    assert set(moved) == {"tensor", "list", "tuple", "scalar"}
    assert moved["list"] is not payload["list"]
    assert moved["tuple"] is not payload["tuple"]
    assert moved["tuple"][0] is not payload["tuple"][0]
    assert moved["tensor"] is tensor
    assert moved["list"][0] is nested_tensor
    assert moved["list"][1] is sentinel
    assert moved["tuple"][0]["inner"] is tensor
    assert moved["tuple"][1] == "metadata"
    assert moved["scalar"] == 3
    assert payload["list"][0] is nested_tensor
    assert payload["list"][1] is sentinel
    assert payload["tuple"][0]["inner"] is tensor
    assert payload["tuple"][1] == "metadata"


@pytest.mark.core_model
@pytest.mark.diffusion
@pytest.mark.cpu
def test_move_tensor_tree_returns_non_tensor_values_unchanged() -> None:
    value = object()

    moved = _move_tensor_tree_to_cpu(value)

    assert moved is value


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_move_tensor_tree_moves_nested_cuda_tensors_to_cpu() -> None:
    tensor = torch.arange(8, dtype=torch.float32, device="cuda")
    other = torch.arange(4, dtype=torch.int64, device="cuda")
    payload = {"tensor": tensor, "items": [other, ("keep", tensor)]}

    moved = _move_tensor_tree_to_cpu(payload)

    assert moved["tensor"].device.type == "cpu"
    assert moved["items"][0].device.type == "cpu"
    assert moved["items"][1][1].device.type == "cpu"
    torch.testing.assert_close(moved["tensor"], tensor.cpu())
    torch.testing.assert_close(moved["items"][0], other.cpu())
    torch.testing.assert_close(moved["items"][1][1], tensor.cpu())
    assert moved["items"][1][0] == "keep"


async def _consume_final_output(generator):
    final_output = None
    async for output in generator:
        final_output = output
    if final_output is None:
        raise RuntimeError("Diffusion execution finished without output.")
    return final_output


@pytest.mark.cpu
@pytest.mark.asyncio
@pytest.mark.parametrize("output_wait", [0.0, 4.0])
async def test_step_streaming_excludes_output_wait_from_execution_time(
    output_wait: float, mocker: MockerFixture
) -> None:
    clock = [0.0]
    mocker.patch.object(diffusion_engine_module.time, "perf_counter", side_effect=lambda: clock[0])
    output = DiffusionOutput(stage_durations={"denoise": 10.0}, output_ready_wait_time=output_wait)
    formatted_output = SimpleNamespace(metrics={})
    request = SimpleNamespace(scheduler_queue_wait_ms=None)

    async def output_stream(request_id):
        # Ten seconds of execution followed by output materialization.
        clock[0] = 10.0 + output_wait
        yield output

    engine = mocker.Mock(
        pre_process_func=None,
        _scheduler_num_waiting_reqs=0,
        _check_and_start_background_loop=mocker.AsyncMock(),
        _prepare_request_for_admission=mocker.Mock(return_value=request),
        _add_prepared_request=mocker.Mock(return_value="timed-request"),
        get_output_stream=output_stream,
        postprocess_output=mocker.Mock(return_value=[formatted_output]),
    )

    results = [batch async for batch in DiffusionEngine.step_streaming(engine, request)]

    assert results == [[formatted_output]]
    assert formatted_output.metrics["diffusion_engine_exec_time_ms"] == pytest.approx(10_000.0)
    assert formatted_output.metrics["output_ready_wait_time_ms"] == pytest.approx(output_wait * 1000)
    assert formatted_output.metrics["postprocess_time_ms"] == 0.0
    assert "scheduler_queue_wait_ms" not in formatted_output.metrics


@pytest.mark.cpu
@pytest.mark.asyncio
async def test_step_streaming_copies_scheduler_queue_wait(mocker: MockerFixture) -> None:
    clock = [0.0]
    mocker.patch.object(diffusion_engine_module.time, "perf_counter", side_effect=lambda: clock[0])
    output = DiffusionOutput(stage_durations={"denoise": 10.0}, output_ready_wait_time=0.0)
    formatted_output = SimpleNamespace(metrics={})
    request = SimpleNamespace(scheduler_queue_wait_ms=125.0)

    async def output_stream(request_id):
        clock[0] = 10.0
        yield output

    engine = mocker.Mock(
        pre_process_func=None,
        _scheduler_num_waiting_reqs=0,
        _check_and_start_background_loop=mocker.AsyncMock(),
        _prepare_request_for_admission=mocker.Mock(return_value=request),
        _add_prepared_request=mocker.Mock(return_value="timed-request"),
        get_output_stream=output_stream,
        postprocess_output=mocker.Mock(return_value=[formatted_output]),
    )

    results = [batch async for batch in DiffusionEngine.step_streaming(engine, request)]

    assert results == [[formatted_output]]
    assert formatted_output.metrics["scheduler_queue_wait_ms"] == pytest.approx(125.0)


@pytest.mark.cpu
@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["single-output", "single-chunk-stream"])
async def test_step_streaming_execution_summary_reports_counted_steps_for_omitted_count(
    mocker: MockerFixture,
    streaming: bool,
) -> None:
    request = OmniDiffusionRequest(
        prompt="a cat",
        sampling_params=OmniDiffusionSamplingParams(seed=7),
        request_id="omitted-steps",
    )
    output = DiffusionOutput(
        num_completed_steps=8,
        num_cached_steps=3,
        execution_facts={"width": 832, "height": 480, "flow_shift": 5.0},
        execution_runtime={"device": "cpu"},
    )
    formatted_output = SimpleNamespace(metrics={})
    formatted_chunk = SimpleNamespace(metrics={})

    async def output_stream(request_id):
        if streaming:
            video = VideoMediaOutput(
                tensor=torch.zeros(1, 3, 4, 2, 2),
                spec=VideoTensorSpec(
                    layout=VideoTensorLayout.BCTHW,
                    encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                    value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
                ),
            )
            chunk = DiffusionOutput(finished=False, media=DiffusionMediaOutput(video=video))
            yield chunk
            output.media = chunk.media
            yield RequestStreamState(next_chunk_index=1).finish(output)
        else:
            yield output

    engine = mocker.Mock(
        od_config=SimpleNamespace(enable_execution_summary=True, flow_shift=None),
        pre_process_func=None,
        _scheduler_num_waiting_reqs=0,
        _check_and_start_background_loop=mocker.AsyncMock(),
        _prepare_request_for_admission=mocker.Mock(return_value=request),
        _add_prepared_request=mocker.Mock(return_value=request.request_id),
        get_output_stream=output_stream,
        postprocess_output=mocker.Mock(
            side_effect=lambda _request, result: [formatted_output if result.finished else formatted_chunk]
        ),
    )
    engine._execution_runtime = {"dtype": "bfloat16"}
    engine._execution_facts = lambda *args: DiffusionEngine._execution_facts(engine, *args)

    results = [batch async for batch in DiffusionEngine.step_streaming(engine, request)]

    assert results == ([[formatted_chunk]] if streaming else []) + [[formatted_output]]
    assert "execution" not in formatted_chunk.metrics
    execution = formatted_output.metrics["execution"]
    facts = execution["diffusion"]
    assert facts["num_inference_steps"] is None
    assert facts["completed_steps"] == 8
    assert facts["cached_steps"] == 3
    if streaming:
        assert facts["num_frames"] == 4
    assert (facts["width"], facts["height"], facts["flow_shift"]) == (832, 480, 5.0)
    assert execution["runtime"] == {"dtype": "bfloat16", "device": "cpu"}


@pytest.mark.cpu
@pytest.mark.parametrize("entrypoint", ["add_request", "async_add_req_and_stream_response"])
@pytest.mark.asyncio
async def test_engine_admission_preprocesses_request_once(entrypoint: str, mocker: MockerFixture) -> None:
    raw_request = OmniDiffusionRequest(
        prompt="raw",
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
        request_id="admission",
    )
    prepared_request = OmniDiffusionRequest(
        prompt="prepared",
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
        request_id="admission",
        prepared_layout=object(),
    )
    preprocess_calls = []

    def preprocess(request):
        preprocess_calls.append(request)
        return prepared_request

    engine = _make_admission_engine(preprocess)

    if entrypoint == "async_add_req_and_stream_response":
        output = DiffusionOutput(output="prepared", finished=True)

        async def output_stream(request_id):
            assert request_id == prepared_request.request_id
            yield output

        mocker.patch.object(engine, "get_output_stream", side_effect=output_stream)
        assert [result async for result in engine.async_add_req_and_stream_response(raw_request)] == [output]
    else:
        engine.add_request(raw_request)

    assert preprocess_calls == [raw_request]
    assert engine.scheduler._waiting_queue == [prepared_request]


@pytest.mark.cpu
@pytest.mark.asyncio
async def test_async_add_req_and_stream_response():
    engine = object.__new__(DiffusionEngine)
    engine._request_chunk_states = {}
    engine.scheduler = MockScheduler()
    engine._out_streams = {}
    engine._unclaimed_async_outputs = {}
    engine._shutdown_output_futures = {}
    abort_queue: queue.Queue[str] = queue.Queue()
    engine.abort_queue = abort_queue
    engine._rpc_queue = queue.Queue()
    engine._rpc_lock = threading.RLock()
    engine._cv = threading.Condition(engine._rpc_lock)
    engine._init_lock = asyncio.Lock()
    engine._closed = False
    # Enable admission wait so concurrent adds land in one schedule wave;
    # otherwise the first request can execute alone (~1s) and the rest in a
    # second wave (~2s), failing the latency-spread assertion.
    engine.od_config = SimpleNamespace(
        streaming_output=False,
        request_batch_max_wait_ms=500.0,
    )
    engine._loop_started = False
    engine.main_loop = None
    engine.supports_request_batch = True
    engine.step_execution = False
    engine.execution_mode = DiffusionExecutionMode.REQUEST_BATCH

    def _finalize(rid, out, err=None, **kwargs):
        # Use the real output contract consumed by the asynchronous stream.
        return DiffusionOutput(custom_output={"result_data": out.result.result_data})

    engine._finalize_finished_request = _finalize

    def mock_execute_batch(sched_output):
        request_ids = sched_output.scheduled_request_ids

        time.sleep(1)

        class MockRunnerOutput:
            def __init__(self, ids):
                self.request_id = ids
                self.step_index = 0
                self.finished = True
                self._results = {rid: SimpleNamespace(result_data=f"data_{rid}") for rid in ids}

            def get_request_output(self, rid):
                return SimpleNamespace(result=self._results[rid], step_index=0, finished=True)

        return MockRunnerOutput(request_ids)

    engine.execute_fn = mock_execute_batch

    await engine._check_and_start_background_loop()

    async def run_task(rid):
        req = SimpleNamespace(request_id=rid, sampling_params=OmniDiffusionSamplingParams())
        start = time.time()
        res = await _consume_final_output(engine.async_add_req_and_stream_response(req))
        return rid, res, time.time() - start

    task_ids = [f"req_{i}" for i in range(5)]
    tasks = [run_task(rid) for rid in task_ids]
    try:
        results = await asyncio.gather(*tasks)
    finally:
        with engine._cv:
            engine.stop_event.set()
            engine._cv.notify_all()
        engine.worker_thread.join(timeout=5)
    assert len(results) == 5
    for rid, res, elapsed in results:
        assert rid in res.custom_output["result_data"]

    eps = 0.5
    latencies = [r[2] for r in results]
    assert max(latencies) - min(latencies) < eps


class _PreTokenizedIdsPipeline:
    supports_pre_tokenized_prompt_ids = True


class TestPreTokenizedPromptContract:
    """Issue #7855: ids a pipeline never reads must be rejected at admission, not run silently."""

    pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

    @staticmethod
    def _engine(*, supported: bool | None) -> DiffusionEngine:
        engine = _make_admission_engine(None)
        engine.od_config = SimpleNamespace(model_class_name="TextOnlyPipeline", enable_prefix_caching=False)
        engine._supports_pre_tokenized_prompt_ids = supported
        return engine

    @staticmethod
    def _request(prompt) -> OmniDiffusionRequest:
        return OmniDiffusionRequest(
            prompt=prompt,
            sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
            request_id="ids-req",
        )

    @pytest.mark.parametrize(
        "prompt",
        [
            {"prompt_ids": [101, 102, 103]},
            {"prompt": "a cat", "prompt_ids": [101, 102, 103]},
            {"prompt": "a cat", "negative_prompt_ids": [7, 8]},
            {"prompt_ids": [[101, 102, 103]]},
        ],
        ids=["ids-only", "text-plus-ids", "negative-ids", "batched-ids"],
    )
    def test_rejects_ids_for_pipeline_without_support(self, prompt) -> None:
        from vllm_omni.errors import OmniClientError

        engine = self._engine(supported=False)

        with pytest.raises(OmniClientError, match="does not support pre-tokenized prompt ids") as excinfo:
            engine.add_request(self._request(prompt))

        assert excinfo.value.status_code == 400
        assert "TextOnlyPipeline" in excinfo.value.message
        assert engine.scheduler._waiting_queue == []

    @pytest.mark.parametrize("key", ["prompt_ids", "negative_prompt_ids"])
    @pytest.mark.parametrize(
        "token_ids",
        [torch.tensor([101, 102]), torch.tensor([0]), torch.tensor(0), torch.tensor([[101, 102]])],
        ids=["multiple-tokens", "zero-token", "scalar-zero", "batched-tokens"],
    )
    @pytest.mark.parametrize(
        "entrypoint", ["add_request", "async_add_req_and_stream_response", "add_req_and_wait_for_response"]
    )
    def test_rejects_tensor_ids_for_pipeline_without_support(self, key, token_ids, entrypoint) -> None:
        from vllm_omni.errors import OmniClientError

        engine = self._engine(supported=False)

        with pytest.raises(OmniClientError, match=key) as excinfo:
            getattr(engine, entrypoint)(self._request({"prompt": "a cat", key: token_ids}))

        assert excinfo.value.status_code == 400
        assert engine.scheduler._waiting_queue == []

    @pytest.mark.parametrize("key", ["prompt_ids", "negative_prompt_ids"])
    @pytest.mark.parametrize(
        "token_ids",
        [torch.empty(0, dtype=torch.long), torch.empty((1, 0), dtype=torch.long)],
        ids=["empty", "batched-empty"],
    )
    def test_admits_empty_tensor_ids(self, key, token_ids) -> None:
        engine = self._engine(supported=False)

        engine.add_request(self._request({"prompt": "a cat", key: token_ids}))

        assert len(engine.scheduler._waiting_queue) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("key", ["prompt_ids", "negative_prompt_ids"])
    @pytest.mark.parametrize("token_ids", [torch.tensor([101, 102]), torch.tensor([0])], ids=["multiple", "zero"])
    async def test_step_streaming_rejects_tensor_ids(self, key, token_ids, mocker: MockerFixture) -> None:
        from vllm_omni.errors import OmniClientError

        engine = self._engine(supported=False)
        mocker.patch.object(engine, "_check_and_start_background_loop", new_callable=mocker.AsyncMock)

        with pytest.raises(OmniClientError, match=key) as excinfo:
            await anext(engine.step_streaming(self._request({"prompt": "a cat", key: token_ids})))

        assert excinfo.value.status_code == 400
        assert engine.scheduler._waiting_queue == []

    @pytest.mark.parametrize("supported", [True, None], ids=["declared-support", "unknown-custom"])
    @pytest.mark.parametrize("key", ["prompt_ids", "negative_prompt_ids"])
    def test_custom_pipeline_tensor_ids_bypass_rejection(self, supported, key) -> None:
        engine = self._engine(supported=supported)

        engine.add_request(self._request({key: torch.tensor([0, 101])}))

        assert len(engine.scheduler._waiting_queue) == 1

    @pytest.mark.parametrize(
        "prompt",
        [
            "a cat",
            {"prompt": "a cat"},
            {"prompt": "a cat", "prompt_ids": []},
            {"prompt_token_ids": [5, 6, 7]},
            {"prompt": "", "prompt_embeds": torch.zeros(1, 4)},
            [1, 2, 3],
        ],
        ids=["str", "text-dict", "empty-ids-field", "native-token-ids", "embeds", "bare-list"],
    )
    def test_admits_prompts_outside_the_custom_ids_contract(self, prompt) -> None:
        engine = self._engine(supported=False)

        engine.add_request(self._request(prompt))

        assert len(engine.scheduler._waiting_queue) == 1

    def test_admits_ids_for_pipeline_that_declares_support(self) -> None:
        engine = self._engine(supported=True)

        engine.add_request(self._request({"prompt_ids": [101, 102, 103]}))

        assert len(engine.scheduler._waiting_queue) == 1

    def test_skips_check_when_capability_is_unknown(self) -> None:
        engine = self._engine(supported=None)

        engine.add_request(self._request({"prompt_ids": [101]}))

        assert len(engine.scheduler._waiting_queue) == 1

    @pytest.mark.parametrize(
        "entrypoint", ["add_request", "async_add_req_and_stream_response", "add_req_and_wait_for_response"]
    )
    def test_every_admission_entrypoint_validates(self, entrypoint: str) -> None:
        from vllm_omni.errors import OmniClientError

        engine = self._engine(supported=False)

        with pytest.raises(OmniClientError, match="pre-tokenized prompt ids"):
            getattr(engine, entrypoint)(self._request({"prompt_ids": [1]}))

    def test_capability_is_read_from_registered_pipeline_class(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            lambda name: {"IdsPipeline": _PreTokenizedIdsPipeline, "TextPipeline": _SingleRequestPipeline}.get(name),
        )

        ids_config = SimpleNamespace(model_class_name="IdsPipeline", custom_pipeline_args=None)
        text_config = SimpleNamespace(model_class_name="TextPipeline", custom_pipeline_args=None)
        unknown_config = SimpleNamespace(model_class_name="Missing", custom_pipeline_args=None)

        assert pipeline_utils_module.supports_pre_tokenized_prompt_ids(ids_config) is True
        assert pipeline_utils_module.supports_pre_tokenized_prompt_ids(text_config) is False
        assert pipeline_utils_module.supports_pre_tokenized_prompt_ids(unknown_config) is False

    def test_diffusers_adapter_capability_shadows_native_pipeline(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            lambda name: _SingleRequestPipeline if name == "DiffusersAdapterPipeline" else _PreTokenizedIdsPipeline,
        )
        od_config = SimpleNamespace(
            model_class_name="IdsPipeline", custom_pipeline_args=None, diffusion_load_format="diffusers"
        )

        assert pipeline_utils_module.supports_pre_tokenized_prompt_ids(od_config) is False


class _UndeclaredCustomPipeline:
    pass


class _OptOutCustomPipeline:
    supports_pre_tokenized_prompt_ids = False


class TestPreTokenizedPromptCustomPipelines:
    """Custom pipelines are user-owned: undeclared means unknown, not unsupported."""

    pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

    @pytest.mark.parametrize(
        ("pipeline_cls", "expected"),
        [
            (_UndeclaredCustomPipeline, None),
            (_PreTokenizedIdsPipeline, True),
            (_OptOutCustomPipeline, False),
        ],
        ids=["undeclared-unknown", "declared-true", "declared-false"],
    )
    def test_custom_pipeline_capability_is_tri_state(self, pipeline_cls, expected) -> None:
        od_config = SimpleNamespace(
            model_class_name="QwenImagePipeline",
            custom_pipeline_args={"pipeline_class": pipeline_cls},
        )

        assert pipeline_utils_module.supports_pre_tokenized_prompt_ids(od_config) is expected

    def test_registered_pipeline_without_flag_is_false_not_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            pipeline_utils_module.DiffusionModelRegistry,
            "_try_load_model_cls",
            lambda name: _UndeclaredCustomPipeline,
        )
        od_config = SimpleNamespace(model_class_name="QwenImagePipeline", custom_pipeline_args=None)

        assert pipeline_utils_module.supports_pre_tokenized_prompt_ids(od_config) is False

    def test_undeclared_custom_pipeline_admits_rl_rollout_ids(self) -> None:
        """The verl-omni rollout path sends {"prompt_ids": ...} to a custom pipeline."""
        engine = _make_admission_engine(None)
        engine.od_config = SimpleNamespace(
            model_class_name="QwenImagePipeline",
            custom_pipeline_args={"pipeline_class": _UndeclaredCustomPipeline},
            enable_prefix_caching=False,
        )
        engine._supports_pre_tokenized_prompt_ids = pipeline_utils_module.supports_pre_tokenized_prompt_ids(
            engine.od_config
        )

        engine.add_request(
            OmniDiffusionRequest(
                prompt={"prompt_ids": list(range(50))},
                sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
                request_id="rollout",
            )
        )

        assert len(engine.scheduler._waiting_queue) == 1


@pytest.mark.cpu
def test_denoise_graph_warmup_profiles_submit_text_only_requests(monkeypatch):
    engine = object.__new__(DiffusionEngine)
    engine.od_config = SimpleNamespace(
        diffusion_use_graph=True,
        enforce_eager=False,
        diffusion_graph_release_after_denoise=False,
    )
    requests = []
    monkeypatch.setattr(diffusion_engine_module, "pipeline_supports", lambda *_: True)

    def submit(request):
        requests.append(request)
        return SimpleNamespace(error=None)

    engine.add_req_and_wait_for_response = submit
    engine.collective_rpc = lambda **_: [True]

    engine._warmup_denoise_graph_profiles(
        [{"height": 512, "width": 512, "prompt": "a fox"}, {"height": 768, "width": 768}]
    )

    assert [(r.sampling_params.height, r.sampling_params.width) for r in requests] == [(512, 512), (768, 768)]
    assert [r.prompt["prompt"] for r in requests] == ["a fox", "a photo"]
    assert all(r.sampling_params.num_inference_steps == 2 and r.is_dummy_run() for r in requests)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "profiles",
    [[], [{"height": 0, "width": 512}], [{"height": 512, "width": True}], [{}] * 3],
)
def test_denoise_graph_warmup_rejects_invalid_profiles(monkeypatch, profiles):
    engine = object.__new__(DiffusionEngine)
    engine.od_config = SimpleNamespace(
        diffusion_use_graph=True,
        enforce_eager=False,
        diffusion_graph_release_after_denoise=False,
    )
    monkeypatch.setattr(diffusion_engine_module, "pipeline_supports", lambda *_: True)
    with pytest.raises(ValueError):
        engine._warmup_denoise_graph_profiles(profiles)


@pytest.mark.cpu
def test_denoise_graph_warmup_profiles_are_rejected_before_workers_start(monkeypatch):
    od_config = SimpleNamespace(
        diffusion_use_graph=False,
        enforce_eager=False,
        diffusion_graph_release_after_denoise=False,
        additional_config={"diffusion_graph_warmup_profiles": [{"height": 512, "width": 512}]},
    )
    monkeypatch.setattr(diffusion_engine_module, "pipeline_supports", lambda *_: True)

    def start_workers(*_args, **_kwargs):
        raise AssertionError("workers started before the graph warmup profiles were validated")

    monkeypatch.setattr(DiffusionEngine, "_init_executor", start_workers)
    with pytest.raises(ValueError, match="requires diffusion_use_graph"):
        DiffusionEngine(od_config)


@pytest.mark.cpu
def test_denoise_graph_warmup_rejects_capture_fallback(monkeypatch):
    engine = object.__new__(DiffusionEngine)
    engine.od_config = SimpleNamespace(
        diffusion_use_graph=True, enforce_eager=False, diffusion_graph_release_after_denoise=False
    )
    monkeypatch.setattr(diffusion_engine_module, "pipeline_supports", lambda *_: True)
    engine.add_req_and_wait_for_response = lambda _: SimpleNamespace(error=None)
    engine.collective_rpc = lambda **_: [False]
    with pytest.raises(RuntimeError, match="did not leave a graph"):
        engine._warmup_denoise_graph_profiles([{"height": 512, "width": 512}])


@pytest.mark.parametrize(
    ("enable_mixfusion", "streaming_output", "expected"),
    [(True, False, True), (False, True, True), (False, False, False)],
    ids=["enable_mixfusion", "streaming_output", "request_execution"],
)
def test_step_execution_is_final_before_executor_init(
    monkeypatch: pytest.MonkeyPatch, enable_mixfusion: bool, streaming_output: bool, expected: bool
) -> None:
    """Workers mount MixFusion from ``od_config.step_execution`` at model load, so the
    engine must apply both step-execution upgrades before it creates the executor."""
    od_config = SimpleNamespace(
        model_class_name="QwenImagePipeline",
        custom_pipeline_args=None,
        enable_mixfusion=enable_mixfusion,
        streaming_output=streaming_output,
        step_execution=False,
        diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
        max_num_seqs=1,
    )
    seen: list[bool] = []

    class _StopError(Exception):
        pass

    def _record(self, config) -> None:
        seen.append(config.step_execution)
        raise _StopError

    for name in ("get_diffusion_post_process_func", "get_diffusion_pre_process_func"):
        monkeypatch.setattr(diffusion_engine_module, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(diffusion_engine_module, "supports_pre_tokenized_prompt_ids", lambda config: False)
    monkeypatch.setattr(diffusion_engine_module, "supports_mixfusion", lambda config: True)
    monkeypatch.setattr(diffusion_engine_module, "resolve_pipeline_cls", lambda config: object)
    monkeypatch.setattr(diffusion_engine_module, "supports_step_execution", lambda cls: True)
    monkeypatch.setattr(diffusion_engine_module, "supports_request_batch", lambda config: False)
    monkeypatch.setattr(DiffusionEngine, "_init_executor", _record)

    with pytest.raises(_StopError):
        DiffusionEngine(od_config)

    assert seen == [expected]


@pytest.mark.cpu
@pytest.mark.parametrize("prefer_request", [False, True])
def test_streaming_output_respects_prefers_request_streaming(
    monkeypatch: pytest.MonkeyPatch, prefer_request: bool
) -> None:
    """A step-capable pipeline opting into request streaming stays on Request execution."""

    class _DualModePipeline:
        @classmethod
        def prefers_request_streaming(cls, cfg) -> bool:
            return cfg.model_config.get("stage_parallel") is True

    od_config = SimpleNamespace(
        model_class_name="ViduS3Pipeline",
        custom_pipeline_args=None,
        enable_mixfusion=False,
        streaming_output=True,
        step_execution=False,
        diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
        max_num_seqs=1,
        model_config={"stage_parallel": prefer_request},
    )
    engine = object.__new__(DiffusionEngine)
    warnings: list[tuple] = []
    monkeypatch.setattr(diffusion_engine_module, "validate_mixfusion_config", lambda *a, **kw: False)
    monkeypatch.setattr(diffusion_engine_module, "resolve_pipeline_cls", lambda cfg: _DualModePipeline)
    monkeypatch.setattr(diffusion_engine_module, "supports_step_execution", lambda cls: True)
    monkeypatch.setattr(diffusion_engine_module, "supports_request_batch", lambda cfg: False)
    monkeypatch.setattr(diffusion_engine_module.logger, "warning_once", lambda *a, **kw: warnings.append(a))

    mode = engine._resolve_execution_mode(od_config)
    expected_step = not prefer_request
    assert engine.step_execution is expected_step
    assert od_config.step_execution is expected_step
    assert mode == (DiffusionExecutionMode.STEP_BATCH if expected_step else DiffusionExecutionMode.REQUEST_BATCH)
    assert warnings == []


@pytest.mark.cpu
def test_submit_interaction_rejected_in_request_execution_mode() -> None:
    """Request-mode execution rejects mid-stream submit_interaction instead of queuing it."""
    engine = object.__new__(DiffusionEngine)
    engine._cv = threading.Condition()
    engine._closed = False
    engine.execution_mode = DiffusionExecutionMode.REQUEST_BATCH
    engine._rpc_queue = queue.Queue()

    task = engine._submit_rpc(
        "submit_interaction",
        5.0,
        ("req-1", {"event_id": "evt-1", "event": {"prompt": "smile"}}),
        None,
        None,
    )
    with pytest.raises(ValueError, match="submit_interaction requires step execution"):
        task.future.result(timeout=1.0)
    assert engine._rpc_queue.empty()

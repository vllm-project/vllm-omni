# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Unit tests for WorkerWrapperBase class.

This module tests the WorkerWrapperBase implementation:
- Initialization with and without worker extensions
- Custom pipeline initialization
- Method delegation via execute_method
- Attribute delegation via __getattr__
- Dynamic worker class extension
"""

import gc
import weakref
from functools import partial, partialmethod
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from pytest_mock import MockerFixture

from vllm_omni.diffusion.utils.pipeline_utils import CustomPipelineConfigError, validate_custom_pipeline_config
from vllm_omni.diffusion.worker.diffusion_worker import (
    CustomPipelineWorkerExtension,
    DiffusionWorker,
    WorkerWrapperBase,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


# -------------------------------------------------------------------------
# Fixtures
# -------------------------------------------------------------------------


@pytest.fixture
def mock_od_config(mocker: MockerFixture):
    """Create a mock OmniDiffusionConfig for use in tests."""
    config = mocker.Mock()
    config.num_gpus = 1
    config.master_port = 12345
    config.enable_sleep_mode = False
    config.cache_backend = None
    config.cache_config = None
    config.model = "test-model"
    config.diffusion_load_format = "default"
    config.dtype = "float32"
    config.max_cpu_loras = 0
    config.lora_path = None
    config.lora_scale = 1.0
    return config


class TestExtension:
    """Simple test extension adding one custom method."""

    def custom_method(self):
        return "extension_method"


class MockCustomPipeline:
    """Mock custom pipeline for testing."""

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def __call__(self, *args, **kwargs):
        return "pipeline_output"


class MissingOdConfigPipeline:
    """Pipeline whose constructor cannot accept the loader's keyword."""

    def __init__(self):
        pass


class VariadicOdConfigPipeline:
    """Pipeline that accepts positional arguments but not loader keywords."""

    def __init__(self, *od_config):
        self.od_config = od_config


class ExtraRequiredPipeline:
    """Pipeline with an additional required constructor field."""

    def __init__(self, *, od_config, required):
        self.od_config = od_config
        self.required = required


class CheckpointLoaderPipeline:
    """Pipeline requiring the loader's conditional checkpoint-loader keyword."""

    def __init__(self, *, od_config, checkpoint_loader):
        self.od_config = od_config
        self.checkpoint_loader = checkpoint_loader


class ExtensionWithoutPipelineHook:
    """Worker extension that cannot initialize a custom pipeline."""

    pass


class ExtensionWithKeywordOnlyPipelineHook:
    def re_init_pipeline(self, *, custom_pipeline_args):
        pass


class ExtensionWithAsyncPipelineHook:
    async def re_init_pipeline(self, custom_pipeline_args):
        pass


class ExtensionWithAsyncGeneratorPipelineHook:
    async def re_init_pipeline(self, custom_pipeline_args):
        yield custom_pipeline_args


class ExtensionWithGeneratorPipelineHook:
    def re_init_pipeline(self, custom_pipeline_args):
        yield custom_pipeline_args


class _AsyncCallablePipelineHook:
    async def __call__(self, custom_pipeline_args):
        return custom_pipeline_args


class ExtensionWithAsyncCallablePipelineHook:
    re_init_pipeline = _AsyncCallablePipelineHook()


class _GeneratorCallablePipelineHook:
    def __call__(self, custom_pipeline_args):
        yield custom_pipeline_args


class ExtensionWithGeneratorCallablePipelineHook:
    re_init_pipeline = _GeneratorCallablePipelineHook()


class ExtensionWithStaticPipelineHook:
    @staticmethod
    def re_init_pipeline(custom_pipeline_args):
        return custom_pipeline_args


class ExtensionWithClassPipelineHook:
    @classmethod
    def re_init_pipeline(cls, custom_pipeline_args):
        return custom_pipeline_args


class ExtensionWithPartialMethodPipelineHook:
    def install(self, mode, custom_pipeline_args):
        self.mode = mode
        return custom_pipeline_args

    re_init_pipeline = partialmethod(install, "worker")


class ExtensionWithStaticPartialMethod:
    @staticmethod
    def install(mode, custom_pipeline_args):
        return custom_pipeline_args

    re_init_pipeline = partialmethod(install, "worker")


class ExtensionWithClassPartialMethod:
    @classmethod
    def install(cls, mode, custom_pipeline_args):
        return custom_pipeline_args

    re_init_pipeline = partialmethod(install, "worker")


class ExtensionWithAsyncPartialMethod:
    async def install(self, mode, custom_pipeline_args):
        return custom_pipeline_args

    re_init_pipeline = partialmethod(install, "worker")


class ExtensionWithGeneratorPartialMethod:
    def install(self, mode, custom_pipeline_args):
        yield custom_pipeline_args

    re_init_pipeline = partialmethod(install, "worker")


class ExtensionWithAsyncGeneratorPartialMethod:
    async def install(self, mode, custom_pipeline_args):
        yield custom_pipeline_args

    re_init_pipeline = partialmethod(install, "worker")


class _AsyncInstaller:
    async def __call__(self, worker, mode, custom_pipeline_args):
        return custom_pipeline_args


class ExtensionWithAsyncCallablePartialMethod:
    re_init_pipeline = partialmethod(_AsyncInstaller(), "worker")


class ExtensionWithAsyncCallablePartial:
    re_init_pipeline = partial(_AsyncInstaller(), object(), "worker")


class ModuleWithGenericConstructor(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.od_config = kwargs["od_config"]

    def forward(self):
        return self.od_config


# -------------------------------------------------------------------------
# Tests: Initialization
# -------------------------------------------------------------------------


class TestWorkerWrapperBaseInitialization:
    """Test WorkerWrapperBase initialization behavior."""

    def test_worker_init_failure_after_device_setup_shuts_down(self, mocker: MockerFixture):
        """A post-device constructor failure must unwind distributed state."""

        class FakeRunner:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        config = SimpleNamespace(
            stage_id=0,
            diffusion_model_runner_cls="tests.FakeRunner",
            diffusion_load_format="default",
        )
        init_device = mocker.patch.object(DiffusionWorker, "init_device")
        mocker.patch(
            "vllm_omni.diffusion.diffusion_engine.resolve_obj_by_qualname",
            return_value=FakeRunner,
        )
        mocker.patch.object(DiffusionWorker, "_create_profiler", return_value=None)
        mocker.patch.object(DiffusionWorker, "load_model", side_effect=RuntimeError("load failed"))
        shutdown = mocker.patch.object(DiffusionWorker, "shutdown")

        with pytest.raises(RuntimeError, match="load failed"):
            DiffusionWorker(local_rank=0, rank=0, od_config=config)

        init_device.assert_called_once_with()
        shutdown.assert_called_once_with()

    def test_basic_initialization(self, mocker: MockerFixture, mock_od_config):
        """Test basic initialization without extensions."""
        mock_worker_init = mocker.patch.object(DiffusionWorker, "__init__", return_value=None)

        wrapper = WorkerWrapperBase(
            gpu_id=0,
            od_config=mock_od_config,
            base_worker_class=DiffusionWorker,
        )

        assert wrapper.gpu_id == 0
        assert wrapper.od_config == mock_od_config
        assert wrapper.base_worker_class == DiffusionWorker
        assert wrapper.worker_extension_cls is None
        assert wrapper.custom_pipeline_args is None
        assert wrapper.worker is not None

        mock_worker_init.assert_called_once_with(
            local_rank=0,
            rank=0,
            od_config=mock_od_config,
            skip_load_model=False,
        )

    def test_set_proc_title_false_is_forwarded(self, mocker: MockerFixture, mock_od_config):
        """``set_proc_title=False`` (UniProc inline worker) must reach the worker."""
        mock_worker_init = mocker.patch.object(DiffusionWorker, "__init__", return_value=None)

        WorkerWrapperBase(
            gpu_id=0,
            od_config=mock_od_config,
            base_worker_class=DiffusionWorker,
            set_proc_title=False,
        )

        mock_worker_init.assert_called_once_with(
            local_rank=0,
            rank=0,
            od_config=mock_od_config,
            skip_load_model=False,
            set_proc_title=False,
        )

    def test_custom_pipeline_args_without_pipeline_class_loads_normally(self, mocker: MockerFixture, mock_od_config):
        """Test native pipeline args do not trigger custom pipeline re-initialization."""
        custom_args = {"components_path": "/tmp/anima-components"}
        mock_worker_init = mocker.patch.object(DiffusionWorker, "__init__", return_value=None)

        wrapper = WorkerWrapperBase(
            gpu_id=0,
            od_config=mock_od_config,
            base_worker_class=DiffusionWorker,
            custom_pipeline_args=custom_args,
        )

        assert wrapper.worker_extension_cls is None
        assert CustomPipelineWorkerExtension not in wrapper.worker.__class__.__bases__
        assert not hasattr(wrapper.worker, "re_init_pipeline")
        mock_worker_init.assert_called_once_with(
            local_rank=0,
            rank=0,
            od_config=mock_od_config,
            skip_load_model=False,
        )

    def test_custom_pipeline_init_failure_shuts_down_worker(self, mocker: MockerFixture, mock_od_config):
        """A failed custom reload must not abandon an initialized worker."""
        instances = []

        class FailingWorker:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.shutdown_calls = 0
                instances.append(self)

            def re_init_pipeline(self, custom_pipeline_args):
                raise RuntimeError(f"failed to load {custom_pipeline_args['pipeline_class']}")

            def shutdown(self):
                self.shutdown_calls += 1

        mocker.patch.object(WorkerWrapperBase, "_prepare_worker_class", return_value=FailingWorker)

        with pytest.raises(
            RuntimeError,
            match="failed to load tests.diffusion.test_worker_wrapper_base.MockCustomPipeline",
        ):
            WorkerWrapperBase(
                gpu_id=0,
                od_config=mock_od_config,
                base_worker_class=DiffusionWorker,
                custom_pipeline_args={"pipeline_class": "tests.diffusion.test_worker_wrapper_base.MockCustomPipeline"},
            )

        assert len(instances) == 1
        assert instances[0].shutdown_calls == 1

    @pytest.mark.parametrize(
        ("pipeline_cls", "missing_field"),
        [
            (MissingOdConfigPipeline, "constructor.od_config"),
            (ExtraRequiredPipeline, "constructor.required"),
            (dict, "constructor.signature"),
        ],
    )
    def test_custom_pipeline_validation_reports_constructor_contract(self, pipeline_cls, missing_field):
        with pytest.raises(CustomPipelineConfigError, match=missing_field):
            validate_custom_pipeline_config({"pipeline_class": pipeline_cls})

    def test_custom_pipeline_validation_rejects_variadic_positional_od_config(self):
        with pytest.raises(CustomPipelineConfigError, match="constructor.od_config"):
            validate_custom_pipeline_config({"pipeline_class": VariadicOdConfigPipeline})

    def test_custom_pipeline_validation_accepts_checkpoint_loader_keyword(self):
        validate_custom_pipeline_config({"pipeline_class": CheckpointLoaderPipeline})

    def test_custom_pipeline_validation_accepts_inherited_torch_kwargs_override(self):
        validate_custom_pipeline_config({"pipeline_class": ModuleWithGenericConstructor})

    def test_custom_pipeline_validation_reports_missing_extension_hook(self):
        with pytest.raises(CustomPipelineConfigError, match="worker_extension.re_init_pipeline"):
            validate_custom_pipeline_config(
                {"pipeline_class": MockCustomPipeline},
                ExtensionWithoutPipelineHook,
            )

    @pytest.mark.parametrize(
        "extension_cls",
        [CustomPipelineWorkerExtension, ExtensionWithStaticPipelineHook, ExtensionWithClassPipelineHook],
    )
    def test_custom_pipeline_validation_accepts_invocable_extension_hooks(self, extension_cls):
        validate_custom_pipeline_config({"pipeline_class": MockCustomPipeline}, extension_cls)

    @pytest.mark.parametrize(
        "extension_cls",
        [
            ExtensionWithStaticPipelineHook,
            ExtensionWithClassPipelineHook,
            ExtensionWithPartialMethodPipelineHook,
            ExtensionWithStaticPartialMethod,
            ExtensionWithClassPartialMethod,
        ],
        ids=["static-method", "class-method", "partialmethod", "static-partialmethod", "class-partialmethod"],
    )
    def test_valid_extension_descriptor_accepts_bound_worker_call(self, extension_cls):
        custom_args = {"pipeline_class": MockCustomPipeline}
        extension = extension_cls()

        assert extension.re_init_pipeline(custom_args) is custom_args
        validate_custom_pipeline_config(custom_args, extension_cls)

    def test_custom_pipeline_validation_rejects_non_class_import(self, mocker: MockerFixture):
        mocker.patch(
            "vllm_omni.diffusion.utils.pipeline_utils.resolve_obj_by_qualname",
            return_value=lambda: None,
        )

        with pytest.raises(CustomPipelineConfigError, match=r"pipeline_class \(class\)"):
            validate_custom_pipeline_config({"pipeline_class": "private.module.factory"})

    def test_custom_pipeline_validation_reports_extension_import_failure(self, mocker: MockerFixture):
        mocker.patch(
            "vllm_omni.diffusion.utils.pipeline_utils.resolve_obj_by_qualname",
            side_effect=AssertionError("private extension config must not escape"),
        )

        with pytest.raises(CustomPipelineConfigError) as exc_info:
            validate_custom_pipeline_config(
                {"pipeline_class": MockCustomPipeline},
                "private.module.Extension",
            )

        message = str(exc_info.value)
        assert "worker_extension_class='Extension'" in message
        assert "worker_extension_module='private.module'" in message
        assert "error_type='AssertionError'" in message
        assert "private extension config" not in message
        assert "pipeline_class=" not in message
        assert exc_info.value.__cause__ is None
        assert exc_info.value.__suppress_context__ is True

    def test_custom_pipeline_validation_rejects_non_class_extension_import(self, mocker: MockerFixture):
        mocker.patch(
            "vllm_omni.diffusion.utils.pipeline_utils.resolve_obj_by_qualname",
            return_value=lambda: None,
        )

        with pytest.raises(CustomPipelineConfigError) as exc_info:
            validate_custom_pipeline_config(
                {"pipeline_class": MockCustomPipeline},
                "private.module.factory",
            )

        message = str(exc_info.value)
        assert "worker_extension_class (class)" in message
        assert "worker_extension_class='factory'" in message
        assert "pipeline_class=" not in message

    def test_custom_pipeline_validation_sanitizes_import_failure(self, mocker: MockerFixture):
        mocker.patch(
            "vllm_omni.diffusion.utils.pipeline_utils.resolve_obj_by_qualname",
            side_effect=KeyError("private pipeline setting must not escape"),
        )

        with pytest.raises(CustomPipelineConfigError) as exc_info:
            validate_custom_pipeline_config({"pipeline_class": "private.module.CustomPipeline"})

        message = str(exc_info.value)
        assert "CustomPipeline" in message
        assert "private.module" in message
        assert "error_type='KeyError'" in message
        assert "private pipeline setting" not in message
        assert exc_info.value.__cause__ is None
        assert exc_info.value.__suppress_context__ is True

    def test_custom_pipeline_validation_happens_before_worker_class_preparation(
        self, mocker: MockerFixture, mock_od_config
    ):
        prepare_worker_class = mocker.patch.object(WorkerWrapperBase, "_prepare_worker_class")

        with pytest.raises(CustomPipelineConfigError, match="constructor.od_config"):
            WorkerWrapperBase(
                gpu_id=0,
                od_config=mock_od_config,
                base_worker_class=DiffusionWorker,
                custom_pipeline_args={"pipeline_class": MissingOdConfigPipeline},
            )

        prepare_worker_class.assert_not_called()

    def test_variadic_od_config_pipeline_fails_before_worker_preparation(
        self, mocker: MockerFixture, mock_od_config
    ) -> None:
        prepare_worker_class = mocker.patch.object(WorkerWrapperBase, "_prepare_worker_class")

        with pytest.raises(CustomPipelineConfigError, match="constructor.od_config"):
            WorkerWrapperBase(
                gpu_id=0,
                od_config=mock_od_config,
                base_worker_class=DiffusionWorker,
                custom_pipeline_args={"pipeline_class": VariadicOdConfigPipeline},
            )

        prepare_worker_class.assert_not_called()

    def test_wrapper_rejects_extension_without_hook_before_worker_class_preparation(
        self, mocker: MockerFixture, mock_od_config
    ):
        prepare_worker_class = mocker.patch.object(WorkerWrapperBase, "_prepare_worker_class")

        with pytest.raises(CustomPipelineConfigError, match="worker_extension.re_init_pipeline"):
            WorkerWrapperBase(
                gpu_id=0,
                od_config=mock_od_config,
                base_worker_class=DiffusionWorker,
                worker_extension_cls=ExtensionWithoutPipelineHook,
                custom_pipeline_args={"pipeline_class": MockCustomPipeline},
            )

        prepare_worker_class.assert_not_called()

    @pytest.mark.parametrize(
        "extension_cls",
        [
            ExtensionWithKeywordOnlyPipelineHook,
            ExtensionWithAsyncPipelineHook,
            ExtensionWithAsyncGeneratorPipelineHook,
            ExtensionWithAsyncCallablePipelineHook,
            ExtensionWithGeneratorPipelineHook,
            ExtensionWithGeneratorCallablePipelineHook,
            ExtensionWithAsyncPartialMethod,
            ExtensionWithGeneratorPartialMethod,
            ExtensionWithAsyncGeneratorPartialMethod,
            ExtensionWithAsyncCallablePartialMethod,
            ExtensionWithAsyncCallablePartial,
        ],
        ids=[
            "keyword-only-hook",
            "async-hook",
            "async-generator-hook",
            "async-callable-hook",
            "generator-hook",
            "generator-callable-hook",
            "async-partialmethod",
            "generator-partialmethod",
            "async-generator-partialmethod",
            "async-callable-partialmethod",
            "async-callable-partial",
        ],
    )
    def test_wrapper_rejects_unusable_extension_before_worker_preparation(
        self, mocker: MockerFixture, mock_od_config, extension_cls
    ):
        prepare_worker_class = mocker.patch.object(WorkerWrapperBase, "_prepare_worker_class")

        with pytest.raises(CustomPipelineConfigError, match="worker_extension.re_init_pipeline"):
            WorkerWrapperBase(
                gpu_id=0,
                od_config=mock_od_config,
                base_worker_class=DiffusionWorker,
                worker_extension_cls=extension_cls,
                custom_pipeline_args={"pipeline_class": MockCustomPipeline},
            )

        prepare_worker_class.assert_not_called()


# -------------------------------------------------------------------------
# Tests: Worker Extension Functionality
# -------------------------------------------------------------------------


class TestWorkerWrapperBaseExtension:
    """Test WorkerWrapperBase worker extension functionality."""

    def test_prepare_worker_class_without_extension(self, mocker: MockerFixture, mock_od_config):
        """Test _prepare_worker_class without a worker extension."""
        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper = WorkerWrapperBase(
            gpu_id=0,
            od_config=mock_od_config,
            base_worker_class=DiffusionWorker,
        )
        worker_class = wrapper._prepare_worker_class()
        assert worker_class == DiffusionWorker

    def test_prepare_worker_class_with_extension_class(self, mocker: MockerFixture, mock_od_config):
        """Test _prepare_worker_class with an explicit extension class."""

        class TestExtension:
            def custom_method(self):
                return "extension_method"

        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper = WorkerWrapperBase(
            gpu_id=0,
            od_config=mock_od_config,
            base_worker_class=DiffusionWorker,
            worker_extension_cls=TestExtension,
        )

        assert hasattr(wrapper.worker.__class__, "custom_method")
        assert TestExtension in wrapper.worker.__class__.__bases__

    def test_prepare_worker_class_with_extension_string(self, mocker: MockerFixture, mock_od_config):
        """Test _prepare_worker_class with worker extension as string."""
        mock_resolve = mocker.patch("vllm.utils.import_utils.resolve_obj_by_qualname")
        mock_resolve.return_value = TestExtension

        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper = WorkerWrapperBase(
            gpu_id=0,
            od_config=mock_od_config,
            base_worker_class=DiffusionWorker,
            worker_extension_cls="tests.diffusion.test_worker_wrapper_base.TestExtension",
        )

        assert hasattr(wrapper.worker.__class__, "custom_method")


# -------------------------------------------------------------------------
# Tests: Method Delegation
# -------------------------------------------------------------------------


class TestWorkerWrapperBaseDelegation:
    """Test WorkerWrapperBase delegation to wrapped worker."""

    def test_execute_model_delegation(self, mocker: MockerFixture, mock_od_config):
        """Test that execute_model() delegates to worker.execute_model()."""
        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper = WorkerWrapperBase(gpu_id=0, od_config=mock_od_config, base_worker_class=DiffusionWorker)
        mock_output = mocker.Mock()
        wrapper.worker.execute_model = mocker.Mock(return_value=mock_output)

        mock_req = mocker.Mock()
        result = wrapper.execute_model(mock_req, mock_od_config)

        wrapper.worker.execute_model.assert_called_once_with(mock_req, mock_od_config, kv_prefetch_job=None)
        assert result == mock_output

    def test_sleep_delegation(self, mocker: MockerFixture, mock_od_config):
        """Test that sleep() delegates to worker.sleep()."""
        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper = WorkerWrapperBase(gpu_id=0, od_config=mock_od_config, base_worker_class=DiffusionWorker)
        wrapper.worker.sleep = mocker.Mock(return_value=True)
        result = wrapper.sleep(level=1)

        wrapper.worker.sleep.assert_called_once_with(1)
        assert result is True

    def test_wake_up_delegation(self, mocker: MockerFixture, mock_od_config):
        """Test that wake_up() delegates to worker.wake_up()."""
        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper = WorkerWrapperBase(gpu_id=0, od_config=mock_od_config, base_worker_class=DiffusionWorker)
        wrapper.worker.wake_up = mocker.Mock(return_value=True)

        result = wrapper.wake_up(tags=["weights"])
        wrapper.worker.wake_up.assert_called_once_with(["weights"])
        assert result is True

    def test_shutdown_delegation(self, mocker: MockerFixture, mock_od_config):
        """Test that shutdown() delegates to worker.shutdown()."""
        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper = WorkerWrapperBase(gpu_id=0, od_config=mock_od_config, base_worker_class=DiffusionWorker)
        wrapper.worker.shutdown = mocker.Mock(return_value=None)

        result = wrapper.shutdown()
        wrapper.worker.shutdown.assert_called_once()
        assert result is None

    @pytest.mark.parametrize("native_kv", [False, True])
    def test_worker_shutdown_releases_model_before_cumem_pools(self, mocker: MockerFixture, native_kv):
        events: list[str] = []
        offload_backend = mocker.Mock()
        offload_backend.shutdown.side_effect = lambda: events.append("offload")
        kv_manager = mocker.Mock()
        kv_manager.close.side_effect = lambda: events.append("kv")
        worker = DiffusionWorker.__new__(DiffusionWorker)
        worker.od_config = SimpleNamespace(enable_sleep_mode=True)
        worker.model_runner = SimpleNamespace(
            offload_backend=offload_backend,
            kv_transfer_manager=None if native_kv else kv_manager,
            _kv_transfer_manager=kv_manager,
        )
        lora_close = mocker.Mock(side_effect=lambda: events.append("lora"))
        lora_weights = torch.ones(1)
        lora_weights_ref = weakref.ref(lora_weights)
        worker.lora_manager = SimpleNamespace(close=lora_close, pipeline=SimpleNamespace(weights=lora_weights))
        del lora_weights
        worker.profiler = object()
        worker._sleep_saved_buffers = {"buffer": object()}
        worker._step_lora_state = {"request": (None, 1.0)}
        worker._shutdown_complete = False
        worker._owns_sleep_pool = True

        class FakeAllocator:
            def __init__(self):
                self.pointer_to_data = {1: SimpleNamespace(handle=(0, 1024, 1, []))}
                self.allocator_and_pools = {"weights": object()}
                self.release_calls = 0

            def get_current_usage(self):
                return sum(data.handle[1] for data in self.pointer_to_data.values())

            def release_pools(self):
                assert worker.model_runner is None
                assert worker.lora_manager is None
                assert lora_weights_ref() is None
                assert worker.profiler is None
                assert worker._sleep_saved_buffers == {}
                assert worker._step_lora_state == {}
                assert self.get_current_usage() == 0
                self.allocator_and_pools.clear()
                self.release_calls += 1
                events.append("pools")

        allocator = FakeAllocator()
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker._get_mem_allocator_instance",
            return_value=allocator,
        )
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.shutdown_kv_connector",
            side_effect=lambda: events.append("connector"),
        )
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.destroy_distributed_env",
            side_effect=lambda: events.append("distributed"),
        )
        synchronize = mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform.synchronize",
        )
        device_synchronized = False

        def synchronize_device():
            nonlocal device_synchronized
            device_synchronized = True
            events.append("synchronize")

        synchronize.side_effect = synchronize_device

        def collect_garbage():
            events.append("gc")
            if device_synchronized and worker.model_runner is None:
                allocator.pointer_to_data.clear()

        collect = mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.gc.collect",
            side_effect=collect_garbage,
        )

        worker.shutdown()
        worker.shutdown()

        assert events == [
            "lora",
            "offload",
            "kv",
            "connector",
            "distributed",
            "synchronize",
            "gc",
            "pools",
            "gc",
        ]
        assert allocator.release_calls == 1
        assert allocator.get_current_usage() == 0
        assert allocator.allocator_and_pools == {}
        assert not worker._owns_sleep_pool
        kv_manager.close.assert_called_once_with()
        lora_close.assert_called_once_with()
        synchronize.assert_called_once_with()
        assert collect.call_count == 2

    def test_sequential_worker_shutdown_releases_upstream_wte(self, mocker: MockerFixture):
        """Retained inline workers must release WTE-owned models before pools."""
        from vllm.config.weight_transfer import WeightTransferConfig
        from vllm.distributed.weight_transfer.ipc_engine import IPCWeightTransferEngine

        events: list[str] = []
        original_shutdown = IPCWeightTransferEngine.shutdown

        def shutdown_engine(engine):
            original_shutdown(engine)
            events.append("wte")

        mocker.patch.object(IPCWeightTransferEngine, "shutdown", new=shutdown_engine)
        mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.shutdown_kv_connector")
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.destroy_distributed_env",
            side_effect=lambda: events.append("distributed"),
        )
        mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform.synchronize")

        def release_pools():
            assert model_ref() is None
            assert engine_ref() is None
            events.append("pools")

        allocator = SimpleNamespace(
            pointer_to_data={},
            get_current_usage=lambda: 0,
            release_pools=release_pools,
        )
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker._get_mem_allocator_instance",
            return_value=allocator,
        )
        workers = []
        for _ in range(2):
            worker = DiffusionWorker.__new__(DiffusionWorker)
            model = torch.nn.Linear(2, 2)
            worker.model_runner = SimpleNamespace(pipeline=model)
            worker.weight_transfer_engine = IPCWeightTransferEngine(
                WeightTransferConfig(backend="ipc"),
                SimpleNamespace(parallel_config=None, model_config=None),
                torch.device("cpu"),
                model,
            )
            worker._owns_sleep_pool = True
            model_ref = weakref.ref(model)
            engine_ref = weakref.ref(worker.weight_transfer_engine)
            del model
            workers.append(worker)

            worker.shutdown()
            worker.shutdown()

            assert worker.weight_transfer_engine is None
            assert model_ref() is None
            assert engine_ref() is None
            assert not worker._owns_sleep_pool

        assert events == ["wte", "distributed", "pools"] * 2

    def test_worker_shutdown_continues_after_wte_cleanup_failure(self, mocker: MockerFixture):
        destroy = mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.destroy_distributed_env")
        connector = mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.shutdown_kv_connector")
        worker = DiffusionWorker.__new__(DiffusionWorker)
        engine = mocker.Mock()
        engine.shutdown.side_effect = RuntimeError("WTE cleanup failed")
        worker.weight_transfer_engine = engine

        worker.shutdown()
        worker.shutdown()

        assert worker.weight_transfer_engine is None
        engine.shutdown.assert_called_once_with()
        destroy.assert_called_once_with()
        connector.assert_called_once_with()

    @pytest.mark.parametrize("cleanup_fails", [False, True])
    def test_worker_shutdown_releases_model_references(self, mocker: MockerFixture, cleanup_fails):
        mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.destroy_distributed_env")
        mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.shutdown_kv_connector")
        offload_backend = mocker.Mock()
        if cleanup_fails:
            offload_backend.shutdown.side_effect = RuntimeError("offload cleanup failed")
        worker = DiffusionWorker.__new__(DiffusionWorker)
        weights = torch.ones(1)
        weights_ref = weakref.ref(weights)
        pipeline = SimpleNamespace(weights=weights)
        worker.model_runner = SimpleNamespace(
            pipeline=pipeline, offload_backend=offload_backend, kv_transfer_manager=None
        )
        lora_close = mocker.Mock()
        worker.lora_manager = SimpleNamespace(pipeline=pipeline, close=lora_close)
        worker._sleep_saved_buffers = {"buffer": weights}
        del weights, pipeline

        worker.shutdown()
        gc.collect()

        assert worker.model_runner is None
        assert worker.lora_manager is None
        assert worker._sleep_saved_buffers == {}
        assert weights_ref() is None
        lora_close.assert_called_once_with()

    @pytest.mark.parametrize("owns_pool", [False, True])
    @pytest.mark.parametrize("cleanup_fails", [False, True])
    @pytest.mark.parametrize("platform", ["cuda", "rocm", "xpu"])
    def test_worker_shutdown_releases_only_owned_sleep_pool(
        self, mocker: MockerFixture, owns_pool, cleanup_fails, platform
    ):
        destroy = mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.destroy_distributed_env")
        shutdown_connector = mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.shutdown_kv_connector")
        allocator = mocker.patch("vllm_omni.diffusion.worker.diffusion_worker._get_mem_allocator_instance").return_value
        release = allocator.release_pools
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform.is_cuda",
            return_value=platform == "cuda",
        )
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform.is_rocm",
            return_value=platform == "rocm",
        )
        retire = mocker.patch("vllm_omni.patch.release_cumem_allocations_for_shutdown", return_value=0)
        if cleanup_fails:
            release.side_effect = RuntimeError("pool release failed")
        worker = DiffusionWorker.__new__(DiffusionWorker)
        worker.model_runner = None
        worker._owns_sleep_pool = owns_pool

        worker.shutdown()

        assert release.call_count == int(owns_pool)
        assert retire.call_count == int(owns_pool and platform in ("cuda", "rocm"))
        shutdown_connector.assert_called_once_with()
        destroy.assert_called_once_with()
        if not cleanup_fails:
            assert not worker._owns_sleep_pool


# -------------------------------------------------------------------------
# Tests: execute_method
# -------------------------------------------------------------------------


class TestWorkerWrapperBaseExecuteMethod:
    """Test WorkerWrapperBase.execute_method functionality."""

    def test_execute_method_success(self, mocker: MockerFixture, mock_od_config):
        """Test execute_method successfully calls worker method."""
        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper = WorkerWrapperBase(gpu_id=0, od_config=mock_od_config, base_worker_class=DiffusionWorker)
        wrapper.worker.test_method = mocker.Mock(return_value="method_result")

        result = wrapper.execute_method("test_method", "arg1", kwarg1="value1")

        wrapper.worker.test_method.assert_called_once_with("arg1", kwarg1="value1")
        assert result == "method_result"

    def test_execute_method_with_no_args(self, mocker: MockerFixture, mock_od_config):
        """Test execute_method with no arguments."""
        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper = WorkerWrapperBase(gpu_id=0, od_config=mock_od_config, base_worker_class=DiffusionWorker)
        wrapper.worker.no_args_method = mocker.Mock(return_value="no_args_result")

        result = wrapper.execute_method("no_args_method")
        wrapper.worker.no_args_method.assert_called_once_with()
        assert result == "no_args_result"

    def test_execute_method_error(self, mocker: MockerFixture, mock_od_config):
        """Test execute_method raises exception on error."""
        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper = WorkerWrapperBase(gpu_id=0, od_config=mock_od_config, base_worker_class=DiffusionWorker)
        wrapper.worker.error_method = mocker.Mock(side_effect=RuntimeError("Test error"))

        with pytest.raises(RuntimeError, match="Test error"):
            wrapper.execute_method("error_method")

    def test_execute_method_invalid_type(self, mocker: MockerFixture, mock_od_config):
        """Test execute_method with invalid method type."""
        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper = WorkerWrapperBase(gpu_id=0, od_config=mock_od_config, base_worker_class=DiffusionWorker)

        with pytest.raises(AssertionError, match="Method must be str"):
            wrapper.execute_method(b"bytes_method")


# -------------------------------------------------------------------------
# Tests: __getattr__ delegation
# -------------------------------------------------------------------------


class TestWorkerWrapperBaseGetAttr:
    """Test WorkerWrapperBase.__getattr__ delegation."""

    def test_getattr_delegation(self, mocker: MockerFixture, mock_od_config):
        """Test __getattr__ delegates to worker attributes."""
        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper = WorkerWrapperBase(gpu_id=0, od_config=mock_od_config, base_worker_class=DiffusionWorker)
        wrapper.worker.custom_attribute = "test_value"
        assert wrapper.custom_attribute == "test_value"

    def test_getattr_method_access(self, mocker: MockerFixture, mock_od_config):
        """Test __getattr__ delegates to worker methods."""
        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper = WorkerWrapperBase(gpu_id=0, od_config=mock_od_config, base_worker_class=DiffusionWorker)
        wrapper.worker.custom_method = mocker.Mock(return_value="method_result")

        result = wrapper.custom_method()
        wrapper.worker.custom_method.assert_called_once()
        assert result == "method_result"

    def test_getattr_missing_attribute(self, mocker: MockerFixture, mock_od_config):
        """Test __getattr__ raises AttributeError for missing attributes."""
        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper = WorkerWrapperBase(gpu_id=0, od_config=mock_od_config, base_worker_class=DiffusionWorker)
        with pytest.raises(AttributeError):
            _ = wrapper.nonexistent_attribute


# -------------------------------------------------------------------------
# Tests: Edge Cases
# -------------------------------------------------------------------------


class TestWorkerWrapperBaseEdgeCases:
    """Test WorkerWrapperBase edge cases and special scenarios."""

    def test_extension_conflict_warning(self, mocker: MockerFixture, mock_od_config, caplog):
        """Test a warning is logged when an extension conflicts with worker."""
        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)

        class ConflictExtension:
            def load_model(self):
                return "extension_load_model"

        mocker.patch.object(DiffusionWorker, "load_model")
        wrapper = WorkerWrapperBase(
            gpu_id=0,
            od_config=mock_od_config,
            base_worker_class=DiffusionWorker,
            worker_extension_cls=ConflictExtension,
        )
        assert wrapper.worker is not None

    def test_multiple_extensions_same_class(self, mocker: MockerFixture, mock_od_config):
        """Test that applying same extension twice doesn't duplicate it."""

        class TestExtension:
            def custom_method(self):
                return "extension"

        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper1 = WorkerWrapperBase(
            gpu_id=0,
            od_config=mock_od_config,
            base_worker_class=DiffusionWorker,
            worker_extension_cls=TestExtension,
        )
        wrapper2 = WorkerWrapperBase(
            gpu_id=0,
            od_config=mock_od_config,
            base_worker_class=DiffusionWorker,
            worker_extension_cls=TestExtension,
        )

        assert hasattr(wrapper1.worker, "custom_method")
        assert hasattr(wrapper2.worker, "custom_method")


# -------------------------------------------------------------------------
# Tests: CustomPipelineWorkerExtension
# -------------------------------------------------------------------------


class TestCustomPipelineWorkerExtension:
    """Test CustomPipelineWorkerExtension functionality."""

    @pytest.fixture
    def pipeline_cleanup(self, mocker: MockerFixture):
        return mocker.patch("gc.collect"), mocker.patch("torch.accelerator.empty_cache")

    @pytest.fixture
    def pipeline_worker(self, mocker: MockerFixture, mock_od_config, pipeline_cleanup):
        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        mock_od_config.weight_backend = "legacy"
        wrapper = WorkerWrapperBase(
            gpu_id=0,
            od_config=mock_od_config,
            base_worker_class=DiffusionWorker,
            worker_extension_cls=CustomPipelineWorkerExtension,
        )
        worker = wrapper.worker
        worker.od_config = mock_od_config
        worker.model_runner = mocker.Mock(pipeline=mocker.Mock())
        worker._weight_update_active = False
        worker.weight_transfer_engine = None
        worker.vllm_config = None
        worker.init_lora_manager = mocker.Mock()
        worker.load_model = mocker.Mock()
        return worker

    def test_re_init_pipeline_basic(self, pipeline_worker):
        pipeline = "tests.diffusion.test_worker_wrapper_base.MockCustomPipeline"
        pipeline_worker.re_init_pipeline({"pipeline_class": pipeline})
        pipeline_worker.load_model.assert_called_once_with(load_format="custom_pipeline", custom_pipeline_name=pipeline)
        pipeline_worker.init_lora_manager.assert_called_once()

    def test_re_init_pipeline_cleanup(self, pipeline_worker, pipeline_cleanup):
        collect, empty_cache = pipeline_cleanup
        pipeline_worker.re_init_pipeline(
            {"pipeline_class": "tests.diffusion.test_worker_wrapper_base.MockCustomPipeline"}
        )
        collect.assert_called_once()
        empty_cache.assert_called_once()

    def test_re_init_pipeline_none_pipeline(self, pipeline_worker, pipeline_cleanup):
        collect, empty_cache = pipeline_cleanup
        pipeline_worker.model_runner.pipeline = None
        pipeline_worker.re_init_pipeline(
            {"pipeline_class": "tests.diffusion.test_worker_wrapper_base.MockCustomPipeline"}
        )
        pipeline_worker.load_model.assert_called_once()
        collect.assert_not_called()
        empty_cache.assert_not_called()

    def test_re_init_pipeline_multiple_calls(self, mocker: MockerFixture, pipeline_worker):
        custom_args = {"pipeline_class": "tests.diffusion.test_worker_wrapper_base.MockCustomPipeline"}
        pipeline_worker.re_init_pipeline(custom_args)
        pipeline_worker.model_runner.pipeline = mocker.Mock()
        pipeline_worker.re_init_pipeline(custom_args)
        assert pipeline_worker.load_model.call_count == 2
        assert pipeline_worker.init_lora_manager.call_count == 2

    def test_custom_pipeline_args_initialization(self, mocker: MockerFixture, mock_od_config):
        """Test initialization with custom_pipeline_args calls re_init_pipeline."""
        custom_args = {"pipeline_class": "tests.diffusion.test_worker_wrapper_base.MockCustomPipeline"}

        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        mock_prepare = mocker.patch.object(WorkerWrapperBase, "_prepare_worker_class")
        # Create a mock worker class with re_init_pipeline
        mock_worker_class = mocker.Mock()
        mock_worker_instance = mocker.Mock()
        mock_worker_instance.re_init_pipeline = mocker.Mock()
        mock_worker_class.return_value = mock_worker_instance
        mock_prepare.return_value = mock_worker_class

        _ = WorkerWrapperBase(
            gpu_id=0,
            od_config=mock_od_config,
            base_worker_class=DiffusionWorker,
            custom_pipeline_args=custom_args,
        )

        mock_worker_class.assert_called_once_with(
            local_rank=0,
            rank=0,
            od_config=mock_od_config,
            skip_load_model=True,
        )
        # Verify re_init_pipeline was called with custom_pipeline_args
        mock_worker_instance.re_init_pipeline.assert_called_once_with(custom_args)

    @pytest.mark.parametrize("cleanup_fails", [False, True])
    def test_custom_pipeline_initialization_failure_cleans_worker(
        self, mocker: MockerFixture, mock_od_config, cleanup_fails
    ):
        worker = mocker.Mock()
        worker.re_init_pipeline.side_effect = RuntimeError("custom pipeline load failed")
        if cleanup_fails:
            worker.shutdown.side_effect = RuntimeError("cleanup failed")
        worker_class = mocker.Mock(return_value=worker)
        mocker.patch.object(WorkerWrapperBase, "_prepare_worker_class", return_value=worker_class)

        with pytest.raises(RuntimeError, match="custom pipeline load failed"):
            WorkerWrapperBase(
                gpu_id=0,
                od_config=mock_od_config,
                custom_pipeline_args={"pipeline_class": "tests.diffusion.test_worker_wrapper_base.MockCustomPipeline"},
            )

        worker.shutdown.assert_called_once_with()

    def test_custom_pipeline_with_explicit_extension(self, mocker: MockerFixture, mock_od_config):
        """Test that explicit worker_extension_cls is preserved when custom_pipeline_args is provided."""

        class CustomExtension:
            def re_init_pipeline(self, custom_pipeline_args: dict[str, Any]):
                return "custom_re_init_pipeline"

            def custom_extension_method(self):
                return "custom_extension_method"

        custom_args = {"pipeline_class": "tests.diffusion.test_worker_wrapper_base.MockCustomPipeline"}

        mocker.patch.object(DiffusionWorker, "__init__", return_value=None)
        wrapper = WorkerWrapperBase(
            gpu_id=0,
            od_config=mock_od_config,
            base_worker_class=DiffusionWorker,
            worker_extension_cls=CustomExtension,
            custom_pipeline_args=custom_args,
        )

        # Should still have the explicitly provided extension
        assert CustomExtension in wrapper.worker.__class__.__bases__
        assert hasattr(wrapper.worker, "custom_extension_method")


@pytest.mark.parametrize("supports_dynamic_lora", [None, True, False])
def test_init_lora_manager_respects_pipeline_opt_out(mocker: MockerFixture, supports_dynamic_lora: bool | None) -> None:
    from vllm_omni.diffusion.worker import diffusion_worker as worker_module

    pipeline = SimpleNamespace()
    if supports_dynamic_lora is not None:
        pipeline.supports_dynamic_lora = supports_dynamic_lora
    previous = mocker.Mock(pipeline=pipeline if supports_dynamic_lora is False else object())
    manager = mocker.patch.object(worker_module, "DiffusionLoRAManager")
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = SimpleNamespace(pipeline=pipeline)
    worker.lora_manager = previous
    worker.device = torch.device("cpu")
    worker.od_config = SimpleNamespace(
        lora_backend=worker_module.LoRABackend.PEFT,
        lora_path=None,
        lora_scale=1.0,
        max_cpu_loras=1,
        dtype=torch.float32,
        lora_application=None,
    )

    worker.init_lora_manager()

    previous.close.assert_called_once_with()
    if supports_dynamic_lora is False:
        manager.assert_not_called()
        assert worker.lora_manager is None
    else:
        manager.assert_called_once()
        assert manager.call_args.kwargs["pipeline"] is pipeline
        assert worker.lora_manager is manager.return_value


@pytest.mark.parametrize(
    ("init_method", "rank", "local_rank", "expected_addr", "expected_port"),
    [
        (None, 1, 1, "localhost", "12345"),
        ("tcp://10.0.0.2:23456", 7, 0, "unrelated-host", "9999"),
    ],
)
def test_worker_rendezvous_preserves_local_device_rank(
    monkeypatch, init_method, rank, local_rank, expected_addr, expected_port
):
    """TCP rendezvous must not confuse a global rank with the actor's GPU index."""
    import os
    from contextlib import nullcontext
    from unittest.mock import Mock

    from vllm_omni.diffusion.worker import diffusion_worker as worker_module

    class ReachedRendezvousError(Exception):
        pass

    worker = object.__new__(DiffusionWorker)
    worker.rank = rank
    worker.local_rank = local_rank
    worker.distributed_init_method = init_method
    worker.od_config = SimpleNamespace(num_gpus=8, master_port=12345, moe_backend="auto")
    config = SimpleNamespace(kernel_config=SimpleNamespace(ir_op_priority=None))
    platform = Mock()
    platform.get_torch_device.return_value = "cuda:0"
    rendezvous = Mock(side_effect=ReachedRendezvousError)
    monkeypatch.setenv("MASTER_ADDR", "unrelated-host")
    monkeypatch.setenv("MASTER_PORT", "9999")
    # Restore these variables after init_device publishes the worker identity.
    for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
        monkeypatch.setenv(key, "stale")
    monkeypatch.setattr(worker_module, "current_omni_platform", platform)
    monkeypatch.setattr(worker_module, "create_diffusion_vllm_config", Mock(return_value=config))
    monkeypatch.setattr(worker_module, "_resolve_ir_op_priority", Mock(return_value=[]))
    monkeypatch.setattr(worker_module, "set_forward_context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(worker_module, "set_current_vllm_config", lambda config: nullcontext())
    monkeypatch.setattr(worker_module, "init_distributed_environment", rendezvous)

    with pytest.raises(ReachedRendezvousError):
        worker.init_device()

    rendezvous.assert_called_once_with(
        world_size=8,
        rank=rank,
        distributed_init_method=init_method or "env://",
        local_rank=local_rank,
    )
    platform.get_torch_device.assert_called_once_with(local_rank)
    assert os.environ["MASTER_ADDR"] == expected_addr
    assert os.environ["MASTER_PORT"] == expected_port
    assert os.environ["LOCAL_RANK"] == str(local_rank)
    assert os.environ["RANK"] == str(rank)


def test_worker_installs_batch_invariance_before_the_model_is_built(monkeypatch, mocker):
    """The transformer reads the switch in ``__init__``."""
    from vllm_omni.diffusion.worker import diffusion_worker as worker_module

    class InitDoneError(Exception):
        pass

    worker = object.__new__(DiffusionWorker)
    worker.rank = worker.local_rank = 0
    worker.distributed_init_method = "tcp://127.0.0.1:1"
    worker.od_config = SimpleNamespace(num_gpus=1)
    for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
        monkeypatch.setenv(key, "0")
    mocker.patch.object(worker_module, "current_omni_platform")
    install = mocker.patch.object(worker_module, "init_batch_invariance")
    mocker.patch.object(worker_module, "create_diffusion_vllm_config", side_effect=InitDoneError)

    with pytest.raises(InitDoneError):
        worker.init_device()

    install.assert_called_once_with(worker.od_config)

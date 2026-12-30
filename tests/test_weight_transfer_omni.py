# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Weight transfer integration tests for vllm-omni.

Verifies that the upstream vLLM weight transfer protocol is wired into both
stage types:

* AR stage — ``OmniGPUWorkerBase`` inherits vLLM's ``GPUWorker``, so the
  four-phase lifecycle comes for free. These tests pin that inheritance so a
  future refactor that stops extending ``GPUWorker`` fails loudly.
* Diffusion stage — ``DiffusionWorker`` does not inherit ``GPUWorker``; the
  lifecycle is implemented directly on it and delegates to the same
  ``WeightTransferEngine`` interface.

Also covers the config plumbing: ``weight_transfer_config`` must survive the
deploy-config merge so it reaches every stage's engine args.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

pytestmark = [pytest.mark.cpu, pytest.mark.advanced_model]

# --- Config plumbing ---


def test_weight_transfer_config_is_pipeline_wide_field():
    """weight_transfer_config must propagate to every stage's engine args."""
    from vllm_omni.config.stage_config import PIPELINE_WIDE_ENGINE_FIELDS

    assert "weight_transfer_config" in PIPELINE_WIDE_ENGINE_FIELDS


@pytest.mark.parametrize("execution_type_name", ["LLM_AR", "LLM_GENERATION"])
def test_weight_transfer_config_is_owned_by_llm_stages(execution_type_name):
    """LLM stage ownership validation must accept vLLM's weight-transfer config."""
    from vllm_omni.config.omni_config import _validate_stage_engine_override_ownership
    from vllm_omni.config.stage_config import StageExecutionType

    _validate_stage_engine_override_ownership(
        0,
        getattr(StageExecutionType, execution_type_name),
        {"weight_transfer_config": {"backend": "omni_lora_ipc"}},
    )


def test_weight_transfer_config_reaches_ar_stage_engine_args():
    """The pipeline-wide setting must reach the LLM worker's VllmConfig."""
    from transformers import Qwen3OmniMoeConfig

    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.config.pipeline_registry import resolve_pipeline_config
    from vllm_omni.config.stage_config import DeployConfig
    from vllm_omni.engine.stage_init_utils import _project_omni_stage_engine_args

    transfer = {"backend": "omni_lora_ipc"}
    pipeline = resolve_pipeline_config("qwen3_omni_moe", Qwen3OmniMoeConfig())
    deploy = DeployConfig(weight_transfer_config=transfer)

    stage = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy).stage_by_id(0)
    assert stage.weight_transfer_config == transfer
    assert _project_omni_stage_engine_args(stage)["weight_transfer_config"] == transfer


def test_weight_transfer_config_is_deploy_override_key():
    """It must survive build_stage_runtime_overrides' internal-key filter."""
    from vllm_omni.config.stage_config import deploy_runtime_override_keys

    assert "weight_transfer_config" in deploy_runtime_override_keys()


def test_weight_transfer_config_survives_stage_overrides():
    """A top-level weight_transfer_config reaches a stage's overrides."""
    from vllm_omni.config.stage_config import build_stage_runtime_overrides

    overrides = build_stage_runtime_overrides(
        stage_id=0,
        cli_overrides={"weight_transfer_config": {"backend": "nccl"}},
    )
    assert overrides["weight_transfer_config"] == {"backend": "nccl"}


def test_stage_scoped_weight_transfer_config_targets_one_stage():
    """stage_<id>_weight_transfer_config only lands on the matching stage."""
    from vllm_omni.config.stage_config import build_stage_runtime_overrides

    cli = {"stage_1_weight_transfer_config": {"backend": "ipc"}}

    assert build_stage_runtime_overrides(1, cli) == {"weight_transfer_config": {"backend": "ipc"}}
    assert build_stage_runtime_overrides(0, cli) == {}


# --- Qwen3-Omni pipeline selection from an unwrapped thinker config ---


# --- AR stage: inherited from upstream GPUWorker ---


_LIFECYCLE_METHODS = (
    "init_weight_transfer_engine",
    "start_weight_update",
    "update_weights",
    "finish_weight_update",
)


@pytest.mark.parametrize("method", _LIFECYCLE_METHODS)
def test_ar_worker_exposes_lifecycle(method):
    from vllm_omni.worker.base import OmniGPUWorkerBase

    assert callable(getattr(OmniGPUWorkerBase, method, None))


def test_ar_worker_still_inherits_upstream_gpu_worker():
    """The AR lifecycle is inherited, not copied — keep it that way."""
    from vllm.v1.worker.gpu_worker import Worker as GPUWorker

    from vllm_omni.worker.base import OmniGPUWorkerBase

    assert issubclass(OmniGPUWorkerBase, GPUWorker)
    for method in _LIFECYCLE_METHODS[:-1]:
        assert method not in vars(OmniGPUWorkerBase), (
            f"{method} is overridden on OmniGPUWorkerBase; the AR stage should "
            "reuse upstream's implementation so the two stay in sync."
        )


def test_ar_merged_backend_rejects_runtime_lora_before_model_load():
    from vllm.config.weight_transfer import WeightTransferConfig

    from vllm_omni.worker.base import OmniGPUWorkerBase

    worker = object.__new__(OmniGPUWorkerBase)
    worker.vllm_config = SimpleNamespace(
        weight_transfer_config=WeightTransferConfig(backend="omni_lora_ipc"),
        lora_config=object(),
    )
    with pytest.raises(ValueError, match="requires enable_lora=False"):
        worker.load_model()


def test_ar_worker_rejects_foreign_finish_id():
    """The AR worker must re-check ownership before committing another session."""
    from vllm_omni.errors import WeightUpdateConflictError
    from vllm_omni.worker.base import OmniGPUWorkerBase

    worker = object.__new__(OmniGPUWorkerBase)
    worker._weight_update_active = True
    worker._weight_update_id = "A"
    worker.finish_weight_update = MagicMock()

    with pytest.raises(WeightUpdateConflictError):
        worker.finish_weight_update_with_id("B")
    worker.finish_weight_update.assert_not_called()

    worker.finish_weight_update_with_id("A")
    worker.finish_weight_update.assert_called_once_with()


def test_ar_merged_finish_failure_uses_pinned_worker_cleanup(monkeypatch):
    from vllm.v1.worker.gpu_worker import Worker as GPUWorker

    from vllm_omni.lora.weight_transfer import MergedLoRAIPCWeightTransferEngine
    from vllm_omni.worker.base import OmniGPUWorkerBase

    engine = object.__new__(MergedLoRAIPCWeightTransferEngine)
    engine.reset_weight_update_target = MagicMock()
    worker = object.__new__(OmniGPUWorkerBase)
    worker.weight_transfer_engine = engine
    worker._weight_update_active = True
    worker._end_weight_update = lambda **kwargs: pytest.fail("unpinned private vLLM cleanup called")

    def fail_finish(self):
        raise RuntimeError("rank vote failed")

    monkeypatch.setattr(GPUWorker, "finish_weight_update", fail_finish)
    with pytest.raises(RuntimeError, match="rank vote failed"):
        worker.finish_weight_update()

    assert worker._weight_update_active is False
    engine.reset_weight_update_target.assert_called_once_with()


# --- Merged-LoRA engine: packed adapter sessions ---


def _bare_merged_adapter_engine(consumer):
    """An adapter session with staged tensors, with __init__ and CUDA bypassed."""
    import torch

    from vllm_omni.lora.weight_transfer import MergedLoRAIPCWeightTransferEngine

    engine = object.__new__(MergedLoRAIPCWeightTransferEngine)
    engine.lora_manager = MagicMock()
    engine.reset_weight_update_target = MagicMock()
    engine.packed = True
    engine.start_weight_update()
    engine._kind = "adapter"
    engine._peft_config = {"r": 1}
    engine._staged.tensors["lora_A"] = torch.zeros(1)
    engine._packed_consumer = consumer
    return engine


def _unfinished_packed_consumer():
    """A real upstream consumer left mid-transfer (no chunk carried ``last``)."""
    from vllm.distributed.weight_transfer.packed_tensor import PackedIpcConsumer

    consumer = PackedIpcConsumer(0, "gpu-uuid")
    consumer._unpacker = object()
    return consumer


def test_merged_adapter_finish_rejects_missing_last_chunk_before_commit(monkeypatch):
    """A packed transfer cut short must fail the vote before prepare or commit."""
    from vllm_omni.lora import weight_transfer

    engine = _bare_merged_adapter_engine(_unfinished_packed_consumer())
    engine.cpu_group = group = object()
    votes = []

    def record_vote(error, vote_group):
        votes.append((error, vote_group))
        if error is not None:
            raise error

    monkeypatch.setattr(weight_transfer, "check_merge_error", record_vote)

    with pytest.raises(RuntimeError, match="before its last chunk"):
        engine.finish_weight_update()

    engine.lora_manager.prepare_merged_adapter.assert_not_called()
    engine.lora_manager.commit_merged_adapter.assert_not_called()
    assert len(votes) == 1
    assert isinstance(votes[0][0], RuntimeError) and votes[0][1] is group
    assert engine._packed_consumer is None
    assert engine._staged.tensors == {}
    engine.reset_weight_update_target.assert_called_once_with()


def test_merged_adapter_finish_closes_complete_transfer_before_prepare(monkeypatch):
    """Completion is validated first, and a committed session closes only once."""
    from vllm_omni.lora import weight_transfer

    order = MagicMock()
    engine = _bare_merged_adapter_engine(order.consumer)
    engine.lora_manager = order.manager
    order.manager.prepare_merged_adapter.return_value = ("prepared",)
    monkeypatch.setattr(weight_transfer, "TensorLoRARequest", MagicMock())

    engine.finish_weight_update()

    steps = [call[0] for call in order.mock_calls]
    assert steps == ["consumer.close", "manager.prepare_merged_adapter", "manager.commit_merged_adapter"]
    order.manager.commit_merged_adapter.assert_called_once_with("prepared", group=None)
    assert engine._packed_consumer is None


def test_merged_adapter_shutdown_and_abort_cleanup_are_idempotent():
    """Tearing down an unfinished packed session never raises or double-closes."""
    from vllm_omni.lora.weight_transfer import MergedLoRAIPCWeightTransferEngine

    consumer = MagicMock()
    consumer.close.side_effect = RuntimeError("packed IPC transfer ended before its last chunk")
    engine = _bare_merged_adapter_engine(consumer)
    engine.shutdown()
    engine.shutdown()
    consumer.close.assert_called_once_with()
    assert engine._packed_consumer is None

    engine = _bare_merged_adapter_engine(_unfinished_packed_consumer())
    assert engine.abort_weight_update() is True
    assert engine.abort_weight_update() is True
    assert engine._packed_consumer is None and engine._staged.tensors == {}

    never_started = object.__new__(MergedLoRAIPCWeightTransferEngine)
    never_started.reset_weight_update_target = MagicMock()
    assert never_started.abort_weight_update() is True


# --- Diffusion stage: implemented on DiffusionWorker ---


@pytest.mark.parametrize("method", _LIFECYCLE_METHODS)
def test_diffusion_worker_exposes_lifecycle(method):
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    assert callable(getattr(DiffusionWorker, method, None))


def _bare_diffusion_worker(engine=None, model=MagicMock()):
    """A DiffusionWorker with __init__ bypassed (no GPU/distributed setup)."""
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    worker = object.__new__(DiffusionWorker)
    worker.weight_transfer_engine = engine
    worker._weight_update_active = False
    worker.model_runner = MagicMock()
    worker.model_runner.pipeline = model
    return worker


def test_diffusion_lifecycle_requires_configured_engine():
    worker = _bare_diffusion_worker(engine=None)

    for method in _LIFECYCLE_METHODS:
        with pytest.raises(RuntimeError, match="not initialized"):
            call = getattr(worker, method)
            call({}) if method in ("init_weight_transfer_engine", "update_weights") else call()


def test_diffusion_happy_path_delegates_to_engine():
    engine = MagicMock()
    worker = _bare_diffusion_worker(engine=engine)

    worker.init_weight_transfer_engine({"backend": "nccl"})
    engine.parse_init_info.assert_called_once_with({"backend": "nccl"})
    engine.init_transfer_engine.assert_called_once_with(engine.parse_init_info.return_value)

    worker.start_weight_update()
    engine.start_weight_update.assert_called_once()
    assert worker._weight_update_active is True

    worker.update_weights({"names": []})
    engine.update_weights.assert_called_once_with({"names": []})

    worker.finish_weight_update()
    engine.finish_weight_update.assert_called_once()
    engine.reset_weight_update_target.assert_called_once()
    assert worker._weight_update_active is False


@pytest.mark.parametrize("has_existing_engine", [False, True])
def test_custom_pipeline_reload_rebinds_weight_transfer(monkeypatch, has_existing_engine):
    """Updates and target resets after reload must use the replacement pipeline."""
    import torch
    from vllm.config.weight_transfer import WeightTransferConfig

    from vllm_omni.diffusion.worker.diffusion_worker import CustomPipelineWorkerExtension

    class Pipeline(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2))
            self.supports_weight_reload = True

        def load_weights(self, weights):
            from vllm.model_executor.model_loader.weight_utils import default_weight_loader

            for name, value in weights:
                param = getattr(self, name)
                getattr(param, "weight_loader", default_weight_loader)(param, value)

    old, replacement = Pipeline(), Pipeline()
    worker = _bare_diffusion_worker(model=old)
    worker.vllm_config = SimpleNamespace(
        weight_transfer_config=WeightTransferConfig(backend="ipc"),
        parallel_config=None,
        model_config=None,
        quant_config=None,
    )
    from vllm_omni.diffusion.model_loader.weight_reload import prepare_model_for_weight_reload

    worker.od_config = _reload_config()
    for pipeline in (old, replacement):
        prepare_model_for_weight_reload(pipeline, worker.od_config, torch.device("cpu"))
    worker.device = torch.device("cpu")
    if has_existing_engine:
        worker._init_weight_transfer_engine()
        previous = worker.weight_transfer_engine
        previous._packed_consumer = MagicMock()
    worker.load_model = lambda **kwargs: setattr(worker.model_runner, "pipeline", replacement)
    worker.init_lora_manager = MagicMock()
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    # The pin's shutdown (eff4de9be3) drops _packed_consumer, so capture the
    # double before re_init_pipeline; re_init closes it before shutdown.
    packed_consumer = previous._packed_consumer if has_existing_engine else None
    CustomPipelineWorkerExtension.re_init_pipeline(worker, {"pipeline_class": "test.Pipeline"})
    if has_existing_engine:
        packed_consumer.close.assert_called_once()
    for value in (1.0, 2.0):
        # Unpacked: the target vLLM creates the packed consumer in
        # start_weight_update, which needs the local GPU. This CPU test loads
        # the weights directly and covers only the rebinding.
        worker.init_weight_transfer_engine({"packed": False})
        worker.start_weight_update()
        assert worker.weight_transfer_engine.model is replacement
        worker.weight_transfer_engine.model.load_weights([("weight", torch.full((2,), value))])
        worker.finish_weight_update()
        assert worker.weight_transfer_engine.model is replacement
        torch.testing.assert_close(replacement.weight, torch.full((2,), value))
        torch.testing.assert_close(old.weight, torch.zeros(2))


def test_custom_pipeline_reload_rejects_active_update():
    from vllm_omni.diffusion.worker.diffusion_worker import CustomPipelineWorkerExtension

    engine = MagicMock()
    worker = _bare_diffusion_worker(engine=engine)
    worker.start_weight_update()
    model = worker.model_runner.pipeline
    with pytest.raises(RuntimeError, match="active weight update"):
        CustomPipelineWorkerExtension.re_init_pipeline(worker, {"pipeline_class": "test.Pipeline"})
    assert worker.model_runner.pipeline is model
    engine.shutdown.assert_not_called()


def test_diffusion_rejects_update_before_start():
    worker = _bare_diffusion_worker(engine=MagicMock())

    with pytest.raises(RuntimeError, match="start_weight_update must be called"):
        worker.update_weights({})


def test_diffusion_rejects_finish_before_start():
    worker = _bare_diffusion_worker(engine=MagicMock())

    with pytest.raises(RuntimeError, match="without a matching start_weight_update"):
        worker.finish_weight_update()


def test_diffusion_rejects_double_start():
    worker = _bare_diffusion_worker(engine=MagicMock())
    worker.start_weight_update()

    with pytest.raises(RuntimeError, match="already"):
        worker.start_weight_update()


def test_diffusion_start_failure_resets_target():
    engine = MagicMock()
    engine.start_weight_update.side_effect = RuntimeError("boom")
    worker = _bare_diffusion_worker(engine=engine)

    with pytest.raises(RuntimeError, match="boom"):
        worker.start_weight_update()

    engine.reset_weight_update_target.assert_called_once()
    assert worker._weight_update_active is False


def test_diffusion_update_failure_ends_session():
    """A failed chunk must not leave a half-open session behind."""
    engine = MagicMock()
    engine.update_weights.side_effect = RuntimeError("nccl abort")
    worker = _bare_diffusion_worker(engine=engine)
    worker.start_weight_update()

    with pytest.raises(RuntimeError, match="nccl abort"):
        worker.update_weights({})

    assert worker._weight_update_active is False
    engine.reset_weight_update_target.assert_called_once()


def test_diffusion_session_is_reusable_after_finish():
    engine = MagicMock()
    worker = _bare_diffusion_worker(engine=engine)

    for _ in range(2):
        worker.start_weight_update()
        worker.update_weights({})
        worker.finish_weight_update()

    assert engine.start_weight_update.call_count == 2
    assert engine.finish_weight_update.call_count == 2


def test_orchestrator_exposes_lifecycle():
    """AsyncOmni must expose the full lifecycle for EngineClient compatibility."""
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    for method in (
        "init_weight_transfer_engine",
        "start_weight_update",
        "update_weights",
        "finish_weight_update",
    ):
        assert callable(getattr(AsyncOmni, method, None))


def _omni_with_stages(stage_configs):
    """A bare AsyncOmni whose engine exposes the given per-stage configs."""
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    omni = object.__new__(AsyncOmni)
    pools = [SimpleNamespace(stage_vllm_config=cfg, clients=[object()]) for cfg in stage_configs]
    omni.engine = SimpleNamespace(stage_pools=pools)
    return omni


def test_orchestrator_raises_on_stage_error_result():
    """A per-stage error result dict must raise, not silently succeed."""
    enabled = SimpleNamespace(weight_transfer_config={"backend": "ipc"})

    omni = _omni_with_stages([enabled])
    omni.collective_rpc = AsyncMock(return_value=[{"supported": False, "error": "boom"}])

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(omni.start_weight_update())


def test_orchestrator_routes_only_to_configured_stages():
    """Lifecycle RPCs skip stages without weight_transfer_config."""
    plain = SimpleNamespace(weight_transfer_config=None)
    diffusion = SimpleNamespace(
        weight_transfer_config=None,
        diffusion_config=SimpleNamespace(weight_transfer_config={"backend": "ipc"}),
    )

    omni = _omni_with_stages([plain, diffusion])
    omni.collective_rpc = AsyncMock(return_value=[True])

    asyncio.run(omni.init_weight_transfer_engine({"packed": False}))
    omni.collective_rpc.assert_awaited_once_with(
        method="init_weight_transfer_engine",
        args=({"packed": False},),
        timeout=300.0,
        stage_ids=[1],
    )


def test_orchestrator_rejects_when_no_stage_configured():
    """No configured stage is a hard error, not a silent no-op."""
    omni = _omni_with_stages([SimpleNamespace(weight_transfer_config=None)])
    omni.collective_rpc = AsyncMock()

    with pytest.raises(RuntimeError, match="No stage has weight transfer enabled"):
        asyncio.run(omni.start_weight_update())
    omni.collective_rpc.assert_not_awaited()


def test_orchestrator_start_weight_update_with_id_routes_to_tagged_rpc():
    """AsyncOmni routes untagged starts to start_weight_update and tagged starts to start_weight_update_with_id."""
    enabled = SimpleNamespace(weight_transfer_config={"backend": "omni_lora_ipc"})
    omni = _omni_with_stages([enabled])
    omni.collective_rpc = AsyncMock(return_value=[True])

    asyncio.run(omni.start_weight_update())
    omni.collective_rpc.assert_awaited_once_with(
        method="start_weight_update",
        args=(),
        timeout=300.0,
        stage_ids=[0],
    )

    asyncio.run(omni.abort_weight_update())
    omni.collective_rpc.reset_mock()
    asyncio.run(omni.start_weight_update(update_id="tok-123"))
    omni.collective_rpc.assert_awaited_once_with(
        method="start_weight_update_with_id",
        args=("tok-123",),
        timeout=300.0,
        stage_ids=[0],
    )


# --- Orchestrator payload keyword compatibility (0.35 aliases + 0.36 names) ---


def _weight_transfer_omni(*, active: bool = False):
    """A bare AsyncOmni with one weight-transfer stage and a fake stage RPC."""
    omni = _omni_with_stages([SimpleNamespace(weight_transfer_config={"backend": "ipc"})])
    omni.collective_rpc = AsyncMock(return_value=[True])
    if active:
        asyncio.run(omni.start_weight_update())
        omni.collective_rpc.reset_mock()
    return omni


_PAYLOAD_KEYWORDS = [
    # method, 0.36 positional-or-keyword name, 0.35 keyword-only alias
    ("init_weight_transfer_engine", "init_request", "init_info"),
    ("update_weights", "request", "update_info"),
]


@pytest.mark.parametrize(("method", "primary", "alias"), _PAYLOAD_KEYWORDS)
def test_orchestrator_payload_accepts_both_keywords_and_positional(method, primary, alias):
    """Both keyword spellings and a positional dict forward the same raw payload."""
    payload = {"packed": False}
    active = method == "update_weights"
    for call_args, call_kwargs, expected in (
        (({},), {}, {}),  # positional empty dict stays a valid payload
        ((), {primary: {}}, {}),  # ... and so does an empty dict under either keyword
        ((), {alias: {}}, {}),
        ((payload,), {}, payload),
        ((), {primary: payload}, payload),
        ((), {alias: payload}, payload),
    ):
        omni = _weight_transfer_omni(active=active)
        assert asyncio.run(getattr(omni, method)(*call_args, **call_kwargs)) is None
        omni.collective_rpc.assert_awaited_once_with(method=method, args=(expected,), timeout=300.0, stage_ids=[0])


@pytest.mark.parametrize(("method", "primary", "alias"), _PAYLOAD_KEYWORDS)
def test_orchestrator_unwraps_typed_request_under_either_keyword(method, primary, alias):
    """A typed upstream request is unwrapped to its raw payload before the RPC."""
    from vllm.distributed.weight_transfer.base import (
        WeightTransferInitRequest,
        WeightTransferUpdateRequest,
    )

    payload: dict[str, list[str]] = {"names": []}
    active = method == "update_weights"
    # The 0.35 aliases take the raw mapping only, so a typed request is passed
    # positionally or under the 0.36 keyword.
    typed_request = (
        WeightTransferInitRequest(init_info=payload)
        if method == "init_weight_transfer_engine"
        else WeightTransferUpdateRequest(update_info=payload)
    )
    for call_args, call_kwargs in (
        ((typed_request,), {}),
        ((), {primary: typed_request}),
    ):
        omni = _weight_transfer_omni(active=active)
        asyncio.run(getattr(omni, method)(*call_args, **call_kwargs))
        omni.collective_rpc.assert_awaited_once_with(method=method, args=(payload,), timeout=300.0, stage_ids=[0])


@pytest.mark.parametrize(("method", "primary", "alias"), _PAYLOAD_KEYWORDS)
def test_orchestrator_rejects_missing_or_ambiguous_payload_before_rpc(method, primary, alias):
    """Missing and doubled payload arguments raise TypeError without any RPC."""
    omni = _weight_transfer_omni(active=(method == "update_weights"))

    with pytest.raises(TypeError, match=f"missing required argument {primary}="):
        asyncio.run(getattr(omni, method)())

    with pytest.raises(TypeError, match="exactly once"):
        asyncio.run(getattr(omni, method)({}, **{alias: {}}))

    with pytest.raises(TypeError, match="exactly once"):
        asyncio.run(getattr(omni, method)(**{primary: {}, alias: {}}))

    omni.collective_rpc.assert_not_awaited()


def test_orchestrator_rejects_per_rank_list_weight_update():
    """Typed per-rank list payloads are rejected explicitly instead of crashing on .get()."""
    from vllm.distributed.weight_transfer.base import WeightTransferUpdateRequest

    omni = _weight_transfer_omni(active=True)
    req = WeightTransferUpdateRequest(update_info=[{"names": ["w0"]}, {"names": ["w1"]}])

    with pytest.raises(ValueError, match="per-rank list"):
        asyncio.run(omni.update_weights(request=req))

    omni.collective_rpc.assert_not_awaited()


def test_orchestrator_rejects_none_and_bare_list_weight_update_before_rpc():
    omni = _weight_transfer_omni(active=True)

    for args, kwargs, error_type in (
        ((), {"request": None}, TypeError),
        ((), {"update_info": None}, TypeError),
        (([{"names": ["w0"]}],), {}, ValueError),
    ):
        with pytest.raises(error_type):
            asyncio.run(omni.update_weights(*args, **kwargs))

    omni.collective_rpc.assert_not_awaited()


def _omni_with_rpc(rpc):
    """A bare AsyncOmni with one stage enabled whose RPC is driven by ``rpc``."""
    enabled = SimpleNamespace(weight_transfer_config={"backend": "ipc"})
    omni = _omni_with_stages([enabled])
    omni.collective_rpc = rpc
    return omni


def _omni_with_internal_dp():
    from vllm_omni.engine.stage_engine_core_client import DPLBStageEngineCoreClient
    from vllm_omni.engine.stage_pool import StagePool
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    client = object.__new__(DPLBStageEngineCoreClient)
    client.stage_type = "llm"
    client.core_engines = [b"engine0", b"engine1"]
    client.vllm_config = SimpleNamespace(
        weight_transfer_config={"backend": "ipc"}, parallel_config=SimpleNamespace(world_size=2)
    )
    pool = StagePool(stage_id=0, clients=[client], stage_vllm_config=client.vllm_config)

    async def dispatch(method, timeout, args, stage_ids):
        assert stage_ids == [0]
        return [await pool.collective_rpc(0, method, timeout, args)]

    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(stage_pools=[pool])
    omni.collective_rpc = dispatch
    return omni, client


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "recoverable"),
    [
        (RuntimeError("bad adapter"), True),
        (Exception("Call to collective_rpc method failed: bad adapter"), True),
        (Exception("unknown transport failure"), False),
        (TimeoutError(), False),
        (Exception("Call to collective_rpc method failed: RPC call to update_weights timed out."), False),
        (ConnectionError(), False),
    ],
)
async def test_internal_dp_failed_chunk_requires_confirmed_cleanup(error, recoverable):
    from vllm_omni.errors import WeightUpdateUnavailableError

    omni, client = _omni_with_internal_dp()
    client.call_utility_all_async = AsyncMock(side_effect=[[[None] * 2] * 2, error, [[True] * 2] * 2])
    await omni.start_weight_update("A")
    with pytest.raises(RuntimeError) as failure:
        await omni.update_weights({"update_id": "A"})
    assert isinstance(failure.value, WeightUpdateUnavailableError) is not recoverable
    assert omni.weight_transfer_status()["inference_ready"] is recoverable
    assert client.call_utility_all_async.await_args_list[-1].args[1] == "abort_weight_update"


@pytest.mark.asyncio
async def test_worker_rejection_does_not_hide_another_replica_timeout():
    from vllm_omni.errors import WeightUpdateUnavailableError

    cfg = SimpleNamespace(weight_transfer_config={"backend": "ipc"})
    omni = _omni_with_stages([cfg, cfg])
    rejected = {"supported": False, "unavailable": False, "error": "invalid payload"}
    timed_out = {"supported": False, "unavailable": True, "error": "timeout"}
    omni.collective_rpc = AsyncMock(side_effect=[[None, None], [rejected, timed_out], [True, True]])
    await omni.start_weight_update("A")
    with pytest.raises(WeightUpdateUnavailableError):
        await omni.update_weights({"update_id": "A"})
    assert omni.weight_transfer_status()["requires_recovery"]


@pytest.mark.asyncio
async def test_internal_dp_stalled_utility_does_not_block_cleanup():
    omni, client = _omni_with_internal_dp()
    pool = omni.engine.stage_pools[0]

    async def stalled(*args):
        await asyncio.Event().wait()

    client.call_utility_all_async = stalled
    reply = await asyncio.wait_for(pool.collective_rpc(0, "update_weights", timeout=0.05), timeout=2)
    assert reply["unavailable"]
    client.call_utility_all_async = AsyncMock(return_value=[[True] * 2] * 2)
    assert await pool.collective_rpc(0, "abort_weight_update") == [True] * 4


@pytest.mark.asyncio
@pytest.mark.parametrize("foreign_engine", [None, b"engine0", b"engine1"])
async def test_internal_dp_abort_requires_every_engine(foreign_engine):
    from vllm_omni.errors import WeightUpdateConflictError

    omni, client = _omni_with_internal_dp()

    async def reply(utility, method, timeout, args, kwargs, *, engine):
        assert utility == "collective_rpc"
        assert args == ("A",)
        if method == "start_weight_update_with_id":
            return [None, None]
        assert method == "abort_weight_update"
        return [True, engine != foreign_engine]

    client._call_utility_async = reply
    await omni.start_weight_update("A")
    if foreign_engine is None:
        await omni.abort_weight_update("A")
    else:
        with pytest.raises(WeightUpdateConflictError):
            await omni.abort_weight_update("A")
    assert omni.weight_transfer_status()["inference_ready"] is (foreign_engine is None)


@pytest.mark.asyncio
@pytest.mark.parametrize("votes", [[[True, True]], [[True, True], [True]], [[True], [True, True, True]]])
async def test_internal_dp_rejects_incomplete_start_and_abort(votes):
    from vllm_omni.errors import WeightUpdateUnavailableError

    omni, client = _omni_with_internal_dp()
    client.call_utility_all_async = AsyncMock(return_value=votes)
    with pytest.raises(WeightUpdateUnavailableError):
        await omni.start_weight_update("A")
    assert client.call_utility_all_async.await_count == 2
    assert omni.weight_transfer_status()["requires_recovery"]
    assert not omni.weight_transfer_status()["inference_ready"]


@pytest.mark.asyncio
async def test_internal_dp_rejects_replaced_engine_before_abort():
    from vllm_omni.errors import WeightUpdateUnavailableError

    omni, client = _omni_with_internal_dp()
    client.call_utility_all_async = AsyncMock(return_value=[[None, None], [None, None]])
    await omni.start_weight_update("A")
    client.core_engines[1] = b"replacement"
    with pytest.raises(WeightUpdateUnavailableError, match="replicas changed"):
        await omni.abort_weight_update("A")
    client.call_utility_all_async.assert_awaited_once()
    assert not omni.weight_transfer_status()["inference_ready"]


@pytest.mark.asyncio
async def test_internal_dp_rejects_short_finish_after_complete_start():
    from vllm_omni.errors import WeightUpdateUnavailableError

    omni, client = _omni_with_internal_dp()
    complete = [[None, None], [None, None]]
    client.call_utility_all_async = AsyncMock(
        side_effect=[complete, complete, [[None, None]], [[True, True], [True, True]]]
    )
    await omni.start_weight_update("A")
    await omni.update_weights({"update_id": "A", "names": ["w"]})
    with pytest.raises(WeightUpdateUnavailableError):
        await omni.finish_weight_update("18", "A")
    assert omni.weight_transfer_status()["weight_version"] == "0"
    assert not omni.weight_transfer_status()["inference_ready"]


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_count", [1, 2])
async def test_llm_weight_rpc_preserves_votes_and_timeout(engine_count):
    from vllm_omni.engine.stage_engine_core_client import DPLBStageEngineCoreClient, StageEngineCoreClient
    from vllm_omni.engine.stage_pool import StagePool

    cls = DPLBStageEngineCoreClient if engine_count == 2 else StageEngineCoreClient
    client = object.__new__(cls)
    client.stage_type = "llm"
    client.core_engines = [b"0", b"1"][:engine_count]
    config = SimpleNamespace(parallel_config=SimpleNamespace(world_size=1))
    pool = StagePool(stage_id=0, clients=[client], stage_vllm_config=config)
    client.call_utility_all_async = AsyncMock(return_value=[[True], [False]][:engine_count])
    client.call_utility_async = AsyncMock(return_value=["ordinary"])
    votes = await pool.collective_rpc(0, "abort_weight_update", timeout=30, args=("A",))
    assert votes == [True, False][:engine_count]
    client.call_utility_all_async.assert_awaited_once_with("collective_rpc", "abort_weight_update", 30, ("A",), {})
    assert await pool.collective_rpc(0, "get_supported_tasks") == ["ordinary"]
    client.call_utility_async.assert_awaited_once_with("collective_rpc", "get_supported_tasks", None, (), {})


@pytest.mark.asyncio
@pytest.mark.parametrize("offline", [False, True])
async def test_subprocess_diffusion_is_required_even_without_client_config(offline):
    from vllm_omni.errors import WeightUpdateUnavailableError

    rpc = AsyncMock(return_value=[[True], [True]])
    omni = _omni_with_rpc(rpc)
    diffusion = SimpleNamespace(diffusion_config=SimpleNamespace(weight_transfer_config={"backend": "ipc"}))
    omni.engine.stage_configs = [SimpleNamespace(), diffusion]
    client = None if offline else SimpleNamespace(_proc_manager=object())
    omni.engine.stage_pools.append(SimpleNamespace(stage_vllm_config=None, stage_client=client, clients=[client]))
    if offline:
        with pytest.raises(WeightUpdateUnavailableError):
            await omni.start_weight_update("A")
        rpc.assert_not_awaited()
        assert omni.weight_transfer_status()["inference_ready"]
    else:
        await omni.start_weight_update("A")
        assert rpc.await_args is not None
        assert rpc.await_args.kwargs["stage_ids"] == [0, 1]


@pytest.mark.asyncio
async def test_start_preflight_can_retry_when_missing_replica_returns():
    from vllm_omni.errors import WeightUpdateUnavailableError

    rpc = AsyncMock(return_value=[[True], [True]])
    omni = _omni_with_rpc(rpc)
    clients = omni.engine.stage_pools[0].clients
    clients.append(None)
    with pytest.raises(WeightUpdateUnavailableError):
        await omni.start_weight_update("A")
    rpc.assert_not_awaited()
    assert omni.weight_transfer_status()["active_update_id"] is None
    assert not omni.weight_transfer_status()["requires_recovery"]
    clients[1] = object()
    await omni.start_weight_update("B")
    rpc.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("recovering", [False, True])
async def test_run_stage_refuses_requests_before_registration(recovering):
    from vllm_omni.errors import WeightUpdateUnavailableError

    omni = _omni_with_rpc(AsyncMock(return_value=[True]))
    omni._idle_timeout_s = None
    omni.request_states = {}
    if recovering:
        omni._weight_reload_required = True
    else:
        await omni.start_weight_update("A")
    with pytest.raises(WeightUpdateUnavailableError):
        async with omni._stage_request("blocked", stage_id=0):
            pytest.fail("stage request admitted")
    assert not omni.request_states


@pytest.mark.asyncio
@pytest.mark.parametrize("pool_timeout", [False, True])
async def test_weight_rpc_forwards_deadlines_and_fences_a_late_chunk(monkeypatch, pool_timeout):
    from vllm_omni.entrypoints import async_omni
    from vllm_omni.errors import WeightUpdateUnavailableError

    monkeypatch.setattr(async_omni, "WEIGHT_TRANSFER_TIMEOUT_S", 0.25)
    monkeypatch.setattr(async_omni, "WEIGHT_ABORT_TIMEOUT_S", 5.0)

    async def dispatch(method, timeout, args, stage_ids):
        if method == "update_weights":
            if pool_timeout:
                return [{"supported": False, "error": "TimeoutError: update_weights timed out"}]
            await asyncio.Event().wait()
        return [True]

    rpc = AsyncMock(side_effect=dispatch)
    omni = _omni_with_rpc(rpc)
    await omni.start_weight_update("A")
    with pytest.raises(WeightUpdateUnavailableError if pool_timeout else TimeoutError):
        await omni.update_weights({"update_id": "A", "names": ["w"]})
    assert [call.kwargs["timeout"] for call in rpc.await_args_list] == [0.25, 0.25, 5.0]
    assert omni.weight_transfer_status()["requires_recovery"]
    assert not omni.weight_transfer_status()["inference_ready"]


def test_orchestrator_rejects_second_concurrent_session():
    """A second publisher must not preempt, or silently adopt, the active session."""
    from vllm_omni.errors import WeightUpdateConflictError

    omni = _omni_with_rpc(AsyncMock(return_value=[True]))
    asyncio.run(omni.start_weight_update(update_id="A"))

    omni.collective_rpc.reset_mock()
    with pytest.raises(WeightUpdateConflictError):
        asyncio.run(omni.start_weight_update(update_id="B"))
    omni.collective_rpc.assert_not_awaited()
    assert omni._active_update_id == "A"


def test_orchestrator_finish_with_wrong_id_keeps_session():
    """A stale finish must not commit another trainer's session, at any stage."""
    from vllm_omni.errors import WeightUpdateConflictError

    omni = _omni_with_rpc(AsyncMock(return_value=[True]))
    asyncio.run(omni.start_weight_update(update_id="A"))

    omni.collective_rpc.reset_mock()
    with pytest.raises(WeightUpdateConflictError):
        asyncio.run(omni.finish_weight_update(update_id="B"))
    omni.collective_rpc.assert_not_awaited()
    assert omni._active_update_id == "A"
    assert omni.weight_transfer_status()["weight_version"] == "0"


def test_orchestrator_abort_with_wrong_id_keeps_session():
    """Aborting with a foreign ID must leave the active session untouched."""
    from vllm_omni.errors import WeightUpdateConflictError

    omni = _omni_with_rpc(AsyncMock(return_value=[True]))
    asyncio.run(omni.start_weight_update(update_id="A"))

    omni.collective_rpc.reset_mock()
    with pytest.raises(WeightUpdateConflictError):
        asyncio.run(omni.abort_weight_update(update_id="B"))
    omni.collective_rpc.assert_not_awaited()
    assert omni._active_update_id == "A"


def test_orchestrator_abort_never_claims_rollback():
    """An unconfirmed abort must report RELOAD_REQUIRED, not a rolled-back version."""
    omni = _omni_with_rpc(AsyncMock(return_value=[True]))
    asyncio.run(omni.start_weight_update(update_id="A"))
    asyncio.run(omni.update_weights({"update_id": "A", "names": []}))

    omni.collective_rpc = AsyncMock(return_value=[None])
    report = asyncio.run(omni.abort_weight_update(update_id="A"))

    assert report["aborted"] is True
    assert report["outcome"] == "RELOAD_REQUIRED"
    assert report["inference_ready"] is False
    assert report["requires_recovery"] is True
    assert report["weight_version"] == "0"
    assert omni._active_update_id is None


def test_orchestrator_abort_before_any_chunk_stays_servable():
    """Aborting a session that never received a chunk leaves the old version live."""
    omni = _omni_with_rpc(AsyncMock(return_value=[True]))
    asyncio.run(omni.start_weight_update(update_id="A"))

    report = asyncio.run(omni.abort_weight_update(update_id="A"))

    assert report["aborted"] is True
    assert report["outcome"] == "ABORTED"
    assert report["inference_ready"] is True
    assert report["requires_recovery"] is False


def test_orchestrator_abort_is_idempotent():
    """Replaying an abort must not reopen or disturb anything."""
    omni = _omni_with_rpc(AsyncMock(return_value=[True]))
    asyncio.run(omni.start_weight_update(update_id="A"))
    asyncio.run(omni.abort_weight_update(update_id="A"))

    omni.collective_rpc.reset_mock()
    replay = asyncio.run(omni.abort_weight_update(update_id="A"))
    assert replay["aborted"] is True
    omni.collective_rpc.assert_not_awaited()


def test_orchestrator_abort_without_session_is_not_an_error():
    omni = _omni_with_rpc(AsyncMock(return_value=[True]))
    report = asyncio.run(omni.abort_weight_update())
    assert report["aborted"] is False
    assert report["inference_ready"] is True
    omni.collective_rpc.assert_not_awaited()


def test_orchestrator_chunk_failure_closes_session_on_both_sides():
    """A failed chunk must not leave the front end reporting IN_PROGRESS."""
    from vllm_omni.errors import WeightUpdateUnavailableError

    rpc = AsyncMock(side_effect=[[True], RuntimeError("nccl abort"), [False], [False]])
    omni = _omni_with_rpc(rpc)
    asyncio.run(omni.start_weight_update(update_id="A"))

    with pytest.raises(RuntimeError, match="nccl abort"):
        asyncio.run(omni.update_weights({"update_id": "A", "names": []}))

    assert omni._active_update_id is None
    assert omni.weight_transfer_status()["weight_version"] == "0"
    assert omni.weight_transfer_status()["requires_recovery"] is True

    with pytest.raises(WeightUpdateUnavailableError):
        asyncio.run(omni.start_weight_update(update_id="B"))
    assert omni._active_update_id is None


def test_orchestrator_finish_forwards_session_id_to_stages():
    omni = _omni_with_rpc(AsyncMock(return_value=[True]))
    asyncio.run(omni.start_weight_update(update_id="A"))

    asyncio.run(omni.update_weights({"update_id": "A", "names": ["w"]}))
    omni.collective_rpc.reset_mock()
    info = asyncio.run(omni.finish_weight_update(update_id="A"))
    omni.collective_rpc.assert_awaited_once_with(
        method="finish_weight_update_with_id",
        args=("A",),
        timeout=300.0,
        stage_ids=[0],
    )
    assert info["outcome"] == "COMMITTED"
    assert info["weight_version"] == "1"


def test_orchestrator_finish_is_idempotent_per_update_id():
    """Replaying finish must not bump the version a second time."""
    omni = _omni_with_rpc(AsyncMock(return_value=[True]))
    asyncio.run(omni.start_weight_update(update_id="A"))
    asyncio.run(omni.update_weights({"update_id": "A", "names": ["w"]}))
    asyncio.run(omni.finish_weight_update(weight_version="18", update_id="A"))

    omni.collective_rpc.reset_mock()
    replay = asyncio.run(omni.finish_weight_update(update_id="A"))
    assert replay["outcome"] == "COMMITTED"
    assert replay["weight_version"] == "18"
    omni.collective_rpc.assert_not_awaited()

    assert asyncio.run(omni.start_weight_update(update_id="A"))["outcome"] == "COMMITTED"
    assert omni.weight_transfer_status()["weight_version"] == "18"


@pytest.mark.asyncio
async def test_named_session_rejects_untagged_chunk_before_rpc():
    from vllm_omni.errors import WeightUpdateConflictError

    rpc = AsyncMock(return_value=[True])
    omni = _omni_with_rpc(rpc)
    await omni.start_weight_update("B")
    rpc.reset_mock()
    with pytest.raises(WeightUpdateConflictError):
        await omni.update_weights({"names": ["late"]})
    rpc.assert_not_awaited()
    assert not omni._weight_chunk_received
    assert omni.weight_transfer_status()["active_update_id"] == "B"

    await omni.update_weights({"update_id": "B", "names": ["w"]})
    rpc.assert_awaited_once_with(method="update_weights", args=({"names": ["w"]},), timeout=300.0, stage_ids=[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("handles", [{"ipc_handles": []}, {"ipc_handles_pickled": "encoded"}, {"ipc_handles_wire": []}])
async def test_empty_ipc_chunk_cannot_publish_version(handles):
    from vllm_omni.errors import WeightUpdateConflictError

    rpc = AsyncMock(return_value=[True])
    omni = _omni_with_rpc(rpc)
    await omni.start_weight_update("A")
    await omni.update_weights({"update_id": "A", "names": [], "dtype_names": [], "shapes": [], **handles})

    rpc.reset_mock()
    with pytest.raises(WeightUpdateConflictError):
        await omni.finish_weight_update("18", "A")
    rpc.assert_not_awaited()
    assert await omni.get_weight_version() == "0"
    assert not omni.weight_transfer_status()["inference_ready"]


@pytest.mark.asyncio
async def test_packed_ipc_continuation_without_new_names_can_finish():
    rpc = AsyncMock(return_value=[True])
    omni = _omni_with_rpc(rpc)
    await omni.init_weight_transfer_engine({"packed": True})
    await omni.start_weight_update()
    await omni.update_weights({"names": ["w"], "ipc_handles": {"gpu": ()}, "chunk_capacity": 256})
    tail = {"names": [], "ipc_handles": {}, "last": True}
    await omni.update_weights(tail)
    rpc.assert_awaited_with(method="update_weights", args=(tail,), timeout=300.0, stage_ids=[0])
    assert (await omni.finish_weight_update("18"))["weight_version"] == "18"


@pytest.mark.asyncio
async def test_version_reuse_keeps_new_owner_fenced_until_corrected():
    from vllm_omni.errors import WeightUpdateConflictError

    rpc = AsyncMock(return_value=[True])
    omni = _omni_with_rpc(rpc)
    await omni.start_weight_update("A")
    await omni.update_weights({"update_id": "A", "names": ["w"]})
    receipt = await omni.finish_weight_update("18", "A")
    rpc.reset_mock()
    assert await omni.finish_weight_update("18", "A") == receipt
    rpc.assert_not_awaited()

    await omni.start_weight_update("B")
    await omni.update_weights({"update_id": "B", "names": ["w"]})
    rpc.reset_mock()
    with pytest.raises(WeightUpdateConflictError):
        await omni.finish_weight_update("18", "B")
    rpc.assert_not_awaited()
    assert omni.weight_transfer_status() == {
        "weight_version": "18",
        "active_update_id": "B",
        "inference_ready": False,
        "requires_recovery": False,
    }
    assert (await omni.finish_weight_update("19", "B"))["weight_version"] == "19"
    assert omni.weight_transfer_status()["inference_ready"]


@pytest.mark.asyncio
async def test_anonymous_updates_skip_previously_published_versions():
    from vllm_omni.errors import WeightUpdateConflictError

    omni = _omni_with_rpc(AsyncMock(return_value=[True]))
    for version in ("2", "1"):
        await omni.start_weight_update()
        await omni.update_weights({"names": ["w"]})
        await omni.finish_weight_update(version)
    await omni.start_weight_update()
    await omni.update_weights({"names": ["w"]})
    for used in ("0", "2"):
        with pytest.raises(WeightUpdateConflictError):
            await omni.finish_weight_update(used)
    assert (await omni.finish_weight_update())["weight_version"] == "3"


def test_orchestrator_failed_finish_does_not_advance_version():
    """A lost finish reply says nothing about the live weights, so keep the version."""
    rpc = AsyncMock(side_effect=[[True], [None], RuntimeError("reply lost"), [True]])
    omni = _omni_with_rpc(rpc)
    asyncio.run(omni.start_weight_update(update_id="A"))

    asyncio.run(omni.update_weights({"update_id": "A", "names": ["w"]}))
    with pytest.raises(RuntimeError, match="reply lost"):
        asyncio.run(omni.finish_weight_update(update_id="A"))

    assert omni.weight_transfer_status()["weight_version"] == "0"
    assert omni._active_update_id is None
    assert omni.weight_transfer_status()["inference_ready"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [[], [False], [[]], [[None]], [[None, {"error": "rank failed"}]]])
async def test_finish_requires_all_worker_replies(reply):
    from vllm_omni.errors import WeightUpdateUnavailableError

    rpc = AsyncMock(side_effect=[[[None, None]], [[None, None]], reply, [[True, True]]])
    omni = _omni_with_rpc(rpc)
    await omni.start_weight_update("A")
    await omni.update_weights({"update_id": "A", "names": ["w"]})
    with pytest.raises((RuntimeError, WeightUpdateUnavailableError)):
        await omni.finish_weight_update("18", "A")
    assert omni.weight_transfer_status()["weight_version"] == "0"
    assert omni.weight_transfer_status()["requires_recovery"]


@pytest.mark.asyncio
async def test_replaced_replica_cannot_confirm_an_update():
    from vllm_omni.errors import WeightUpdateUnavailableError

    omni = _omni_with_rpc(AsyncMock(return_value=[None]))
    await omni.start_weight_update("A")
    await omni.update_weights({"update_id": "A", "names": ["w"]})
    omni.engine.stage_pools[0].clients[0] = object()
    with pytest.raises(WeightUpdateUnavailableError):
        await omni.finish_weight_update("18", "A")
    assert omni.weight_transfer_status()["weight_version"] == "0"
    assert not omni.weight_transfer_status()["inference_ready"]


@pytest.mark.asyncio
async def test_worker_rejecting_abort_preserves_owner():
    from vllm_omni.errors import WeightUpdateConflictError, WeightUpdateUnavailableError

    omni = _omni_with_rpc(AsyncMock(side_effect=[[None], [False]]))
    await omni.start_weight_update("A")
    with pytest.raises(WeightUpdateConflictError):
        await omni.abort_weight_update("A")
    status = omni.weight_transfer_status()
    assert status["active_update_id"] == "A"
    assert not status["inference_ready"]
    with pytest.raises(WeightUpdateUnavailableError):
        await omni.start_weight_update("B")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["chunk", "abort", "rejected_abort"])
async def test_weight_recovery_wakes_paused_requests(failure):
    from vllm_omni.errors import WeightUpdateConflictError, WeightUpdateUnavailableError

    omni = _omni_with_rpc(AsyncMock(return_value=[None]))
    omni._output_loop = asyncio.get_running_loop()
    omni._frontend_shutting_down = False
    omni._pause_cond = asyncio.Condition()
    omni._paused = True
    waiting = asyncio.create_task(omni._wait_for_admission())
    await asyncio.sleep(0)
    assert not waiting.done()
    await omni.start_weight_update("A")
    if failure == "chunk":
        omni.collective_rpc.side_effect = [RuntimeError("bad chunk"), [None]]
        with pytest.raises(RuntimeError, match="bad chunk"):
            await omni.update_weights({"update_id": "A"})
    elif failure == "rejected_abort":
        omni.collective_rpc.return_value = [False]
        with pytest.raises(WeightUpdateConflictError):
            await omni.abort_weight_update("A")
    else:
        await omni.abort_weight_update("A")
    with pytest.raises(WeightUpdateUnavailableError):
        await asyncio.wait_for(waiting, timeout=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("recovering", [True, False])
async def test_weight_fence_blocks_sleep_and_lora(recovering):
    from vllm_omni.errors import WeightUpdateUnavailableError

    omni = _omni_with_rpc(AsyncMock(return_value=[None]))
    await omni.start_weight_update("A")
    if recovering:
        await omni.abort_weight_update("A")
    omni.collective_rpc.reset_mock()
    with pytest.raises(WeightUpdateUnavailableError):
        await omni.add_lora(MagicMock())
    with pytest.raises(WeightUpdateUnavailableError):
        await omni.remove_lora(1)
    with pytest.raises(WeightUpdateUnavailableError):
        await omni.sleep()
    omni.collective_rpc.assert_not_awaited()


@pytest.mark.asyncio
async def test_partial_write_blocks_admission_and_resume():
    import torch

    from vllm_omni.errors import WeightUpdateUnavailableError

    live = torch.tensor([1, 2, 3])

    def load_chunk(chunk):
        if chunk["names"] == ["second"]:
            raise RuntimeError("failed second chunk")
        live[0] = 10

    engine = MagicMock()
    engine.update_weights.side_effect = load_chunk
    worker = _bare_diffusion_worker(engine, SimpleNamespace(supports_inplace_weight_reload=True))

    async def dispatch(method, args, stage_ids, timeout):
        return [getattr(worker, method)(*args)]

    omni = _omni_with_rpc(dispatch)
    omni._weight_version = "17"
    omni._output_loop = asyncio.get_running_loop()
    omni._frontend_shutting_down = False
    omni._paused = False
    await omni.start_weight_update("A")
    await omni.update_weights({"names": ["first"], "update_id": "A"})
    engine.update_weights.assert_called_once_with({"names": ["first"]})
    with pytest.raises(RuntimeError, match="failed second chunk"):
        await omni.update_weights({"update_id": "A", "names": ["second"]})
    assert live.tolist() == [10, 2, 3]
    assert not worker._weight_update_active
    assert (await omni.abort_weight_update("A"))["outcome"] == "RELOAD_REQUIRED"
    assert omni.weight_transfer_status()["weight_version"] == "17"
    with pytest.raises(WeightUpdateUnavailableError):
        omni._generation_admission_ready()
    with pytest.raises(WeightUpdateUnavailableError):
        await omni.resume_generation()
    with pytest.raises(WeightUpdateUnavailableError):
        await omni.start_weight_update("A")


@pytest.mark.asyncio
async def test_cancelled_start_releases_session_after_confirmed_cleanup():
    from vllm_omni.errors import WeightUpdateConflictError

    started = asyncio.Event()

    async def dispatch(method, args, stage_ids, timeout):
        if method == "start_weight_update_with_id":
            started.set()
            await asyncio.Event().wait()
        return [True]

    omni = _omni_with_rpc(dispatch)
    task = asyncio.create_task(omni.start_weight_update("A"))
    await started.wait()
    with pytest.raises(WeightUpdateConflictError):
        await omni.start_weight_update("B")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert omni.weight_transfer_status()["inference_ready"]


def test_ar_abort_cannot_confirm_failed_kv_loan_cleanup():
    from vllm_omni.lora.weight_transfer import MergedLoRAIPCWeightTransferEngine
    from vllm_omni.worker.base import OmniGPUWorkerBase

    worker = object.__new__(OmniGPUWorkerBase)
    worker._weight_update_active = True
    worker.weight_transfer_engine = MagicMock(spec=MergedLoRAIPCWeightTransferEngine)
    worker.weight_transfer_engine.abort_weight_update.return_value = True
    worker._weight_update_kv_cache_loan = MagicMock()
    worker._weight_update_kv_cache_loan.close.side_effect = RuntimeError("KV restore failed")
    assert worker.abort_weight_update() is None
    worker._weight_update_kv_cache_loan.close.assert_called_once_with()


def test_ar_dense_abort_cannot_confirm_untouched_weights():
    from vllm_omni.worker.base import OmniGPUWorkerBase

    worker = object.__new__(OmniGPUWorkerBase)
    worker._weight_update_active = True
    worker._weight_update_id = "A"
    worker.weight_transfer_engine = MagicMock()
    assert worker.abort_weight_update("A") is None
    worker.weight_transfer_engine.reset_weight_update_target.assert_called_once()


@pytest.mark.parametrize(
    ("method", "peer_votes", "expected"),
    [
        ("abort_weight_update", [None], [True, None]),
        ("abort_weight_update", [False], [True, False]),
        ("abort_weight_update", [True], [True, True]),
        ("finish_weight_update", [], []),
    ],
)
def test_diffusion_rpc_preserves_weight_votes(monkeypatch, method, peer_votes, expected):
    import torch

    from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker, WorkerProc

    proc = object.__new__(WorkerProc)
    proc.gpu_id = 0
    proc.result_mq = object()
    proc.worker = SimpleNamespace(
        execute_method=MagicMock(return_value=True), rank_vote_methods=DiffusionWorker.rank_vote_methods
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    peers = [{"rank": 1, "ok": True, "bool_result": vote} for vote in peer_votes]
    monkeypatch.setattr(proc, "_gather_rpc_rank_statuses", lambda local: [local, *peers])
    response, _ = proc._execute_rpc(
        {"method": method, "output_rank": 0, "exec_all_ranks": True, "collect_rank_status": True}
    )
    assert MultiprocDiffusionExecutor._handle_rpc_response(response) == expected

    proc.worker.execute_method.return_value = {"unexpected": True}
    response, _ = proc._execute_rpc(
        {"method": method, "output_rank": 0, "exec_all_ranks": True, "collect_rank_status": True}
    )
    with pytest.raises(RuntimeError, match="invalid rank vote"):
        MultiprocDiffusionExecutor._handle_rpc_response(response)


def test_diffusion_inplace_capability_requires_explicit_true():
    """Only a literal True may skip the regular staged reload path."""
    engine = MagicMock()
    worker = _bare_diffusion_worker(engine=engine)

    worker.start_weight_update()
    engine.start_weight_update.assert_called_once()
    worker.finish_weight_update()

    inplace_model = SimpleNamespace(supports_inplace_weight_reload=True)
    inplace_engine = MagicMock()
    inplace_worker = _bare_diffusion_worker(engine=inplace_engine, model=inplace_model)
    inplace_engine.packed = False

    inplace_worker.start_weight_update()
    inplace_engine.start_weight_update.assert_not_called()
    inplace_worker.finish_weight_update()
    inplace_engine.finish_weight_update.assert_not_called()
    inplace_engine.reset_weight_update_target.assert_called_once()

    inplace_engine.packed = True
    inplace_worker.start_weight_update()
    inplace_worker.finish_weight_update()
    inplace_engine.start_weight_update.assert_called_once()
    inplace_engine.finish_weight_update.assert_called_once()


def test_diffusion_finish_with_wrong_id_keeps_worker_session():
    from vllm_omni.errors import WeightUpdateConflictError

    engine = MagicMock()
    worker = _bare_diffusion_worker(engine=engine)
    worker.start_weight_update(update_id="A")

    with pytest.raises(WeightUpdateConflictError):
        worker.finish_weight_update_with_id("B")
    assert worker._weight_update_active is True
    engine.finish_weight_update.assert_not_called()

    worker.finish_weight_update_with_id("A")
    engine.finish_weight_update.assert_called_once()


def test_diffusion_abort_reports_engine_confirmation():
    """Only a positive engine confirmation proves that no weights changed."""
    unconfirmed = _bare_diffusion_worker(engine=MagicMock())
    unconfirmed.start_weight_update()
    assert unconfirmed.abort_weight_update() is None

    confirmed_engine = MagicMock()
    confirmed_engine.abort_weight_update.return_value = True
    confirmed = _bare_diffusion_worker(engine=confirmed_engine)
    confirmed.start_weight_update()
    assert confirmed.abort_weight_update() is True


def _reload_config(**overrides):
    return SimpleNamespace(
        **{
            "weight_transfer_config": {"backend": "ipc"},
            "quantization_config": None,
            "parallel_config": SimpleNamespace(use_hsdp=False),
            "cache_backend": "none",
            **overrides,
        }
    )


def test_upstream_reload_preserves_storage_and_frozen_components():
    """Split a layer across chunks and repeat reload without changing frozen state."""
    import torch
    from vllm.config.weight_transfer import WeightTransferConfig
    from vllm.distributed.weight_transfer.ipc_engine import IPCWeightTransferEngine
    from vllm.model_executor.models.utils import AutoWeightsLoader

    from vllm_omni.diffusion.model_loader.weight_reload import prepare_model_for_weight_reload

    class Pipeline(torch.nn.Module):
        supports_weight_reload = True

        def __init__(self):
            super().__init__()
            self.transformer = torch.nn.Module()
            self.transformer.register_parameter("weight", torch.nn.Parameter(torch.zeros(2, 3)))
            self.transformer.register_parameter("gain", torch.nn.Parameter(torch.zeros(2)))
            self.frozen = torch.nn.Linear(2, 2)
            self.frozen.register_buffer("constant", torch.ones(2), persistent=False)

        def load_weights(self, weights):
            return AutoWeightsLoader(self).load_weights(weights)

    pipeline = Pipeline()
    prepare_model_for_weight_reload(pipeline, _reload_config(), torch.device("cpu"))
    tensors = dict(pipeline.named_parameters()) | dict(pipeline.named_buffers())
    pointers = {name: value.data_ptr() for name, value in tensors.items()}
    frozen = {name: value.clone() for name, value in tensors.items() if name.startswith("frozen.")}
    engine = IPCWeightTransferEngine(
        WeightTransferConfig(backend="ipc"),
        SimpleNamespace(parallel_config=None, model_config=None),
        torch.device("cpu"),
        pipeline,
    )
    for value in (2.0, 3.0):
        engine.start_weight_update()
        pipeline.load_weights([("transformer.weight", torch.full((2, 3), value))])
        assert pipeline.transformer.weight.is_meta
        pipeline.load_weights([("transformer.gain", torch.full((2,), value + 1))])
        engine.finish_weight_update()
        torch.testing.assert_close(pipeline.transformer.weight, torch.full((2, 3), value))
        torch.testing.assert_close(pipeline.transformer.gain, torch.full((2,), value + 1))
        current = dict(pipeline.named_parameters()) | dict(pipeline.named_buffers())
        assert {name: tensor.data_ptr() for name, tensor in current.items()} == pointers
        assert all(tensor.device.type == "cpu" for tensor in current.values())
        for name, expected in frozen.items():
            torch.testing.assert_close(current[name], expected)
        assert "constant" in pipeline.frozen._non_persistent_buffers_set


@pytest.mark.parametrize("unsupported", ["pipeline", "quantization", "hsdp", "offload", "cache"])
def test_reload_rejects_unsupported_configuration_before_mutation(unsupported):
    import torch

    from vllm_omni.diffusion.model_loader.weight_reload import prepare_model_for_weight_reload

    model = torch.nn.Linear(2, 2)
    model.supports_weight_reload = unsupported != "pipeline"
    config = _reload_config()
    if unsupported == "quantization":
        config.quantization_config = object()
    elif unsupported == "hsdp":
        config.parallel_config.use_hsdp = True
    elif unsupported == "offload":
        config.enable_cpu_offload = True
    elif unsupported == "cache":
        config.cache_backend = "cache_dit"
    original = model.weight
    with pytest.raises(ValueError):
        prepare_model_for_weight_reload(model, config, torch.device("cpu"))
    assert model.weight is original and not model.weight.is_meta
    assert not getattr(model, "_omni_weight_reload_prepared", False)


def test_reload_preparation_is_opt_in():
    import torch

    from vllm_omni.diffusion.model_loader.weight_reload import prepare_model_for_weight_reload

    model = torch.nn.Linear(2, 2)
    prepare_model_for_weight_reload(model, _reload_config(weight_transfer_config=None), torch.device("cpu"))
    assert not getattr(model, "_omni_weight_reload_prepared", False)


@pytest.mark.parametrize("load_format", ["default", "custom_pipeline"])
def test_loader_prepares_default_and_custom_pipelines(monkeypatch, load_format):
    import torch
    from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info

    from vllm_omni.diffusion.model_loader import diffusers_loader

    class Pipeline(torch.nn.Module):
        supports_weight_reload = True

        def __init__(self, **kwargs):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2))

    monkeypatch.setattr(
        diffusers_loader,
        "initialize_model",
        lambda config, model_init_kwargs=None, loader=None: Pipeline(**(model_init_kwargs or {})),
    )
    monkeypatch.setattr(diffusers_loader, "_resolve_custom_pipeline_cls", lambda name: Pipeline)
    loader = object.__new__(diffusers_loader.DiffusersPipelineLoader)
    loader.od_config = _reload_config()
    loader.quant_config = None
    pipeline = loader._init_from_load_format(load_format, torch.device("cpu"), "test.Pipeline")
    assert pipeline._omni_weight_reload_prepared
    info = get_layerwise_info(pipeline)
    assert info.restore_device == torch.device("cpu")
    assert info.restore_metadata[0]["weight"].is_meta
    assert not pipeline.weight.is_meta


def test_worker_rejects_pipeline_without_reload_metadata():
    import torch
    from vllm.config.weight_transfer import WeightTransferConfig

    worker = _bare_diffusion_worker(model=torch.nn.Linear(2, 2))
    worker.vllm_config = SimpleNamespace(weight_transfer_config=WeightTransferConfig(backend="ipc"))
    with pytest.raises(RuntimeError, match="no weight-reload metadata"):
        worker._init_weight_transfer_engine()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

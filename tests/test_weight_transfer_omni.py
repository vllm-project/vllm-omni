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
    from vllm_omni.engine.stage_pool import StagePool
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    omni = object.__new__(AsyncOmni)
    pools = [StagePool(i, [MagicMock(spec=[])], stage_vllm_config=cfg) for i, cfg in enumerate(stage_configs)]
    omni.engine = SimpleNamespace(stage_configs=stage_configs, stage_pools=pools)
    omni._weight_update_lock = asyncio.Lock()
    omni._weight_update_id = None
    omni._require_update_id_on_finish = False
    omni._weight_update_membership = None
    return omni


def test_orchestrator_raises_on_stage_error_result():
    """A per-stage error result dict must raise, not silently succeed."""
    import asyncio

    enabled = SimpleNamespace(weight_transfer_config={"backend": "ipc"})

    omni = _omni_with_stages([enabled])
    omni.collective_rpc = AsyncMock(return_value=[{"supported": False, "error": "boom"}])

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(omni.start_weight_update())


def test_orchestrator_routes_only_to_configured_stages():
    """Lifecycle RPCs skip stages without weight_transfer_config."""
    import asyncio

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
        stage_ids=[1],
    )


def test_orchestrator_rejects_when_no_stage_configured():
    """No configured stage is a hard error, not a silent no-op."""
    import asyncio

    omni = _omni_with_stages([SimpleNamespace(weight_transfer_config=None)])
    omni.collective_rpc = AsyncMock()

    with pytest.raises(RuntimeError, match="No stage has weight transfer enabled"):
        asyncio.run(omni.start_weight_update())
    omni.collective_rpc.assert_not_awaited()


def test_orchestrator_start_weight_update_with_id_routes_to_tagged_rpc():
    """AsyncOmni routes untagged starts to start_weight_update and tagged starts to start_weight_update_with_id."""
    import asyncio

    enabled = SimpleNamespace(weight_transfer_config={"backend": "omni_lora_ipc"})
    omni = _omni_with_stages([enabled])
    omni.collective_rpc = AsyncMock(return_value=[True])

    asyncio.run(omni.start_weight_update())
    omni.collective_rpc.assert_awaited_once_with(
        method="start_weight_update",
        args=(),
        stage_ids=[0],
    )

    omni.collective_rpc.reset_mock()
    asyncio.run(omni.start_weight_update(update_id="tok-123"))
    omni.collective_rpc.assert_awaited_once_with(
        method="start_weight_update_with_id",
        args=("tok-123",),
        stage_ids=[0],
    )


def test_weight_transfer_api_start_weight_update_optional_update_id():
    """Omni's /start_weight_update route accepts both empty bodies and {"update_id": ...}."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from vllm_omni.entrypoints.serve.weight_transfer_api import router

    app = FastAPI()
    app.include_router(router)
    engine = SimpleNamespace(start_weight_update=AsyncMock())
    app.state.engine_client = engine

    client = TestClient(app)

    resp_empty = client.post("/start_weight_update")
    assert resp_empty.status_code == 200
    engine.start_weight_update.assert_awaited_once_with()

    engine.start_weight_update.reset_mock()
    resp_tagged = client.post("/start_weight_update", json={"update_id": "tok-abc"})
    assert resp_tagged.status_code == 200
    engine.start_weight_update.assert_awaited_once_with(update_id="tok-abc")

    engine.start_weight_update.reset_mock()
    resp_bad = client.post("/start_weight_update", json={"update_id": "   "})
    assert resp_bad.status_code == 400
    engine.start_weight_update.assert_not_awaited()

    for invalid in ({"require_update_id_on_finish": True}, {"update_id": "B", "require_update_id_on_finish": "true"}):
        assert client.post("/start_weight_update", json=invalid).status_code == 400
    engine.start_weight_update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [None, "missing", "empty", "wrong_version", "stage_error", "replace", "remove", "during_finish"],
)
async def test_versioned_finish_requires_every_replica(failure):
    enabled = SimpleNamespace(weight_transfer_config={"backend": "ipc"})
    omni = _omni_with_stages([enabled, enabled])
    pool = omni.engine.stage_pools[1]
    pool.add_client("second", MagicMock(), replica_id=1)
    omni.collective_rpc = AsyncMock(return_value=[[None]] * 3)
    await omni.start_weight_update(update_id="B", require_update_id_on_finish=True)
    omni.collective_rpc.assert_awaited_once_with(
        method="start_weight_update_with_id", args=("B", True), stage_ids=[0, 1]
    )

    replies: list[object] = [["v2"], ["v2"], ["v2"]]
    if failure == "missing":
        replies.pop()
    elif failure == "empty":
        replies[-1] = []
    elif failure == "wrong_version":
        replies[-1] = ["v1"]
    elif failure == "stage_error":
        replies[-1] = {"supported": False, "error": "worker failed"}
    elif failure in ("replace", "remove"):
        pool.remove_client("second")
        if failure == "replace":
            pool.add_client("second", MagicMock(), replica_id=1)
    omni.collective_rpc.reset_mock()
    omni.collective_rpc.return_value = replies
    if failure == "during_finish":

        def finish_and_detach(**kwargs):
            pool.remove_client("second")
            return replies

        omni.collective_rpc.side_effect = finish_and_detach
    if failure:
        with pytest.raises(RuntimeError):
            await omni.finish_weight_update("v2", update_id="B")
        if failure in ("replace", "remove"):
            omni.collective_rpc.assert_not_awaited()
    else:
        from vllm_omni.errors import OmniClientError

        with pytest.raises(OmniClientError) as empty_finish:
            await omni.finish_weight_update()
        assert empty_finish.value.status_code == 409
        with pytest.raises(OmniClientError) as exc:
            await omni.finish_weight_update("v1", update_id="A")
        assert exc.value.status_code == 409
        omni.collective_rpc.assert_not_awaited()
        await omni.finish_weight_update("v2", update_id="B")
        omni.collective_rpc.assert_awaited_once_with(
            method="finish_weight_update_with_version", args=("v2", "B"), stage_ids=[0, 1]
        )


@pytest.mark.parametrize("stage", ["ar", "diffusion"])
def test_worker_rejects_finish_for_different_update_id(stage):
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
    from vllm_omni.worker.base import OmniGPUWorkerBase

    worker_cls = OmniGPUWorkerBase if stage == "ar" else DiffusionWorker
    worker = object.__new__(worker_cls)
    worker._weight_update_id = "B"
    worker._required_finish_id = "B"
    with pytest.raises(ValueError, match="requires its update_id"):
        worker.finish_weight_update()
    worker.finish_weight_update = MagicMock()
    with pytest.raises(ValueError, match="No active update matches"):
        worker.finish_weight_update_with_version("v1", "A")
    worker.finish_weight_update.assert_not_called()
    assert worker.finish_weight_update_with_version("v2", "B") == "v2"
    worker.finish_weight_update.assert_called_once_with(update_id="B")


@pytest.mark.parametrize(
    ("results", "expected"),
    [([[False, False], False], False), ([[False, True], False], True), ([[False], True], True)],
)
def test_abort_weight_update_reports_any_matching_worker(results, expected):
    import asyncio

    enabled = SimpleNamespace(weight_transfer_config={"backend": "ipc"})
    omni = _omni_with_stages([enabled, None, enabled])
    omni.collective_rpc = AsyncMock(return_value=results)

    assert asyncio.run(omni.abort_weight_update(" A ")) is expected
    omni.collective_rpc.assert_awaited_once_with(method="abort_weight_update", args=(" A ",), stage_ids=[0, 2])


def test_weight_transfer_api_abort_surfaces_partial_failure():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from vllm_omni.entrypoints.serve.weight_transfer_api import router

    enabled = SimpleNamespace(weight_transfer_config={"backend": "ipc"})
    omni = _omni_with_stages([enabled, enabled])
    omni.collective_rpc = AsyncMock(return_value=[[True], {"supported": False, "error": "worker unavailable"}])
    app = FastAPI()
    app.include_router(router)
    app.state.engine_client = omni
    with TestClient(app) as client:
        response = client.post("/abort_weight_update", json={"update_id": "A"})
    assert response.status_code == 500
    assert response.json() == {"error": "Failed to abort weight update"}


@pytest.mark.asyncio
@pytest.mark.parametrize("replies", [[[None]], [[None], []]])
async def test_protected_start_requires_replica_acknowledgements(replies):
    enabled = SimpleNamespace(weight_transfer_config={"backend": "ipc"})
    omni = _omni_with_stages([enabled, enabled])
    omni.collective_rpc = AsyncMock(return_value=replies)
    with pytest.raises(RuntimeError, match="Missing weight update start acknowledgement"):
        await omni.start_weight_update("A", require_update_id_on_finish=True)


@pytest.mark.asyncio
async def test_protected_start_rejects_configured_diffusion_stage_without_live_replicas():
    from vllm_omni.engine.stage_pool import StagePool

    ar = SimpleNamespace(weight_transfer_config={"backend": "ipc"})
    diffusion = SimpleNamespace(diffusion_config=SimpleNamespace(weight_transfer_config={"backend": "ipc"}))
    omni = _omni_with_stages([ar, diffusion])
    pool = StagePool(1, [])
    omni.engine.stage_pools[1] = pool
    pool.add_client("diffusion", SimpleNamespace(od_config=diffusion.diffusion_config), replica_id=0)
    pool.remove_client("diffusion")
    omni.collective_rpc = AsyncMock()

    with pytest.raises(RuntimeError, match="no live replicas"):
        await omni.start_weight_update("A", require_update_id_on_finish=True)
    omni.collective_rpc.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["lost_start_reply", "detached_before_finish"])
async def test_scoped_abort_recovers_surviving_workers(failure):
    enabled = SimpleNamespace(weight_transfer_config={"backend": "omni_lora_ipc"})
    omni = _omni_with_stages([enabled])
    pool = omni.engine.stage_pools[0]
    for slot in range(2):
        pool.add_client(str(slot), _bare_diffusion_worker(engine=MagicMock()), replica_id=slot)

    async def dispatch(method, args, stage_ids):
        assert stage_ids == [0]
        replies = []
        for slot in pool.live_replica_ids():
            replies.append([getattr(pool.clients[slot], method)(*args)])
            if failure == "lost_start_reply" and method == "start_weight_update_with_id" and args[0] == "A":
                raise TimeoutError("start reply lost")
        return replies

    omni.collective_rpc = dispatch
    if failure == "lost_start_reply":
        with pytest.raises(TimeoutError):
            await omni.start_weight_update("A", require_update_id_on_finish=True)
    else:
        await omni.start_weight_update("A", require_update_id_on_finish=True)
        detached = pool.remove_client("1")
        with pytest.raises(RuntimeError, match="participants changed"):
            await omni.finish_weight_update("v1", update_id="A")

    assert await omni.abort_weight_update("A")
    assert not await omni.abort_weight_update("A")
    if failure == "detached_before_finish":
        pool.add_client("1", detached, replica_id=1)
        assert await omni.abort_weight_update("A")
    await omni.start_weight_update("B", require_update_id_on_finish=True)
    assert not await omni.abort_weight_update("A")
    await omni.finish_weight_update("v2", update_id="B")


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
        lambda config, model_init_kwargs=None: Pipeline(**(model_init_kwargs or {})),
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

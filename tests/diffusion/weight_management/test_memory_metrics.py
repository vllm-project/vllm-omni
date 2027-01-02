# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from types import SimpleNamespace

import pytest
from prometheus_client import REGISTRY

from vllm_omni.diffusion.weight_management.observability import WeightMemoryReport
from vllm_omni.metrics import definitions as defs
from vllm_omni.metrics.prometheus import OmniPrometheusMetrics
from vllm_omni.metrics.utils import DIFFUSION_METRICS_ONLY_REQUEST_ID

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def report(rank=0, pss=0, boot="boot", machine="machine"):
    return WeightMemoryReport(
        rank,
        boot,
        machine,
        pss,
        {"private": 0, "shared": 4096, "shard": 8192},
        32,
        16,
        {"ring_rank_local": 8, "ring_allgather": 0, "shard": 4, "overlay": 2},
    ).to_dict()


def sample(name, model, **labels):
    return REGISTRY.get_sample_value(name, {"model_name": model, **{k: str(v) for k, v in labels.items()}})


def make_orchestrator(model):
    from vllm_omni.engine.orchestrator import Orchestrator

    return Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[],
        stage_metadata=[],
        prom_metrics=OmniPrometheusMetrics(model),
    )


def test_real_gauges_zero_missing_bounded_labels_and_removal():
    model = "weight-memory-label-test"
    metrics = OmniPrometheusMetrics(model)
    value = report()
    value["host_bytes"]["unbounded"] = 123
    value["device_slot_bytes"]["request-1"] = 456
    metrics.replace_weight_memory({(1, 2): [value]}, {"machine": 0})
    labels = dict(stage=1, replica=2, rank=0)
    assert sample(defs.DIFFUSION_WORKER_PSS_BYTES, model, **labels) == 0
    assert sample(defs.DIFFUSION_HOST_STORAGE_BYTES, model, **labels, kind="shared") == 4096
    assert sample(defs.DIFFUSION_HOST_STORAGE_BYTES, model, **labels, kind="unbounded") is None
    assert sample(defs.DIFFUSION_DEVICE_SLOT_BYTES, model, **labels, slot="request-1") is None
    metrics.replace_weight_memory({(1, 2): [report(pss=None)]}, {})
    assert sample(defs.DIFFUSION_WORKER_PSS_BYTES, model, **labels) is None
    assert sample(defs.DIFFUSION_STAGING_BYTES, model, **labels) == 16
    metrics.replace_weight_memory({}, {})
    assert sample(defs.DIFFUSION_HOST_STORAGE_BYTES, model, **labels, kind="shared") is None
    disabled = OmniPrometheusMetrics("weight-memory-disabled", log_stats=False)
    disabled.replace_weight_memory({(1, 2): [value]}, {"machine": 5})
    assert sample(defs.DIFFUSION_STAGING_BYTES, "weight-memory-disabled", **labels) is None
    assert sample(defs.DIFFUSION_MACHINE_PSS_BYTES, "weight-memory-disabled", machine="machine") is None


async def test_orchestrator_absorbs_snapshots_and_removes_dead_replica():
    from vllm_omni.outputs import OmniRequestOutput

    model = "weight-memory-orchestrator"
    orch = make_orchestrator(model)
    output = OmniRequestOutput(
        request_id=DIFFUSION_METRICS_ONLY_REQUEST_ID,
        finished=True,
        metrics={defs.DIFFUSION_WEIGHT_MEMORY_KEY: [report(pss=100), report(1, 200)]},
    )
    assert orch._absorb_diffusion_metrics(0, 0, output)
    assert defs.DIFFUSION_WEIGHT_MEMORY_KEY not in output.metrics
    orch._update_stage_replica_weight_memory(0, 1, [report(pss=400)])
    assert sample(defs.DIFFUSION_MACHINE_PSS_BYTES, model, machine="machine") == 700
    orch._remove_stage_replica_metrics(0, 0)
    assert sample(defs.DIFFUSION_MACHINE_PSS_BYTES, model, machine="machine") == 400
    assert sample(defs.DIFFUSION_STAGING_BYTES, model, stage=0, replica=0, rank=1) is None
    orch._remove_stage_replica_metrics(0, 1)
    assert sample(defs.DIFFUSION_MACHINE_PSS_BYTES, model, machine="machine") is None


def test_worker_report_excludes_legacy_and_incomplete_startup():
    from vllm_omni.diffusion.weight_management.interfaces import LoadState
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    worker = object.__new__(DiffusionWorker)
    worker.od_config = SimpleNamespace(weight_backend="legacy")
    worker.model_runner = None
    assert worker.weight_memory_report() is None
    worker.od_config.weight_backend = "unified"
    worker.model_runner = SimpleNamespace(weight_runtime=SimpleNamespace(state=LoadState.COMMITTED))
    assert worker.weight_memory_report() is None
    worker.model_runner.weight_runtime.state = LoadState.IN_SERVICE
    assert isinstance(worker.weight_memory_report(), WeightMemoryReport)


@pytest.fixture
def memory_rpc():
    from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor
    from vllm_omni.diffusion.worker.diffusion_worker import WorkerProc

    replies = []

    def broadcast(request):
        statuses: list[dict] = []
        for rank in (1, 0):
            worker = object.__new__(WorkerProc)
            worker.gpu_id = rank
            worker.result_mq = object() if rank == 0 else None
            worker._video_shm = None
            snapshot = WeightMemoryReport(rank, "boot", "machine", (rank + 1) * 100, {}, 0, 0, {})
            worker.worker = SimpleNamespace(execute_method=lambda method, value=snapshot: value)

            def gather(status):
                statuses.insert(0, status)
                return statuses

            worker._gather_rpc_rank_statuses = gather
            response, reply = worker._execute_rpc(request)
            if reply:
                replies.append(response)

    executor = object.__new__(MultiprocDiffusionExecutor)
    executor._ensure_open = lambda: None
    executor._rpc_wave_id = 0
    executor.od_config = SimpleNamespace(step_execution=False)
    executor._broadcast_mq = SimpleNamespace(enqueue=broadcast)
    executor._dequeue_one_with_failure_polling = lambda *args: replies.pop()
    return executor.collective_rpc


async def test_inline_memory_output_is_metrics_only_and_changed_once(memory_rpc):
    from vllm_omni.diffusion.inline_stage_diffusion_client import InlineStageDiffusionClient
    from vllm_omni.diffusion.weight_management.observability import MemoryReportCollector

    client = object.__new__(InlineStageDiffusionClient)
    client._weight_memory_collector = MemoryReportCollector()
    client._output_queue = asyncio.Queue()
    client._executor = None
    client._engine = SimpleNamespace(collective_rpc=memory_rpc)
    await client._collect_weight_memory()
    output = client._output_queue.get_nowait()
    assert output.request_id == DIFFUSION_METRICS_ONLY_REQUEST_ID
    model = "weight-memory-inline"
    orch = make_orchestrator(model)
    assert orch._absorb_diffusion_metrics(0, 0, output)
    for rank, size in enumerate((100, 200)):
        assert sample(defs.DIFFUSION_WORKER_PSS_BYTES, model, stage=0, replica=0, rank=rank) == size
    assert sample(defs.DIFFUSION_MACHINE_PSS_BYTES, model, machine="machine") == 300
    await client._collect_weight_memory()
    assert client._output_queue.empty()


async def test_stage_memory_payload_uses_existing_response_socket(memory_rpc):
    from vllm_omni.diffusion.stage_diffusion_proc import OmniMsgpackDecoder, OmniMsgpackEncoder, StageDiffusionProc

    requests: asyncio.Queue[bytes] = asyncio.Queue()
    received = []
    encoder = OmniMsgpackEncoder()
    decoder = OmniMsgpackDecoder()

    async def send(payload):
        message = decoder.decode(payload)
        received.append(message)
        requests.put_nowait(encoder.encode({"type": "shutdown"}))

    proc = object.__new__(StageDiffusionProc)
    proc._od_config = SimpleNamespace(weight_backend="unified")
    proc._executor = None
    expected = [
        WeightMemoryReport(rank, "boot", "machine", size, {}, 0, 0, {}).to_dict()
        for rank, size in enumerate((100, 200))
    ]
    proc._engine = SimpleNamespace(collective_rpc=memory_rpc)
    proc._watch_executor_failure = lambda loop: None
    await asyncio.wait_for(
        proc._run_loop(SimpleNamespace(recv=requests.get), SimpleNamespace(send=send), lambda: None), timeout=10
    )
    assert received == [{"type": "metrics", "metrics": {defs.DIFFUSION_WEIGHT_MEMORY_KEY: expected}}]


async def test_inline_collects_once_after_initialization_before_output_poll(monkeypatch):
    from unittest.mock import MagicMock

    from tests.helpers.stage_metadata import make_stage_metadata
    from vllm_omni.diffusion import inline_stage_diffusion_client as inline

    engine = MagicMock()
    engine.collective_rpc.return_value = [WeightMemoryReport(0, "boot", "machine", 0, {}, 0, 0, {})]
    monkeypatch.setattr(inline.DiffusionEngine, "make_engine", lambda config: engine)
    monkeypatch.setattr(inline.InlineStageDiffusionClient, "_enrich_config", lambda self: None)
    client = inline.InlineStageDiffusionClient(
        model="model",
        od_config=SimpleNamespace(weight_backend="unified", max_num_seqs=1),
        metadata=make_stage_metadata(stage_type="diffusion"),
    )
    try:
        output = await asyncio.wait_for(client._output_queue.get(), timeout=2)
        assert output.request_id == DIFFUSION_METRICS_ONLY_REQUEST_ID
        engine.collective_rpc.assert_called_once_with("weight_memory_report")
    finally:
        client.shutdown()


async def test_dead_shared_replica_drops_memory_series_before_group_failure():
    from vllm.v1.engine.exceptions import EngineDeadError

    model = "weight-memory-shared-dead"
    orch = make_orchestrator(model)
    orch.weight_sharing = SimpleNamespace(fail=lambda reason: None)
    orch._update_stage_replica_weight_memory(0, 0, [report(pss=100)])
    with pytest.raises(RuntimeError, match="terminating the sharing group"):
        await orch._handle_dead_replica(0, 0, EngineDeadError())
    assert sample(defs.DIFFUSION_MACHINE_PSS_BYTES, model, machine="machine") is None
    assert sample(defs.DIFFUSION_STAGING_BYTES, model, stage=0, replica=0, rank=0) is None


async def test_stage_shutdown_cancels_requests_before_draining_memory_rpc():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from vllm_omni.diffusion.stage_diffusion_proc import OmniMsgpackEncoder, StageDiffusionProc

    release, entered = threading.Event(), threading.Event()
    requests: asyncio.Queue[bytes] = asyncio.Queue()
    encoder = OmniMsgpackEncoder()
    requests.put_nowait(encoder.encode(dict(type="add_request", request_id="active", prompt="p", sampling_params={})))
    request_cancelled = False

    def rpc(method):
        entered.set()
        assert release.wait(20)
        return []

    async def process(*args, **kwargs):
        nonlocal request_cancelled
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            requests.put_nowait(encoder.encode({"type": "shutdown"}))
            await asyncio.Future()
        finally:
            request_cancelled = True
            release.set()

    async def send(payload):
        pass

    async def notify():
        pass

    proc = object.__new__(StageDiffusionProc)
    proc._od_config = SimpleNamespace(weight_backend="unified", streaming_output=False)
    proc._engine = SimpleNamespace(collective_rpc=rpc)
    proc._executor = ThreadPoolExecutor(max_workers=1)
    proc._watch_executor_failure = lambda loop: None
    proc._process_request = process
    try:
        await asyncio.wait_for(
            proc._run_loop(SimpleNamespace(recv=requests.get), SimpleNamespace(send=send), notify), timeout=5
        )
        assert request_cancelled
    finally:
        release.set()
        proc._executor.shutdown(wait=True)


def test_published_snapshot_is_immutable_and_coherent_across_threads():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    model = "weight-memory-concurrent"
    metrics = OmniPrometheusMetrics(model)
    value = report(pss=1)
    metrics.replace_weight_memory({(0, 0): [value]}, {"machine": 1})
    value["pss_bytes"] = 999
    value["host_bytes"]["shared"] = 999
    assert sample(defs.DIFFUSION_WORKER_PSS_BYTES, model, stage=0, replica=0, rank=0) == 1
    assert sample(defs.DIFFUSION_HOST_STORAGE_BYTES, model, stage=0, replica=0, rank=0, kind="shared") == 4096
    started = Event()
    stop = Event()

    def publish():
        started.set()
        value = 0
        while not stop.is_set():
            value += 1
            metrics.replace_weight_memory({(0, 0): [report(pss=value)]}, {"machine": value})

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(publish)
        assert started.wait(timeout=5)
        try:
            for _ in range(100):
                rows = [
                    s for family in REGISTRY.collect() for s in family.samples if s.labels.get("model_name") == model
                ]
                worker = [s.value for s in rows if s.name == defs.DIFFUSION_WORKER_PSS_BYTES]
                machine = [s.value for s in rows if s.name == defs.DIFFUSION_MACHINE_PSS_BYTES]
                assert worker == machine
        finally:
            stop.set()
        future.result(timeout=5)
    metrics.replace_weight_memory({}, {})


@pytest.mark.parametrize("close_error", [False, True])
async def test_shared_shutdown_clears_weight_snapshot_even_if_close_fails(mocker, close_error):
    from vllm.v1.engine.exceptions import EngineDeadError

    from vllm_omni.distributed.weight_sharing.runtime import SharingRuntime

    model = "weight-memory-shared-shutdown"
    orch = make_orchestrator(model)
    orch._update_stage_replica_weight_memory(0, 0, [report(pss=100)])
    sharing = mocker.Mock(spec=SharingRuntime)
    sharing.monitor = mocker.AsyncMock()
    sharing.close = mocker.AsyncMock(side_effect=RuntimeError("close failed") if close_error else None)
    orch.weight_sharing = sharing
    queue = mocker.patch("vllm_omni.engine.orchestrator.SharedRequestQueue", autospec=True).return_value
    queue.pending = {}
    queue.run = mocker.AsyncMock()
    mocker.patch.object(orch, "_background_tasks", return_value=[])
    mocker.patch.object(orch, "_request_handler", side_effect=EngineDeadError())
    mocker.patch.object(orch, "_orchestration_output_handler", new=mocker.AsyncMock())
    if close_error:
        with pytest.raises(RuntimeError, match="close failed"):
            await orch.run()
    else:
        await orch.run()
    sharing.close.assert_awaited_once()
    assert not orch._stage_replica_weight_memory
    assert sample(defs.DIFFUSION_MACHINE_PSS_BYTES, model, machine="machine") is None
    assert sample(defs.DIFFUSION_STAGING_BYTES, model, stage=0, replica=0, rank=0) is None

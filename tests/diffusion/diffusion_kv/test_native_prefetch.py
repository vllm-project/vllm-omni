# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from collections.abc import Iterator
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor
from vllm.v1.outputs import KVConnectorOutput

from tests.diffusion.test_diffusion_engine_cleanup import _make_engine, _make_shutdown_output_executor
from tests.diffusion.test_diffusion_engine_pipeline import _running_engine, _step_output, _wait_until
from tests.helpers.kv_groups import full_attention_group
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.diffusion_kv.kv_connector import KVReceiveProgress, native_prefetch_enabled
from vllm_omni.diffusion.diffusion_kv.request import DiffusionKVRequest
from vllm_omni.diffusion.executor.abstract import DiffusionExecutor
from vllm_omni.diffusion.executor.multiproc_executor import _ExecutorShutdownCleaner
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched import DiffusionRequestStatus, RequestScheduler, StepScheduler
from vllm_omni.diffusion.sched.interface import CachedRequestData, DiffusionSchedulerOutput
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _output(*, submit=(), required=(), retire=(), metadata=None):
    return DiffusionSchedulerOutput(
        step_id=0,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        finished_req_ids=set(),
        num_running_reqs=0,
        num_waiting_reqs=0,
        kv_connector_metadata=metadata,
        kv_transfer_request_ids=set(submit),
        kv_required_request_ids=set(required),
        kv_finished_request_ids=set(retire),
        kv_poll_only=metadata is None,
    )


def _completed(*ids, invalid=()):
    return KVConnectorOutput(finished_recving=set(ids), invalid_block_ids=set(invalid))


def _native_kv_cache_config():
    """A rank-local paged Diffusion KV config, as the backend installs it.

    The pinned ``ActiveKVConnector`` takes it explicitly instead of reading it
    back off the runner, and hands it to the KV checksum worker.
    """
    spec = AttentionSpec(block_size=4, num_kv_heads=2, head_size=8, dtype=torch.bfloat16)
    return KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[full_attention_group(["layer0"], spec)],
    )


@dataclass(frozen=True)
class _NativeParallelConfig:
    pipeline_parallel_size: int = 1


@dataclass(frozen=True)
class _NativeVllmConfig:
    kv_transfer_config: KVTransferConfig
    model_config: object = None
    parallel_config: _NativeParallelConfig = field(default_factory=_NativeParallelConfig)


@dataclass(frozen=True)
class _FakeOdConfig:
    kv_transfer_config: KVTransferConfig


@dataclass
class _FakeDiffusionKVBackend:
    initialize_kv_cache: object
    kv_cache_config: KVCacheConfig
    kv_caches_by_layer: dict[str, torch.Tensor]


def _native_vllm_config() -> _NativeVllmConfig:
    """The config fields the pinned ActiveKVConnector reads on construction."""
    return _NativeVllmConfig(
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeConnector",
            kv_role="kv_consumer",
            engine_id="prefetch-test",
            kv_connector_extra_config={"mooncake_protocol": "tcp"},
        ),
    )


def test_prefetch_survives_post_forward_and_is_not_submitted_twice():
    progress = KVReceiveProgress()
    active = Mock()
    # B finishes before A, in a different get_finished/post_forward call.
    active.post_forward.side_effect = [_completed("B0"), _completed("A0"), _completed(), _completed()]
    first = _output(submit=["A0", "B0"], required=["A0"], metadata=object())
    assert progress.prepare(active, first, 1).finished_recving == {"A0", "B0"}
    second = _output(required=["B0"], retire=["A0"])
    assert progress.prepare(active, second, 1).finished_recving == {"B0"}
    active.pre_forward.assert_called_once_with(first)
    progress.prepare(active, _output(retire=["B0"]), 1)
    assert not progress.submitted
    assert not progress.received
    assert not progress.deadlines


def test_submit_b_does_not_wait_for_b():
    progress = KVReceiveProgress()
    active = Mock()
    active.post_forward.return_value = _completed("A0")
    result = progress.prepare(active, _output(submit=["A0", "B0"], required=["A0"], metadata=object()), 10)
    assert result.finished_recving == {"A0"}
    assert progress.submitted == {"A0", "B0"}
    active.post_forward.assert_called_once()
    active.post_forward.side_effect = [_completed(), _completed("B0")]
    progress.prepare(active, _output(required=["B0"]), 10)
    assert progress.received == {"A0", "B0"}
    assert active.pre_forward.call_count == 1


def test_duplicate_submission_and_unknown_required_fail_before_transfer():
    progress = KVReceiveProgress(submitted={"B0"})
    active = Mock()
    with pytest.raises(RuntimeError, match="Duplicate"):
        progress.prepare(active, _output(submit=["B0"], metadata=object()), 1)
    with pytest.raises(RuntimeError, match="never submitted"):
        progress.prepare(active, _output(required=["C0"]), 1)
    active.pre_forward.assert_not_called()


def test_poll_checks_timeout_without_resetting_it(monkeypatch):
    now = [1.0]
    monkeypatch.setattr("vllm_omni.diffusion.diffusion_kv.kv_connector.time.monotonic", lambda: now[0])
    progress = KVReceiveProgress()
    active = Mock()
    active.post_forward.side_effect = lambda *_: _completed()
    progress.prepare(active, _output(submit=["B0"], metadata=object()), 5)
    now[0] = 7
    with pytest.raises(TimeoutError, match="B0"):
        progress.prepare(active, _output(), 5)
    assert progress.submitted == {"B0"}


def test_poll_checks_load_errors_and_refuses_early_retirement():
    progress = KVReceiveProgress(submitted={"B0"})
    active = Mock()
    active.post_forward.return_value = _completed(invalid=[42])
    with pytest.raises(RuntimeError, match="invalid remote pages"):
        progress.prepare(active, _output(), 1)
    active.post_forward.return_value = _completed()
    with pytest.raises(RuntimeError, match="unfinished"):
        progress.prepare(active, _output(retire=["B0"]), 1)
    assert progress.submitted == {"B0"}


def test_late_unsubmitted_cancellation_ack_is_not_retained():
    progress = KVReceiveProgress()
    active = Mock()
    active.post_forward.return_value = _completed("cancelled-before-admission")
    result = progress.prepare(active, _output(), 1)
    assert not result.finished_recving
    assert not progress.received


def test_executor_intersects_rank_completions_and_waits_only_required():
    executor = SimpleNamespace(od_config=SimpleNamespace(num_gpus=2), collective_rpc=Mock())
    output = _output(submit=["A0", "B0"], required=["A0"], metadata=object())
    executor.collective_rpc.return_value = [_completed("A0", "B0"), _completed("A0")]
    result = DiffusionExecutor.prepare_kv_for_forward(executor, output)
    assert result.finished_recving == {"A0"}
    assert executor.collective_rpc.call_args.kwargs["exec_all_ranks"] is True
    executor.collective_rpc.return_value = [_completed("A0", "B0"), _completed("A0", "B0")]
    assert DiffusionExecutor.prepare_kv_for_forward(executor, _output()).finished_recving == {"A0", "B0"}
    executor.collective_rpc.return_value = [_completed("B0"), _completed()]
    # Background polling can return early, but compute B requires every rank.
    assert not DiffusionExecutor.prepare_kv_for_forward(executor, _output()).finished_recving
    with pytest.raises(RuntimeError, match="every rank"):
        DiffusionExecutor.prepare_kv_for_forward(executor, _output(required=["B0"]))


def test_executor_submits_prefetch_after_current_rank_barrier():
    calls = []

    def rpc(method, **kwargs):
        output = kwargs["args"][0]
        calls.append(output)
        if len(calls) == 1:
            assert output.kv_transfer_request_ids == output.kv_required_request_ids == {"A0"}
            assert output.has_sync_kv_loads
        else:
            assert output.kv_transfer_request_ids == {"B0"}
            assert not output.kv_required_request_ids
            assert not output.has_sync_kv_loads
            assert output.kv_connector_metadata == "B metadata"
        # B is still in flight on both ranks. This must not block compute A.
        return [_completed("A0"), _completed("A0")]

    executor = SimpleNamespace(od_config=SimpleNamespace(num_gpus=2), collective_rpc=rpc)
    executor.prepare_kv_for_forward = lambda out: DiffusionExecutor.prepare_kv_for_forward(executor, out)
    output = _output(submit=["A0", "B0"], required=["A0"], metadata="A metadata")
    output.kv_prefetch_connector_metadata = "B metadata"
    output.kv_prefetch_request_ids = {"B0"}
    assert executor.prepare_kv_for_forward(output).finished_recving == {"A0"}
    assert len(calls) == 2


def _config(*, native_prefetch=True):
    return SimpleNamespace(
        stage_role=None,
        model_stage=None,
        omni_kv_config={},
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeConnector",
            kv_role="kv_consumer",
            engine_id="prefetch-test",
            kv_connector_extra_config={"mooncake_protocol": "tcp", "enable_kv_async_prefetch": native_prefetch},
        ),
        diffusion_kv_mode=DiffusionKVCacheMode.PAGED_SCHEDULER,
        max_num_seqs=1,
        model_class_name="TestDiffusionPipeline",
        diffusion_attention_schedule=None,
    )


def test_mock_config_does_not_enable_native_prefetch():
    assert not native_prefetch_enabled(Mock())


@pytest.mark.parametrize("enabled", ["true", "false", 0, 1, None])
def test_native_prefetch_rejects_non_boolean_flag(enabled):
    config = _config()
    config.kv_transfer_config.kv_connector_extra_config["enable_kv_async_prefetch"] = enabled
    with pytest.raises(ValueError, match="must be a boolean"):
        native_prefetch_enabled(config)


def test_opt_in_and_platform_validation(monkeypatch):
    monkeypatch.setattr("vllm_omni.platforms.current_omni_platform.is_cuda", lambda: True)
    config = _config()
    assert native_prefetch_enabled(config)
    config.model_class_name = "AnotherDiffusionPipeline"
    assert native_prefetch_enabled(config)
    config.max_num_seqs = 2
    with pytest.raises(ValueError, match="max_num_seqs=1"):
        native_prefetch_enabled(config)
    config.max_num_seqs = 1
    monkeypatch.setattr("vllm_omni.platforms.current_omni_platform.is_cuda", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        native_prefetch_enabled(config)
    config.kv_transfer_config.kv_connector_extra_config["enable_kv_async_prefetch"] = False
    assert not native_prefetch_enabled(config)
    assert not native_prefetch_enabled(SimpleNamespace())


class _Connector:
    def __init__(self):
        self.commits = []
        self.metas = []

    def get_num_new_matched_tokens(self, request, computed):
        return 4, True

    def update_state_after_alloc(self, request, blocks, tokens):
        self.commits.append(request.request_id)
        self.metas.append(request.request_id)
        # Upstream Mooncake mutates this flag after staging the receive.
        request.kv_transfer_params["do_remote_prefill"] = False

    def build_connector_meta(self, output):
        meta, self.metas = tuple(self.metas), []
        return meta

    def update_connector_output(self, output):
        pass

    def request_finished(self, request, blocks):
        return False, None

    def shutdown(self):
        pass


def _scheduler(monkeypatch, num_blocks=24, *, scheduler_cls=RequestScheduler, native_prefetch=True):
    monkeypatch.setattr("vllm_omni.platforms.current_omni_platform.is_cuda", lambda: True)
    connector = _Connector()
    monkeypatch.setattr(
        "vllm_omni.diffusion.diffusion_kv.kv_connector.create_scheduler_kv_connector", lambda *args: connector
    )
    spec = AttentionSpec(block_size=4, num_kv_heads=2, head_size=8, dtype=torch.bfloat16)
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=spec.page_size_bytes * num_blocks,
                layers=["layer0"],
                layer_stride=spec.page_size_bytes,
                block_stride=spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[full_attention_group(["layer0"], spec)],
    )
    scheduler = scheduler_cls()
    scheduler.initialize(
        _config(native_prefetch=native_prefetch),
        kv_cache_config=config,
        scheduler_block_size=4,
        hash_block_size=4,
        kv_vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=64),
            max_in_flight_tokens=64,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        ),
    )
    return scheduler, connector


def _request(rid):
    return OmniDiffusionRequest(
        prompt=rid,
        request_id=rid,
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
        diffusion_kv_requests=tuple(
            DiffusionKVRequest(
                f"{rid}/{row}", sequence_id=row, prefix_len=4, target_len=4, seq_len=8, prompt_token_ids=[1] * 4
            )
            for row in range(2)
        ),
        kv_transfer_params={
            "do_remote_prefill": True,
            "transfer_id": f"xfer-{rid}",
            "remote_engine_id": "ar",
            "remote_bootstrap_addr": "localhost:8998",
            "num_transfer_tokens": 4,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("num_blocks", "queue_b_immediately"), [(5, False), (5, True), (9, True)])
async def test_step_pipeline_drains_timed_out_receive_before_reusing_pages(
    monkeypatch, num_blocks, queue_b_immediately
):
    scheduler, connector = _scheduler(monkeypatch, num_blocks, scheduler_cls=StepScheduler, native_prefetch=False)
    manager = scheduler._diffusion_kv_manager
    polls = iter([_completed(), _completed("A/1")])
    retired = set()

    def pages(rid):
        return {block for row in manager.get_metadata(rid).sequences for group in row.block_ids for block in group}

    def prepare(output):
        assert output.kv_required_request_ids is None
        assert output.kv_connector_metadata is not None
        retired.update(output.kv_finished_request_ids)
        if output.scheduled_request_ids == ["A"]:
            return _completed("A/0")
        if output.scheduled_request_ids == ["B"]:
            if num_blocks == 9:
                assert pages("A").isdisjoint(pages("B"))
            else:
                assert not manager.has_request("A")
            return _completed("B/0", "B/1")
        assert not output.scheduled_request_ids and not output.kv_transfer_request_ids
        if output.kv_finished_request_ids:
            return _completed()
        assert manager.has_request("A") and not manager.has_request("B")
        return next(polls)

    def cleanup(targets):
        assert targets == [("A", manager.get_metadata("A").allocation_generation)]
        assert "A" in scheduler.completed_kv_drains()

    with _running_engine(scheduler=scheduler) as engine:
        engine.executor.prepare_kv_for_forward = prepare
        engine.executor.remove_diffusion_kv_requests = Mock(side_effect=cleanup)
        with engine._cv:
            engine.add_request(_request("A"))
            output_a = engine._out_streams["A"]
            if queue_b_immediately:
                engine.add_request(_request("B"))

        assert "Timed out receiving diffusion KV" in (await asyncio.wait_for(output_a.get(), 2)).error
        if not queue_b_immediately:
            await _wait_until(lambda: retired == {"A/0", "A/1"})
            engine.add_request(_request("B"))
        output_b = engine._out_streams["B"]
        await _wait_until(lambda: bool(engine.executor.batches))
        [(batch, pp0_done, step_done)] = engine.executor.batches
        assert batch.scheduled_request_ids == ["B"]
        assert connector.commits == ["A/0", "A/1", "B/0", "B/1"]
        pp0_done.set_result(None)
        step_done.set_result(_step_output("B"))
        assert (await asyncio.wait_for(output_b.get(), 2)).finished
        await _wait_until(lambda: {"A/0", "A/1"} <= retired)
        engine.executor.remove_diffusion_kv_requests.assert_called_once()


def test_close_retains_draining_pages_until_executor_shutdown_succeeds(monkeypatch):
    scheduler, _ = _scheduler(monkeypatch, native_prefetch=False)
    scheduler.add_request(_request("A"))
    scheduler.schedule()
    scheduler.fail_incomplete_kv_loads({"A/1"})
    manager = scheduler._diffusion_kv_manager
    engine = _make_engine()
    engine.scheduler = scheduler
    engine.executor.shutdown.side_effect = [RuntimeError("worker shutdown failed"), None]

    assert scheduler.has_pending_kv_drains()
    with pytest.raises(RuntimeError, match="worker shutdown failed"):
        engine.close()
    assert manager.has_request("A")
    engine.close()
    assert not manager.has_request("A")
    assert not scheduler.has_pending_kv_drains()


@pytest.mark.parametrize("engine_failure", [False, True], ids=["close", "failure"])
def test_shutdown_retains_kv_and_cancellation_until_surviving_worker_exits(monkeypatch, mocker, engine_failure):
    scheduler, _ = _scheduler(monkeypatch, native_prefetch=False)
    scheduler.add_request(_request("A"))
    scheduler.schedule()
    scheduler.fail_incomplete_kv_loads({"A/1"})
    manager = scheduler._diffusion_kv_manager
    engine = _make_engine()
    engine.scheduler = scheduler
    engine._request_cancellations = Mock()
    engine._fail_pending_rpcs = Mock()
    poll = mocker.spy(engine, "_poll_native_kv")
    executor = _make_shutdown_output_executor()
    engine.executor = executor
    worker = Mock(pid=123)
    worker.is_alive.return_value = True
    executor._processes = [worker]
    executor._shutdown_cleaner = _ExecutorShutdownCleaner(processes=[worker])

    if engine_failure:
        engine._fail_engine(RuntimeError("step failed"))
    else:
        engine.close()

    worker.kill.assert_called_once_with()
    assert manager.has_request("A")
    assert scheduler.has_pending_kv_drains()
    engine._request_cancellations.close.assert_not_called()
    assert not engine._shutdown_complete

    worker.is_alive.return_value = False
    engine.close()
    engine.close()
    assert not executor._processes
    assert not manager.has_request("A")
    assert not scheduler.has_pending_kv_drains()
    engine._request_cancellations.close.assert_called_once_with()
    assert poll.call_count == (0 if engine_failure else 1)
    assert engine._shutdown_complete


def test_close_drains_all_native_prefetch_loads_via_public_poll(monkeypatch):
    scheduler, _ = _scheduler(monkeypatch, native_prefetch=True)
    for rid in ("A", "B"):
        scheduler.add_request(_request(rid))
    scheduler.schedule()
    engine = _make_engine()
    engine.scheduler = scheduler
    engine.abort_queue = SimpleNamespace(empty=lambda: True)
    seen_required: list[set[str] | None] = []

    def prepare(output):
        seen_required.append(output.kv_required_request_ids)
        return _completed("A/0", "A/1", "B/0", "B/1")

    engine.executor.prepare_kv_for_forward = prepare
    engine.close()
    assert seen_required == [{"A/0", "A/1", "B/0", "B/1"}]
    assert not scheduler._diffusion_kv_manager
    engine.executor.shutdown.assert_called_once()


def test_scheduler_prefetches_one_waiting_request_and_reuses_allocation(monkeypatch):
    scheduler, connector = _scheduler(monkeypatch)
    for rid in ("A", "B", "C"):
        scheduler.add_request(_request(rid))
    output = scheduler.schedule()
    assert output.scheduled_request_ids == ["A"]
    assert output.kv_transfer_request_ids == {"A/0", "A/1", "B/0", "B/1"}
    assert output.kv_required_request_ids == {"A/0", "A/1"}
    assert output.kv_connector_metadata == ("A/0", "A/1")
    assert output.kv_prefetch_connector_metadata == ("B/0", "B/1")
    assert scheduler.get_request_state("B").status == DiffusionRequestStatus.WAITING
    manager = scheduler._diffusion_kv_manager
    b_meta = manager.get_metadata("B")
    assert not manager.has_request("C")
    a_blocks = {b for row in manager.get_metadata("A").sequences for group in row.block_ids for b in group}
    b_blocks = {b for row in b_meta.sequences for group in row.block_ids for b in group}
    assert a_blocks.isdisjoint(b_blocks)
    scheduler.update_kv_connector_output(_completed("A/0", "A/1", "B/0", "B/1"))
    scheduler.finish_requests("A", DiffusionRequestStatus.FINISHED_COMPLETED)
    output = scheduler.schedule()
    assert output.scheduled_request_ids == ["B"]
    assert manager.get_metadata("B") is b_meta
    assert output.kv_transfer_request_ids == {"C/0", "C/1"}
    assert not output.kv_required_request_ids
    assert output.kv_finished_request_ids == {"A/0", "A/1"}
    assert connector.commits.count("B/0") == connector.commits.count("B/1") == 1


def test_scheduler_reports_in_flight_receives_for_native_pre_forward(monkeypatch):
    scheduler, _ = _scheduler(monkeypatch)
    for rid in ("A", "B"):
        scheduler.add_request(_request(rid))
    # A is required and B is prefetched in the same cycle: both are in flight.
    assert scheduler.schedule().has_pending_kv_transfers
    scheduler.update_kv_connector_output(_completed("A/0", "A/1", "B/0"))
    # One CFG row of B is still outstanding on some rank.
    assert scheduler.native_kv_poll_output().has_pending_kv_transfers
    scheduler.update_kv_connector_output(_completed("B/1"))
    assert scheduler.native_kv_poll_output() is None
    scheduler.finish_requests("A", DiffusionRequestStatus.FINISHED_COMPLETED)
    output = scheduler.schedule()
    assert output.scheduled_request_ids == ["B"]
    assert output.kv_connector_metadata is not None
    assert not output.has_pending_kv_transfers


def test_scheduler_without_connector_never_reports_pending_transfers():
    scheduler = RequestScheduler()
    output = scheduler.schedule()
    assert output.kv_connector_metadata is None
    assert not output.has_pending_kv_transfers
    assert not _output().has_pending_kv_transfers


def test_prefetch_capacity_failure_rolls_back_all_cfg_rows(monkeypatch):
    # One sentinel + A's four pages + only one of B's two CFG rows.
    scheduler, connector = _scheduler(monkeypatch, num_blocks=7)
    for rid in ("A", "B"):
        scheduler.add_request(_request(rid))
    output = scheduler.schedule()
    assert output.kv_transfer_request_ids == {"A/0", "A/1"}
    assert not scheduler._diffusion_kv_manager.has_request("B")
    assert scheduler._native_prefetch_request_id is None
    assert connector.commits == ["A/0", "A/1"]


def test_abort_drains_b_before_releasing_pages(monkeypatch):
    scheduler, _ = _scheduler(monkeypatch)
    for rid in ("A", "B"):
        scheduler.add_request(_request(rid))
    scheduler.schedule()
    scheduler.update_kv_connector_output(_completed("A/0", "A/1"))
    scheduler.finish_requests("B", DiffusionRequestStatus.FINISHED_ABORTED)
    assert "B" in scheduler._kv_draining_requests
    assert scheduler._diffusion_kv_manager.has_request("B")
    engine = object.__new__(DiffusionEngine)
    engine._request_chunk_states = {}
    engine._streaming_playback = None
    engine.scheduler = scheduler
    engine._remove_diffusion_kv_requests = Mock()
    engine.abort_queue = SimpleNamespace(empty=lambda: True)

    def drain(output):
        assert output.kv_required_request_ids == {"B/0", "B/1"}
        assert scheduler._diffusion_kv_manager.has_request("B")
        engine._remove_diffusion_kv_requests.assert_not_called()
        return _completed("A/0", "A/1", "B/0", "B/1")

    engine.executor = SimpleNamespace(prepare_kv_for_forward=drain)
    engine._abort_requests(["B"])
    assert not scheduler._diffusion_kv_manager.has_request("B")
    assert scheduler.get_request_state("B").status == DiffusionRequestStatus.FINISHED_ABORTED
    assert scheduler._native_prefetch_request_id is None


def test_pending_prefetch_reuses_transfer_when_admitted(monkeypatch):
    scheduler, connector = _scheduler(monkeypatch)
    for rid in ("A", "B"):
        scheduler.add_request(_request(rid))
    scheduler.schedule()
    scheduler.update_kv_connector_output(_completed("A/0", "A/1", "B/0"))
    assert "B" in scheduler._kv_loading_request_ids
    scheduler.finish_requests("A", DiffusionRequestStatus.FINISHED_COMPLETED)
    output = scheduler.schedule()
    assert output.scheduled_request_ids == ["B"]
    assert output.kv_required_request_ids == {"B/0", "B/1"}
    assert not output.kv_transfer_request_ids
    assert len(connector.commits) == 4


def test_missing_source_skips_prefetch_without_allocating(monkeypatch):
    scheduler, connector = _scheduler(monkeypatch)
    scheduler.add_request(_request("A"))
    b = _request("B")
    del b.kv_transfer_params["remote_bootstrap_addr"]
    scheduler.add_request(b)
    scheduler.schedule()
    assert not scheduler._diffusion_kv_manager.has_request("B")
    assert connector.commits == ["A/0", "A/1"]


def test_prefetch_reservation_error_does_not_fail_current_request(monkeypatch):
    scheduler, connector = _scheduler(monkeypatch)
    for rid in ("A", "B"):
        scheduler.add_request(_request(rid))
    manager = scheduler._diffusion_kv_manager
    reserve = manager.reserve_request

    def fail_b(request_id, requests):
        if request_id == "B":
            raise ValueError("invalid B layout")
        return reserve(request_id, requests)

    monkeypatch.setattr(manager, "reserve_request", fail_b)
    output = scheduler.schedule()
    assert output.scheduled_request_ids == ["A"]
    assert connector.commits == ["A/0", "A/1"]
    assert not manager.has_request("B")
    scheduler.update_kv_connector_output(_completed("A/0", "A/1"))
    scheduler.finish_requests("A", DiffusionRequestStatus.FINISHED_COMPLETED)
    output = scheduler.schedule()
    assert scheduler.get_request_state("B").status == DiffusionRequestStatus.FINISHED_ERROR
    assert "B" in output.finished_req_ids


def test_invalid_prefetch_boundary_is_rejected_before_reservation(monkeypatch):
    scheduler, connector = _scheduler(monkeypatch)
    for rid in ("A", "B"):
        scheduler.add_request(_request(rid))
    b_rows = scheduler.get_request_state("B").diffusion_kv_requests
    b_rows[1].kv_transfer_params["num_transfer_tokens"] = b_rows[1].num_tokens + 1
    manager = scheduler._diffusion_kv_manager
    reserve = manager.reserve_request

    def fail_if_b_reserved(request_id, requests):
        if request_id == "B":
            raise AssertionError("invalid B must be rejected before reservation")
        return reserve(request_id, requests)

    monkeypatch.setattr(manager, "reserve_request", fail_if_b_reserved)
    output = scheduler.schedule()
    assert output.scheduled_request_ids == ["A"]
    assert scheduler.get_request_state("B").status == DiffusionRequestStatus.WAITING
    assert not manager.has_request("B")


def test_abort_timeout_keeps_target_pages(monkeypatch):
    scheduler, _ = _scheduler(monkeypatch)
    for rid in ("A", "B"):
        scheduler.add_request(_request(rid))
    scheduler.schedule()
    engine = object.__new__(DiffusionEngine)
    engine._request_chunk_states = {}
    engine._streaming_playback = None
    engine.scheduler = scheduler
    engine.executor = SimpleNamespace(prepare_kv_for_forward=Mock(side_effect=TimeoutError("receive")))
    engine._fail_engine = Mock()
    engine._remove_diffusion_kv_requests = Mock()
    with pytest.raises(TimeoutError):
        engine._abort_requests(["B"])
    engine._fail_engine.assert_called_once()
    engine._remove_diffusion_kv_requests.assert_not_called()
    assert scheduler._diffusion_kv_manager.has_request("B")


def test_sleep_rejects_live_prefetch_before_touching_allocator():
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.model_runner = SimpleNamespace(_kv_receive_progress=KVReceiveProgress(submitted={"B/0"}))
    with pytest.raises(RuntimeError, match="Cannot sleep"):
        worker.sleep()


def test_registration_failure_retires_b_and_flushes_cancellation(monkeypatch):
    from vllm_omni.diffusion.diffusion_kv import kv_connector

    scheduler, connector = _scheduler(monkeypatch)
    for rid in ("A", "B"):
        scheduler.add_request(_request(rid))
    commit = kv_connector.commit_kv_load

    def fail_b(conn, manager, requests, matched):
        if requests[0].request_id.startswith("B/"):
            conn.metas.append("B cancellation")
            raise kv_connector.KVTransferRegistrationError("registration rollback")
        return commit(conn, manager, requests, matched)

    monkeypatch.setattr("vllm_omni.diffusion.sched.base_scheduler.commit_kv_load", fail_b)
    output = scheduler.schedule()
    assert output.scheduled_request_ids == ["A"]
    assert output.finished_req_ids == {"B"}
    assert output.kv_finished_request_ids == {"B/0", "B/1"}
    assert output.kv_prefetch_connector_metadata == ("B cancellation",)
    assert not output.kv_prefetch_request_ids
    assert output.num_waiting_reqs == 0
    assert scheduler.get_request_state("B").status == DiffusionRequestStatus.FINISHED_ERROR
    assert not scheduler._diffusion_kv_manager.has_request("B")
    assert scheduler._diffusion_kv_manager.has_request("A")


def test_partial_cfg_registration_rolls_back_every_row(monkeypatch):
    from vllm_omni.diffusion.diffusion_kv import kv_connector

    class FakeMooncakeConnector:
        def __init__(self):
            self.staged = []
            self.cancelled = []

        def update_state_after_alloc(self, request, blocks, tokens):
            self.staged.append(request.request_id)
            if request.request_id.endswith("/1"):
                raise RuntimeError("second CFG row failed")

        def request_finished(self, request, blocks):
            self.cancelled.append(request.request_id)
            return False, None

    monkeypatch.setattr(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector.MooncakeConnector",
        FakeMooncakeConnector,
    )
    scheduler, _ = _scheduler(monkeypatch)
    scheduler.add_request(_request("B"))
    state = scheduler.get_request_state("B")
    rows = state.diffusion_kv_requests
    for row in rows:
        row.kv_transfer_params = dict(state.req.kv_transfer_params)
    allocation = scheduler._diffusion_kv_manager.reserve_request("B", rows)
    connector = FakeMooncakeConnector()

    with pytest.raises(kv_connector.KVTransferRegistrationError, match="Could not register"):
        kv_connector.commit_kv_load(
            connector,
            scheduler._diffusion_kv_manager.native_manager,
            rows,
            [4, 4],
        )
    assert allocation is not None
    assert connector.staged == ["B/0", "B/1"]
    assert connector.cancelled == ["B/0", "B/1"]


def test_drain_after_terminal_request_state_was_popped(monkeypatch):
    scheduler, _ = _scheduler(monkeypatch)
    for rid in ("A", "B"):
        scheduler.add_request(_request(rid))
    scheduler.schedule()
    scheduler.finish_requests("B", DiffusionRequestStatus.FINISHED_ABORTED)
    scheduler.pop_request_state("B")
    output = scheduler.native_kv_poll_output(drain_request_ids=["B"])
    assert output.kv_required_request_ids == {"B/0", "B/1"}
    assert scheduler._diffusion_kv_manager.has_request("B")


@pytest.mark.parametrize("prefetch", [False, True])
def test_real_active_connector_starts_required_load_before_polling(prefetch, monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
    from vllm.v1.worker.gpu import kv_connector as native_kv_connector

    from vllm_omni.diffusion.diffusion_kv.kv_connector import wait_for_kv_load

    connector = Mock(spec=KVConnectorBase_V1)
    # A connector without polling reports its completions from post_forward.
    connector.supports_transfer_polling = False
    connector.get_block_ids_with_load_errors.return_value = set()
    # Exercise upstream's compatibility adapter instead of returning an
    # unconstrained Mock from the v0.30 get_transfer_results API.
    connector.get_transfer_results.side_effect = lambda ids: KVConnectorBase_V1.get_transfer_results(connector, ids)
    monkeypatch.setattr(native_kv_connector, "get_kv_transfer_group", lambda: connector)
    context = object()
    monkeypatch.setattr(native_kv_connector, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(native_kv_connector, "get_forward_context", lambda: context)
    kv_caches = {"layer0": torch.zeros(1)}
    active = native_kv_connector.ActiveKVConnector(
        _native_vllm_config(), _native_kv_cache_config(), kv_caches, Mock(spec=torch.Stream)
    )
    assert not active._polls
    connector.register_kv_caches.assert_called_once_with(kv_caches)

    completions: Iterator[tuple[set[str], set[str]]] = iter([(set(), {"A0"}), (set(), set())])

    def finished(_):
        connector.start_load_kv.assert_called_once_with(context)
        return next(completions)

    connector.get_finished.side_effect = finished
    output = _output(submit=["A0"], required=["A0"], metadata=object())
    if prefetch:
        result = KVReceiveProgress().prepare(active, output, 1)
    else:
        output.kv_required_request_ids = None
        result = wait_for_kv_load(active, output, 1)
    assert result.finished_recving == {"A0"}
    assert result.finished_sending == set()
    connector.get_transfer_results.assert_called_once_with(set())
    connector.start_load_kv.assert_called_once_with(context)


def test_polling_active_connector_held_completions_are_drained(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
    from vllm.v1.worker.gpu import kv_connector as native_kv_connector

    from vllm_omni.diffusion.diffusion_kv.kv_connector import wait_for_kv_load

    connector = Mock(spec=KVConnectorBase_V1)
    connector.supports_transfer_polling = True
    connector.get_block_ids_with_load_errors.return_value = set()
    connector.build_connector_worker_meta.return_value = None
    connector.get_kv_connector_stats.return_value = None
    connector.get_kv_connector_kv_cache_events.return_value = None
    monkeypatch.setattr(native_kv_connector, "get_kv_transfer_group", lambda: connector)
    monkeypatch.setattr(native_kv_connector, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(native_kv_connector, "get_forward_context", lambda: object())
    active = native_kv_connector.ActiveKVConnector(
        _native_vllm_config(),
        _native_kv_cache_config(),
        {"layer0": torch.zeros(1)},
        Mock(spec=torch.Stream),
    )
    assert active._polls

    # Results in arrival order; the taker may add polls of its own, so any
    # extra call simply finds nothing.
    arrivals: list[dict[str, set[str]]] = []

    def transfer_results(_):
        event = arrivals.pop(0) if arrivals else {}
        return SimpleNamespace(
            finished_sending=event.get("sent", set()),
            finished_recving=event.get("received", set()),
            failed_recving=event.get("failed", set()),
        )

    connector.get_transfer_results.side_effect = transfer_results

    # post_forward alone holds the completion back: this is the rc0 drift.
    arrivals.append({"received": {"held"}})
    active.pre_forward(_output(metadata=object()))
    assert not active.post_forward(set()).finished_recving
    assert active._held_results

    progress = KVReceiveProgress()
    arrivals.extend([{}, {"received": {"A0"}}])
    result = progress.prepare(active, _output(submit=["A0"], required=["A0"], metadata=object()), 5)
    assert result.finished_recving == {"A0"}
    assert not active._held_results

    # A failed receive is reported as finished too, but must not be credited.
    arrivals.append({"received": {"B0"}, "failed": {"B0"}})
    with pytest.raises(RuntimeError, match="failed to receive.*B0"):
        progress.prepare(active, _output(submit=["B0"], required=["B0"], metadata=object()), 5)
    assert "B0" not in progress.received
    assert not active._held_results

    # The non-prefetch caller drains the same held results.
    connector.get_finished.return_value = (set(), {"C0"})
    arrivals.append({"sent": {"S0"}})
    output = _output(submit=["C0"], metadata=object())
    output.kv_required_request_ids = None
    result = wait_for_kv_load(active, output, 5)
    assert result.finished_recving == {"C0"}
    assert result.finished_sending == {"S0"}
    assert not active._held_results

    connector.get_finished.return_value = (set(), {"D0"})
    arrivals.append({"failed": {"D0"}})
    output = _output(submit=["D0"], metadata=object())
    output.kv_required_request_ids = None
    with pytest.raises(RuntimeError, match="failed to receive.*D0"):
        wait_for_kv_load(active, output, 5)


def test_model_runner_builds_the_native_connector_from_its_installed_cache(monkeypatch, mocker):
    """The runner must pass the backend's own config, pages and copy stream."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
    from vllm.v1.worker.gpu import async_utils as native_async_utils
    from vllm.v1.worker.gpu import kv_connector as native_kv_connector

    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

    connector = Mock(spec=KVConnectorBase_V1)
    connector.supports_transfer_polling = False
    monkeypatch.setattr(native_kv_connector, "get_kv_transfer_group", lambda: connector)
    # No accelerator in a CPU test: record the device the stream is built for.
    stream = Mock(spec=torch.Stream)
    stream_devices: list[torch.device] = []

    def _new_d2h_stream(device: torch.device) -> Mock:
        stream_devices.append(device)
        return stream

    monkeypatch.setattr(native_async_utils, "new_d2h_stream", _new_d2h_stream)

    engine_kv_cache_config = _native_kv_cache_config()
    backend_kv_cache_config = _native_kv_cache_config()
    assert engine_kv_cache_config is not backend_kv_cache_config
    kv_caches = {"layer0": torch.zeros(1)}
    installed: list[KVCacheConfig] = []
    runner = object.__new__(DiffusionModelRunner)
    runner.vllm_config = _native_vllm_config()
    runner.device = torch.device("cpu")
    runner.od_config = _FakeOdConfig(kv_transfer_config=runner.vllm_config.kv_transfer_config)
    runner._kv_connector = None
    runner._kv_output_copy_stream = None
    runner.diffusion_kv_backend = _FakeDiffusionKVBackend(
        initialize_kv_cache=installed.append,
        kv_cache_config=backend_kv_cache_config,
        kv_caches_by_layer=kv_caches,
    )
    checksum_worker = mocker.spy(native_kv_connector, "create_kv_checksum_worker")

    DiffusionModelRunner.set_kv_cache_config(runner, engine_kv_cache_config)

    # The Engine config goes into the backend; the backend's own config comes
    # back out and is what the runner publishes and forwards.
    assert len(installed) == 1
    assert installed[0] is engine_kv_cache_config
    assert runner.kv_cache_config is backend_kv_cache_config
    active = runner._kv_connector
    assert isinstance(active, native_kv_connector.ActiveKVConnector)
    assert active.kv_connector is connector
    # The backend owns the pages; the connector registers exactly those.
    connector.register_kv_caches.assert_called_once_with(kv_caches)
    assert active._output_copy_stream is stream
    assert stream_devices == [torch.device("cpu")]
    assert checksum_worker.call_count == 1
    assert checksum_worker.call_args.args[1] is backend_kv_cache_config

    # Reinstalling the cache rebuilds the connector on the same copy stream.
    DiffusionModelRunner.set_kv_cache_config(runner, engine_kv_cache_config)
    rebuilt = runner._kv_connector
    assert isinstance(rebuilt, native_kv_connector.ActiveKVConnector)
    assert rebuilt is not active
    assert rebuilt._output_copy_stream is stream
    assert stream_devices == [torch.device("cpu")]
    assert checksum_worker.call_count == 2
    assert checksum_worker.call_args.args[1] is backend_kv_cache_config


def test_validate_kv_transfer_config_rejects_enable_kv_checksum():
    from vllm_omni.diffusion.diffusion_kv.kv_connector import _validate_kv_transfer_config

    cfg = KVTransferConfig(
        kv_connector="MooncakeConnector",
        kv_role="kv_consumer",
        engine_id="prefetch-test",
        enable_kv_checksum=True,
    )
    with pytest.raises(ValueError, match="enable_kv_checksum"):
        _validate_kv_transfer_config(cfg)

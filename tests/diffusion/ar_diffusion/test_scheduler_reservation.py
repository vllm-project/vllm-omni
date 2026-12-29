# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Scheduler reservations over one native block pool and rank-local CPU tensors."""

from __future__ import annotations

import functools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.kv_cache_manager import KVCacheManager

from tests.diffusion.ar_diffusion.test_capability_runner import make_runner
from tests.diffusion.ar_diffusion.test_kv_backend import _paged
from tests.diffusion.ar_diffusion.test_noisy_kv import _cache
from tests.diffusion.ar_diffusion.test_segmented_kv import SPEC, append, make_cache, make_state
from tests.diffusion.models.causvid_wan.test_causvid_wan_layers import _bare_pipeline
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
from vllm_omni.diffusion.diffusion_kv.manager import DiffusionKVAdmissionError, DiffusionKVCacheManager
from vllm_omni.diffusion.diffusion_kv.metadata import DiffusionKVCommit
from vllm_omni.diffusion.diffusion_kv.model_runner_backend import DiffusionKVModelRunnerBackend
from vllm_omni.diffusion.diffusion_kv.policy import DiffusionKVPolicy
from vllm_omni.diffusion.diffusion_kv.streaming import StreamingKVConfig
from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_executor import (
    ARDiffusionCellContext,
    CellRunSpec,
    CellTopology,
)
from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_plan import (
    PRIOR_HANDOFF_SLOT,
    CellSchedule,
    Ordering,
    build_cell_plan,
)
from vllm_omni.diffusion.executor.uniproc_executor import UniProcDiffusionExecutor
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import (
    CachedRequestData,
    DiffusionRequestStatus,
    DiffusionSchedulerOutput,
    NewRequestData,
)
from vllm_omni.diffusion.sched.request_scheduler import RequestScheduler
from vllm_omni.diffusion.sched.step_scheduler import StepScheduler
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker, WorkerWrapperBase
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput
from vllm_omni.experimental.ar_diffusion.engine import AR_DIFFUSION_MODEL_RUNNER_CLS, ARDiffusionEngine
from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import NoisyKVState
from vllm_omni.experimental.ar_diffusion.kv_cache.scheduling import NoisyKVSchedule
from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _wave():
    return DiffusionSchedulerOutput(0, [], CachedRequestData(["session"]), set(), 1, 0)


def _paged_runner():
    cache, state = _paged()
    runner = object.__new__(ARDiffusionModelRunner)
    runner.kv_cache = cache
    runner._noisy_kv_policy = None
    runner._sessions = {"session": state}
    runner.od_config = SimpleNamespace(step_execution=True)
    runner._ar_diffusion_kv_cache_spec = SimpleNamespace(multi_block_rollout=True, segmented=None, prefill_frames=0)
    return runner


_process_runner = functools.cache(_paged_runner)


def _window_worker(output):
    runner = _process_runner()
    if not output.kv_metadata_by_rank:
        return runner.streaming_kv_config(None)
    state = runner._sessions["session"]
    pages = []
    with runner.bind_diffusion_kv_metadata(output.kv_metadata_by_rank[0], ()):
        for _ in range(18):
            view = state.get_kv_caches("positive", 4, True)[0].forward_ctx
            view.ensure_video_slots(torch.device("cpu"))
            pages.extend(view.current_video_block_ids)
            runner.kv_cache.blocks.key_pools[0][view.current_video_slot_mapping] = 1
            state.commit_paged_context("positive")
    return state.resident_block_ids(), pages, runner.kv_commits(output.kv_metadata.for_rank(0))


def _pages(output, request_id="session", rank=0):
    return output.kv_metadata_by_rank[rank][request_id].sequences[0].block_ids[0]


def _assert_released(scheduler):
    manager = scheduler.kv_cache_manager
    assert isinstance(manager, DiffusionKVCacheManager)
    assert not manager._pending
    live = set()
    for history in manager._histories:
        retained = [page for table in history.values() for page in table]
        assert len(set(retained)) == len(retained)
        live.update(retained)
    native = manager.native_manager.block_pool
    assert native.get_num_free_blocks() + len(live) == native.num_gpu_blocks - 1
    assert all(native.blocks[page].ref_cnt == 1 for page in live)


def test_scheduler_window_reservation_crosses_process_boundary():
    scheduler = StepScheduler()
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as executor:
        spec = executor.submit(_window_worker, _wave()).result(timeout=90)
        scheduler.initialize_streaming_kv([spec])
        allocation = scheduler.kv_cache_manager
        for _ in range(2):
            output = _wave()
            allocation.schedule(output)
            assigned = _pages(output)
            history = allocation._histories[0].get("session", ())
            if not history:
                assigned.reverse()
            resident, pages, commits = executor.submit(_window_worker, output).result(timeout=90)
            cycle = assigned[: len(assigned) // 2 - len(history)] + list(history)
            assert pages == cycle * 6
            assert resident == pages[-2:]
            allocation.update(output, RunnerOutput("session", kv_commits=(commits,)))
            assert allocation._histories[0]["session"] == tuple(resident)
            _assert_released(scheduler)
    scheduler.close()


@pytest.mark.parametrize("rollout", [False, True])
def test_grants_preserve_ragged_sink_and_cfg_history_across_dispatches(rollout, monkeypatch):
    from tests.diffusion.ar_diffusion.test_paged_attention import make_state as make_window

    runner = _paged_runner()
    cache, state = make_window(chunk_size=24, window_chunks=2, sink_chunks=1)
    runner.kv_cache = cache
    runner._sessions = {"session": state}
    runner._ar_diffusion_kv_cache_spec.multi_block_rollout = rollout
    scheduler = StepScheduler()
    scheduler.initialize_streaming_kv([runner.streaming_kv_config(None)])
    manager = scheduler.kv_cache_manager
    monkeypatch.setattr(cache.cache_manager, "available_pages", lambda _: pytest.fail("unexpected page search"))
    keys = cache.blocks.key_pools[0]
    for turn in range(7):
        output = _wave()
        manager.schedule(output)
        if turn == 0:
            _pages(output).reverse()
        with runner.bind_diffusion_kv_metadata(output.kv_metadata.for_rank(0), ()):
            for step in range(9 if rollout else 1):
                for branch, sign in (("negative", -1), ("positive", 1)):
                    adapter = state.adapter(branch)
                    start = adapter.absolute_num_computed_tokens
                    length = 24 if (turn + step) % 2 else 48
                    ctx = state.get_kv_caches(branch, length, True)[0].forward_ctx
                    ctx.ensure_video_slots(cache.device)
                    values = sign * torch.arange(start, start + length, dtype=keys.dtype)
                    keys[ctx.current_video_slot_mapping] = values[:, None, None]
                    state.commit_paged_context(branch)
                    end = start + length
                    for position in (*range(24), *range(max(24, end - 48), end)):
                        compact = position if position < 24 else position - adapter.compacted_tokens
                        block, offset = divmod(compact, cache.block_size)
                        page = adapter.block_ids[block]
                        assert page and keys[page * cache.block_size + offset, 0, 0] == sign * position
                resident = state.resident_block_ids()
                assert len(resident) == len(set(resident))
        commits = runner.kv_commits(output.kv_metadata.for_rank(0))
        manager.update(output, RunnerOutput("session", kv_commits=(commits,)))
        _assert_released(scheduler)
    scheduler.close()


def test_reservation_rollback_and_invalid_metadata():
    runner = _paged_runner()
    output = _wave()
    spec = runner.streaming_kv_config(None)
    scheduler = StepScheduler()
    oversized = replace(spec, policy=replace(spec.policy, regular_blocks=100000))
    scheduler.initialize_streaming_kv([spec, oversized])
    with pytest.raises(DiffusionKVAdmissionError):
        scheduler.kv_cache_manager.schedule(output)
    assert not output.kv_metadata_by_rank
    _assert_released(scheduler)
    scheduler.initialize_streaming_kv([spec, spec])
    scheduler.kv_cache_manager.schedule(output)
    metadata = output.kv_metadata.for_rank(0)
    ids = _pages(output)
    for invalid in ([0], [1, 1], [-1], [spec.config.num_blocks]):
        ids[:] = invalid
        with pytest.raises(ValueError, match="page IDs"), runner.bind_diffusion_kv_metadata(metadata, ()):
            pass
    ids.clear()
    with pytest.raises(ValueError, match="table length"), runner.bind_diffusion_kv_metadata(metadata, ()):
        pass
    metadata["session"].sequences[0].seq_len = 0
    with pytest.raises(RuntimeError, match="exhausted"), runner.bind_diffusion_kv_metadata(metadata, ()):
        runner.kv_cache.allocate_chunk(runner._sessions["session"].adapter("positive"))
    scheduler.kv_cache_manager._retire()
    _assert_released(scheduler)


def _cell_config(cache, schedule):
    return StreamingKVConfig(
        cache.kv_cache_config, NoisyKVSchedule(lambda req, binding: schedule), cache.max_batch_size
    )


def test_noisy_serial_admission_reuses_only_retired_blocks():
    runner = object.__new__(ARDiffusionModelRunner)
    runner.kv_cache = cache = _cache(max_batch_size=1)
    schedule = CellSchedule(1, 1, 1, 1, Ordering.SELF_FORCING, 0, blocks=1, blocks_per_rank=1)
    plan = build_cell_plan(schedule)
    owners = ("first", "second")
    output = _new_output(*owners)
    scheduler = RequestScheduler()
    spec = _cell_config(cache, schedule)
    runner._noisy_kv_policy = spec.policy
    scheduler.initialize_streaming_kv([replace(spec, config=replace(cache.kv_cache_config, num_blocks=2))])
    state = NoisyKVState(cache)
    allocation = scheduler.kv_cache_manager
    assert isinstance(allocation.policy, DiffusionKVPolicy)
    assert allocation.policy is spec.policy
    allocation.schedule(output)
    metadata = output.kv_metadata.for_rank(0)
    with runner.bind_diffusion_kv_metadata(metadata, [item.req for item in output.scheduled_new_reqs]):
        for owner in owners:
            state.begin_request(owner, plan, chunk_tokens=4)
            assert cache.noisy.policy(owner).block_ids == (1,)
            with pytest.raises(RuntimeError, match="Missing Scheduler"):
                state.begin_request("extra", plan, chunk_tokens=4)
            assert "extra" not in cache.cache_manager.sequences
            state.finish_request(owner)
    allocation.update(output, BatchRunnerOutput([], kv_commits=(runner.kv_commits(metadata),)))
    _assert_released(scheduler)


def test_noisy_rebind_waits_for_the_previous_user_of_the_same_ring(monkeypatch):
    runner = object.__new__(ARDiffusionModelRunner)
    runner.kv_cache = cache = _cache(max_batch_size=2)
    schedule = CellSchedule(1, 1, 1, 1, Ordering.SELF_FORCING, 0, blocks=1, blocks_per_rank=1)
    plan = build_cell_plan(schedule)
    output = _new_output("a", "b", "c")
    scheduler = RequestScheduler()
    spec = _cell_config(cache, schedule)
    runner._noisy_kv_policy = spec.policy
    scheduler.initialize_streaming_kv([spec])
    manager = scheduler.kv_cache_manager
    manager.schedule(output)
    assert _pages(output, "a") == _pages(output, "c") != _pages(output, "b")
    state = NoisyKVState(cache)
    ctx = ARDiffusionCellContext(CellRunSpec(CellTopology(1, 1), max_batch_size=2), state)
    monkeypatch.setattr(cache.cache_manager, "available_pages", lambda _: pytest.fail("unexpected page search"))
    metadata = output.kv_metadata.for_rank(0)
    with runner.bind_diffusion_kv_metadata(metadata, [item.req for item in output.scheduled_new_reqs]):
        assert ctx.admit("a", plan, chunk_tokens=4, slot=0)
        assert ctx.admit("b", plan, chunk_tokens=4, slot=1)
        ctx.drop("b")
        assert not ctx.admit("c", plan, chunk_tokens=4, slot=2)
        ctx.drop("a")
        assert ctx.admit("c", plan, chunk_tokens=4, slot=3)
        ctx.drop("c")
    manager.update(output, BatchRunnerOutput([], kv_commits=(runner.kv_commits(metadata),)))
    _assert_released(scheduler)
    scheduler.close()


@pytest.mark.parametrize(
    "ordering,replicas", [(Ordering.SELF_FORCING, 1), (Ordering.LATEST_KV, 3), (Ordering.SAME_STEP, 2)]
)
def test_noisy_reservations_cover_cell_writes_and_remote_receives(ordering, replicas):
    schedule = CellSchedule(16, 2, replicas, 1, ordering, 3, blocks=2, blocks_per_rank=2)
    plan = build_cell_plan(schedule)
    scheduler = RequestScheduler()
    output = _new_output("session")
    caches = [_cache(max_chunk_tokens=8) for _ in range(replicas)]
    scheduler.initialize_streaming_kv([_cell_config(cache, schedule) for cache in caches])
    allocation = scheduler.kv_cache_manager
    allocation.schedule(output)
    commits = []
    for rank, cache in enumerate(caches):
        runner = object.__new__(ARDiffusionModelRunner)
        runner.kv_cache = cache
        runner._noisy_kv_policy = _cell_config(cache, schedule).policy
        state = NoisyKVState(cache)
        state.bind_rank(rank, None)
        assigned = _pages(output, rank=rank)
        assigned.reverse()
        with runner.bind_diffusion_kv_metadata(output.kv_metadata_by_rank[rank], [output.scheduled_new_reqs[0].req]):
            state.begin_request("session", plan, chunk_tokens=8)
            policy = cache.noisy.policy("session")
            assert policy.block_ids == tuple(assigned)
            for tick in range(PRIOR_HANDOFF_SLOT, plan.num_slots):
                task = plan.task(tick, rank)
                if task is not None:
                    tasks = (("session", task),)
                    view = state.prepare(tasks)[0][0]
                    assert view.video_slots[0].item() == policy.block_id(task) * 8
                    state.publish(tasks)
                for transfer in plan.transfers(tick):
                    if transfer.dst == rank:
                        key, _ = cache.noisy.chunk_views("session", transfer.version)
                        block = policy.block_id(transfer.version)
                        assert block in tuple(assigned)
                        assert key.data_ptr() == cache.blocks.key_pools[transfer.version[2]][block * 8].data_ptr()
            state.finish_request("session")
        assert cache.cache_manager.pages is None
        assert not cache.cache_manager.sequences
        commits.append(runner.kv_commits(output.kv_metadata.for_rank(rank)))
    allocation.update(output, RunnerOutput("session", kv_commits=tuple(commits)))
    _assert_released(scheduler)


def test_segment_reservations_reuse_only_retired_pages():
    runner = _paged_runner()
    runner.kv_cache = cache = make_cache()
    runner._sessions = {"session": make_state(cache)}
    runner._ar_diffusion_kv_cache_spec.segmented = SPEC
    segments = runner._sessions["session"].segmented("main")
    scheduler = StepScheduler()
    scheduler.initialize_streaming_kv([runner.streaming_kv_config(None)])
    allocation = scheduler.kv_cache_manager
    for turn in range(2):
        output = _wave()
        allocation.schedule(output)
        assigned = _pages(output)
        assert len(assigned) == SPEC.retained_blocks(16) + SPEC.pending_blocks(16)
        with runner.bind_diffusion_kv_metadata(output.kv_metadata_by_rank[0], ()):
            for step in range(12):
                previous = set(segments.resident_block_ids())
                append(segments, (17, 3), offset=turn * 12 + step)
                assert previous.isdisjoint(segments.resident_block_ids())
                assert set(segments.resident_block_ids()).issubset(assigned)
        commits = runner.kv_commits(output.kv_metadata.for_rank(0))
        allocation.update(output, RunnerOutput("session", kv_commits=(commits,)))
        assert allocation._histories[0]["session"] == tuple(segments.resident_block_ids())
        assert not allocation._pending
    retained = allocation._histories[0]["session"]
    (undo,) = allocation.reserve_undo("session")
    commit = DiffusionKVCommit("session", undo["session"].allocation_generation, "session", retained[:1])
    allocation.undo("session", [{"frame_start": 1, "kv_commit": commit}])
    assert allocation._histories[0]["session"] == retained[:1]
    native = allocation.native_manager.block_pool
    assert native.get_num_free_blocks() == native.num_gpu_blocks - 2
    allocation.reserve_undo("session")
    with pytest.raises(RuntimeError, match="Missing rank-local"):
        allocation.undo("session", [])
    allocation.release_history("session")
    assert not allocation._histories[0]
    _assert_released(scheduler)
    scheduler.close()


def _engine(runner, *, step, explicit):
    cls = DiffusionEngine if explicit else ARDiffusionEngine
    engine = object.__new__(cls)
    engine.od_config = runner.od_config = SimpleNamespace(
        diffusion_model_runner_cls=AR_DIFFUSION_MODEL_RUNNER_CLS if explicit else None,
        num_gpus=1,
        step_execution=step,
    )
    engine.execution_mode = DiffusionExecutionMode.STEP_BATCH if step else DiffusionExecutionMode.REQUEST_BATCH
    engine.scheduler = StepScheduler() if step else RequestScheduler()
    engine.executor = executor = object.__new__(UniProcDiffusionExecutor)
    executor.od_config = engine.od_config
    executor._closed = False
    executor.driver_worker = wrapper = object.__new__(WorkerWrapperBase)
    wrapper.worker = worker = object.__new__(DiffusionWorker)
    worker.od_config = engine.od_config
    worker.model_runner = runner
    worker.lora_manager = None
    worker.rank = 0
    worker._step_lora_state = {}
    worker._flashinfer_autotune_context = lambda *args, **kwargs: nullcontext()
    worker._finish_flashinfer_tuning = lambda *args, **kwargs: None
    engine._init_execute_fn()
    return engine


def _new_output(*ids, **extra):
    requests = []
    for rid in ids:
        params = OmniDiffusionSamplingParams(extra_args=extra, num_inference_steps=2)
        request = OmniDiffusionRequest(prompt="a", request_id=rid, sampling_params=params)
        requests.append(NewRequestData(rid, request))
    return DiffusionSchedulerOutput(0, requests, CachedRequestData.make_empty(), set(), len(ids), 0)


@pytest.mark.parametrize("model,default_chunks", [("wan", 19), ("ltx", 14), ("h3", 48)])
def test_physis_scheduler_reserves_the_worker_same_step_ring(model, default_chunks):
    from vllm_omni.diffusion.models.physis.h3.pipeline_physis_h3 import PhysisH3Pipeline
    from vllm_omni.diffusion.models.physis.ltx.pipeline_physis_ltx import PhysisLTXPipeline
    from vllm_omni.diffusion.models.physis.wan.pipeline_physis_wan import PhysisWanPipeline

    cls = {"wan": PhysisWanPipeline, "ltx": PhysisLTXPipeline, "h3": PhysisH3Pipeline}[model]
    pipeline = cls.__new__(cls)
    pipeline.transformer = SimpleNamespace(num_layers=2, local_num_layers=2, num_heads=1, head_dim=4)
    pipeline.default_chunks = default_chunks
    pipeline.step_replicas, pipeline.layer_groups = 4, 1
    pipeline.block_size = pipeline.max_chunk_tokens = 4
    pipeline.max_history_chunks = 18
    runner = make_runner(pipeline, preallocate=False)
    runner.od_config.parallel_config = SimpleNamespace(pipeline_parallel_size=4)
    runner.od_config.ar_diffusion_stage_config = {"step_replicas": 4}
    runner._preallocate_kv_cache(available_bytes=1 << 20)
    receiver, sender = multiprocessing.Pipe(duplex=False)
    with receiver, sender:
        sender.send(runner.streaming_kv_config(None))
        spec = receiver.recv()
    manager = DiffusionKVCacheManager.for_streaming([spec])
    output = _new_output("turn")
    req = output.scheduled_new_reqs[0].req
    extra: dict[str, str | int] = {"session_id": "ignored"}
    if model == "wan":
        extra["num_chunks"] = 2
    req.sampling_params = OmniDiffusionSamplingParams(num_frames=None, extra_args=extra)
    manager.schedule(output)
    plan = pipeline._plan_for(req)[0]
    assert spec.policy.cell_schedule(req, spec.policy.binding(req)) == plan.schedule
    assert plan.schedule.ordering is Ordering.SAME_STEP
    assert len(_pages(output, "turn")) == 19 + int(plan.schedule.chunks > 1)
    metadata = output.kv_metadata.for_rank(0)
    assert metadata["turn"].owner_id == "turn"
    with runner.bind_diffusion_kv_metadata(metadata, [req]):
        state = NoisyKVState(runner.kv_cache)
        state.begin_request("turn", plan, chunk_tokens=4)
        state.finish_request("turn")
    manager.update(output, RunnerOutput("turn", kv_commits=(runner.kv_commits(metadata),)))
    assert not manager._histories[0]
    manager.close()
    runner.kv_cache.close()


@pytest.mark.parametrize("step,explicit", [(False, True), (True, False)])
def test_engine_reservations_reach_worker_and_recover_after_failure(step, explicit):
    runner = _paged_runner()
    runner._ar_diffusion_kv_cache_spec.multi_block_rollout = False
    engine = _engine(runner, step=step, explicit=explicit)
    scheduler = engine.scheduler
    state = runner._sessions["session"]
    views = runner.kv_cache.cache_manager

    first = True

    def run(*args, **kwargs):
        nonlocal first
        if first:
            first = False
            raise ValueError("model rejected this input")
        ctx = state.get_kv_caches("positive", 4, True)[0].forward_ctx
        ctx.ensure_video_slots(torch.device("cpu"))
        assert ctx.current_video_block_ids == _pages(output)[:1]
        state.commit_paged_context("positive")
        if step:
            return BatchRunnerOutput.from_list([RunnerOutput("session", 1, False, None)])
        return DiffusionOutput()

    runner.execute_model = runner.execute_stepwise = run
    runner.close_session = lambda owner: None
    runner.release_step_requests = lambda ids: None
    output = _wave() if step else _new_output("session", session_id="session")
    allocation = scheduler.kv_cache_manager
    allocation.schedule(output)
    result = engine.execute_fn(output)
    assert "model rejected" in result["session"].result.error
    allocation.update(output, result)
    assert views.pages is None
    assert not allocation._pending
    output = _new_output("session", session_id="session")
    allocation.schedule(output)
    result = engine.execute_fn(output)
    allocation.update(output, result)
    assert result["session"].result is None or not result["session"].result.error
    assert len(_pages(output)) == runner.kv_cache.num_local_kv_branches
    worker = engine.executor.driver_worker.worker
    with pytest.raises(ValueError, match="Stale"), worker._bind_scheduled_kv(output):
        pass
    with pytest.raises(RuntimeError, match="Missing Scheduler"), worker._bind_scheduled_kv(_wave()):
        pass
    assert views.pages is None
    _assert_released(scheduler)
    engine.scheduler.close()
    assert scheduler.kv_cache_manager is None


def test_noisy_batch_reservations_follow_session_even_in_reverse_order():
    runner = object.__new__(ARDiffusionModelRunner)
    runner.kv_cache = cache = _cache(max_batch_size=2)
    runner.pipeline = _bare_pipeline(history=2)
    runner.pipeline.transformer = SimpleNamespace(num_layers=2, local_num_layers=2)
    runner._noisy_kv_policy = runner.pipeline.ar_diffusion_kv_planner()
    engine = _engine(runner, step=False, explicit=True)
    scheduler = engine.scheduler

    def run_batch(output, config):
        views = NoisyKVState(cache)
        views.bind_rank(0, None)
        active = []
        for item in reversed(output.scheduled_new_reqs):
            binding = runner._noisy_kv_policy.binding(item.req)
            plan, _, _ = runner.pipeline._plan_for(item.req, binding)
            views.begin_request(binding.owner, plan, chunk_tokens=4, persist=True)
            assert cache.noisy.policy(binding.owner).block_ids == tuple(_pages(output, item.request_id))
            active.append((binding.owner, plan))
        for tick in range(max(plan.num_slots for _, plan in active)):
            tasks = tuple((owner, cell) for owner, plan in active if (cell := plan.task(tick, 0)) is not None)
            if tasks:
                views.prepare(tasks)
                views.publish(tasks)
            for owner, plan in active:
                if tick + 1 == plan.num_slots:
                    views.finish_request(owner)
        return BatchRunnerOutput.from_list(
            [RunnerOutput(rid, None, True, DiffusionOutput()) for rid in output.scheduled_request_ids]
        )

    runner.execute_model_batch = run_batch
    for base in (0, 4):
        output = _new_output("a", "b", num_chunks=4, chunk_base=base, ignored_tensor=torch.ones(5))
        for item in output.scheduled_new_reqs:
            item.req.sampling_params.extra_args = dict(
                item.req.sampling_params.extra_args, session_id="world-" + item.request_id
            )
        allocation = scheduler.kv_cache_manager
        allocation.schedule(output)
        result = engine.execute_fn(output)
        allocation.update(output, result)
        assert allocation._histories[0]["world-a"] == tuple(_pages(output, "a"))
        if base == 0:
            initial = tuple(_pages(output, "a"))
        else:
            assert tuple(_pages(output, "a")) == initial
        assert set(_pages(output, "a")).isdisjoint(_pages(output, "b"))
        assert len(_pages(output, "a")) == len(_pages(output, "b")) == 3
        if base == 0:
            continuation = _new_output("next", session_id="world-a", chunk_base=4, num_chunks=4)
            allocation.schedule(continuation)
            try:
                _pages(continuation, "next").reverse()
                with (
                    pytest.raises(ValueError, match="continuation"),
                    runner.bind_diffusion_kv_metadata(
                        continuation.kv_metadata_by_rank[0], [continuation.scheduled_new_reqs[0].req]
                    ),
                ):
                    pass
            finally:
                allocation._retire()
        assert cache.cache_manager.pages is None
        _assert_released(scheduler)
    assert len(allocation._histories[0]) == 2
    runner._ar_diffusion_capability = None
    engine._execute_rpc("close_ar_diffusion_session", None, ("world-a",), {}, None)
    assert list(allocation._histories[0]) == ["world-b"]
    assert list(cache.cache_manager.sequences) == ["world-b"]
    scheduler.close()


def test_ar_and_noisy_tensors_are_owned_by_diffusion_kv_backend():
    backend = DiffusionKVModelRunnerBackend(
        vllm_config=SimpleNamespace(),
        od_config=SimpleNamespace(),
        device=torch.device("cpu"),
    )
    cache, _ = _paged()
    ar_cache = type(cache)(
        cache.config,
        num_layers=1,
        num_kv_heads=1,
        head_size=4,
        dtype=torch.float32,
        block_size=4,
        max_model_len=64,
        available_bytes=8192,
        kv_branches=cache.kv_branches,
        session_capacity=2,
        device=torch.device("cpu"),
        kv_backend=backend,
    )
    assert ar_cache.blocks is backend.block_cache
    ar_cache.close()
    assert backend.block_cache is None

    noisy = _cache(num_planes=2)
    noisy_cache = type(noisy).for_noisy(
        noisy.noisy.spec,
        dtype=torch.float32,
        device=torch.device("cpu"),
        max_batch_size=1,
        kv_backend=backend,
    )
    assert noisy_cache.blocks is backend.block_cache
    assert noisy_cache.noisy is not None
    assert backend.block_cache is not None
    assert backend.layer_storage(0, plane=1) is backend.block_cache.layer_storage(0, 1)
    ar_cache.close()
    assert noisy_cache.blocks is backend.block_cache
    with pytest.raises(RuntimeError, match="not initialized"):
        _ = ar_cache.blocks
    noisy_cache.close()


@pytest.mark.parametrize("budgets", [(15, 21), (21, 15), (15, 15), (21, 21)])
def test_session_eviction_uses_the_shared_rank_limit(budgets):
    from tests.diffusion.ar_diffusion.test_capability_runner import CapablePipeline, commit_one_block, lingbot_like_spec

    runners = [
        make_runner(CapablePipeline(lingbot_like_spec()), available_bytes=pages * 65536, gpu_memory_fraction=1.0)
        for pages in budgets
    ]
    assert [r.kv_cache.session_capacity for r in runners] == [1 if pages == 15 else 2 for pages in budgets]
    scheduler = RequestScheduler()
    scheduler.initialize_streaming_kv([runner.streaming_kv_config(None) for runner in runners])
    manager = scheduler.kv_cache_manager
    for tick, owner in enumerate(("A", "A", "B", "B")):
        rid = str(tick)
        output = _new_output(rid, session_id=owner)
        manager.schedule(output)
        commits = []
        for rank, runner in enumerate(runners):
            metadata = output.kv_metadata.for_rank(rank)
            with runner.bind_diffusion_kv_metadata(metadata, [output.scheduled_new_reqs[0].req]):
                commit_one_block(runner, owner, "main")
            commits.append(runner.kv_commits(metadata))
        manager.update(output, RunnerOutput(rid, kv_commits=tuple(commits)))
        assert commits[0] == commits[1]
        _assert_released(scheduler)

    expected = ["A", "B"] if min(budgets) == 21 else ["B"]
    for rank, runner in enumerate(runners):
        assert list(manager._histories[rank]) == list(runner._sessions) == expected
        assert runner.pipeline.closes == ([] if "A" in expected else ["A"])
    scheduler.close()


def test_bounded_session_history_survives_interleaving_eviction_and_reset():
    from tests.diffusion.ar_diffusion.test_capability_runner import (
        CapablePipeline,
        commit_one_block,
        lingbot_like_spec,
    )

    runner = make_runner(CapablePipeline(lingbot_like_spec(capacity=2)))
    scheduler = RequestScheduler()
    spec = runner.streaming_kv_config(None)
    retained, in_flight, null_block = 2 * 6, 3, 1
    config = replace(spec.config, num_blocks=retained + in_flight + null_block)
    scheduler.initialize_streaming_kv([replace(spec, config=config)])
    allocation = scheduler.kv_cache_manager
    for tick, owner in enumerate(("default", "b", "default", "b", "default", "c", "c")):
        reset = tick == 6
        args = {} if owner == "default" else {"session_id": owner}
        output = _new_output(str(tick), reset=reset, **args)
        prior = {key: set(state.resident_block_ids()) for key, state in runner._sessions.items()}
        resident = set().union(*prior.values())
        scheduler.kv_cache_manager.schedule(output)
        assigned = _pages(output, str(tick))
        if tick == 4:
            assert len(resident) == retained
            assert resident.isdisjoint(assigned)
        if tick == 5:
            assert set(assigned) <= prior["b"]
        with runner.bind_diffusion_kv_metadata(output.kv_metadata_by_rank[0], [output.scheduled_new_reqs[0].req]):
            if reset:
                runner.reset_session(owner)
            state = commit_one_block(runner, owner, "main")
            assert set(state.resident_block_ids()) <= set(assigned) | prior.get(owner, set())
            for other, current in runner._sessions.items():
                if other != owner:
                    assert set(current.resident_block_ids()) == prior[other]
                    assert prior[other].isdisjoint(state.resident_block_ids())
        commits = runner.kv_commits(output.kv_metadata.for_rank(0))
        scheduler.kv_cache_manager.update(output, RunnerOutput(str(tick), kv_commits=(commits,)))
        assert list(allocation._histories[0]) == list(runner._sessions)
        assert allocation._histories[0][owner] == tuple(state.resident_block_ids())
    assert list(runner._sessions) == ["default", "c"]
    runner.close_session("c")
    scheduler.kv_cache_manager.release_history("c")
    assert set(allocation._histories[0]) == {"default"}
    _assert_released(scheduler)
    scheduler.close()


@pytest.mark.parametrize("same_request", [True, False])
def test_partial_rank_failure_discards_only_matching_execution(monkeypatch, same_request):
    runner = _paged_runner()
    engine = _engine(runner, step=False, explicit=True)
    worker = engine.executor.driver_worker.worker
    output = _new_output("req", session_id="session")
    if not same_request:
        output.scheduled_new_reqs.extend(_new_output("other-dp", session_id="other").scheduled_new_reqs)
    engine.scheduler.initialize_streaming_kv([runner.streaming_kv_config(i) for i in range(2)])
    allocation = engine.scheduler.kv_cache_manager
    allocation.schedule(output)
    local = replace(output, scheduled_new_reqs=output.scheduled_new_reqs[:1])
    (peer,) = output.kv_metadata.for_rank(1).values()
    closed: list[str] = []
    runner.close_session = closed.append
    monkeypatch.setattr(
        "vllm_omni.diffusion.worker.diffusion_worker._all_gather_rank_values",
        lambda report: [report, ({peer.request_id}, {})],
    )

    def confirm(operation, retire):
        return [
            retire(),
            {peer.request_id: DiffusionKVCommit(peer.request_id, peer.allocation_generation, peer.owner_id, ())},
        ]

    monkeypatch.setattr("vllm_omni.diffusion.worker.diffusion_worker._run_and_gather_rank_values", confirm)
    with worker._bind_scheduled_kv(local) as dispatch:
        assert runner.kv_cache.cache_manager.pages
    assert bool(dispatch.failure) == same_request
    assert closed == (["session"] if same_request else [])
    assert runner.kv_cache.cache_manager.pages is None
    allocation.update(output, BatchRunnerOutput([], kv_commits=tuple(dispatch.commits)))
    _assert_released(engine.scheduler)


def test_worker_builds_views_without_a_physical_allocator(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Worker created a second native block pool")

    monkeypatch.setattr("vllm.v1.core.kv_cache_manager.KVCacheManager.__init__", unexpected)
    for cache in (_paged_runner().kv_cache, _cache(), make_cache()):
        assert cache.cache_manager.get_num_free_blocks() == cache.kv_cache_config.num_blocks - 1
        cache.close()


def test_dispatch_selects_shared_or_rank_local_metadata():
    from vllm_omni.diffusion.diffusion_kv.metadata import DiffusionKVMetadata

    output = _new_output("a")
    shared = DiffusionKVMetadata("a", 1, ())
    output.scheduled_new_reqs[0].diffusion_kv_metadata = shared
    assert output.kv_metadata.for_rank(7) == {"a": shared}
    output.kv_metadata_by_rank = ({}, {"a": shared})
    with pytest.raises(ValueError, match="Ambiguous"):
        output.kv_metadata.for_rank(1)
    output.scheduled_new_reqs.clear()
    assert output.kv_metadata.for_rank(0) == {}
    assert output.kv_metadata.for_rank(1)["a"] is shared
    with pytest.raises(ValueError, match="Missing"):
        output.kv_metadata.for_rank(2)


@pytest.mark.parametrize("rejected_owner,chunks", [("b", 4), ("a", float("inf"))])
def test_noisy_scheduler_preserves_confirmed_rings_on_rejection(rejected_owner, chunks):
    runner = object.__new__(ARDiffusionModelRunner)
    runner.kv_cache = _cache(max_batch_size=1)
    runner._noisy_kv_policy = _bare_pipeline(history=2).ar_diffusion_kv_planner()
    scheduler = RequestScheduler()
    scheduler.initialize(OmniDiffusionConfig(num_gpus=1))
    spec = runner.streaming_kv_config(None)
    scheduler.initialize_streaming_kv([replace(spec, config=replace(spec.config, num_blocks=4))])
    allocation = scheduler.kv_cache_manager
    initial = ()
    for rid, owner, count in (("one", "a", 4), ("two", rejected_owner, chunks), ("three", "a", 4)):
        req = _new_output(rid, session_id=owner, num_chunks=count).scheduled_new_reqs[0].req
        scheduler.add_request(req)
        out = scheduler.schedule()
        if rid == "two":
            assert out.is_empty
            assert rid in out.finished_req_ids
            assert scheduler.get_request_state(rid).status == DiffusionRequestStatus.FINISHED_ERROR
            assert not allocation._pending
            assert allocation._histories[0]["a"] == initial
            continue
        item = out.kv_metadata.for_rank(0)[rid]
        table = tuple(_pages(out, rid))
        if rid == "one":
            initial = table
        else:
            assert table == initial
        commit = DiffusionKVCommit(rid, item.allocation_generation, owner, table)
        result = RunnerOutput(rid, finished=True, async_output_id="done", kv_commits=({rid: commit},))
        scheduler.update_from_output(out, result)
        assert allocation._histories[0][owner] == table
        assert allocation.native_manager.block_pool.get_num_free_blocks() == 0
    scheduler.kv_cache_manager.release_history("a")
    assert allocation.native_manager.block_pool.get_num_free_blocks() == 3


def test_cached_dispatch_refuses_stale_commit_and_retains_cancelled_pages_until_confirmation():
    runner = _paged_runner()
    scheduler = StepScheduler()
    scheduler.initialize_streaming_kv([runner.streaming_kv_config(None)])
    allocation = scheduler.kv_cache_manager
    wave = _wave()
    allocation.schedule(wave)
    with runner.bind_diffusion_kv_metadata(wave.kv_metadata.for_rank(0), ()):
        state = runner._sessions["session"]
        state.get_kv_caches("positive", 4, True)
        state.commit_paged_context("positive")
    previous = RunnerOutput("session", kv_commits=(runner.kv_commits(wave.kv_metadata.for_rank(0)),))
    allocation.update(wave, previous)
    next_wave = _wave()
    allocation.schedule(next_wave)
    with pytest.raises(RuntimeError, match="Invalid streaming KV commit"):
        allocation.update(wave, previous)
    assert allocation._histories[0]["session"] == tuple(state.resident_block_ids())
    allocation.cancel("session")
    assert allocation._pending
    current = runner.kv_commits(next_wave.kv_metadata.for_rank(0))
    allocation.update(next_wave, RunnerOutput("session", kv_commits=(current,)))
    assert not allocation._histories[0]
    native = allocation.native_manager.block_pool
    assert native.get_num_free_blocks() == native.num_gpu_blocks - 1


def test_unconfirmed_or_forged_commit_preserves_all_rank_reservations():
    runner = _paged_runner()
    spec = runner.streaming_kv_config(None)
    scheduler = StepScheduler()
    scheduler.initialize_streaming_kv([spec, spec])
    allocation = scheduler.kv_cache_manager
    wave = _wave()
    allocation.schedule(wave)
    commits = []
    for rank in range(2):
        metadata = wave.kv_metadata.for_rank(rank)["session"]
        commits.append(
            {
                "session": DiffusionKVCommit(
                    "session", metadata.allocation_generation, "session", (_pages(wave, rank=rank)[0],)
                )
            }
        )
    with pytest.raises(RuntimeError, match="Missing streaming KV commit"):
        allocation.update(wave, RunnerOutput("session", kv_commits=(commits[0],)))
    original = commits[1]["session"]
    _pages(wave, rank=1).append(spec.config.num_blocks)
    commits[1]["session"] = replace(original, block_ids=(spec.config.num_blocks,))
    with pytest.raises(RuntimeError, match="Invalid streaming KV commit"):
        allocation.update(wave, RunnerOutput("session", kv_commits=tuple(commits)))
    assert allocation._pending and not any(allocation._histories)
    commits[1]["session"] = original
    allocation.update(wave, RunnerOutput("session", kv_commits=tuple(commits)))
    _assert_released(scheduler)
    scheduler.close()


def test_uneven_pp_stages_share_one_pool_and_preserve_local_history(mocker):
    from vllm_omni.experimental.ar_diffusion.kv_cache.manager import build_kv_config

    runner = _paged_runner()
    spec = runner.streaming_kv_config(None)
    capacity = spec.policy.regular_blocks + 1
    smaller = build_kv_config(runner.kv_cache.spec, ["stage.1", "stage.2"], capacity)
    scheduler = StepScheduler()
    create = mocker.spy(KVCacheManager, "__init__")
    scheduler.initialize_streaming_kv([spec, replace(spec, config=smaller), spec])
    manager = scheduler.kv_cache_manager
    assert manager.native_manager.block_pool.num_gpu_blocks == capacity
    reserve = mocker.spy(type(manager.policy), "reserve_blocks")
    for turn in range(3):
        output = _wave()
        manager.schedule(output)
        assert reserve.call_count == 1
        reserve.reset_mock()
        if turn < 2:
            assert manager._histories[0] is manager._histories[1]
            assert _pages(output) == _pages(output, rank=1) == _pages(output, rank=2)
        commits = []
        for rank in range(3):
            item = output.kv_metadata.for_rank(rank)["session"]
            assert item.retained_block_ids == manager._histories[rank].get("session", ())
            assert set(_pages(output, rank=rank)) == set(range(1, capacity))
            page = _pages(output, rank=rank)[0 if turn == 0 else min(rank, 1)]
            commits.append({"session": DiffusionKVCommit("session", item.allocation_generation, "session", (page,))})
        manager.update(output, RunnerOutput("session", kv_commits=tuple(commits)))
        for history, result in zip(manager._histories, commits, strict=True):
            assert history["session"] == result["session"].block_ids
        _assert_released(scheduler)
    assert create.call_count == 1
    scheduler.close()
    assert not any(manager._histories)
    assert manager.native_manager.block_pool.get_num_free_blocks() == capacity - 1


def test_undo_validates_all_ranks_before_retiring_history():
    runner = _paged_runner()
    engine = _engine(runner, step=True, explicit=True)
    spec = runner.streaming_kv_config(None)
    engine.scheduler.initialize_streaming_kv([spec, spec])
    allocation = engine.scheduler.kv_cache_manager
    output = _wave()
    allocation.schedule(output)
    commits = []
    for rank in range(2):
        generation = output.kv_metadata.for_rank(rank)["session"].allocation_generation
        pages = tuple(_pages(output, rank=rank)[:2])
        commits.append({"session": DiffusionKVCommit("session", generation, "session", pages)})
    allocation.update(output, RunnerOutput("session", kv_commits=tuple(commits)))
    original = [history["session"] for history in allocation._histories]
    grants = allocation.reserve_undo("session")
    replies = []
    for rank, table in enumerate(grants):
        commit = DiffusionKVCommit(
            "session", table["session"].allocation_generation, "session", original[rank][rank : rank + 1]
        )
        replies.append({"frame_start": 8, "kv_commit": commit})
    with pytest.raises(RuntimeError, match="Missing rank-local"):
        allocation.undo("session", replies[:1])
    with pytest.raises(RuntimeError, match="Invalid streaming KV commit"):
        allocation.undo("session", [replies[0], {"frame_start": 8, "kv_commit": replace(commit, block_ids=(0,))}])
    with pytest.raises(RuntimeError, match="Invalid streaming KV commit"):
        allocation.undo("session", [replies[0], {"frame_start": 8, "kv_commit": commits[1]["session"]}])
    with pytest.raises(RuntimeError, match="Invalid streaming KV undo frame"):
        allocation.undo("session", [replies[0], {"frame_start": -1}])
    with pytest.raises(RuntimeError, match="disagree"):
        allocation.undo("session", [replies[0], {"frame_start": None}])
    assert [history["session"] for history in allocation._histories] == original

    allocation.undo("session", replies)
    assert replies == [{"frame_start": 8}, {"frame_start": 8}]
    assert [history["session"] for history in allocation._histories] == [original[0][:1], original[1][1:]]
    _assert_released(engine.scheduler)
    engine.scheduler.close()


def test_returned_batch_error_retires_only_the_failed_noisy_session():
    runner = object.__new__(ARDiffusionModelRunner)
    runner.kv_cache = _cache(max_batch_size=2)
    runner._noisy_kv_policy = _bare_pipeline(history=2).ar_diffusion_kv_planner()
    engine = _engine(runner, step=False, explicit=True)
    output = _new_output("a", "b", num_chunks=4)
    for item in output.scheduled_new_reqs:
        item.req.sampling_params.extra_args = {"session_id": item.request_id, "num_chunks": 4}
    released: list[str] = []
    runner.release_noisy_kv = released.append
    runner.execute_model_batch = lambda *_: BatchRunnerOutput.from_list(
        [
            RunnerOutput("a", finished=True, result=DiffusionOutput(error="failed")),
            RunnerOutput("b", finished=True, result=DiffusionOutput()),
        ]
    )
    allocation = engine.scheduler.kv_cache_manager
    allocation.schedule(output)
    result = engine.execute_fn(output)
    allocation.update(output, result)
    assert released == ["a"]
    assert result["a"].result.error == "failed"
    assert not result["b"].result.error
    _assert_released(engine.scheduler)
    engine.scheduler.close()


def test_disabled_streaming_runner_uses_regular_execution():
    runner = _paged_runner()
    runner.kv_cache = None
    engine = _engine(runner, step=False, explicit=True)
    assert engine.scheduler.kv_cache_manager is None
    runner.execute_model = lambda *args, **kwargs: DiffusionOutput()
    assert not engine.execute_fn(_new_output("req"))["req"].result.error


def test_dp_rank_local_noisy_reservations_bind_to_selected_request(monkeypatch):
    runner = object.__new__(ARDiffusionModelRunner)
    cache = _cache(max_batch_size=1)
    schedule = CellSchedule(1, 1, 1, 1, Ordering.SELF_FORCING, 0, blocks=1, blocks_per_rank=1)
    runner._noisy_kv_policy = _cell_config(cache, schedule).policy
    runner.kv_cache = cache
    scheduler = RequestScheduler()
    scheduler.initialize_streaming_kv([runner.streaming_kv_config(rank) for rank in range(2)])
    output = _new_output("a", "b")
    for item in output.scheduled_new_reqs:
        item.req.sampling_params.extra_args = {"session_id": item.request_id}
    allocation = scheduler.kv_cache_manager
    allocation.schedule(output)
    assert _pages(output, "a", rank=0) == _pages(output, "b", rank=1)
    assert [set(table) for table in output.kv_metadata_by_rank] == [{"a"}, {"b"}]
    engine = _engine(runner, step=False, explicit=True)
    engine.scheduler = scheduler
    worker = engine.executor.driver_worker.worker
    runner.execute_model = lambda req, **kwargs: DiffusionOutput()
    commits = []
    rank_runners = [runner]
    for _ in range(1, 2):
        local = object.__new__(ARDiffusionModelRunner)
        local.kv_cache = _cache(max_batch_size=1)
        local._noisy_kv_policy = runner._noisy_kv_policy
        rank_runners.append(local)
    for rank, item in enumerate(output.scheduled_new_reqs):
        local_runner = rank_runners[rank]
        worker.model_runner = local_runner
        worker.rank = rank
        state = NoisyKVState(local_runner.kv_cache)
        state.bind_rank(0, None)
        plan = build_cell_plan(schedule)

        def gather(report, local_rank=rank):
            empty_peer: tuple[set[str], dict[str, DiffusionKVCommit]] = (set(), {})
            return [report if index == local_rank else empty_peer for index in range(2)]

        monkeypatch.setattr("vllm_omni.diffusion.worker.diffusion_worker._all_gather_rank_values", gather)
        with worker._bind_scheduled_kv(item.req, output.kv_metadata_by_rank) as dispatch:
            state.begin_request(item.request_id, plan, chunk_tokens=4, persist=True)
            state.finish_request(item.request_id)
            dispatch.output = DiffusionOutput()
        assert set(dispatch.commits[rank]) == {item.request_id}
        table = output.kv_metadata_by_rank[rank][item.request_id].sequences[0].block_ids[0]
        assert set(dispatch.commits[rank][item.request_id].block_ids) == set(table)
        commits.append(dispatch.commits[rank])
    allocation.update(output, BatchRunnerOutput([], kv_commits=tuple(commits)))
    _assert_released(scheduler)
    scheduler.close()


def test_rank_local_dp_replica_policy_selects_one_local_request():
    runner = _paged_runner()
    spec0 = replace(
        runner.streaming_kv_config(0), policy=replace(runner.streaming_kv_config(0).policy, step_execution=False)
    )
    spec1 = replace(spec0, dp_rank=1)
    scheduler = RequestScheduler()
    scheduler.initialize_streaming_kv([spec0, spec1])
    output = _new_output("a", "b")
    scheduler.kv_cache_manager.schedule(output)
    assert [set(rank) for rank in output.kv_metadata_by_rank] == [{"a"}, {"b"}]
    commits = tuple(
        {rid: DiffusionKVCommit(rid, item.allocation_generation, item.owner_id, ()) for rid, item in metadata.items()}
        for metadata in output.kv_metadata_by_rank
    )
    scheduler.kv_cache_manager.update(output, BatchRunnerOutput([], kv_commits=commits))
    _assert_released(scheduler)
    scheduler.close()

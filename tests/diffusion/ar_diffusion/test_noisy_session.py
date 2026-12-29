# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for Noisy PP session_id / chunk_base continuity."""

from __future__ import annotations

import gc
import weakref
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_executor import (
    ARDiffusionCellContext,
    CellAdapter,
    CellRunSpec,
    CellTopology,
    run_cell_pipeline,
)
from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_plan import (
    PRIOR_HANDOFF_SLOT,
    CellSchedule,
    Ordering,
    build_cell_plan,
    expected_prior_cells,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.experimental.ar_diffusion.kv_cache.config import ARDiffusionKVConfig
from vllm_omni.experimental.ar_diffusion.kv_cache.manager import ARDiffusionKVCache
from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import (
    ARDiffusionNoisyKVSpec,
    NoisyKVState,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.scheduling import NoisyKVSchedule
from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_request(request_id: str = "r0", **extra) -> OmniDiffusionRequest:
    """Build a request carrying the given noisy-session extra args."""
    return OmniDiffusionRequest(
        prompt="x",
        request_id=request_id,
        sampling_params=OmniDiffusionSamplingParams(extra_args=extra),
    )


class _OrderRecorder:
    """Wrap two NoisyKVState methods so their call order is observable."""

    def __init__(self, kv: NoisyKVState, *, order: list[str]) -> None:
        self.kv = kv
        self.order = order
        self._orig_prior = kv.exchange_and_await_prior_handoffs
        self._orig_prepare = kv.prepare

    def install(self) -> None:
        self.kv.exchange_and_await_prior_handoffs = self.prior  # type: ignore[method-assign]
        self.kv.prepare = self.prepare  # type: ignore[method-assign]

    def prior(self, slot):
        self.order.append("prior")
        return self._orig_prior(slot)

    def prepare(self, tasks):
        self.order.append("prepare")
        return self._orig_prepare(tasks)


def _fail_after_allocation(self, scheduler_output, od_config):
    """``execute_model_batch`` stand-in that fails after allocating a peer row."""
    del scheduler_output, od_config
    _seed(self.kv_cache, "session-b")
    raise ValueError("batch forward failed")


def _cache(*, history: int = 2) -> ARDiffusionKVCache:
    return ARDiffusionKVCache.for_noisy(
        ARDiffusionNoisyKVSpec(
            num_layers=1,
            num_kv_heads=1,
            head_size=4,
            block_size=4,
            max_chunk_tokens=4,
            max_history_chunks=history,
        ),
        dtype=torch.float32,
        device=torch.device("cpu"),
        max_batch_size=1,
    )


def _schedule(**kwargs) -> CellSchedule:
    base = dict(
        chunks=1,
        num_denoise_steps=1,
        step_replicas=1,
        layer_groups=1,
        ordering=Ordering.SELF_FORCING,
        kv_history_chunks=1,
    )
    base.update(kwargs)
    return CellSchedule(**base)


def _seed(cache, owner, schedule=None):
    state = NoisyKVState(cache)
    state.begin_request(owner, build_cell_plan(schedule or _schedule()), chunk_tokens=4, persist=True)
    state.finish_request(owner)


class _CountingAdapter(CellAdapter):
    def compatibility_key(self, cell):
        return cell

    def forward(self, batch, members, *, member_inputs):
        del members, member_inputs
        return {"hidden_states": torch.zeros(batch.size, 4, 8)}

    def pack_activation(self, output):
        return output if isinstance(output, dict) else {"hidden_states": output}

    def unpack_activation(self, payload):
        return payload["hidden_states"]


def _bare_noisy_runner() -> ARDiffusionModelRunner:
    runner = object.__new__(ARDiffusionModelRunner)
    runner.od_config = SimpleNamespace(max_num_seqs=1, dtype=torch.float32, ar_diffusion_stage_config={})
    runner.device = torch.device("cpu")
    runner.pipeline = SimpleNamespace(bind_ar_diffusion_noisy_kv=nullcontext)
    runner.ar_diffusion_kv_config = ARDiffusionKVConfig(enable=True)
    runner.kv_cache = _cache()
    runner._ar_diffusion_capability = None
    runner._noisy_kv_policy = NoisyKVSchedule(lambda req, binding: _schedule())
    runner._ar_diffusion_kv_cache_spec = None
    runner._sessions = OrderedDict()
    runner._perf_e2e_times = []
    runner._stepwise_chunk_started = {}
    runner._active_stepwise_request_id = None
    return runner


@pytest.mark.parametrize("active", [False, True])
def test_unload_releases_noisy_history_and_pool(active: bool):
    runner = _bare_noisy_runner()
    assert not hasattr(runner, "noisy_kv_cache")
    assert not hasattr(runner, "kv_cache_manager")
    cache = runner.kv_cache
    manager = runner.kv_cache.cache_manager
    state = NoisyKVState(cache)
    state.begin_request("world", build_cell_plan(_schedule()), chunk_tokens=4, persist=True)
    if not active:
        state.finish_request("world")
    keys = weakref.ref(cache.blocks.layer_storage(0).keys)
    values = weakref.ref(cache.blocks.layer_storage(0).values)
    del cache, state

    runner.close_weight_runtime()
    gc.collect()

    assert keys() is None
    assert values() is None
    assert not manager.histories
    assert not manager.active_histories
    assert runner.kv_cache is None
    runner.close_weight_runtime()


def test_unload_preserves_noisy_pool_for_transport_wait_retry(monkeypatch):
    runner = _bare_noisy_runner()
    cache = runner.kv_cache
    state = NoisyKVState(cache)
    state.begin_request("world", build_cell_plan(_schedule()), chunk_tokens=4)

    def fail_wait() -> None:
        raise RuntimeError("pending KV transfer")

    with monkeypatch.context() as patch:
        patch.setattr(cache.noisy.transport, "wait_sends", fail_wait)
        with pytest.raises(RuntimeError, match="pending KV transfer"):
            runner.close_weight_runtime()

    assert runner.kv_cache is cache
    assert runner.kv_cache.cache_manager is cache.cache_manager
    assert cache.cache_manager.active_histories["world"] is state
    assert "world" in cache.cache_manager.sequences
    runner.close_weight_runtime()
    assert runner.kv_cache is None


def test_prior_plan_sources_and_cross_rank_handoff():
    local = _schedule(chunk_base=1)
    prior = expected_prior_cells(local)
    assert prior == frozenset({(0, 1, 0)})
    plan = build_cell_plan(local, prior_history=prior)
    task = next(plan.task(t, 0) for t in range(plan.num_slots) if plan.task(t, 0) and plan.task(t, 0)[0] == 1)
    assert plan.sources(task, 0)[0].version == (0, 1, 0)
    assert plan.transfers(0) == ()

    vertical = _schedule(num_denoise_steps=1, step_replicas=2, ordering=Ordering.LATEST_KV, chunk_base=1)
    prior = expected_prior_cells(vertical)
    plan = build_cell_plan(vertical, prior_history=prior)
    task = next(plan.task(t, 0) for t in range(plan.num_slots) if plan.task(t, 0) == (1, 0, 0))
    src = plan.sources(task, 0)[0]
    assert src.version == (0, 1, 0) and src.owner == 1
    assert any(x.version == (0, 1, 0) and x.src == 1 and x.dst == 0 for x in plan.transfers(PRIOR_HANDOFF_SLOT))
    assert plan.transfers(0) == ()
    assert (0, 1, 0) not in plan.wait_ready(0, 0)


def test_prior_handoff_runs_before_first_prepare():
    schedule = _schedule(step_replicas=2, ordering=Ordering.LATEST_KV, chunk_base=1)
    plan = build_cell_plan(schedule, prior_history=expected_prior_cells(schedule))
    cache = _cache(history=1)
    kv = NoisyKVState(cache)
    order: list[str] = []
    _seed(cache, "world", replace(schedule, chunk_base=0))
    _OrderRecorder(kv, order=order).install()
    ctx = ARDiffusionCellContext(
        spec=CellRunSpec(topology=CellTopology(step_replicas=2, layer_groups=1), rank=0),
        kv=kv,
    )
    ctx.enqueue("world", plan, chunk_tokens=4, persist=True)
    adapter = _CountingAdapter()
    run_cell_pipeline(ctx=ctx, members={item.req: adapter for item in (*ctx.inflight, *ctx.pending)})
    assert order.index("prior") < order.index("prepare")


def test_session_continuity_validated_before_reusing_table():
    cache = _cache()
    state = NoisyKVState(cache)
    first = _schedule(chunks=2)
    _seed(cache, "world", first)
    previous = cache.noisy.policy("world")
    for schedule, error in [
        (_schedule(chunk_base=2, num_denoise_steps=2), "structural_key"),
        (_schedule(chunk_base=3), "expected chunk_base"),
        (_schedule(chunk_base=1), "expected chunk_base"),
    ]:
        plan = build_cell_plan(schedule, prior_history=expected_prior_cells(schedule))
        with pytest.raises(ValueError, match=error):
            state.begin_request("world", plan, chunk_tokens=4)
        assert cache.noisy.policy("world") is previous
    cache.cache_manager.release_history("world")
    with pytest.raises(ValueError, match="missing history"):
        state.begin_request("world", plan, chunk_tokens=4)


def test_session_continuation_reuses_one_table_across_long_rollouts():
    cache = _cache(history=1)
    kv = NoisyKVState(cache)
    ctx = ARDiffusionCellContext(spec=CellRunSpec(topology=CellTopology(1, 1), rank=0), kv=kv)
    tables = []
    for base in (0, 6, 12):
        schedule = _schedule(chunks=6, chunk_base=base)
        plan = build_cell_plan(schedule, prior_history=expected_prior_cells(schedule))
        ctx.enqueue("world", plan, chunk_tokens=4, persist=True)
        run_cell_pipeline(ctx=ctx, members={"world": _CountingAdapter()})
        tables.append(cache.noisy.policy("world").block_ids)
        assert not cache.cache_manager.active_histories
    assert len(tables[0]) == 2
    assert tables[0] == tables[1] == tables[2]


def test_runner_lifecycle_and_batch_isolation(monkeypatch):
    from vllm_omni.diffusion.worker import diffusion_model_runner as dmr

    _req = _make_request
    runner = _bare_noisy_runner()
    released: list[str] = []
    monkeypatch.setattr(runner, "release_noisy_kv", lambda kv_id: released.append(kv_id))
    monkeypatch.setattr(
        dmr.DiffusionModelRunner,
        "execute_model",
        lambda self, req, kv_prefetch_job=None, diffusion_kv_metadata=None: SimpleNamespace(ok=True),
    )
    assert ARDiffusionModelRunner.execute_model(runner, _req("ephemeral-1")).ok
    assert released == ["ephemeral-1"]
    released.clear()
    assert ARDiffusionModelRunner.execute_model(runner, _req("req-1", session_id="world")).ok
    assert released == []

    runner = _bare_noisy_runner()
    key = _schedule().structural_key()
    _seed(runner.kv_cache, "world")
    runner.reset_session("world")
    assert "world" not in runner.kv_cache.cache_manager.sequences
    _seed(runner.kv_cache, "world")
    runner.close_session("world")
    assert "world" not in runner.kv_cache.cache_manager.sequences

    # Batch failure for B/C must not wipe retained session A.
    runner = _bare_noisy_runner()
    cache = runner.kv_cache
    _seed(cache, "session-a")

    monkeypatch.setattr(dmr.DiffusionModelRunner, "execute_model_batch", _fail_after_allocation)
    with pytest.raises(ValueError, match="batch forward failed"):
        runner.execute_model_batch(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(req=_req("rb", session_id="session-b")),
                    SimpleNamespace(req=_req("rc", session_id="session-c")),
                ]
            ),
            od_config=SimpleNamespace(),
        )
    assert "session-a" in cache.cache_manager.sequences
    assert cache.noisy.policy("session-a").schedule.structural_key() == key
    assert "session-b" not in cache.cache_manager.sequences

    # Batch shares single-request lifecycle: reset clears before bind; close releases after.
    runner = _bare_noisy_runner()
    cache = runner.kv_cache
    _seed(cache, "world")
    monkeypatch.setattr(
        dmr.DiffusionModelRunner,
        "execute_model_batch",
        lambda self, scheduler_output, od_config: SimpleNamespace(ok=True),
    )
    assert runner.execute_model_batch(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req=_req("r-reset", session_id="world", reset=True)),
            ]
        ),
        od_config=SimpleNamespace(),
    ).ok
    assert "world" not in cache.cache_manager.sequences

    _seed(cache, "world")
    assert runner.execute_model_batch(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req=_req("r-keep", session_id="world")),
            ]
        ),
        od_config=SimpleNamespace(),
    ).ok
    assert "world" in cache.cache_manager.sequences
    assert runner.execute_model_batch(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req=_req("r-close", session_id="world", close_session=True)),
            ]
        ),
        od_config=SimpleNamespace(),
    ).ok
    assert "world" not in cache.cache_manager.sequences

    # Same-session co-batch must fail before any reset wipes history for R1.
    runner = _bare_noisy_runner()
    cache = runner.kv_cache
    _seed(cache, "world")
    with pytest.raises(ValueError, match="same session"):
        runner.execute_model_batch(
            SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(req=_req("r1", session_id="world", chunk_base=10)),
                    SimpleNamespace(req=_req("r2", session_id="world", reset=True, chunk_base=0)),
                ]
            ),
            od_config=SimpleNamespace(),
        )
    assert "world" in cache.cache_manager.sequences
    assert cache.noisy.policy("world").schedule.structural_key() == key

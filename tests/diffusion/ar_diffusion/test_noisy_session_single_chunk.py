# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for one-chunk Same-Step session sink lifecycle."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.distributed.noisy_pipeline_parallel import (
    ARDiffusionCellContext,
    CellAdapter,
    CellRunSpec,
    CellSchedule,
    CellTopology,
    Ordering,
    build_cell_plan,
    run_cell_pipeline,
)
from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_plan import expected_prior_cells
from vllm_omni.experimental.ar_diffusion.kv_cache.manager import ARDiffusionKVCache
from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import (
    ARDiffusionNoisyKVSpec,
    NoisyKVState,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _Recorder(CellAdapter):
    """Record the KV view width each executed cell actually reads."""

    def __init__(self) -> None:
        self.seq_lens: list[int] = []

    def compatibility_key(self, cell):
        return tuple(cell)

    def forward(self, batch, members, *, member_inputs):
        del members, member_inputs
        for views in batch.kv_views:
            context = views[0] if isinstance(views, list) else views
            self.seq_lens.append(context.seq_len)
        return {"latent": torch.zeros(batch.size, 4, 8)}

    def pack_activation(self, output):
        return {"latent": output["latent"].contiguous()}

    def unpack_activation(self, payload):
        return payload["latent"]


def _schedule(*, chunk_base: int, chunks: int = 1, persistent: bool = False) -> CellSchedule:
    return CellSchedule(
        chunks=chunks,
        num_denoise_steps=1,
        step_replicas=1,
        layer_groups=1,
        ordering=Ordering.SAME_STEP,
        kv_history_chunks=2,
        blocks=1,
        blocks_per_rank=1,
        chunk_base=chunk_base,
        same_step_session=persistent,
    )


def _cache() -> ARDiffusionKVCache:
    return ARDiffusionKVCache.for_noisy(
        ARDiffusionNoisyKVSpec(
            num_layers=1,
            num_kv_heads=1,
            head_size=1,
            block_size=4,
            max_chunk_tokens=4,
            max_history_chunks=2,
        ),
        dtype=torch.float32,
        device=torch.device("cpu"),
        max_batch_size=1,
    )


def _run(cache: ARDiffusionKVCache, session_id: str, plan, *, persist: bool = False) -> _Recorder:
    kv = NoisyKVState(cache)
    ctx = ARDiffusionCellContext(
        spec=CellRunSpec(topology=CellTopology(step_replicas=1, layer_groups=1), rank=0),
        kv=kv,
    )
    ctx.enqueue(session_id, plan, chunk_tokens=4, persist=persist)
    recorder = _Recorder()
    run_cell_pipeline(ctx=ctx, members={session_id: recorder})
    return recorder


def test_persistent_single_chunk_same_step_writes_and_retains_its_sink():
    cache = _cache()
    schedule = _schedule(chunk_base=0, persistent=True)
    plan = build_cell_plan(schedule)
    produced = {plan.task(slot, rank) for slot in range(plan.num_slots) for rank in range(plan.world)} - {None}

    recorder = _run(cache, "session", plan, persist=True)

    assert (0, 1, 0) in produced, "persistent request skipped the clean sink"
    policy = cache.noisy.policy("session")
    assert policy.block_id((0, 1, 0)) == policy.block_ids[-1]
    assert len(recorder.seq_lens) == 2, "persistent admission must execute the noisy cell and clean sink"
    assert len(policy.block_ids) == 4


def test_single_chunk_same_step_continuation_reads_sink_within_view_width():
    cache = _cache()
    first = _schedule(chunk_base=0, chunks=4, persistent=True)
    _run(cache, "session", build_cell_plan(first), persist=True)
    continuation = _schedule(chunk_base=4)
    prior = expected_prior_cells(continuation)

    assert prior == frozenset({(0, 1, 0), (2, 0, 0), (3, 0, 0)})
    assert len({cache.noisy.policy("session").block_id(cell) for cell in prior}) == 3
    plan = build_cell_plan(continuation, prior_history=prior)
    recorder = _run(cache, "session", plan, persist=True)

    # Two trailing versions, the clean sink, and the current write are all live.
    assert recorder.seq_lens == [16]


def test_one_shot_single_chunk_same_step_keeps_legacy_no_sink_schedule():
    schedule = _schedule(chunk_base=0)
    plan = build_cell_plan(schedule)
    produced = {plan.task(slot, rank) for slot in range(plan.num_slots) for rank in range(plan.world)} - {None}

    assert (0, 1, 0) not in produced
    cache = _cache()
    assert _run(cache, "one-shot", plan).seq_lens == [4]
    assert not cache.cache_manager.sequences

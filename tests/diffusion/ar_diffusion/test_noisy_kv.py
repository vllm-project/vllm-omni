# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Noisy KV ring addressing, layer views and lifecycle."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_plan import (
    CellPlan,
    CellSchedule,
    Inflight,
    Ordering,
    build_cell_plan,
    union_wait_ready,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.manager import ARDiffusionKVCache
from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import (
    ARDiffusionNoisyKVSpec,
    NoisyKVState,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.paged import compute_slot_mapping
from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import paged_write_attn

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _cache(**kwargs) -> ARDiffusionKVCache:
    spec = ARDiffusionNoisyKVSpec(
        num_layers=2,
        num_kv_heads=2,
        head_size=4,
        block_size=4,
        max_chunk_tokens=kwargs.get("max_chunk_tokens", 4),
        max_history_chunks=6,
        num_planes=kwargs.get("num_planes", 1),
    )
    return ARDiffusionKVCache.for_noisy(
        spec,
        dtype=torch.float32,
        device=torch.device("cpu"),
        max_batch_size=kwargs.get("max_batch_size", 1),
    )


def test_noisy_mode_uses_the_common_ar_cache_owner():
    cache = _cache(num_planes=2)

    assert cache.noisy is not None
    assert cache.noisy.cache is cache
    assert cache.noisy.cache.blocks is cache.diffusion_kv_backend.block_cache


@pytest.mark.parametrize("planes", [1, 3])
def test_capacity_includes_planes_and_native_null_block(planes):
    cache = _cache(num_planes=planes, max_batch_size=2)
    assert cache.capacity == 2 * (6 + 2)
    size = 2 * planes * 2 * (cache.capacity + 1) * 4 * 2 * 4 * torch.float32.itemsize
    assert cache.reserved_bytes == size
    assert cache.kv_cache_config.num_blocks == cache.capacity + 1
    assert len(cache.kv_cache_config.kv_cache_tensors[0].layers) == planes * cache.num_layers
    assert cache.kv_cache_config.kv_cache_tensors[0].size == cache.blocks.layout.nbytes(torch.float32.itemsize)
    args = dict(spec=cache.noisy.spec, dtype=torch.float32, device=torch.device("cpu"), max_batch_size=2)
    with pytest.raises(RuntimeError, match="budget"):
        ARDiffusionKVCache.for_noisy(**args, available_bytes=size - 1)
    assert ARDiffusionKVCache.for_noisy(**args, available_bytes=size).reserved_bytes == size


def _history_plan() -> CellPlan:
    return build_cell_plan(
        CellSchedule(
            chunks=2,
            num_denoise_steps=2,
            step_replicas=3,
            layer_groups=2,
            ordering=Ordering.LATEST_KV,
            kv_history_chunks=6,
        )
    )


def test_reset_releases_active_and_persistent_tables():
    cache = _cache(max_batch_size=2)
    state = NoisyKVState(cache)
    manager = cache.cache_manager
    for owner in ("A", "B"):
        state.begin_request(owner, _history_plan(), chunk_tokens=4, persist=True)
    assert set(cache.noisy.policy("A").block_ids).isdisjoint(cache.noisy.policy("B").block_ids)
    state.finish_request("A")
    assert set(manager.active_histories) == {"B"}
    state.reset_all()
    assert not manager.sequences and not manager.histories and not manager.active_histories
    assert manager.get_num_free_blocks() == cache.capacity


def test_ring_admission_failure_preserves_existing_table():
    cache = _cache()
    state = NoisyKVState(cache)
    state.begin_request("A", _history_plan(), chunk_tokens=4)
    blocks = cache.noisy.policy("A").block_ids
    with pytest.raises(RuntimeError, match="exhausted"):
        state.begin_request("B", _history_plan(), chunk_tokens=4)
    assert set(cache.cache_manager.sequences) == {"A"}
    assert cache.noisy.policy("A").block_ids == blocks
    state.finish_request("A")
    state.begin_request("B", _history_plan(), chunk_tokens=4)
    state.finish_request("B")
    assert cache.cache_manager.get_num_free_blocks() == cache.capacity


def test_same_step_planes_share_a_table_and_keep_independent_values():
    cache = _cache(num_planes=2)
    state = NoisyKVState(cache)
    plan = build_cell_plan(CellSchedule(4, 2, 2, 1, Ordering.SAME_STEP, 2, blocks=2))
    state.begin_request("A", plan, chunk_tokens=4)
    policy = cache.noisy.policy("A")
    assert len(policy.block_ids) == 4
    assert policy.block_id((1, 0, 0)) == policy.block_id((1, 1, 1))
    for step in (0, 1):
        k, v = cache.noisy.chunk_views("A", (1, step, 0))
        k.fill_(step + 1)
        v.fill_(-step - 1)
    sink = (0, 2, 0)
    cache.noisy.chunk_views("A", sink)[0].fill_(42)
    cache.noisy.publish_sink("A", sink)
    for step in (0, 1):
        k, v = cache.noisy.chunk_views("A", (1, step, 0))
        assert (k == step + 1).all() and (v == -step - 1).all()
        assert (cache.blocks.layer_storage(0, step).keys[policy.block_id(sink)] == 42).all()


@pytest.mark.parametrize("chunk_tokens", [4, 8, 12])
@pytest.mark.parametrize("start_block", [0, 3, 9])
def test_cached_write_slots_match_compute_slot_mapping(chunk_tokens, start_block):
    cache = _cache(max_chunk_tokens=12)
    state = NoisyKVState(cache)
    device = torch.device("cpu")
    got = state._cached_write_slots(start_block, chunk_tokens, device)
    write_blocks = list(range(start_block, start_block + chunk_tokens // cache.noisy.spec.block_size))
    expect = compute_slot_mapping(
        write_blocks, torch.arange(chunk_tokens, dtype=torch.long), cache.noisy.spec.block_size
    )
    torch.testing.assert_close(got, expect)
    # Second call hits cache (same tensor object).
    assert state._cached_write_slots(start_block, chunk_tokens, device) is got


def test_latest_kv_overwrites_the_same_chunk_and_wraps_at_history_plus_one():
    cache = _cache()
    state = NoisyKVState(cache)
    state.begin_request("A", _history_plan(), chunk_tokens=4)
    original = cache.noisy.chunk_views("A", (0, 0, 0))[0]
    original.fill_(17)
    for chunk in range(1, 7):
        cache.noisy.chunk_views("A", (chunk, 1, 0))[0].fill_(chunk)
    assert (original == 17).all()
    updated = cache.noisy.chunk_views("A", (0, 1, 0))[0]
    assert updated.data_ptr() == original.data_ptr()
    updated.fill_(23)
    assert (original == 23).all()
    assert cache.noisy.chunk_views("A", (7, 0, 0))[0].data_ptr() == original.data_ptr()


def _vertical_plan() -> CellPlan:
    return build_cell_plan(
        CellSchedule(
            chunks=4,
            num_denoise_steps=2,
            step_replicas=3,
            layer_groups=2,
            ordering=Ordering.LATEST_KV,
            kv_history_chunks=6,
        )
    )


def test_wait_ready_covers_first_remote_consume():
    """Await remotes at the tick before first consume (not only same-slot inbound)."""
    plan = _vertical_plan()
    inflight = (Inflight(req="A", t0=0, plan=plan),)
    first_consume: dict[tuple[int, int, int], int] = {}
    for slot in range(plan.num_slots):
        task = plan.task(slot, 0)
        if task is None:
            continue
        for src in plan.sources(task, 0):
            if src.owner != 0:
                first_consume.setdefault(src.version, slot)
    # Every first remote consume at C has wait_ready at C-1 (or 0 if C==0).
    for version, consume_slot in first_consume.items():
        wait_slot = 0 if consume_slot == 0 else consume_slot - 1
        ready = {v for _req, v in union_wait_ready(inflight, wait_slot, 0)}
        assert version in ready, f"{version} first used at {consume_slot} missing wait at {wait_slot}"
    # wait_ready must be non-empty when there is any remote history (cell expand).
    assert first_consume
    assert any(union_wait_ready(inflight, slot, 0) for slot in range(plan.num_slots))


def test_wait_ready_is_empty_without_kv_history():
    plan = build_cell_plan(
        CellSchedule(
            chunks=2,
            num_denoise_steps=1,
            step_replicas=1,
            layer_groups=2,
            ordering=Ordering.SAME_STEP,
            kv_history_chunks=0,
        )
    )
    inflight = (Inflight(req="A", t0=0, plan=plan),)
    for slot in range(plan.num_slots):
        assert union_wait_ready(inflight, slot, 0) == frozenset()


@pytest.mark.parametrize(
    ("stages", "ordering"),
    [(1, Ordering.SELF_FORCING), (3, Ordering.LATEST_KV)],
)
@pytest.mark.parametrize("chunk", [1, 3])
@pytest.mark.parametrize("chunk_tokens", [4, 8, 12])
def test_attention_reads_only_valid_chunk_pages(stages, ordering, chunk, chunk_tokens):
    plan = build_cell_plan(
        CellSchedule(
            chunks=4,
            num_denoise_steps=2,
            step_replicas=stages,
            layer_groups=2,
            ordering=ordering,
            kv_history_chunks=6,
        )
    )
    cache = _cache(max_chunk_tokens=12)
    state = NoisyKVState(cache)
    state.bind_rank(0, None)
    state.begin_request("A", plan, chunk_tokens=chunk_tokens)
    task = (chunk, 0, 0)
    sources = plan.sources(task, 0)
    assert len(sources) == chunk
    source_blocks = [
        cache.blocks.layout.attention_pages(
            cache.noisy.policy("A").block_id(src.version), cache.noisy.spec.block_size, chunk_tokens
        )
        for src in sources
    ]
    contexts = state.prepare((("A", task),))[0]
    generator = torch.Generator().manual_seed(42)
    shape = (chunk_tokens, cache.noisy.spec.num_kv_heads, cache.noisy.spec.head_size)
    for context in contexts:  # one layer per cell
        context.key_pool.zero_()
        context.value_pool.zero_()
        unused = torch.ones(context.key_pool.shape[0], dtype=torch.bool)
        keys, values = [], []
        for blocks in source_blocks:
            start = blocks[0] * cache.noisy.spec.block_size
            key = torch.randn(shape, generator=generator)
            value = torch.randn(shape, generator=generator)
            context.key_pool[start : start + chunk_tokens] = key
            context.value_pool[start : start + chunk_tokens] = value
            unused[start : start + chunk_tokens] = False
            keys.append(key)
            values.append(value)
        query = torch.randn(shape, generator=generator)
        current_key = torch.randn(shape, generator=generator)
        current_value = torch.randn(shape, generator=generator)
        keys.append(current_key)
        values.append(current_value)
        unused[context.video_slots] = False
        expected = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(0, 1),
            torch.cat(keys).transpose(0, 1),
            torch.cat(values).transpose(0, 1),
        ).transpose(0, 1)
        inputs = context.to_layer_inputs()
        actual = paged_write_attn(
            inputs, query, current_key, current_value, None, None, cache.noisy.spec.head_size**-0.5
        )
        torch.testing.assert_close(actual, expected)

        context.key_pool[unused] = 50
        context.value_pool[unused] = -100
        after = paged_write_attn(
            inputs, query, current_key, current_value, None, None, cache.noisy.spec.head_size**-0.5
        )
        torch.testing.assert_close(after, actual, rtol=0, atol=0)


@pytest.mark.parametrize("chunk_tokens", [-4, 0, 3, 5, 16])
def test_begin_request_rejects_invalid_chunk_length(chunk_tokens):
    state = NoisyKVState(_cache(max_chunk_tokens=12))
    with pytest.raises(ValueError, match="chunk_tokens"):
        state.begin_request("A", _vertical_plan(), chunk_tokens=chunk_tokens)
    assert not state.cache.cache_manager.sequences


@pytest.mark.parametrize("history", [0, 1, 3])
@pytest.mark.parametrize(
    ("ordering", "replicas"), [(Ordering.SELF_FORCING, 1), (Ordering.LATEST_KV, 3), (Ordering.SAME_STEP, 2)]
)
def test_ring_history_matches_every_planned_source(history, ordering, replicas):
    steps, blocks, chunks = 2, 2, 12
    plan = build_cell_plan(
        CellSchedule(
            chunks=chunks,
            num_denoise_steps=steps,
            step_replicas=replicas,
            layer_groups=1,
            ordering=ordering,
            kv_history_chunks=history,
            blocks=blocks,
        )
    )
    states = []
    for rank in range(plan.world):
        spec = ARDiffusionNoisyKVSpec(
            num_layers=blocks,
            num_kv_heads=2,
            head_size=4,
            block_size=4,
            max_chunk_tokens=4,
            max_history_chunks=max(1, history),
        )
        cache = ARDiffusionKVCache.for_noisy(spec, dtype=torch.float32, device=torch.device("cpu"), max_batch_size=1)
        state = NoisyKVState(cache)
        state.bind_rank(rank, None)
        state.begin_request("A", plan, chunk_tokens=4)
        states.append(state)
    for tick in range(plan.num_slots):
        for rank, state in enumerate(states):
            task = plan.task(tick, rank)
            if task is None:
                continue
            context = state.prepare((("A", task),))[0][0]
            cache = state.cache
            for src in plan.sources(task, rank):
                k, v = cache.noisy.chunk_views("A", src.version)
                expected = 1000 + 100 * src.version[0] + 10 * src.version[1] + src.version[2]
                torch.testing.assert_close(k, torch.full_like(k, expected))
                torch.testing.assert_close(v, torch.full_like(v, -expected))
            assert context.seq_len == (len(plan.sources(task, rank)) + 1) * 4
            k, v = cache.noisy.chunk_views("A", task)
            value = 1000 + 100 * task[0] + 10 * task[1] + task[2]
            k.fill_(value)
            v.fill_(-value)
            state.publish((("A", task),))
        for xfer in plan.transfers(tick):
            source = states[xfer.src].cache
            target = states[xfer.dst].cache
            for dst, src in zip(
                target.noisy.chunk_views("A", xfer.version),
                source.noisy.chunk_views("A", xfer.version),
                strict=True,
            ):
                dst.copy_(src)
            target.noisy.publish_sink("A", xfer.version)
    for state in states:
        state.end_request("A")
        assert not state.cache.cache_manager.sequences


@pytest.mark.parametrize("groups", [1, 2, 4])
def test_same_step_tables_stay_bounded_across_layers_and_requests(groups):
    plan = build_cell_plan(
        CellSchedule(
            chunks=24,
            num_denoise_steps=4,
            step_replicas=4,
            layer_groups=groups,
            ordering=Ordering.SAME_STEP,
            kv_history_chunks=18,
            blocks=2 * groups,
        )
    )
    spec = ARDiffusionNoisyKVSpec(
        num_layers=2,
        num_kv_heads=1,
        head_size=4,
        block_size=4,
        max_chunk_tokens=4,
        max_history_chunks=18,
    )
    states = []
    for rank in range(plan.world):
        cache = ARDiffusionKVCache.for_noisy(
            spec,
            dtype=torch.float32,
            device=torch.device("cpu"),
            max_batch_size=2,
            layer_offset=2 * (rank % groups),
        )
        state = NoisyKVState(cache)
        state.bind_rank(rank, None)
        for req in ("A", "B"):
            state.begin_request(req, plan, chunk_tokens=4)
        states.append(state)
        a, b = (cache.noisy.policy(req).block_ids for req in ("A", "B"))
        assert len(a) == len(b) == 20
        assert set(a).isdisjoint(b)
        assert cache.cache_manager.get_num_free_blocks() == 0
    for tick in range(plan.num_ticks):
        for rank, state in enumerate(states):
            task = plan.task(tick, rank)
            if task is not None:
                tasks = tuple((req, task) for req in ("A", "B"))
                contexts = state.prepare(tasks)
                assert all(context[0].seq_len == (len(plan.sources(task, rank)) + 1) * 4 for context in contexts)
                state.publish(tasks)
    for state in states:
        for req in ("A", "B"):
            state.finish_request(req)
        assert not state.cache.cache_manager.sequences

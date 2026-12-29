# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real CPU pools exercising the common execution and history lifecycle."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TypeVar

import pytest
import torch

from tests.diffusion.ar_diffusion.test_noisy_kv import _cache, _history_plan
from vllm_omni.diffusion.diffusion_kv.manager import DiffusionKVWorkerState
from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_plan import (
    CellSchedule,
    Ordering,
    build_cell_plan,
    expected_prior_cells,
)
from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionKVBranchSpec
from vllm_omni.experimental.ar_diffusion.kv_cache import ARDiffusionKVCache, ARDiffusionKVConfig
from vllm_omni.experimental.ar_diffusion.kv_cache.lifecycle import KVBackend, KVCacheLifecycle
from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import NoisyKVState, NoisyLayerContext
from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import (
    ARDiffusionPagedLayerContext,
    ARDiffusionPagedLayerInputs,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState, PagedKVTask

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
TaskT = TypeVar("TaskT")
ViewT = TypeVar("ViewT", bound=list[ARDiffusionPagedLayerContext] | list[NoisyLayerContext])


def _forward(backend: KVBackend[TaskT, ViewT], tasks: Sequence[TaskT]) -> Sequence[ViewT]:
    """Same executor boundary for both real backends, without converting tasks."""
    views = backend.prepare(tasks)
    assert len(views) == len(tasks)
    for layers in views:
        for layer in layers:
            if isinstance(layer, ARDiffusionPagedLayerContext):
                layer.forward_ctx.prepare(torch.device("cpu"), action_len=0, query_len=4)
            inputs = layer.to_layer_inputs()
            assert isinstance(inputs, ARDiffusionPagedLayerInputs)
            if isinstance(layer, NoisyLayerContext) and inputs.seq_len > 4:
                blocks = inputs.block_table[0, : (inputs.seq_len - 4) // inputs.block_size].long()
                history_slots = (blocks[:, None] * inputs.block_size + torch.arange(inputs.block_size)).flatten()
                actual = inputs.key_pool[history_slots]
                torch.testing.assert_close(actual, torch.full_like(actual, 3))
            inputs.key_pool[inputs.video_slots] = 3
            inputs.value_pool[inputs.video_slots] = 7
    backend.publish(tasks)
    return views


def _paged():
    cache = ARDiffusionKVCache(
        ARDiffusionKVConfig(enable=True, chunk_size=4, window_chunks=2),
        num_layers=1,
        num_kv_heads=1,
        head_size=4,
        dtype=torch.float32,
        block_size=4,
        max_model_len=64,
        available_bytes=8192,
        kv_branches=(ARDiffusionKVBranchSpec("positive", 0), ARDiffusionKVBranchSpec("negative", 1)),
        session_capacity=2,
        device=torch.device("cpu"),
    )
    adapters = {branch.name: cache.begin_request(branch.name) for branch in cache.kv_branches}
    return cache, ARDiffusionKVState(cache, "session", adapters, num_layers=1)


def test_paged_prepare_reserves_every_chunk_before_attention(mocker):
    cache, state = _paged()
    task = PagedKVTask("positive", 8, True)
    owner = state.adapter("positive")
    allocate = mocker.spy(cache, "allocate_token_slots")

    layers = state.prepare((task,))[0]
    table = cache.block_table(owner)
    assert len(table) == 2
    assert layers[0].forward_ctx.reserved_block_ids == table
    assert owner.num_computed_tokens == 0
    allocate.assert_called_once_with(owner, 8)

    layers[0].forward_ctx.prepare(torch.device("cpu"), action_len=0, query_len=8)
    allocate.assert_called_once_with(owner, 8)
    assert layers[0].forward_ctx.current_video_block_ids == table
    state.publish((task,))
    assert state.adapter("positive").completed_chunks == 2


@pytest.mark.parametrize("kind", ["paged", "cell"])
def test_real_backends_prepare_publish_finish_retained_release(kind):
    if kind == "paged":
        cache, state = _paged()
        task = PagedKVTask("positive", 4, True)
        owner = state.adapter("positive")
        lifecycle: KVCacheLifecycle = cache
        layers: list[ARDiffusionPagedLayerContext] = _forward(state, (task,))[0]
        slots = layers[0].forward_ctx.current_video_slot_mapping
        keys = cache.blocks.key_pools[0]
        history = cache.window_block_ids(owner)
        assert history
        assert cache.window_block_ids(state.adapter("negative")) == []
    else:
        cache = _cache()
        state = NoisyKVState(cache)
        plan = _history_plan()
        owner = "session"
        state.begin_request(owner, plan, chunk_tokens=4, persist=True)
        cell = next(plan.task(slot, 0) for slot in range(plan.num_slots) if plan.task(slot, 0) is not None)
        task = (owner, cell)
        noisy_layers: list[NoisyLayerContext] = _forward(state, (task,))[0]
        slots = noisy_layers[0].video_slots
        keys = noisy_layers[0].key_pool
        assert noisy_layers[0].layer_idx == cache.noisy.local_layer(cell)
        history = cache.noisy.policy(owner).block_ids
        assert slots[0] == cache.noisy.policy(owner).block_id(cell) * cache.noisy.spec.max_chunk_tokens
        lifecycle = state
    lifecycle.finish_request(owner)
    torch.testing.assert_close(keys[slots], torch.full_like(keys[slots], 3))
    if kind == "paged":
        assert cache.window_block_ids(owner) == history
        lifecycle.release_history(owner)
        with pytest.raises(RuntimeError, match="matching active adapter"):
            state.prepare((task,))
        cache.release_history(state.adapter("negative"))
    else:
        assert cache.noisy.policy(owner).block_ids == history
        lifecycle.release_history(owner)
        assert owner not in cache.cache_manager.sequences
        with pytest.raises(ValueError, match="no active request"):
            state.prepare((task,))


@pytest.mark.parametrize("kind", ["paged", "cell", "segmented"])
def test_worker_state_owns_real_backend_history_and_release(kind):
    if kind == "cell":
        cache = _cache()
        state = NoisyKVState(cache)
        manager = cache.cache_manager
        plan = _history_plan()
        state.begin_request("session", plan, chunk_tokens=4, persist=True)
        cell = next(plan.task(slot, 0) for slot in range(plan.num_slots) if plan.task(slot, 0) is not None)
        task = ("session", cell)
        _forward(state, (task,))
        assert manager.active_histories["session"] is state
        sequence = manager.sequences["session"]
        table = cache.noisy.policy("session").block_ids
        manager.finish_request("session")
        assert not manager.active_histories
        assert table == sequence.block_ids
    elif kind == "segmented":
        from tests.diffusion.ar_diffusion.test_segmented_kv import append, make_cache, make_state

        cache = make_cache()
        state = make_state(cache, "session")
        manager = cache.cache_manager
        manager.get_or_create_history("session", lambda: state)
        append(state.segmented("main"), (3, 5))
        manager.finish_request("session")
        assert state.segmented("main").history_tokens == 8
    else:
        cache, state = _paged()
        manager = cache.cache_manager
        manager.get_or_create_history("session", lambda: state)
        _forward(state, (PagedKVTask("positive", 4, True),))
        manager.finish_request("session")
        assert cache.window_block_ids(state.adapter("positive"))
    assert isinstance(manager, DiffusionKVWorkerState)
    assert manager.histories["session"] is state
    manager.release_history("session")
    manager.release_history("session")
    assert not manager.histories
    assert not manager.active_histories
    assert not manager.sequences
    assert manager.get_num_free_blocks() == manager.num_blocks - 1


@pytest.mark.parametrize("close", [False, True])
def test_worker_state_wait_failure_preserves_tables_until_retry(close):
    cache = _cache(max_batch_size=2)
    manager = cache.cache_manager
    state = NoisyKVState(cache)
    for owner in ("session", "other"):
        state.begin_request(owner, _history_plan(), chunk_tokens=4, persist=True)
    if not close:
        manager.finish_request("session")
    key = ("session", (0, 1, 0))
    recv = _FailingRecvHandle(cache, key)
    cache.noisy.transport._pending_recv[key] = ([recv], 0)
    release = manager.close if close else lambda: manager.release_history("session")
    with pytest.raises(RuntimeError, match="receive incomplete"):
        release()
    assert manager.histories["session"] is state
    assert key in cache.noisy.transport._pending_recv
    assert set(manager.sequences) == {"session", "other"}
    assert set(manager.active_histories) == ({"session", "other"} if close else {"other"})
    release()
    assert set(manager.sequences) == (set() if close else {"other"})
    assert not cache.noisy.transport._pending_recv
    manager.close()
    assert not manager.histories and not manager.active_histories
    assert manager.get_num_free_blocks() == cache.capacity


def test_paged_backend_stale_boundary_and_closed_rules():
    cache, state = _paged()
    task = PagedKVTask("positive", 4, True)
    with pytest.raises(RuntimeError, match="prepared task"):
        state.publish((task,))
    state.prepare((task,))
    with pytest.raises(RuntimeError, match="prepared task"):
        state.publish((PagedKVTask("positive", 4, True),))
    state.prepare((task,))
    with pytest.raises(ValueError, match="positive"):
        state.prepare((PagedKVTask("positive", 0, False),))
    with pytest.raises(AssertionError, match="frame-aligned"):
        state.prepare((PagedKVTask("positive", 3, False),))
    with pytest.raises(ValueError, match="same branch"):
        state.prepare((task, task))
    state.close()
    state.close()
    with pytest.raises(RuntimeError, match="closed"):
        state.prepare((task,))
    assert not cache.cache_manager.sequences


class _FailingRecvHandle:
    """Receive handle that fails its first wait, keeping the pool entry alive."""

    def __init__(self, pool, slot) -> None:
        self._pool = pool
        self._slot = slot
        self.failed = False

    def wait(self) -> None:
        assert self._slot[0] in self._pool.cache_manager.sequences
        if not self.failed:
            self.failed = True
            raise RuntimeError("receive incomplete")


class _BackendSpy:
    """Wrap a bound prepare/publish pair and record the tasks it saw."""

    def __init__(self, state) -> None:
        self._prepare = state.prepare
        self._publish = state.publish
        self.prepared: list = []
        self.published: list = []

    def record_prepare(self, tasks):
        self.prepared.extend(tasks)
        return self._prepare(tasks)

    def record_publish(self, tasks):
        self.published.extend(tasks)
        return self._publish(tasks)


def test_model_facing_wrappers_call_real_backend(monkeypatch):
    _, state = _paged()
    spy = _BackendSpy(state)
    monkeypatch.setattr(state, "prepare", spy.record_prepare)
    monkeypatch.setattr(state, "publish", spy.record_publish)
    state.get_kv_caches("positive", seq_len=4, commit_current=True)
    state.commit_paged_context("positive")
    assert spy.prepared == spy.published
    assert isinstance(spy.prepared[0], PagedKVTask)
    state.close()


def test_noisy_backend_publication_and_rank_ownership():
    cache = _cache()
    state = NoisyKVState(cache)
    plan = _history_plan()
    state.begin_request("owner", plan, chunk_tokens=4)
    cell = next(plan.task(slot, 0) for slot in range(plan.num_slots) if plan.task(slot, 0) is not None)
    task = ("owner", cell)
    with pytest.raises(RuntimeError, match="not prepared"):
        state.publish((task,))
    with pytest.raises(ValueError, match="unique"):
        state.prepare((task, task))
    remote = next(plan.task(slot, 1) for slot in range(plan.num_slots) if plan.task(slot, 1) is not None)
    with pytest.raises(ValueError, match="not scheduled locally"):
        state.prepare((("owner", remote),))
    _forward(state, (task,))
    with pytest.raises(RuntimeError, match="not prepared"):
        state.publish((task,))
    state.finish_request("owner")
    assert not cache.cache_manager.sequences


def test_shared_cache_new_state_continuation_reads_and_replaces_history():
    cache = _cache()
    first = NoisyKVState(cache)
    initial = CellSchedule(
        chunks=1,
        num_denoise_steps=1,
        step_replicas=1,
        layer_groups=1,
        ordering=Ordering.SELF_FORCING,
        kv_history_chunks=1,
    )
    plan = build_cell_plan(initial)
    first.begin_request("session", plan, chunk_tokens=4, persist=True)
    for slot in range(plan.num_slots):
        cell = plan.task(slot, 0)
        if cell is not None:
            _forward(first, (("session", cell),))
    first.finish_request("session")
    continuation = NoisyKVState(cache)
    table = cache.noisy.policy("session").block_ids
    following = replace(initial, chunk_base=1)
    prior = expected_prior_cells(following)
    next_plan = build_cell_plan(following, prior_history=prior)
    continuation.begin_request("session", next_plan, chunk_tokens=4, persist=True)
    with pytest.raises(RuntimeError, match="another state"):
        first.end_request("session")
    with pytest.raises(RuntimeError, match="Finish"):
        first.release_history("session")
    with pytest.raises(RuntimeError, match="already has an active"):
        first.begin_request("session", next_plan, chunk_tokens=4)
    for slot in range(next_plan.num_slots):
        cell = next_plan.task(slot, 0)
        if cell is not None:
            _forward(continuation, (("session", cell),))
    continuation.finish_request("session")
    assert cache.noisy.policy("session").block_ids == table
    assert cache.cache_manager.histories["session"] is continuation
    with pytest.raises(RuntimeError, match="another state"):
        first.release_history("session")
    cache.cache_manager.release_history("session")
    assert not cache.cache_manager.sequences and not cache.cache_manager.histories


@pytest.mark.parametrize("length", [-4, 0, 3, 16])
def test_noisy_invalid_lengths_do_not_admit_owner(length):
    cache = _cache(max_chunk_tokens=12)
    state = NoisyKVState(cache)
    with pytest.raises(ValueError, match="chunk_tokens"):
        state.begin_request("owner", _history_plan(), chunk_tokens=length)
    assert not cache.cache_manager.active_histories and not cache.cache_manager.sequences


def test_noisy_history_release_owns_active_state_cleanup():
    cache = _cache()
    state = NoisyKVState(cache)
    plan = _history_plan()
    state.begin_request("session", plan, chunk_tokens=4, persist=True)
    cell = next(plan_cell for plan_cell in (plan.task(0, 0),) if plan_cell is not None)
    # A real prepared allocation makes the public cache operation observable.
    state.prepare((("session", cell),))
    cache.cache_manager.release_history("session")
    assert "session" not in cache.cache_manager.active_histories
    assert "session" not in cache.cache_manager.sequences

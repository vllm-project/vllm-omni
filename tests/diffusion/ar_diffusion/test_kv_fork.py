# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for copy-on-write session fork over the AR-Diffusion KV cache.

Exercised against the installed vLLM KV stack on CPU (both block bookkeeping
and CPU-backed pool tensors), plus an optional GPU write-isolation check.
"""

from collections import OrderedDict

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.experimental.ar_diffusion.capability import (
    ARDiffusionKVBranchSpec,
    ARDiffusionSegmentedKVSpec,
)
from vllm_omni.experimental.ar_diffusion.kv_cache import ARDiffusionKVCache, ARDiffusionKVConfig
from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState
from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

BRANCHES = (
    ARDiffusionKVBranchSpec("positive", 0),
    ARDiffusionKVBranchSpec("negative", 1),
)
DIMS = dict(
    num_layers=2,
    num_kv_heads=4,
    head_size=64,
    dtype=torch.float16,
    block_size=16,
    kv_branches=BRANCHES,
    session_capacity=2,
)


def make_cache(
    *,
    chunk_size=16,
    window_chunks=4,
    sink_chunks=0,
    block_size=16,
    available_bytes=1 << 24,
    device=None,
    kv_branches=BRANCHES,
    session_capacity=2,
    cross_attention_lengths=None,
    segmented=None,
):
    cfg = ARDiffusionKVConfig(
        enable=True,
        chunk_size=chunk_size,
        window_chunks=window_chunks,
        sink_chunks=sink_chunks,
    )
    dims = {
        **DIMS,
        "block_size": block_size,
        "kv_branches": kv_branches,
        "session_capacity": session_capacity,
    }
    return ARDiffusionKVCache(
        cfg,
        max_model_len=4096,
        available_bytes=available_bytes,
        device=device,
        cross_attention_lengths=cross_attention_lengths,
        segmented=segmented,
        **dims,
    )


def run_chunks(kv, adapter, n):
    for _ in range(n):
        kv.allocate_chunk(adapter)
        kv.commit_chunk(adapter)


def write_filled_chunk(kv, adapter, fill: float):
    kv.allocate_chunk(adapter)
    slots = kv.chunk_write_slots(adapter)
    chunk_kv_shape = (1, kv.spec.chunk_size, kv.num_kv_heads, kv.head_size)
    for layer in range(kv.num_layers):
        k = torch.full(chunk_kv_shape, fill, dtype=kv.dtype, device=kv.device)
        v = torch.full(chunk_kv_shape, -fill, dtype=kv.dtype, device=kv.device)
        kv.write_chunk_kv(layer, k, v, adapter)
    kv.commit_chunk(adapter)
    return slots


def resident(kv, adapter):
    return kv.window_block_ids(adapter)


@pytest.mark.cpu
class TestForkAtLastCommit:
    def test_fork_shares_blocks_without_allocation(self):
        kv = make_cache()
        parent = kv.begin_request("parent")
        run_chunks(kv, parent, 3)
        free_before = kv.manager.block_pool.get_num_free_blocks()

        child = kv.fork_at_last_commit(parent, "child")

        # Zero new blocks consumed: the fork is a table copy plus refcounts.
        assert kv.manager.block_pool.get_num_free_blocks() == free_before
        assert resident(kv, child) == resident(kv, parent)
        assert child.num_computed_tokens == parent.num_computed_tokens
        assert child.absolute_num_computed_tokens == parent.absolute_num_computed_tokens
        assert child.completed_chunks == parent.completed_chunks
        assert child.compacted_tokens == parent.compacted_tokens

    def test_fork_empty_parent_before_first_chunk(self):
        kv = make_cache()
        parent = kv.begin_request("parent")
        free_before = kv.manager.block_pool.get_num_free_blocks()

        child = kv.fork_at_last_commit(parent, "child")
        assert kv.manager.block_pool.get_num_free_blocks() == free_before
        assert resident(kv, child) == []
        assert child.completed_chunks == 0

        run_chunks(kv, child, 1)
        run_chunks(kv, parent, 1)
        assert set(resident(kv, child)).isdisjoint(set(resident(kv, parent)))

        kv.end_request(parent)
        kv.end_request(child)
        assert kv.manager.block_pool.get_num_free_blocks() == free_before

    def test_post_fork_divergence_is_isolated(self):
        kv = make_cache()
        parent = kv.begin_request("parent")
        run_chunks(kv, parent, 2)
        child = kv.fork_at_last_commit(parent, "child")

        shared = set(resident(kv, parent))
        run_chunks(kv, child, 1)
        run_chunks(kv, parent, 1)

        parent_new = set(resident(kv, parent)) - shared
        child_new = set(resident(kv, child)) - shared
        # Each branch appended fresh physical blocks, and they do not collide.
        assert parent_new and child_new
        assert parent_new.isdisjoint(child_new)

    def test_shared_blocks_survive_parent_free(self):
        kv = make_cache()
        parent = kv.begin_request("parent")
        run_chunks(kv, parent, 2)
        child = kv.fork_at_last_commit(parent, "child")
        shared = resident(kv, child)

        kv.end_request(parent)
        # The child still resolves the shared history blocks.
        assert resident(kv, child) == shared

        # Allocating a fresh session must not hand out the child's blocks.
        other = kv.begin_request("other")
        run_chunks(kv, other, 2)
        assert set(resident(kv, other)).isdisjoint(set(shared))

    def test_refcounts_balance_after_both_free(self):
        kv = make_cache()
        free_at_start = kv.manager.block_pool.get_num_free_blocks()
        parent = kv.begin_request("parent")
        run_chunks(kv, parent, 3)
        child = kv.fork_at_last_commit(parent, "child")
        run_chunks(kv, child, 1)

        kv.end_request(parent)
        kv.end_request(child)
        assert kv.manager.block_pool.get_num_free_blocks() == free_at_start

    def test_fork_mid_chunk_is_rejected(self):
        kv = make_cache()
        parent = kv.begin_request("parent")
        run_chunks(kv, parent, 1)
        kv.allocate_chunk(parent)  # in-flight, not committed
        with pytest.raises(RuntimeError, match="chunk-commit boundary"):
            kv.fork_at_last_commit(parent, "child")

    def test_fork_mid_chunk_rejected_even_when_fitting_in_partial_block(self):
        # chunk_size=8 inside block_size=16: second chunk allocates 0 new blocks,
        # so _uncommitted_chunk_tokens must still catch the uncommitted chunk.
        kv = make_cache(chunk_size=8, block_size=16, window_chunks=4)
        parent = kv.begin_request("parent")
        run_chunks(kv, parent, 1)
        kv.allocate_chunk(parent)
        with pytest.raises(RuntimeError, match="chunk-commit boundary"):
            kv.fork_at_last_commit(parent, "child")

    def test_fork_rejects_duplicate_and_unknown_ids(self):
        kv = make_cache()
        parent = kv.begin_request("parent")
        run_chunks(kv, parent, 1)
        kv.fork_at_last_commit(parent, "child")
        with pytest.raises(ValueError, match="already exists"):
            kv.fork_at_last_commit(parent, "child")

        stale = kv.begin_request("stale")
        kv.end_request(stale)
        with pytest.raises(RuntimeError, match="no matching active adapter"):
            kv.fork_at_last_commit(stale, "child2")

    @pytest.mark.parametrize("sink_chunks", [0, 1])
    def test_fork_after_window_eviction_and_compaction(self, sink_chunks):
        # Roll past the window so old blocks are evicted and compacted;
        # child must inherit compacted_tokens and diverge cleanly without
        # disturbing the parent's block table or token counts.
        kv = make_cache(window_chunks=2, sink_chunks=sink_chunks, device=torch.device("cpu"))
        free_at_start = kv.manager.block_pool.get_num_free_blocks()
        parent = kv.begin_request("parent")
        for i in range(6):
            write_filled_chunk(kv, parent, fill=float(i + 1))

        assert parent.compacted_tokens > 0
        child = kv.fork_at_last_commit(parent, "child")
        assert child.compacted_tokens == parent.compacted_tokens
        assert child.num_computed_tokens == parent.num_computed_tokens
        assert child.absolute_num_computed_tokens == parent.absolute_num_computed_tokens
        assert resident(kv, child) == resident(kv, parent)

        parent_blocks = list(resident(kv, parent))
        parent_kv_before = [
            (kv.key_cache(layer)[parent_blocks].clone(), kv.value_cache(layer)[parent_blocks].clone())
            for layer in range(kv.num_layers)
        ]

        # Child rolls forward and triggers further eviction + compaction.
        write_filled_chunk(kv, child, fill=99.0)
        write_filled_chunk(kv, child, fill=100.0)
        assert child.compacted_tokens > parent.compacted_tokens
        assert resident(kv, parent) == parent_blocks
        for layer, (k0, v0) in enumerate(parent_kv_before):
            assert torch.equal(kv.key_cache(layer)[parent_blocks], k0)
            assert torch.equal(kv.value_cache(layer)[parent_blocks], v0)

        kv.end_request(parent)
        kv.end_request(child)
        assert kv.manager.block_pool.get_num_free_blocks() == free_at_start

    def test_partial_tail_block_is_isolated_on_non_aligned_chunk_geometry(self):
        # chunk_size=24 with block_size=16 leaves 8 written tokens and 8 free
        # slots in the tail block after chunk 0 (same geometry class as 1560 % 16 == 8).
        kv = make_cache(chunk_size=24, block_size=16, window_chunks=4, device=torch.device("cpu"))
        free_at_start = kv.manager.block_pool.get_num_free_blocks()
        parent = kv.begin_request("parent")
        parent_slots_0 = write_filled_chunk(kv, parent, fill=3.0)
        assert parent.num_computed_tokens == 24
        parent_blocks_0 = resident(kv, parent)
        assert len(parent_blocks_0) == 2  # 1 full prefix block + 1 half-filled tail block

        free_before_fork = kv.manager.block_pool.get_num_free_blocks()
        child = kv.fork_at_last_commit(parent, "child")
        # Only 1 block allocated for the private partial tail; full prefix block is shared.
        assert kv.manager.block_pool.get_num_free_blocks() == free_before_fork - 1
        child_blocks_0 = resident(kv, child)
        assert child_blocks_0[0] == parent_blocks_0[0]
        assert child_blocks_0[1] != parent_blocks_0[1]

        # Copied prefix inside child's private tail block matches parent's committed values.
        for layer in range(kv.num_layers):
            assert torch.equal(kv.key_cache(layer)[child_blocks_0[1], :8], kv.key_cache(layer)[parent_blocks_0[1], :8])
            assert torch.equal(
                kv.value_cache(layer)[child_blocks_0[1], :8], kv.value_cache(layer)[parent_blocks_0[1], :8]
            )

        # Diverge both parent and child: both write into positions [24, 48), which
        # start at offset 8 of their respective tail blocks. Neither may corrupt the other.
        child_slots_1 = write_filled_chunk(kv, child, fill=11.0)
        parent_slots_1 = write_filled_chunk(kv, parent, fill=22.0)

        for layer in range(kv.num_layers):
            assert torch.all(kv._k_pools[layer][parent_slots_0] == 3.0)
            assert torch.all(kv._k_pools[layer][child_slots_1] == 11.0)
            assert torch.all(kv._v_pools[layer][child_slots_1] == -11.0)
            assert torch.all(kv._k_pools[layer][parent_slots_1] == 22.0)
            assert torch.all(kv._v_pools[layer][parent_slots_1] == -22.0)

        kv.end_request(parent)
        kv.end_request(child)
        assert kv.manager.block_pool.get_num_free_blocks() == free_at_start

    def test_fork_with_prefill_prefix_isolates_tail(self):
        # prefill_prefix_tokens=8 with chunk_size=24 and block_size=16 leaves
        # 56 committed tokens after 2 chunks (3 full blocks + 8 tokens in tail block).
        kv = make_cache(chunk_size=24, block_size=16, window_chunks=4, device=torch.device("cpu"))
        free_at_start = kv.manager.block_pool.get_num_free_blocks()
        parent = kv.begin_request("parent", prefill_prefix_tokens=8)
        write_filled_chunk(kv, parent, fill=2.0)
        write_filled_chunk(kv, parent, fill=4.0)
        assert parent.num_computed_tokens == 56
        parent_blocks = resident(kv, parent)
        assert len(parent_blocks) == 4

        free_before_fork = kv.manager.block_pool.get_num_free_blocks()
        child = kv.fork_at_last_commit(parent, "child")
        assert child._prefill == 8
        assert child.num_computed_tokens == parent.num_computed_tokens
        assert child.absolute_num_computed_tokens == parent.absolute_num_computed_tokens
        assert kv.manager.block_pool.get_num_free_blocks() == free_before_fork - 1
        child_blocks = resident(kv, child)
        assert child_blocks[:3] == parent_blocks[:3]
        assert child_blocks[3] != parent_blocks[3]

        for layer in range(kv.num_layers):
            assert torch.equal(kv.key_cache(layer)[child_blocks[3], :8], kv.key_cache(layer)[parent_blocks[3], :8])
            assert torch.equal(kv.value_cache(layer)[child_blocks[3], :8], kv.value_cache(layer)[parent_blocks[3], :8])

        child_slots = write_filled_chunk(kv, child, fill=13.0)
        parent_slots = write_filled_chunk(kv, parent, fill=17.0)
        for layer in range(kv.num_layers):
            assert torch.all(kv._k_pools[layer][child_slots] == 13.0)
            assert torch.all(kv._k_pools[layer][parent_slots] == 17.0)

        kv.end_request(parent)
        kv.end_request(child)
        assert kv.manager.block_pool.get_num_free_blocks() == free_at_start

    def test_partial_tail_fork_raises_cleanly_when_pool_exhausted(self):
        kv = make_cache(chunk_size=24, block_size=16, window_chunks=4, device=torch.device("cpu"))
        parent = kv.begin_request("parent")
        write_filled_chunk(kv, parent, fill=1.0)
        # Drain remaining free blocks so private tail allocation fails.
        drained = kv.manager.block_pool.get_new_blocks(kv.manager.block_pool.get_num_free_blocks())
        try:
            with pytest.raises(RuntimeError, match="exhausted"):
                kv.fork_at_last_commit(parent, "child")
            assert "child" not in kv._adapters
        finally:
            kv.manager.block_pool.free_blocks(drained)
            kv.end_request(parent)

    def test_multi_branch_fanout(self):
        # RL-style: N branches from one state, each rolled independently.
        kv = make_cache(available_bytes=1 << 26)
        parent = kv.begin_request("parent")
        run_chunks(kv, parent, 2)
        free_before = kv.manager.block_pool.get_num_free_blocks()
        branches = [kv.fork_at_last_commit(parent, f"b{i}") for i in range(4)]
        assert kv.manager.block_pool.get_num_free_blocks() == free_before

        for branch in branches:
            run_chunks(kv, branch, 1)
        tails = [set(resident(kv, b)) - set(resident(kv, parent)) for b in branches]
        for i in range(len(tails)):
            for j in range(i + 1, len(tails)):
                assert tails[i].isdisjoint(tails[j])

    def test_fork_rejects_segmented_kv_cache(self):
        segmented = ARDiffusionSegmentedKVSpec(
            block_size=16,
            initial_staging_tokens=96,
            max_retained_tokens=64,
            max_pending_tokens=32,
            max_retained_segments=2,
            max_pending_segments=1,
        )
        kv = make_cache(segmented=segmented)
        seg = kv.begin_segment("seg-0", 16)
        with pytest.raises(RuntimeError, match="segmented"):
            kv.fork_at_last_commit(seg, "seg-child")
        kv.end_request(seg)


def _assert_write_isolation(device: torch.device) -> None:
    kv = make_cache(chunk_size=16, window_chunks=4, device=device)

    parent = kv.begin_request("parent")
    parent_slots = [write_filled_chunk(kv, parent, fill=float(i + 1)) for i in range(2)]

    def read_bytes(slot_list):
        return [
            (kv._k_pools[layer][slots].clone(), kv._v_pools[layer][slots].clone())
            for layer in range(kv.num_layers)
            for slots in slot_list
        ]

    before = read_bytes(parent_slots)
    child = kv.fork_at_last_commit(parent, "child")

    assert kv.window_block_ids(child) == kv.window_block_ids(parent)

    write_filled_chunk(kv, child, fill=99.0)
    after = read_bytes(parent_slots)
    for (k0, v0), (k1, v1) in zip(before, after):
        assert torch.equal(k0, k1)
        assert torch.equal(v0, v1)

    child_prefix_before = read_bytes(parent_slots)
    write_filled_chunk(kv, parent, fill=77.0)
    child_prefix_after = read_bytes(parent_slots)
    for (k0, v0), (k1, v1) in zip(child_prefix_before, child_prefix_after):
        assert torch.equal(k0, k1)
        assert torch.equal(v0, v1)

    kv.end_request(parent)
    kv.end_request(child)


@pytest.mark.cpu
class TestForkWriteIsolationCPU:
    """Tensor-level check of the commit-once assumption on CPU-backed pools."""

    def test_child_divergence_does_not_touch_parent_bytes(self):
        _assert_write_isolation(torch.device("cpu"))


@hardware_test(res={"cuda": "L4"}, num_cards=1)
class TestForkWriteIsolationCUDA:
    """Device-level tensor isolation check for block-aligned and partial-tail forks."""

    def test_child_divergence_does_not_touch_parent_bytes_cuda(self):
        _assert_write_isolation(torch.device("cuda"))

    def test_partial_tail_block_copy_is_isolated_cuda(self):
        kv = make_cache(chunk_size=24, block_size=16, window_chunks=4, device=torch.device("cuda"))
        parent = kv.begin_request("parent")
        parent_slots_0 = write_filled_chunk(kv, parent, fill=3.0)
        child = kv.fork_at_last_commit(parent, "child")
        child_slots_1 = write_filled_chunk(kv, child, fill=11.0)
        parent_slots_1 = write_filled_chunk(kv, parent, fill=22.0)
        for layer in range(kv.num_layers):
            assert torch.all(kv._k_pools[layer][parent_slots_0] == 3.0)
            assert torch.all(kv._k_pools[layer][child_slots_1] == 11.0)
            assert torch.all(kv._k_pools[layer][parent_slots_1] == 22.0)
        kv.end_request(parent)
        kv.end_request(child)


@pytest.mark.cpu
class TestSessionFork:
    def test_forks_all_configured_kv_branches_and_pins_child(self):
        kv = make_cache()
        free_at_start = kv.manager.block_pool.get_num_free_blocks()
        adapters = {
            "positive": kv.begin_request("ar::s0::positive"),
            "negative": kv.begin_request("ar::s0::negative"),
        }
        state = ARDiffusionKVState(kv, "s0", adapters, num_layers=2)
        for branch in ("positive", "negative"):
            run_chunks(kv, state.adapter(branch), 2)
        state._committed = {"positive": 32, "negative": 32}

        child = state.fork("s0-b0")
        assert child.session_id == "s0-b0"
        assert child.pinned is True
        assert state.pinned is False
        assert child._committed == {"positive": 32, "negative": 32}
        for branch in ("positive", "negative"):
            assert resident(kv, child.adapter(branch)) == resident(kv, state.adapter(branch))

        unpinned_child = state.fork("s0-b1", pinned=False)
        assert unpinned_child.pinned is False

        child.close()
        unpinned_child.close()
        state.close()
        assert kv.manager.block_pool.get_num_free_blocks() == free_at_start

    def test_fork_isolates_per_session_cross_attention(self):
        kv = make_cache(
            device=torch.device("cpu"),
            cross_attention_lengths={"text": 4},
        )
        adapters = {
            "positive": kv.begin_request("ar::s0::positive"),
            "negative": kv.begin_request("ar::s0::negative"),
        }
        state = ARDiffusionKVState(kv, "s0", adapters, num_layers=2)
        run_chunks(kv, state.adapter("positive"), 1)
        run_chunks(kv, state.adapter("negative"), 1)

        k_in = torch.ones((1, 4, DIMS["num_kv_heads"], DIMS["head_size"]), dtype=DIMS["dtype"])
        v_in = torch.full_like(k_in, 2.0)
        state.populate_cross_attention("positive", "text", [(k_in, v_in), (k_in, v_in)])
        assert state.is_cross_attention_populated("positive", "text")

        child = state.fork("s0-b0")
        # Child gets an independent cross-attention scope; parent stays intact.
        assert state.is_cross_attention_populated("positive", "text")
        assert not child.is_cross_attention_populated("positive", "text")
        assert child.conditioning_kv.scope_token != state.conditioning_kv.scope_token

        # Closing child does not disturb parent's cross-attention cache.
        child.close()
        assert state.is_cross_attention_populated("positive", "text")
        state.close()

    def test_fork_rejects_pending_uncommitted_paged_context(self):
        kv = make_cache(device=torch.device("cpu"))
        adapters = {
            "positive": kv.begin_request("ar::s0::positive"),
            "negative": kv.begin_request("ar::s0::negative"),
        }
        state = ARDiffusionKVState(kv, "s0", adapters, num_layers=2)
        ctx = state.prepare_paged_context("positive", seq_len=16, commit_current=True)[0].forward_ctx
        ctx.ensure_video_slots(torch.device("cpu"))
        with pytest.raises(RuntimeError, match="cannot fork mid-chunk"):
            state.fork("s0-b0")
        state.commit_paged_context("positive")
        child = state.fork("s0-b0")
        child.close()
        state.close()

    def test_partial_fork_failure_rolls_back(self):
        kv = make_cache()
        adapters = {
            "positive": kv.begin_request("pos"),
            "negative": kv.begin_request("neg"),
        }
        state = ARDiffusionKVState(kv, "s0", adapters, num_layers=2)
        run_chunks(kv, state.adapter("positive"), 1)
        run_chunks(kv, state.adapter("negative"), 1)
        # Occupy the negative child id to force failure after positive forks.
        blocker = kv.begin_request("neg.b0")
        run_chunks(kv, blocker, 1)

        free_before = kv.manager.block_pool.get_num_free_blocks()
        with pytest.raises(ValueError, match="already exists"):
            state.fork("s0-b0", {"positive": "pos.b0", "negative": "neg.b0"})
        # The half-made positive fork was released; no leaked references.
        assert kv.manager.block_pool.get_num_free_blocks() == free_before
        assert "pos.b0" not in kv._adapters

        kv.end_request(blocker)
        state.close()

    def test_fork_rejects_closed_or_invalid_arguments(self):
        kv = make_cache()
        adapters = {
            "positive": kv.begin_request("pos"),
            "negative": kv.begin_request("neg"),
        }
        state = ARDiffusionKVState(kv, "s0", adapters, num_layers=2)
        with pytest.raises(ValueError, match="must differ"):
            state.fork("s0")
        with pytest.raises(ValueError, match="must match"):
            state.fork("s1", {"positive": "pos.b0"})
        state.close()
        with pytest.raises(RuntimeError, match="is closed"):
            state.fork("s1")


@pytest.mark.cpu
class TestRunnerPinnedEviction:
    def test_lru_eviction_skips_pinned_forked_sessions(self):
        kv = make_cache(session_capacity=2)
        runner = object.__new__(ARDiffusionModelRunner)
        runner.kv_cache = kv
        runner.noisy_kv_cache = None
        runner._ar_diffusion_capability = None
        runner._ar_diffusion_kv_cache_spec = type("Spec", (), {"kv_branches": BRANCHES, "num_layers": 2})()
        runner._sessions = OrderedDict()
        runner._session_capacity = 2

        parent = runner._get_or_create_session("s0")
        for branch in ("positive", "negative"):
            run_chunks(kv, parent.adapter(branch), 1)

        # Register a pinned forked child as the oldest session in LRU order.
        child = parent.fork("s0-fork")
        assert child.pinned is True
        runner._sessions["s0-fork"] = child
        runner._sessions.move_to_end("s0-fork", last=False)

        # Admitting a third session must evict unpinned "s0", keeping pinned "s0-fork".
        s1 = runner._get_or_create_session("s1")
        assert "s0-fork" in runner._sessions
        assert "s0" not in runner._sessions
        assert s1.session_id == "s1"

        # If every resident session is pinned, admitting another raises instead of evicting.
        s1.pinned = True
        with pytest.raises(RuntimeError, match="all resident sessions are pinned"):
            runner._get_or_create_session("s2")

        # Unpinning allows normal LRU eviction again.
        child.pinned = False
        s2 = runner._get_or_create_session("s2")
        assert "s0-fork" not in runner._sessions
        assert s2.session_id == "s2"

        for sid in list(runner._sessions):
            runner._release_session(sid, reset_model=False, reason="cleanup")

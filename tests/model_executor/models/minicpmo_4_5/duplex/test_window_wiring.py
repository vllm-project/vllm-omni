# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests covering the Scheduler, Worker, and Batch Wiring for MiniCPM-o 4.5 duplex KV window.

Covers:
1. Block-table in-place compaction on the Worker side without row moves.
2. rotate_cached_keys numeric identity with attention dot products.
3. Multi-request concurrency / batched execution:
   - Request 0: triggers window trim with delta=16
   - Request 1: normal decode (untouched)
   - Request 2: triggers window trim with delta=32
4. Scheduler-side watermark detection and reanchor plan attachment without full re-prefill.
5. KV-cache dispatch: an installed ``Attention`` layer reports the duplex spec and manager
   through the hook vLLM actually calls.
"""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    MiniCPMO45Stage0DuplexRuntime,
    _MiniCPMO45Stage0SessionState,
    _MiniCPMO45WindowUnit,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import (
    DUPLEX_WINDOW_BLOCK_SIZE,
    MiniCPMO45DuplexWindowManager,
    MiniCPMO45DuplexWindowSpec,
    MiniCPMO45DuplexWorkerHelper,
    MiniCPMO45SchedulerWindowPolicy,
    assert_uniform_position_shift,
    duplex_window_geometry,
    install_duplex_window_layers,
    rotate_cached_keys,
    rotate_keys,
    validate_duplex_window_install,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_plan import (
    PositionReanchor,
    plan_position_reanchor,
    prepare_stage0_window,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

BLOCK_SIZE = DUPLEX_WINDOW_BLOCK_SIZE  # 16
HEAD_DIM = 128
NUM_KV_HEADS = 8


def _get_inv_freq(head_dim: int = HEAD_DIM, base: float = 1000000.0) -> torch.Tensor:
    return 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))


def _forward_rope(x_raw: torch.Tensor, pos: int, inv_freq: torch.Tensor) -> torch.Tensor:
    half = x_raw.shape[-1] // 2
    angle = float(pos) * inv_freq.to(device=x_raw.device, dtype=torch.float32)
    cos = torch.cos(angle).to(dtype=x_raw.dtype).unsqueeze(0).unsqueeze(1)
    sin = torch.sin(angle).to(dtype=x_raw.dtype).unsqueeze(0).unsqueeze(1)
    x1, x2 = x_raw[..., :half], x_raw[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def test_rotate_cached_keys_attention_equivalence():
    """Verify that rotated cached keys and attention scores match ground-truth forward RoPE."""
    inv_freq = _get_inv_freq()
    delta = 16
    moved_from = 32
    sink_blocks = 1  # 16 tokens sink (block 0), 16 tokens gap (block 1), retained tail from pos 32 (block 2..)
    plan = PositionReanchor(delta=delta, moved_from=moved_from, sink_blocks=sink_blocks)

    # Initial physical blocks: [0, 1, 2, 3]. Gap is block 1.
    # Compacted block table after trim: [0, 2, 3]
    compacted_blocks = [0, 2, 3]
    num_tokens = 64
    positions = torch.arange(moved_from, num_tokens, dtype=torch.long)

    torch.manual_seed(42)
    # Generate raw unrotated key features
    raw_keys = torch.randn(num_tokens, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float32)

    # Populate cache by applying ground-truth forward RoPE at original positions:
    # Block 0: 0..15, Block 1: 16..31 (gap), Block 2: 32..47, Block 3: 48..63
    k_pool = torch.zeros(4, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float32)
    for p in range(num_tokens):
        b = p // BLOCK_SIZE
        o = p % BLOCK_SIZE
        k_pool[b, o] = _forward_rope(raw_keys[p : p + 1], p, inv_freq).squeeze(0)

    # Rotate retained tail in place
    touched = rotate_cached_keys(
        k_pool,
        block_ids=compacted_blocks,
        positions=positions,
        plan=plan,
        inv_freq=inv_freq,
    )
    assert touched == len(positions)

    # Ground-truth comparison:
    # In compacted table, token p is re-indexed to logical pos new_p = p - delta.
    # Its physical slot is compacted_blocks[new_p // BLOCK_SIZE] at new_p % BLOCK_SIZE.
    # The rotated cached key MUST equal computing forward RoPE directly at pos new_p!
    for p in range(moved_from, num_tokens):
        new_p = p - delta
        phys_b = compacted_blocks[new_p // BLOCK_SIZE]
        o = new_p % BLOCK_SIZE
        rotated_k = k_pool[phys_b, o]
        gt_k = _forward_rope(raw_keys[p : p + 1], new_p, inv_freq).squeeze(0)
        assert torch.allclose(rotated_k, gt_k, atol=1e-5)

    # Attention score check with a query at step Q
    q_raw = torch.randn(1, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float32)
    q_pos = 80
    q = _forward_rope(q_raw, q_pos, inv_freq).squeeze(0)

    for p in range(moved_from, num_tokens):
        new_p = p - delta
        phys_b = compacted_blocks[new_p // BLOCK_SIZE]
        o = new_p % BLOCK_SIZE
        rotated_k = k_pool[phys_b, o]
        score_rotated = (q * rotated_k).sum()
        gt_k = _forward_rope(raw_keys[p : p + 1], new_p, inv_freq).squeeze(0)
        score_gt = (q * gt_k).sum()
        assert torch.allclose(score_rotated, score_gt, atol=1e-5)


def test_rotate_keys_precision_ground_truth_bf16():
    """Verify that rotate_keys in bfloat16 at large delta matches ground truth forward RoPE.

    In bfloat16, values in [1024, 2048] have ULP = 8. At delta = 6000 (standard Stage-0
    sliding window size), computing angles in bfloat16 introduces ~4-5.7 rad quantization
    error, scrambling trigonometric values. Computing in float32 and casting back ensures
    numerical fidelity (<0.05 max error vs >2.0 for buggy bfloat16).
    """
    inv_freq = _get_inv_freq()
    torch.manual_seed(42)
    tokens, heads = 16, 8
    x_raw = torch.randn(tokens, heads, HEAD_DIM, dtype=torch.bfloat16)

    p_old = 7000
    delta = 6000
    p_new = p_old - delta

    k_old = _forward_rope(x_raw, p_old, inv_freq)
    k_gt = _forward_rope(x_raw, p_new, inv_freq)

    # Fixed rotate_keys (fp32 trig):
    k_rotated = rotate_keys(k_old, delta, inv_freq)
    err = (k_rotated.float() - k_gt.float()).abs().max().item()
    assert err < 0.05, f"Expected precision < 0.05, got {err}"

    # Verify that the buggy calculation (angle in bf16 before cos/sin) fails drastically:
    half = HEAD_DIM // 2
    angle_buggy = (int(delta) * inv_freq).to(dtype=torch.bfloat16)
    cos_buggy = torch.cos(angle_buggy).unsqueeze(0).unsqueeze(1)
    sin_buggy = torch.sin(angle_buggy).unsqueeze(0).unsqueeze(1)
    k1, k2 = k_old[..., :half], k_old[..., half:]
    k_buggy = torch.cat([k1 * cos_buggy + k2 * sin_buggy, k2 * cos_buggy - k1 * sin_buggy], dim=-1)
    err_buggy = (k_buggy.float() - k_gt.float()).abs().max().item()
    assert err_buggy > 2.0, f"Buggy bf16 angle calculation should exhibit >2.0 error, got {err_buggy}"


def test_batched_concurrency_isolation():
    """Verify that in a batch of multiple concurrent requests:
    - Request 0 triggers trim (delta=16)
    - Request 1 is normal decode (untouched)
    - Request 2 triggers trim with different delta=32
    Non-triggering requests are completely unaffected.
    """
    inv_freq = _get_inv_freq()
    num_blocks = 20
    torch.manual_seed(123)
    k_pool = torch.randn(num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float32)
    k_pool_snapshot = k_pool.clone()

    # Request 0: blocks [0, 1, 2, 3], needs delta=16, moved_from=32, sink_blocks=1
    # Gap is block 1. Compacted table after trim is [0, 2, 3].
    plan_0 = PositionReanchor(delta=16, moved_from=32, sink_blocks=1)
    req0_blocks_compacted = [0, 2, 3]
    req0_positions = torch.arange(32, 64, dtype=torch.long)

    # Request 1: blocks [4, 5, 6, 7], normal decode, NO trim
    req1_blocks = [4, 5, 6, 7]

    # Request 2: blocks [8, 9, 10, 11, 12], needs delta=32, moved_from=48, sink_blocks=1
    # Gap is blocks [9, 10]. Compacted table after trim is [8, 11, 12].
    plan_2 = PositionReanchor(delta=32, moved_from=48, sink_blocks=1)
    req2_blocks_compacted = [8, 11, 12]
    req2_positions = torch.arange(48, 80, dtype=torch.long)

    # Execute Re-RoPE for the batch
    reanchor_batch = {
        0: (req0_blocks_compacted, req0_positions, plan_0),
        2: (req2_blocks_compacted, req2_positions, plan_2),
    }

    for req_idx, (b_ids, pos, plan) in reanchor_batch.items():
        rotate_cached_keys(
            k_pool,
            block_ids=b_ids,
            positions=pos,
            plan=plan,
            inv_freq=inv_freq,
        )

    # ASSERTION 1: Request 1's physical blocks [4, 5, 6, 7] are 100% UNTOUCHED
    for b in req1_blocks:
        assert torch.equal(k_pool[b], k_pool_snapshot[b]), f"Block {b} of Request 1 was corrupted!"

    # ASSERTION 2: Request 0's sink block [0] is UNTOUCHED
    assert torch.equal(k_pool[0], k_pool_snapshot[0]), "Request 0 sink block was corrupted!"

    # ASSERTION 3: Request 0's tail blocks [2, 3] are rotated by delta=16
    for b in [2, 3]:
        expected = rotate_keys(k_pool_snapshot[b], 16, inv_freq)
        assert torch.allclose(k_pool[b], expected, atol=1e-6)

    # ASSERTION 4: Request 2's sink block [8] is UNTOUCHED
    assert torch.equal(k_pool[8], k_pool_snapshot[8]), "Request 2 sink block was corrupted!"

    # ASSERTION 5: Request 2's tail blocks [11, 12] are rotated by delta=32
    for b in [11, 12]:
        expected = rotate_keys(k_pool_snapshot[b], 32, inv_freq)
        assert torch.allclose(k_pool[b], expected, atol=1e-6)


def test_scheduler_reanchor_planning_and_no_full_reprefill():
    """Verify that Scheduler triggers reanchor without replacing the session prompt."""
    geometry = duplex_window_geometry(
        prefix_tokens=96,
        window_tokens=6000,
        block_size=16,
        max_model_len=40960,
        high_watermark_tokens=8000,
    )

    # Below high watermark (96 + 8000 = 8096): no reanchor
    plan = plan_position_reanchor(geometry, computed_tokens=7900, pending_tokens=12)
    assert plan is None

    # Crossing watermark: 8090 + 12 = 8102 > 8096
    # Target is prefix(96) + window(6000) = 6096
    target = geometry.prefix_tokens + geometry.window_tokens
    plan = plan_position_reanchor(geometry, computed_tokens=8090, pending_tokens=12)
    assert plan is not None
    assert plan.delta % BLOCK_SIZE == 0
    assert plan.delta > 0
    # Retained sequence stays within target budget
    retained = (8090 + 12) - plan.delta
    assert target - BLOCK_SIZE < retained <= target
    # Total retained equals sink_end + retained tail
    assert (8090 + 12) - plan.delta == plan.sink_end + ((8090 + 12) - plan.moved_from)


def test_scheduler_worker_end_to_end_state_agreement():
    """Verify production update path: append -> scheduler compaction -> worker state update -> agreement."""
    inv_freq = _get_inv_freq()
    num_blocks = 10
    k_pool = torch.randn(num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float32)
    k_pool_orig = k_pool.clone()

    # Initial session prompt: 64 tokens, 4 blocks [0, 1, 2, 3]
    # Prefix: 16 tokens (block 0), gap: 16 tokens (block 1, delta=16), tail: 32 tokens (blocks 2, 3)
    prompt_ids = list(range(100, 164))
    session = SimpleNamespace(
        request_id="req-1",
        prompt_token_ids=list(prompt_ids),
        _all_token_ids=list(prompt_ids),
        num_prompt_tokens=64,
        num_computed_tokens=64,
    )

    class _MockDuplexManager(MiniCPMO45DuplexWindowManager):
        def __init__(self):
            self.enable_caching = False
            self.blocks = [0, 1, 2, 3]
            self.req_to_blocks = {"req-1": self.blocks}
            self.block_size = BLOCK_SIZE
            self._null_block = -1

        def compact_request_blocks(self, request_id: str, *, sink_blocks: int, num_blocks: int) -> int:
            del self.blocks[sink_blocks : sink_blocks + num_blocks]
            return num_blocks * BLOCK_SIZE

        def reanchor_block_table(self, request_id: str, plan: PositionReanchor) -> int:
            return self.compact_request_blocks(
                request_id,
                sink_blocks=plan.sink_blocks,
                num_blocks=plan.delta // BLOCK_SIZE,
            )

    duplex_mgr = _MockDuplexManager()
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE),
        model_config=SimpleNamespace(max_model_len=40960),
        kv_cache_manager=SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[duplex_mgr])),
    )

    # 1. Update arrives: 1 token append, triggering window trim
    update = SimpleNamespace(
        prompt_token_ids=[999],
        model_intermediate_buffer={
            "duplex": {
                "data_plane": True,
                "runtime_config": {
                    "duplex_window_prefix_tokens": 16,
                    "duplex_window_config": {
                        "sliding_window_mode": "basic",
                        "basic_window_high_tokens": 64,  # Total watermark trigger at 64 tokens (< 64+1=65)
                        "basic_window_low_tokens": 64,  # Target total is 64 tokens (drop_needed=1 -> delta=16)
                    },
                },
            }
        },
    )

    plan = MiniCPMO45SchedulerWindowPolicy.apply_session_window(scheduler, session, update)
    assert plan is not None
    assert plan.delta == 16
    assert plan.moved_from == 32
    assert plan.sink_blocks == 1

    # Scheduler compacted session state:
    # 64 tokens -> trimmed middle gap [16:32] -> 48 tokens surviving
    assert len(session.prompt_token_ids) == 48
    assert len(session._all_token_ids) == 48
    assert session.prompt_token_ids == prompt_ids[:16] + prompt_ids[32:]
    assert session._all_token_ids == prompt_ids[:16] + prompt_ids[32:]
    assert session.num_computed_tokens == 48
    assert session.num_prompt_tokens == 48
    assert duplex_mgr.blocks == [0, 2, 3]

    # Subsequent append from upstream _update_request_as_session adds the 1 pending token:
    session.prompt_token_ids.extend(update.prompt_token_ids)
    session._all_token_ids.extend(update.prompt_token_ids)
    session.num_prompt_tokens = len(session.prompt_token_ids)
    # Both token histories are now consistent with length 49!
    assert len(session.prompt_token_ids) == 49
    assert len(session._all_token_ids) == 49

    # 2. Worker state update via production path:
    # Scheduler provides post-compaction block IDs [0, 2, 3] and computed count 48
    table_np = np.zeros((2, 16), dtype=np.int32)
    table_np[0, :3] = [0, 2, 3]
    num_blocks_per_row = np.array([3, 0], dtype=np.int32)

    class _MockBlockTable:
        def __init__(self):
            self.block_table = SimpleNamespace(np=table_np)
            self.num_blocks_per_row = num_blocks_per_row

    class _MockRunner:
        def __init__(self):
            self.device = torch.device("cpu")
            self.cache_config = SimpleNamespace(block_size=BLOCK_SIZE)
            self.model_config = SimpleNamespace(
                get_head_size=lambda: HEAD_DIM,
                hf_config=SimpleNamespace(rope_theta=1000000.0),
            )
            self._duplex_inv_freq = inv_freq
            self.kv_caches = [k_pool]
            self.requests = {
                "req-1": SimpleNamespace(
                    block_ids=([0, 2, 3],),  # Production grouped tuple layout
                    num_computed_tokens=48,
                    mrope_positions=None,
                )
            }
            self.input_batch = SimpleNamespace(
                num_reqs=1,
                req_ids=["req-1"],
                block_table=_MockBlockTable(),
                num_computed_tokens_cpu=np.array([48], dtype=np.int32),
            )
            self.model_intermediate_buffer = {
                "req-1": update.model_intermediate_buffer,
            }

    runner = _MockRunner()
    # Execute worker helper
    MiniCPMO45DuplexWorkerHelper.maybe_apply_reanchor(runner)

    # 3. Assertions: Both sides strictly agree on computed counts and block IDs!
    assert runner.input_batch.num_computed_tokens_cpu[0] == 48, "Worker must NOT decrement computed tokens twice!"
    assert session.num_computed_tokens == runner.input_batch.num_computed_tokens_cpu[0] == 48
    bt = runner.input_batch.block_table
    assert bt.num_blocks_per_row[0] == 3, "Worker must NOT delete blocks twice!"
    assert list(bt.block_table.np[0, :3]) == [0, 2, 3]
    assert duplex_mgr.blocks == list(bt.block_table.np[0, :3]) == [0, 2, 3]

    # Verify KV cache rotation: sink block 0 untouched, blocks 2 and 3 rotated
    assert torch.equal(k_pool[0], k_pool_orig[0])
    for b in [2, 3]:
        expected = rotate_keys(k_pool_orig[b], 16, inv_freq)
        assert torch.allclose(k_pool[b], expected, atol=1e-6)


def test_differing_prefix_lengths_dynamic_sink():
    """Verify that differing instruction / reference audio prefix lengths work without spec mismatch."""
    # Prefix length 112 tokens = 7 blocks (differs from standard 96 tokens = 6 blocks)
    prefix_tokens = 112
    sink_blocks = 7
    blocks = [100 + i for i in range(12)]

    class _MockSpec:
        chunk_size = BLOCK_SIZE
        sink_chunks = 6  # Static spec default is 6, while session has 7

    manager = MiniCPMO45DuplexWindowManager.__new__(MiniCPMO45DuplexWindowManager)
    manager.block_size = BLOCK_SIZE
    manager.enable_caching = False
    manager.kv_cache_spec = _MockSpec()
    manager._null_block = -1
    manager.req_to_blocks = {"req-dyn": list(blocks)}
    manager.num_cached_block = {}

    def mock_remove(req_id, start, end):
        b = manager.req_to_blocks[req_id]
        for i in range(start, end):
            b[i] = manager._null_block

    manager._remove_blocks_in_range = mock_remove

    plan = PositionReanchor(delta=16, moved_from=prefix_tokens + 16, sink_blocks=sink_blocks)
    # Exercises real inherited compact_block_table / compact_request_blocks path without mock lambda
    freed = manager.reanchor_block_table("req-dyn", plan)
    assert freed == 16
    # Verified: sink blocks 0..6 (7 blocks) preserved, gap block 7 freed!
    assert len(manager.req_to_blocks["req-dyn"]) == 11
    assert manager.req_to_blocks["req-dyn"][:7] == blocks[:7]
    assert manager.req_to_blocks["req-dyn"][7:] == blocks[8:]


def test_context_mode_explicit_fallback():
    """Verify context mode explicitly returns None from zero-copy reanchor policy to route to official fallback."""
    session = SimpleNamespace(num_computed_tokens=600)
    update = SimpleNamespace(
        prompt_token_ids=[1] * 10,
        model_intermediate_buffer={
            "duplex": {
                "data_plane": True,
                "runtime_config": {
                    "duplex_window_prefix_tokens": 96,
                    "duplex_window_config": {
                        "sliding_window_mode": "context",
                        "context_max_units": 24,
                        "context_previous_max_tokens": 16,
                    },
                },
            }
        },
    )
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import MiniCPMO45DuplexWindowPolicy

    # Context mode must return None from zero-copy reanchor policy to route to official fallback
    assert MiniCPMO45DuplexWindowPolicy.plan_reanchor(session, update, block_size=16, max_model_len=40960) is None


def test_vllm_030_packed_flash_attn_kv_layout_and_storage_alias():
    """Verify vLLM 0.30 FlashAttention packed layout (B, H, N, 2*D) rotates in-place and preserves V cache."""
    # Real H20-3e GPU observed layout: 8 heads, block_size 16, head_dim 128 (2*head_dim = 256)
    # Transposed strides: [32768, 256, 2048, 1]
    base = torch.randn(10, 16, 8, 256, dtype=torch.bfloat16)
    kv_cache = base.transpose(1, 2)
    assert kv_cache.shape == (10, 8, 16, 256)
    assert kv_cache.stride() == (32768, 256, 2048, 1)

    storage_ptr = kv_cache.data_ptr()
    v_cache_copy = kv_cache[..., 128:].clone()
    inv_freq = torch.randn(64, dtype=torch.float32)

    plan = PositionReanchor(delta=16, moved_from=16, sink_blocks=1)
    block_ids = [0, 2, 5]
    positions = torch.tensor([16, 17, 30, 32, 47], dtype=torch.long)

    touched = rotate_cached_keys(
        kv_cache,
        block_ids=block_ids,
        positions=positions,
        plan=plan,
        inv_freq=inv_freq,
        block_size=16,
    )
    assert touched == 5
    # Must write in-place into the existing storage: no copies!
    assert kv_cache.data_ptr() == storage_ptr
    # V cache in [..., 128:] must be completely untouched!
    assert torch.equal(kv_cache[..., 128:], v_cache_copy)
    # Untouched blocks must remain unchanged
    assert torch.equal(kv_cache[1, ..., :128], base.transpose(1, 2)[1, ..., :128])


def test_worker_history_bounded_across_long_session_reanchors():
    """Verify worker-held state.window_units is pruned when stage0_reanchor triggers, staying bounded."""
    units = [SimpleNamespace(token_ids=list(range(i * 12, (i + 1) * 12))) for i in range(50)]
    session_state = SimpleNamespace(window_units=units)

    class _MockHelper:
        def __init__(self):
            self.sessions = {"sess-1": session_state}

        def _evict_window_units_for_reanchor(self, state, reanchor):
            delta = int(reanchor.get("delta", 0) or 0)
            if delta <= 0 or not state.window_units:
                return
            dropped = 0
            idx = 0
            while idx < len(state.window_units):
                unit_len = len(state.window_units[idx].token_ids)
                if dropped + unit_len <= delta:
                    dropped += unit_len
                    idx += 1
                else:
                    break
            if idx > 0:
                del state.window_units[:idx]

    mock_helper = _MockHelper()
    mock_model = SimpleNamespace(
        _minicpmo45_duplex_data_plane_helper=mock_helper,
        _minicpmo45_duplex_request_sessions={"req-1": "sess-1"},
    )
    runner = SimpleNamespace(
        model=mock_model,
        input_batch=SimpleNamespace(
            req_ids=["req-1"],
            num_reqs=1,
            num_computed_tokens_cpu=[600],
        ),
        model_intermediate_buffer={
            "req-1": {
                "duplex": {
                    "stage0_reanchor": {
                        "delta": 240,  # 20 units * 12 tokens
                        "moved_from": 336,
                        "sink_blocks": 6,
                    }
                }
            }
        },
        requests={},
        device=torch.device("cpu"),
        cache_config=SimpleNamespace(block_size=16),
        kv_caches=[],
    )

    MiniCPMO45DuplexWorkerHelper.maybe_apply_reanchor(runner)
    # Pruned from 50 units down to 30 units:
    assert len(session_state.window_units) == 30
    assert session_state.window_units[0].token_ids[0] == 240


def test_grouped_block_table_worker_rotation():
    """Verify worker unpacks production grouped block tables (tuple of lists) across multiple layers and groups."""
    inv_freq = _get_inv_freq()
    k_pool_g0 = torch.randn(10, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float32)
    k_pool_g1 = torch.randn(20, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float32)
    k_pool_g0_orig = k_pool_g0.clone()
    k_pool_g1_orig = k_pool_g1.clone()

    class _MockRunnerGrouped:
        def __init__(self):
            self.device = torch.device("cpu")
            self.cache_config = SimpleNamespace(block_size=BLOCK_SIZE)
            self.model_config = SimpleNamespace(
                get_head_size=lambda: HEAD_DIM,
                hf_config=SimpleNamespace(rope_theta=1000000.0),
            )
            self._duplex_inv_freq = inv_freq
            # Layer 0 belongs to group 0, Layer 1 belongs to group 1
            self.kv_caches = [k_pool_g0, k_pool_g1]
            self.kv_cache_group_ids = [0, 1]
            self.requests = {
                "req-grp": SimpleNamespace(
                    # Tuple of lists: Group 0 has [0, 2, 3], Group 1 has [5, 7, 8]
                    block_ids=([0, 2, 3], [5, 7, 8]),
                    num_computed_tokens=48,
                    mrope_positions=None,
                )
            }
            self.input_batch = SimpleNamespace(
                num_reqs=1,
                req_ids=["req-grp"],
                num_computed_tokens_cpu=np.array([48], dtype=np.int32),
            )
            self.model_intermediate_buffer = {
                "req-grp": {
                    "duplex": {
                        "stage0_reanchor": {
                            "delta": 16,
                            "moved_from": 32,
                            "sink_blocks": 1,
                            "old_computed_tokens": 64,
                        }
                    }
                }
            }

    runner = _MockRunnerGrouped()
    # Worker must resolve each layer's KV group without indexing errors
    MiniCPMO45DuplexWorkerHelper.maybe_apply_reanchor(runner)

    # Group 0: block 0 is sink (untouched), blocks 2 and 3 rotated
    assert torch.equal(k_pool_g0[0], k_pool_g0_orig[0])
    for b in [2, 3]:
        expected = rotate_keys(k_pool_g0_orig[b], 16, inv_freq)
        assert torch.allclose(k_pool_g0[b], expected, atol=1e-6)

    # Group 1: block 5 is sink (untouched), blocks 7 and 8 rotated
    assert torch.equal(k_pool_g1[5], k_pool_g1_orig[5])
    for b in [7, 8]:
        expected = rotate_keys(k_pool_g1_orig[b], 16, inv_freq)
        assert torch.allclose(k_pool_g1[b], expected, atol=1e-6)


def test_rejection_before_state_mutation():
    """Verify rejection before any state mutation when compaction plan is unsupported or fails."""
    session = SimpleNamespace(
        request_id="req-unsupported",
        prompt_token_ids=[1, 2, 3, 4],
        _all_token_ids=[1, 2, 3, 4],
        num_prompt_tokens=4,
        num_computed_tokens=4,
    )

    class _MockFailingDuplexManager:
        def compact_request_blocks(self, request_id: str, *, sink_blocks: int, num_blocks: int) -> int:
            return 0  # Rejection: cannot compact

    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE),
        model_config=SimpleNamespace(max_model_len=40960),
        kv_cache_manager=SimpleNamespace(
            coordinator=SimpleNamespace(single_type_managers=[_MockFailingDuplexManager()])
        ),
    )
    update = SimpleNamespace(
        prompt_token_ids=[5],
        model_intermediate_buffer={
            "duplex": {
                "data_plane": True,
                "runtime_config": {
                    "duplex_window_prefix_tokens": 16,
                    "duplex_window_config": {
                        "sliding_window_mode": "basic",
                        "basic_window_high_tokens": 20,
                        "basic_window_low_tokens": 16,
                    },
                },
            }
        },
    )

    result = MiniCPMO45SchedulerWindowPolicy.apply_session_window(scheduler, session, update)
    assert result is None
    # Verify zero state mutation: token sequences and counters are untouched!
    assert session.prompt_token_ids == [1, 2, 3, 4]
    assert session._all_token_ids == [1, 2, 3, 4]
    assert session.num_prompt_tokens == 4
    assert session.num_computed_tokens == 4
    assert "stage0_reanchor" not in update.model_intermediate_buffer["duplex"]


def test_reanchor_waits_until_the_worker_has_closed_the_first_unit(mocker):
    manager = mocker.Mock(spec=MiniCPMO45DuplexWindowManager)
    manager.compact_request_blocks.return_value = 192
    scheduler = _rollback_scheduler(manager)
    scheduler.cache_config.block_size = 64
    prefix = 81
    prompt_length = 319
    generated = 19
    session = SimpleNamespace(
        request_id="duplex-s.dGVzdA.e.0.r.stage0",
        prompt_token_ids=[0] * prompt_length,
        _all_token_ids=[0] * (prompt_length + generated),
        num_prompt_tokens=prompt_length,
        num_computed_tokens=prompt_length + generated,
        _minicpmo45_window_open_start=prefix,
        _minicpmo45_window_units=[],
        model_intermediate_buffer={"duplex": {"seq": 1}},
    )
    duplex = {
        "data_plane": True,
        "seq": 2,
        "playback_rollback_floor_seq": 0,
        "runtime_config": {
            "duplex_first_append_context_tokens": prefix,
            "duplex_window_prefix_tokens": prefix,
            "duplex_window_config": {
                "sliding_window_mode": "basic",
                "basic_window_high_tokens": 256,
                "basic_window_low_tokens": 208,
            },
        },
    }
    append = SimpleNamespace(prompt_token_ids=[0] * 13, model_intermediate_buffer={"duplex": duplex})
    length = MiniCPMO45SchedulerWindowPolicy().prepare_append(
        scheduler, session, append, segment_output_ids=[21] * generated, completed_terminator=None
    )
    manager.compact_request_blocks.assert_not_called()
    window = append.model_intermediate_buffer["duplex"]["stage0_window"]
    assert length == len(append.prompt_token_ids) == window["replacement_prompt_len"]
    assert window["drop_units"] == 1
    assert len(session.prompt_token_ids) == prompt_length
    assert list(session._minicpmo45_evicted_previous) == [1]


def test_non_duplex_regression():
    """Verify that non-duplex requests or sliding_window_mode='off' are completely bypassed."""
    session = SimpleNamespace(
        request_id="req-non-duplex",
        prompt_token_ids=[1, 2, 3],
        _all_token_ids=[1, 2, 3],
        num_prompt_tokens=3,
        num_computed_tokens=3,
    )
    # Case 1: No duplex in buffer
    update1 = SimpleNamespace(prompt_token_ids=[4], model_intermediate_buffer={})
    scheduler = SimpleNamespace()
    assert MiniCPMO45SchedulerWindowPolicy.apply_session_window(scheduler, session, update1) is None
    assert session.num_computed_tokens == 3

    # Case 2: sliding_window_mode = 'off'
    update2 = SimpleNamespace(
        prompt_token_ids=[4],
        model_intermediate_buffer={
            "duplex": {
                "data_plane": True,
                "runtime_config": {
                    "duplex_window_config": {"sliding_window_mode": "off"},
                },
            }
        },
    )
    assert MiniCPMO45SchedulerWindowPolicy.apply_session_window(scheduler, session, update2) is None
    assert session.num_computed_tokens == 3


def test_assert_uniform_position_shift():
    """Verify position validation: uniform shifts pass, non-uniform MRoPE raises."""
    # 1. Uniform 2D positions (e.g. streaming audio/text where rows advance identically)
    pos_uniform = torch.arange(100).unsqueeze(0).repeat(3, 1)
    assert_uniform_position_shift(pos_uniform, moved_from=32)

    # 2. Vision tokens in sink only (e.g. 0..20 < 32), uniform in retained tail
    pos_sink_only_vision = pos_uniform.clone()
    pos_sink_only_vision[1, :20] += 5
    pos_sink_only_vision[2, :20] += 10
    assert_uniform_position_shift(pos_sink_only_vision, moved_from=32)

    # 3. Vision tokens in retained tail (>= 32) must be rejected
    pos_tail_vision = pos_uniform.clone()
    pos_tail_vision[1, 40:] += 5
    with pytest.raises(RuntimeError, match="duplex re-anchor needs one position row across the retained tail"):
        assert_uniform_position_shift(pos_tail_vision, moved_from=32)

    # 4. 1D positions trivially uniform
    pos_1d = torch.arange(100)
    assert_uniform_position_shift(pos_1d, moved_from=32)

    # 5. Invalid rank
    with pytest.raises(ValueError, match="expected a \\(rows, tokens\\) position tensor"):
        assert_uniform_position_shift(pos_1d.unsqueeze(0).unsqueeze(0), moved_from=32)


@pytest.mark.parametrize("interruption", [False, True])
def test_reanchor_ordinary_append_fallback_rebuild_sequence(interruption):
    """Reviewer @amy-why-3459 Issue 1: Sequence test: reanchor -> ordinary append -> fallback rebuild.

    Verifies that:
    1. Re-anchor updates scheduler window units and coordinates (_minicpmo45_window_open_start) atomically.
    2. Next ordinary append computes positive unit_len and records unit correctly without early return.
    3. Subsequent fallback rebuild (_window_replacement_parts) succeeds without rebuild-length mismatch.
    """
    block_size = 16
    prefix_tokens = 96
    high_watermark = 8000
    low_watermark = 6000

    class _MockDuplexManager(MiniCPMO45DuplexWindowManager):
        def __init__(self):
            self.block_size = block_size
            self.blocks = list(range(600))
            self.req_to_blocks = {"req-seq": self.blocks}

        def compact_request_blocks(self, request_id: str, *, sink_blocks: int, num_blocks: int) -> int:
            del self.blocks[sink_blocks : sink_blocks + num_blocks]
            return num_blocks * block_size

    duplex_mgr = _MockDuplexManager()
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=block_size),
        model_config=SimpleNamespace(max_model_len=40960),
        kv_cache_manager=SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[duplex_mgr])),
    )

    # Initial state before reanchor:
    # prefix (96) + 80 units * 100 = 8096; boundary after turn 80 is 8096 + 2 = 8098.
    open_start_initial = prefix_tokens + 80 * 100 + 2
    initial_computed = 8192
    initial_prompt = list(range(initial_computed))
    session = SimpleNamespace(
        request_id="req-seq",
        prompt_token_ids=list(initial_prompt),
        _all_token_ids=list(initial_prompt),
        num_prompt_tokens=initial_computed,
        num_computed_tokens=initial_computed,
        _minicpmo45_window_open_start=open_start_initial,
        _minicpmo45_window_units=[{"seq": seq, "length": 100, "generated_token_ids": [1] * 10} for seq in range(1, 81)],
    )

    worker_state = _MiniCPMO45Stage0SessionState(
        session_id="req-seq",
        window_enabled=True,
        context_embeds=[torch.zeros(1, 10)] * prefix_tokens,
        context_token_ids=list(range(prefix_tokens)),
        window_units=[
            _MiniCPMO45WindowUnit(
                embeds=[torch.zeros(1, 10)] * 100,
                token_ids=list(range(100)),
                seq=seq,
                history_before=[seq - 1],
            )
            for seq in range(1, 81)
        ],
    )

    # --- Step 1: Trigger Re-anchor Append ---
    update_reanchor = SimpleNamespace(
        prompt_token_ids=[1000] * 64,
        model_intermediate_buffer={
            "duplex": {
                "data_plane": True,
                "seq": 82,
                "playback_rollback_floor_seq": 3,
                "playback_rollback_idle_ranges": [(8, 13)],
                "payload": {"duplex_interruption": interruption},
                "runtime_config": {
                    "duplex_first_append_context_tokens": prefix_tokens,
                    "duplex_window_prefix_tokens": prefix_tokens,
                    "duplex_window_config": {
                        "sliding_window_mode": "basic",
                        "basic_window_high_tokens": high_watermark,
                        "basic_window_low_tokens": low_watermark,
                    },
                },
            }
        },
    )

    plan = MiniCPMO45SchedulerWindowPolicy.apply_session_window(
        scheduler,
        session,
        update_reanchor,
        segment_output_ids=[42],
        completed_terminator=None,
    )
    assert plan is not None
    delta = plan.delta
    assert delta > 0
    assert delta % block_size == 0

    # Verify atomic update of scheduler history and rebasing of coordinates
    assert session.num_computed_tokens == initial_computed - delta
    assert session.num_prompt_tokens == initial_computed - delta
    closure = ([997] if interruption else []) + [999, 998]
    assert session._minicpmo45_window_open_start == (initial_computed + len([42]) + len(closure)) - delta

    # Worker evicts corresponding window units
    stage0_reanchor = update_reanchor.model_intermediate_buffer["duplex"]["stage0_reanchor"]
    worker_helper = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    worker_helper._embed_token = lambda tok: torch.zeros(1, 10)
    worker_helper._evict_window_units_for_reanchor(worker_state, stage0_reanchor)

    first_full_seq = (plan.sink_end - prefix_tokens + 99) // 100 + 1
    last_full_seq = (plan.moved_from - prefix_tokens) // 100
    eligible = [seq for seq in range(max(4, first_full_seq), last_full_seq + 1) if seq not in range(8, 13)]
    assert list(session._minicpmo45_evicted_previous) == list(eligible)
    assert worker_state.evicted_sampling_history == {seq: [seq - 1] for seq in eligible}

    # Finalize the completed turn on the worker
    stage0_window = update_reanchor.model_intermediate_buffer["duplex"]["stage0_window"]
    unclosed_prompt_len = (initial_computed + 1 + 2 - open_start_initial) - 3
    worker_state.pending_window_unit = _MiniCPMO45WindowUnit(
        embeds=[torch.zeros(1, 10)] * unclosed_prompt_len,
        token_ids=list(range(unclosed_prompt_len)),
    )
    worker_state.pending_window_generated_tokens = stage0_window["completed_token_ids"]
    worker_helper._finalize_window_unit(worker_state, closure_token_ids=closure)

    # Simulate scheduler extending prompt with the update's tokens
    session.prompt_token_ids.extend(update_reanchor.prompt_token_ids)
    session.num_prompt_tokens = len(session.prompt_token_ids)

    # --- Step 2: Next Ordinary Append ---
    # Now computed is around 6032 + 64 = 6096, well below 8000
    session.num_computed_tokens = session.num_prompt_tokens
    update_ordinary = SimpleNamespace(
        prompt_token_ids=[2000] * 64,
        model_intermediate_buffer={
            "duplex": {
                "data_plane": True,
                "seq": 83,
                "runtime_config": {
                    "duplex_first_append_context_tokens": prefix_tokens,
                    "duplex_window_prefix_tokens": prefix_tokens,
                    "duplex_window_config": {
                        "sliding_window_mode": "basic",
                        "basic_window_high_tokens": high_watermark,
                        "basic_window_low_tokens": low_watermark,
                    },
                },
            }
        },
    )

    # Zero-copy policy returns None (inside window)
    plan_ordinary = MiniCPMO45SchedulerWindowPolicy.apply_session_window(
        scheduler,
        session,
        update_ordinary,
        segment_output_ids=[43],
    )
    assert plan_ordinary is None

    # Fallback / ordinary prepare helper runs
    replaced = prepare_stage0_window(
        session,
        update_ordinary,
        segment_output_ids=[43],
    )
    # Must NOT replace, and MUST NOT fail with negative unit_len!
    assert replaced is False
    assert session._minicpmo45_window_open_start > 0

    # Worker finalizes turn from Step 1 on ordinary append
    worker_state.pending_window_unit = _MiniCPMO45WindowUnit(
        embeds=[torch.zeros(1, 10)] * (64 - 3 - int(interruption)),
        token_ids=[1000] * (64 - 3 - int(interruption)),
    )
    worker_state.pending_window_generated_tokens = [43]
    worker_helper._finalize_window_unit(worker_state, closure_token_ids=[999, 998])

    session.prompt_token_ids.extend(update_ordinary.prompt_token_ids)
    session.num_prompt_tokens = len(session.prompt_token_ids)

    # --- Step 3: Trigger Fallback Rebuild ---
    # If a watermark fires requesting replace=True, verify worker rebuilds successfully without mismatch!
    update_fallback = SimpleNamespace(
        prompt_token_ids=[3000] * 64,
        model_intermediate_buffer={
            "duplex": {
                "data_plane": True,
                "seq": 84,
                "runtime_config": {
                    "duplex_first_append_context_tokens": prefix_tokens,
                    "duplex_window_prefix_tokens": prefix_tokens,
                    "duplex_window_config": {
                        "sliding_window_mode": "basic",
                        "basic_window_high_tokens": 100,  # Force watermark to fire
                        "basic_window_low_tokens": 80,
                    },
                },
            }
        },
    )
    replaced_fb = prepare_stage0_window(
        session,
        update_fallback,
        segment_output_ids=[44],
    )
    assert replaced_fb is True
    fb_stage0_window = update_fallback.model_intermediate_buffer["duplex"]["stage0_window"]
    assert fb_stage0_window["replace"] is True

    # Worker finalizes turn from Step 2 when replacement append arrives
    worker_state.pending_window_unit = _MiniCPMO45WindowUnit(
        embeds=[torch.zeros(1, 10)] * (64 - 3),
        token_ids=[2000] * (64 - 3),
    )
    worker_state.pending_window_generated_tokens = [44]
    worker_helper._finalize_window_unit(worker_state, closure_token_ids=[999, 998])

    # Worker sets up pending unit for Step 3 append
    worker_state.pending_window_unit = _MiniCPMO45WindowUnit(
        embeds=[torch.zeros(1, 10)] * 64,
        token_ids=[3000] * 64,
    )

    # Worker rebuilds from history: must succeed without RuntimeError!
    embeds, token_ids = worker_helper._window_replacement_parts(worker_state, fb_stage0_window)
    assert len(token_ids) == fb_stage0_window["replacement_prompt_len"]
    assert len(embeds) == len(token_ids)


def test_worker_history_partial_unit_slice_and_exact_range():
    """Reviewer @amy-why-3459 Issue 2: Preserve exact retained token range when pruning worker history.

    With unit token ranges [0..31] and [32..63], delta=16:
    KV dropped: 16 tokens -> retains [16..63]
    Worker history must also retain [16..63], starting at token 16 (NOT token 32).
    """
    unit0 = _MiniCPMO45WindowUnit(
        embeds=[torch.full((1, 4), float(i)) for i in range(32)],
        token_ids=list(range(32)),
    )
    unit1 = _MiniCPMO45WindowUnit(
        embeds=[torch.full((1, 4), float(i)) for i in range(32, 64)],
        token_ids=list(range(32, 64)),
    )

    state = _MiniCPMO45Stage0SessionState(
        session_id="req-slice",
        window_enabled=True,
        window_units=[unit0, unit1],
    )

    helper = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    helper._evict_window_units_for_reanchor(state, {"delta": 16})

    # Exactly 16 tokens dropped from history!
    remaining_tokens = [tok for u in state.window_units for tok in u.token_ids]
    assert remaining_tokens == list(range(16, 64))
    assert remaining_tokens[0] == 16, "Worker history must retain [16..63], starting at token 16!"
    assert len(remaining_tokens) == 48

    # Verify embeddings match the retained token range [16..64]
    remaining_embeds = [emb for u in state.window_units for emb in u.embeds]
    assert len(remaining_embeds) == 48
    assert remaining_embeds[0][0, 0].item() == 16.0


def test_watermark_interval_high_to_high_plus_prefix():
    """Reviewer @amy-why-3459 Issue 3: Dispatch around the [high, high + prefix] interval.

    With prefix=96, high=8000, computed=7970, pending=64 -> projected=8034.
    The zero-copy policy must trigger (return a plan), avoiding repeated expensive re-prefill.
    """
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import (
        MiniCPMO45DuplexWindowPolicy,
    )

    prefix_tokens = 96
    high_watermark = 8000
    low_watermark = 6000

    session = SimpleNamespace(
        request_id="req-watermark",
        num_computed_tokens=7970,
        num_prompt_tokens=7970,
    )
    update = SimpleNamespace(
        prompt_token_ids=[1] * 64,
        model_intermediate_buffer={
            "duplex": {
                "data_plane": True,
                "runtime_config": {
                    "duplex_window_prefix_tokens": prefix_tokens,
                    "duplex_window_config": {
                        "sliding_window_mode": "basic",
                        "basic_window_high_tokens": high_watermark,
                        "basic_window_low_tokens": low_watermark,
                    },
                },
            }
        },
    )

    # projected = 7970 + 64 = 8034.
    # In the [8000, 8096] interval, plan_reanchor MUST trigger!
    plan = MiniCPMO45DuplexWindowPolicy.plan_reanchor(
        session,
        update,
        block_size=16,
        max_model_len=40960,
    )
    assert plan is not None, "Zero-copy policy must trigger when total length passes basic_window_high_tokens!"
    assert plan.delta > 0
    # Post-trim length must be bounded by low_watermark
    assert 8034 - plan.delta <= low_watermark


def test_validate_duplex_window_install_block_sizes():
    """Verify validate_duplex_window_install supports arbitrary block sizes (including NPU 128)."""
    # Standard CUDA block_size=16
    cache_config_cuda = SimpleNamespace(enable_prefix_caching=False, block_size=16)
    model_config = SimpleNamespace(max_model_len=40960)
    geometry_16 = duplex_window_geometry(
        prefix_tokens=96,
        window_tokens=6000,
        block_size=16,
        max_model_len=40960,
        high_watermark_tokens=8000,
    )
    validate_duplex_window_install(cache_config_cuda, model_config, geometry_16)

    # Ascend NPU block_size=128
    cache_config_npu = SimpleNamespace(enable_prefix_caching=False, block_size=128)
    geometry_128 = duplex_window_geometry(
        prefix_tokens=96,
        window_tokens=6000,
        block_size=128,
        max_model_len=40960,
        high_watermark_tokens=8000,
    )
    validate_duplex_window_install(cache_config_npu, model_config, geometry_128)

    # Rejects mismatched block size between geometry and cache_config
    with pytest.raises(ValueError, match="does not match"):
        validate_duplex_window_install(cache_config_npu, model_config, geometry_16)

    # Rejects prefix caching
    cache_config_pc = SimpleNamespace(enable_prefix_caching=True, block_size=128)
    with pytest.raises(ValueError, match="enable_prefix_caching=False"):
        validate_duplex_window_install(cache_config_pc, model_config, geometry_128)

    # Rejects when window does not fit max_model_len
    model_config_small = SimpleNamespace(max_model_len=2048)
    with pytest.raises(ValueError, match="does not fit max_model_len"):
        validate_duplex_window_install(cache_config_npu, model_config_small, geometry_128)


def test_installed_attention_dispatches_duplex_window_config():
    """The hook vLLM 0.35 calls must give the cache group the duplex spec and manager.

    Upstream alone answers for a windowed layer with a plain ``AttentionSpec`` under
    ``SlidingWindowManager``: the worker then masks history the session still attends, and the
    manager has no chunk/sink fields to trim with. The duplex config keeps upstream's physical
    layout and the pre-0.35 admission bound, and changes only who owns the window.
    """
    from dataclasses import fields, replace

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup

    max_model_len = 40960
    geometry = duplex_window_geometry(
        prefix_tokens=96,
        window_tokens=6000,
        block_size=BLOCK_SIZE,
        max_model_len=max_model_len,
        high_watermark_tokens=8000,
    )
    vllm_config = VllmConfig()
    vllm_config.cache_config.block_size = BLOCK_SIZE
    with set_current_vllm_config(vllm_config):
        layer = Attention(
            num_heads=NUM_KV_HEADS,
            head_size=HEAD_DIM,
            scale=HEAD_DIM**-0.5,
            cache_config=vllm_config.cache_config,
            prefix="llm.layers.0.self_attn.attn",
            attn_backend=FlashAttentionBackend,
        )
        assert install_duplex_window_layers(torch.nn.ModuleDict({"attn": layer}), geometry=geometry) == ["attn"]
        # What upstream reports for the installed layer on its own, and what the override makes of it.
        ordinary = Attention.get_kv_cache_config(layer, vllm_config)
        windowed = layer.get_kv_cache_config(vllm_config)

        # The planner and the kernel must count in the same pages, or the trim edits the wrong table.
        layer._duplex_window_geometry = replace(geometry, block_size=128)
        with pytest.raises(ValueError, match="align cache_config.block_size with the geometry"):
            layer.get_kv_cache_config(vllm_config)

    assert ordinary.manager_cls is SlidingWindowManager
    assert type(ordinary.spec) is AttentionSpec
    assert ordinary.manager_config.params.sliding_window == 8097  # prefix + high watermark + sample room

    spec = windowed.spec
    assert windowed.manager_cls is MiniCPMO45DuplexWindowManager
    assert type(spec) is MiniCPMO45DuplexWindowSpec
    assert (spec.chunk_size, spec.sink_chunks, spec.window_chunks, spec.sliding_window) == (16, 6, 507, 8112)

    # Upstream's physical layout and remaining policy are carried over untouched.
    for field in fields(AttentionSpec):
        assert getattr(spec, field.name) == getattr(ordinary.spec, field.name), field.name
    assert spec.page_size_bytes == ordinary.spec.page_size_bytes
    assert windowed.is_draft == ordinary.is_draft
    assert windowed.manager_config.params == replace(ordinary.manager_config.params, sliding_window=8112)

    # Admission stays bounded at the window, at the block counts the spec gave before 0.35. Upstream's
    # unaligned window is one block short of that whenever the in-flight tokens fill whole pages.
    for in_flight in (0, 1, 128):
        admitted = windowed.manager_cls.max_admission_blocks(
            windowed.manager_config, BLOCK_SIZE, in_flight, max_model_len
        )
        upstream_admitted = SlidingWindowManager.max_admission_blocks(
            ordinary.manager_config, BLOCK_SIZE, in_flight, max_model_len
        )
        assert admitted == -(-min(spec.sliding_window - 1 + in_flight, max_model_len) // BLOCK_SIZE) + 1
        assert upstream_admitted <= admitted < max_model_len // BLOCK_SIZE

    # The worker reads its mask reach from the group: dense for duplex, a window for upstream.
    group = KVCacheGroup.from_layers({"attn": windowed})
    assert group.sliding_window_reach == 0
    assert KVCacheGroup.from_layers({"attn": ordinary}).sliding_window_reach == 8096

    # The manager the scheduler builds from that group never evicts on its own, and trims with the
    # spec's sink when told to.
    freed: list[int] = []
    manager = group.manager_cls(
        group,
        block_pool=SimpleNamespace(null_block=object(), free_blocks=freed.extend),
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=BLOCK_SIZE,
    )
    assert manager.kv_cache_spec == spec
    assert manager.get_num_skipped_tokens(max_model_len) == 0
    blocks = list(range(100, 112))
    manager.req_to_blocks["req"].extend(blocks)
    plan = PositionReanchor(delta=2 * BLOCK_SIZE, moved_from=96 + 2 * BLOCK_SIZE, sink_blocks=spec.sink_chunks)
    assert manager.reanchor_block_table("req", plan) == 2 * BLOCK_SIZE
    assert list(manager.req_to_blocks["req"]) == blocks[:6] + blocks[8:]
    assert sorted(freed) == blocks[6:8]


def test_exactly_once_reanchor_across_metadata_refreshes():
    """Verify that stage0_reanchor executes exactly once even across runner metadata refreshes.

    1. _update_states() pops stage0_reanchor and rotates KV caches.
    2. scheduled_new_reqs is sanitized so subsequent _update_additional_information()
       does not re-inject the reanchor command.
    3. Even if re-injected with the same reanchor_id, rotation and history eviction
       are skipped (idempotent).
    """
    head_dim = 16
    inv_freq = torch.tensor([1.0 / (10000.0 ** (2 * i / head_dim)) for i in range(head_dim // 2)])
    block_size = 16
    k_pool = torch.randn(8, 1, block_size, head_dim)

    evicted_reanchors = []

    class _MockHelper:
        def __init__(self):
            self.sessions = {
                "sess-1": SimpleNamespace(
                    window_units=[
                        SimpleNamespace(
                            token_ids=list(range(i * 16, (i + 1) * 16)),
                            embeds=[torch.zeros(1, 10)] * 16,
                        )
                        for i in range(10)
                    ]
                )
            }

        def _evict_window_units_for_reanchor(self, state, reanchor):
            evicted_reanchors.append(reanchor)

    mock_helper = _MockHelper()
    mock_model = SimpleNamespace(
        _minicpmo45_duplex_data_plane_helper=mock_helper,
        _minicpmo45_duplex_request_sessions={"req-1": "sess-1"},
    )

    reanchor_dict = {
        "reanchor_id": "req-1-r1-48-16",
        "delta": 16,
        "moved_from": 48,
        "sink_blocks": 1,
        "sink_end": 16,
        "old_computed_tokens": 64,
    }

    new_req = SimpleNamespace(
        req_id="req-1",
        model_intermediate_buffer={
            "duplex": {
                "session_id": "sess-1",
                "stage0_reanchor": dict(reanchor_dict),
            }
        },
    )
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[new_req],
    )

    runner = SimpleNamespace(
        model=mock_model,
        input_batch=SimpleNamespace(
            num_reqs=1,
            req_ids=["req-1"],
            block_table=SimpleNamespace(
                num_blocks_per_row=np.array([4]),
                block_table=SimpleNamespace(np=np.array([[0, 1, 2, 3]])),
            ),
            num_computed_tokens_cpu=np.array([48], dtype=np.int32),
        ),
        model_intermediate_buffer={
            "req-1": {
                "duplex": {
                    "session_id": "sess-1",
                    "stage0_reanchor": dict(reanchor_dict),
                }
            }
        },
        requests={
            "req-1": SimpleNamespace(
                block_ids=[0, 1, 2, 3],
                num_computed_tokens=48,
                mrope_positions=None,
            )
        },
        device=torch.device("cpu"),
        cache_config=SimpleNamespace(block_size=block_size),
        kv_caches=[k_pool],
        _duplex_inv_freq=inv_freq,
    )

    # Step 1: worker reanchor runs
    MiniCPMO45DuplexWorkerHelper.maybe_apply_reanchor(runner, scheduler_output=scheduler_output)

    # Assert KV rotated once
    assert len(evicted_reanchors) == 1
    # Check that new_req buffer in scheduler_output was sanitized
    assert "stage0_reanchor" not in new_req.model_intermediate_buffer["duplex"]
    # Save rotated state
    k_pool_after_first = k_pool.clone()

    # Step 2: Simulate second call with the same reanchor_id (e.g. reinjection or duplicate metadata)
    runner.model_intermediate_buffer["req-1"]["duplex"]["stage0_reanchor"] = dict(reanchor_dict)
    MiniCPMO45DuplexWorkerHelper.maybe_apply_reanchor(runner, scheduler_output=scheduler_output)

    # Verify: rotation was SKIPPED, no second rotation occurred!
    assert len(evicted_reanchors) == 1
    assert torch.equal(k_pool, k_pool_after_first)


@pytest.mark.parametrize("explicit_old_computed", [False, True])
def test_mrv2_reanchor_uses_request_slot_without_persistent_input_batch(explicit_old_computed):
    reanchor = {"delta": 16, "moved_from": 48, "sink_blocks": 2}
    if explicit_old_computed:
        reanchor["old_computed_tokens"] = 64
    pool = torch.randn(8, 1, 16, 16)
    original = pool.clone()
    inv_freq = _get_inv_freq(head_dim=16)
    block_ids = [0, 1, 2, 3]
    info = {"duplex": {"stage0_reanchor": dict(reanchor)}}
    runner = SimpleNamespace(
        req_states=SimpleNamespace(req_id_to_index={"r": 2}, num_computed_tokens_np=np.array([0, 0, 48])),
        model_state=SimpleNamespace(intermediate_buffer=SimpleNamespace(buffers=[{}, {}, info])),
        block_tables=SimpleNamespace(
            num_blocks=SimpleNamespace(np=np.array([[0, 0, 4]])),
            block_tables=[SimpleNamespace(gpu=torch.tensor([[0] * 4, [0] * 4, block_ids]))],
        ),
        device=torch.device("cpu"),
        cache_config=SimpleNamespace(block_size=16),
        kv_caches=[pool],
        _duplex_inv_freq=inv_freq,
    )
    scheduler = SimpleNamespace(num_scheduled_tokens={"r": 1}, scheduled_new_reqs=[])
    MiniCPMO45DuplexWorkerHelper.maybe_apply_reanchor(runner, scheduler_output=scheduler)
    # Only the retained tail in compacted block 2 is shifted; sink and
    # unrelated pages stay untouched and scheduler counts are not decremented twice.
    torch.testing.assert_close(pool[2], rotate_keys(original[2], 16, inv_freq), rtol=1e-5, atol=1e-6)
    assert torch.equal(pool[:2], original[:2])
    assert torch.equal(pool[3:], original[3:])
    assert runner.req_states.num_computed_tokens_np.tolist() == [0, 0, 48]
    assert "stage0_reanchor" not in info["duplex"]


@pytest.mark.parametrize(
    ("invalid", "dtype"),
    [(None, torch.int32), (None, torch.int64), ("mrope", torch.int32), ("short_table", torch.int32)],
)
def test_worker_dual_span_reanchor(monkeypatch, invalid, dtype):
    from vllm_omni.model_executor.models.minicpmo_4_5.ops import relocate_kv

    gaps = [(4, 9), (15, 18), (31, 38)]
    command = {"span_gaps": gaps, "old_computed_tokens": 46, "delta": 15, "moved_from": 38, "sink_blocks": 0}
    info = {"duplex": {"stage0_reanchor": command}}
    counts = torch.tensor([12, 46])
    runner = SimpleNamespace(
        req_states=SimpleNamespace(req_id_to_index={"r": 1}, num_computed_tokens=SimpleNamespace(gpu=counts)),
        model_state=SimpleNamespace(intermediate_buffer=SimpleNamespace(buffers=[{}, info])),
        requests={"r": SimpleNamespace(mrope_positions=torch.zeros(3, 46) if invalid == "mrope" else None)},
        block_tables=SimpleNamespace(
            num_blocks=SimpleNamespace(np=np.array([[0, 2 if invalid == "short_table" else 3]])),
            block_tables=[SimpleNamespace(gpu=torch.tensor([[0, 0, 0], [3, 0, 2]], dtype=dtype))],
        ),
        device=torch.device("cpu"),
        cache_config=SimpleNamespace(block_size=16),
        kv_caches=[torch.empty(4, 1, 16, 32)],
        _duplex_inv_freq=_get_inv_freq(head_dim=16),
    )
    moves = []

    def record_move(caches, table, source, target, count, head_dim, inv_freq):
        assert table.dtype == torch.int64
        if dtype == torch.int64:
            assert table.data_ptr() == runner.block_tables.block_tables[0].gpu[1].data_ptr()
        assert table.tolist() == [3, 0, 2]
        moves.append((source, target, count))

    monkeypatch.setattr(relocate_kv, "relocate_packed_kv", record_move)
    scheduler = SimpleNamespace(num_scheduled_tokens={"r": 1})
    if invalid:
        with pytest.raises(RuntimeError, match="Invalid dual-span KV table or position encoding"):
            MiniCPMO45DuplexWorkerHelper.maybe_apply_reanchor(runner, scheduler_output=scheduler)
        assert not moves
        assert counts.tolist() == [12, 46]
        return

    MiniCPMO45DuplexWorkerHelper.maybe_apply_reanchor(runner, scheduler_output=scheduler)
    assert moves == [(9, 4, 6), (18, 10, 13), (38, 23, 8)]
    assert counts.tolist() == [12, 31]


def test_mrv2_reanchor_reads_each_group_block_table_once(monkeypatch):
    pools = [torch.randn(8, 1, 16, 16) for _ in range(3)]
    originals = [pool.clone() for pool in pools]
    inv_freq = _get_inv_freq(head_dim=16)
    info = {"duplex": {"stage0_reanchor": {"delta": 16, "moved_from": 48, "sink_blocks": 2}}}
    runner = SimpleNamespace(
        req_states=SimpleNamespace(req_id_to_index={"r": 0}, num_computed_tokens_np=np.array([48])),
        model_state=SimpleNamespace(intermediate_buffer=SimpleNamespace(buffers=[info])),
        block_tables=SimpleNamespace(
            num_blocks=SimpleNamespace(np=np.array([[4]])),
            block_tables=[SimpleNamespace(gpu=torch.tensor([[0, 1, 2, 3]]))],
        ),
        device=torch.device("cpu"),
        cache_config=SimpleNamespace(block_size=16),
        kv_caches=pools,
        _duplex_inv_freq=inv_freq,
    )
    resolve = MiniCPMO45DuplexWorkerHelper.resolve_group_block_ids
    calls = []

    def counted(runner_, req_id, req_idx, group_idx=0):
        calls.append(group_idx)
        return resolve(runner_, req_id, req_idx, group_idx=group_idx)

    monkeypatch.setattr(MiniCPMO45DuplexWorkerHelper, "resolve_group_block_ids", staticmethod(counted))
    MiniCPMO45DuplexWorkerHelper.maybe_apply_reanchor(
        runner, scheduler_output=SimpleNamespace(num_scheduled_tokens={"r": 1}, scheduled_new_reqs=[])
    )
    assert calls == [0]
    for pool, original in zip(pools, originals):
        torch.testing.assert_close(pool[2], rotate_keys(original[2], 16, inv_freq), rtol=1e-5, atol=1e-6)


def test_history_slicing_multi_row_embeddings_and_non_aligned_prefix():
    """Verify that history eviction properly handles:
    1. Non-aligned prefix: tokens in [prefix_tokens, sink_end) are kept in the sink!
    2. Multi-row embedding tensors: audio and vision tensors are sliced by token row,
       preserving 1-to-1 correspondence with token IDs for fallback prompt rebuild.
    """
    prefix_tokens = 100
    sink_end = 112
    moved_from = 176
    delta = 64

    # Unit 0: 64 tokens (covers relative [0, 64), absolute [100, 164))
    unit0_embeds = [
        torch.full((1, 8), 100.0),
        torch.stack([torch.full((8,), float(101 + i)) for i in range(32)]),
        torch.full((1, 8), 133.0),
        *[torch.full((1, 8), float(134 + i)) for i in range(30)],
    ]
    unit0_tokens = list(range(100, 164))
    assert sum(t.shape[0] for t in unit0_embeds) == 64
    assert len(unit0_tokens) == 64
    unit0 = _MiniCPMO45WindowUnit(embeds=unit0_embeds, token_ids=unit0_tokens)

    # Unit 1: 64 tokens (covers relative [64, 128), absolute [164, 228))
    unit1_embeds = [torch.stack([torch.full((8,), float(164 + i)) for i in range(64)])]
    unit1_tokens = list(range(164, 228))
    assert sum(t.shape[0] for t in unit1_embeds) == 64
    assert len(unit1_tokens) == 64
    unit1 = _MiniCPMO45WindowUnit(embeds=unit1_embeds, token_ids=unit1_tokens)

    state = _MiniCPMO45Stage0SessionState(
        session_id="req-multi-row",
        window_enabled=True,
        context_embeds=[torch.full((1, 8), float(i)) for i in range(prefix_tokens)],
        context_token_ids=list(range(prefix_tokens)),
        context_prefix_embeds=[torch.full((1, 8), float(i)) for i in range(prefix_tokens)],
        context_prefix_token_ids=list(range(prefix_tokens)),
        window_units=[unit0, unit1],
    )

    helper = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    reanchor_payload = {
        "reanchor_id": "r-slice-1",
        "delta": delta,
        "moved_from": moved_from,
        "sink_end": sink_end,
        "prefix_tokens": prefix_tokens,
    }
    helper._evict_window_units_for_reanchor(state, reanchor_payload)

    # Dropped absolute interval: [112, 176)
    # Unit 0 (absolute [100, 164)):
    # - Retains [100, 112) -> 12 tokens!
    # - Token IDs must be 100..111
    # - Embeddings must have exactly 12 rows, matching token IDs 100..111
    assert len(state.window_units) == 2
    u0_retained = state.window_units[0]
    assert len(u0_retained.token_ids) == 12
    assert u0_retained.token_ids == list(range(100, 112))
    u0_rows = [row[0].item() for emb in u0_retained.embeds for row in emb]
    assert len(u0_rows) == 12
    assert u0_rows == [float(x) for x in range(100, 112)]

    # Unit 1 (absolute [164, 228)):
    # - Dropped [164, 176) -> first 12 tokens dropped
    # - Retains [176, 228) -> 52 tokens!
    # - Token IDs must be 176..227
    # - Embeddings must have exactly 52 rows, matching token IDs 176..227
    u1_retained = state.window_units[1]
    assert len(u1_retained.token_ids) == 52
    assert u1_retained.token_ids == list(range(176, 228))
    u1_rows = [row[0].item() for emb in u1_retained.embeds for row in emb]
    assert len(u1_rows) == 52
    assert u1_rows == [float(x) for x in range(176, 228)]

    # Verify fallback rebuild parts: row count must equal token ID count
    rebuild_parts = helper._window_replacement_parts(
        state,
        {
            "replace": True,
            "drop_units": 0,
            "mode": "basic",
            "replacement_prompt_len": prefix_tokens + 12 + 52,
        },
    )
    assert rebuild_parts is not None
    embeds, token_ids = rebuild_parts
    total_embed_rows = sum(t.shape[0] if t.ndim >= 2 else 1 for t in embeds)
    assert total_embed_rows == len(token_ids) == prefix_tokens + 12 + 52


def test_duplex_window_install_tolerates_missing_cache_or_model_config() -> None:
    """Startup installation must tolerate minimal or absent cache/model configs."""
    geometry = duplex_window_geometry(
        prefix_tokens=96,
        window_tokens=6000,
        block_size=16,
        max_model_len=8192,
        high_watermark_tokens=8000,
    )
    # cache_config is None, model_config is SimpleNamespace with no max_model_len
    validate_duplex_window_install(None, SimpleNamespace(), geometry)
    validate_duplex_window_install(None, None, geometry)

    # Worker rope inv freq helper tolerates runner with no or minimal model_config
    runner = SimpleNamespace(device=torch.device("cpu"))
    inv_freq = MiniCPMO45DuplexWorkerHelper.get_rope_inv_freq(runner)
    assert inv_freq is not None and inv_freq.shape == (64,)


@pytest.mark.parametrize("container", [tuple, list])
@pytest.mark.parametrize("flattened", [False, True])
def test_split_kv_reanchor_updates_original_storage(container, flattened):
    """Ascend split caches must update K in place and preserve V and sink."""
    block_size, head_dim = 16, 8
    inv_freq = torch.tensor([1.0, 0.1, 0.01, 0.001])
    keys = torch.randn(4, block_size, 2, head_dim)
    values = torch.randn_like(keys)
    original = keys.clone()
    original_values = values.clone()
    cache = (
        container((keys.view(4, block_size, -1), values.view(4, block_size, -1)))
        if flattened
        else container((keys, values))
    )
    plan = PositionReanchor(delta=16, moved_from=32, sink_blocks=1)
    positions = torch.arange(32, 48)
    expected = rotate_keys(original[1], 16, inv_freq)
    touched = rotate_cached_keys(
        cache,
        block_ids=[0, 1, 2, 3],
        positions=positions,
        plan=plan,
        inv_freq=inv_freq,
        block_size=block_size,
        head_dim=head_dim,
    )
    assert touched == 16
    torch.testing.assert_close(keys[1], expected)
    torch.testing.assert_close(keys[0], original[0])
    torch.testing.assert_close(keys[2:], original[2:])
    torch.testing.assert_close(values, original_values)


def test_flattened_cache_rejects_partial_rotary():
    with pytest.raises(ValueError, match="explicit head_dim and full rotary"):
        rotate_cached_keys(
            torch.zeros(4, 16, 32),
            block_ids=[0, 1, 2, 3],
            positions=torch.arange(32, 48),
            plan=PositionReanchor(delta=16, moved_from=32, sink_blocks=1),
            inv_freq=torch.ones(4),
            block_size=16,
            head_dim=16,
        )


def test_flattened_split_cache_noncontiguous_storage():
    # Splitting the last axis of a combined allocation leaves gaps between rows,
    # but splitting the head axis with view is still valid and must not copy.
    storage = torch.randn(4, 16, 32)
    keys, values = storage[..., :16], storage[..., 16:]
    before = storage.clone()
    assert not keys.is_contiguous()
    frequencies = torch.ones(4)
    rotate_cached_keys(
        (keys, values),
        block_ids=[0, 1, 2, 3],
        positions=torch.arange(32, 48),
        plan=PositionReanchor(delta=16, moved_from=32, sink_blocks=1),
        inv_freq=frequencies,
        block_size=16,
        head_dim=8,
    )
    expected = rotate_keys(before[1, :, :16].view(16, 2, 8), 16, frequencies)
    torch.testing.assert_close(keys[1].view(16, 2, 8), expected)
    torch.testing.assert_close(values, before[..., 16:])
    torch.testing.assert_close(keys[0], before[0, :, :16])


@pytest.mark.parametrize("head_dim,rotary_dim,width", [(16, 8, 32), (8, 8, 17)])
def test_flattened_layout_preflight_rejects_invalid_config(head_dim, rotary_dim, width):
    validate = rotate_cached_keys.__globals__["flattened_key_cache_view"]
    with pytest.raises(ValueError):
        validate(torch.zeros(4, 16, width), 16, head_dim, rotary_dim)


def test_flattened_layout_preflight_preserves_storage():
    validate = rotate_cached_keys.__globals__["flattened_key_cache_view"]
    storage = torch.randn(4, 16, 32)
    key = storage[..., :16]
    before = storage.clone()
    view = validate(key, 16, 8, 8)
    assert view.data_ptr() == key.data_ptr()
    torch.testing.assert_close(storage, before)


def test_dual_span_preserves_the_same_units_on_scheduler_and_worker(monkeypatch, mocker, rollback_runtime):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import window_kv
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import MiniCPMO45DuplexWindowConfig

    platform = SimpleNamespace(is_cuda=lambda: True)
    monkeypatch.setattr(window_kv, "current_platform", platform)
    cfg = MiniCPMO45DuplexWindowConfig.from_mapping({"basic_dual_span": True}).as_dict()
    units = [{"length": 100, "input_seq": i, "score": float(i in (5, 6, 7, 15, 16, 17))} for i in range(80)]
    for seq, unit in enumerate(units, 1):
        unit.update(seq=seq, input_length=98)
    prefix = 16
    size = prefix + 8000
    pages = [SimpleNamespace(ref_cnt=1) for _ in range(size // BLOCK_SIZE)]
    manager = SimpleNamespace(req_to_blocks={"r": pages})
    policy = MiniCPMO45SchedulerWindowPolicy
    monkeypatch.setattr(policy, "find_duplex_window_manager", lambda scheduler: manager)
    scheduler = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[manager])),
        vllm_config=SimpleNamespace(attention_config=SimpleNamespace(backend=SimpleNamespace(name="FLASH_ATTN"))),
    )
    session = SimpleNamespace(
        request_id="r",
        num_computed_tokens=size - 2,
        num_prompt_tokens=size - 2,
        prompt_token_ids=list(range(size - 2)),
        _all_token_ids=list(range(size - 2)),
        _minicpmo45_window_units=units[:-1],
        _minicpmo45_window_open_start=size - 100,
    )
    runtime = {
        "duplex_window_config": cfg,
        "duplex_first_append_context_tokens": prefix,
        "duplex_window_prefix_tokens": prefix,
    }
    duplex = {"seq": 81, "data_plane": True, "runtime_config": runtime}
    update = SimpleNamespace(prompt_token_ids=[0] * 50, model_intermediate_buffer={"duplex": duplex})
    manager.compact_request_blocks = lambda *args, **kwargs: 0
    scheduler.cache_config = SimpleNamespace(block_size=BLOCK_SIZE, cache_dtype="fp8")
    assert policy.apply_session_window(scheduler, session, update) is None
    scheduler.cache_config.cache_dtype = "auto"
    pages[0].ref_cnt = 2
    assert policy.apply_session_window(scheduler, session, update) is None
    assert "stage0_reanchor" not in duplex
    assert session.num_computed_tokens == size - 2
    pages[0].ref_cnt = 1
    platform.is_cuda = lambda: False
    assert policy.apply_session_window(scheduler, session, update) is None
    assert "stage0_reanchor" not in duplex
    platform.is_cuda = lambda: True
    # A missing prefix can balance if the ledger counted the prefix in unit 1.
    manager.compact_request_blocks = mocker.Mock(return_value=0)
    del runtime["duplex_first_append_context_tokens"]
    units[0]["length"] += prefix
    assert policy.apply_session_window(scheduler, session, update) is None
    manager.compact_request_blocks.assert_called_once()
    assert "stage0_reanchor" not in duplex
    runtime["duplex_first_append_context_tokens"] = prefix
    units[0]["length"] -= prefix
    with monkeypatch.context() as patch:
        patch.setitem(cfg, "basic_window_low_tokens", 1000)
        assert policy.apply_session_window(scheduler, session, update) is None
        assert manager.compact_request_blocks.call_count == 2
        assert "stage0_reanchor" not in duplex
    session._minicpmo45_window_units[10]["tool_lengths"] = (2,)
    protected, append = deepcopy((session, update))
    duplex.update(playback_rollback_floor_seq=19, playback_rollback_idle_ranges=[(22, 23)])
    plan = policy.apply_session_window(scheduler, session, update)
    assert plan is not None
    command = duplex["stage0_reanchor"]
    assert isinstance(command, dict)
    assert len(command["span_gaps"]) == 3
    # The tail starts on the whole-unit boundary nearest the basic plan's
    # moved_from, not on the later unit the raw span planner would pick.
    assert command["span_gaps"][-1][1] == 2416
    assert session.num_computed_tokens + 50 <= 6600
    assert session.prompt_token_ids == session._all_token_ids
    assert session.prompt_token_ids[:prefix] == list(range(prefix))
    rt = rollback_runtime

    def make_unit(seq, start, length, input_len):
        return _MiniCPMO45WindowUnit(
            [torch.zeros(length, 8)],
            list(range(start, start + length)),
            seq=seq,
            input_len=input_len,
            history_before=[seq - 1],
        )

    state = _MiniCPMO45Stage0SessionState(
        session_id="r",
        window_enabled=True,
        context_token_ids=list(range(prefix)),
        context_embeds=[torch.zeros(prefix, 8)],
        window_units=[make_unit(seq, i, 100, 98) for seq, i in enumerate(range(prefix, size, 100), 1)],
    )
    tool_start = prefix + 1000
    assert any(a <= tool_start and tool_start + 100 <= b for a, b in command["span_gaps"])
    guarded = append.model_intermediate_buffer["duplex"]
    guarded["runtime_config"]["duplex_preserve_tool_frames"] = True
    assert policy.apply_session_window(scheduler, protected, append) is None
    assert "stage0_reanchor" not in guarded
    assert prepare_stage0_window(protected, append, segment_output_ids=[])
    worker = deepcopy(state)
    frame = worker.window_units[10].token_ids[96:98]
    worker.window_units[10].tool_frames = [frame]
    worker.pending_window_unit = make_unit(81, size, 48, 48)
    _, rebuilt = rt._window_replacement_parts(worker, guarded["stage0_window"])
    assert len(rebuilt) == len(append.prompt_token_ids)
    assert rebuilt[prefix : prefix + 2] == frame
    assert all(rebuilt.count(token) == 1 for token in frame)

    rt._evict_window_units_for_reanchor(state, command)
    ids = [token for u in state.window_units for token in u.token_ids]
    assert ids[:-2] == session.prompt_token_ids[prefix:]
    assert len(state.window_units) == len(session._minicpmo45_window_units)
    assert all(prefix + i * 100 in ids for i in (5, 6, 7, 15, 16, 17, 79))
    tail_start = command["span_gaps"][-1][1]
    assert sum(i < tail_start for i in ids) == 800
    assert ids[800:] == list(range(tail_start, size))
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.dual_span import choose_gaps

    raw = choose_gaps(units, prefix, size - 2, size - 2 + 50, 6000)

    def moved_rows(gaps):
        return size - 2 - gaps[0][0] - sum(b - a for a, b in gaps)

    assert moved_rows(raw) == 5898
    assert moved_rows(command["span_gaps"]) == 6398

    # Playback stopped at 19. Units 20-24 are gone, so unit 25's history is too late.
    assert list(session._minicpmo45_evicted_previous) == list(state.evicted_sampling_history) == [20, 21, 23, 24]
    session.num_prompt_tokens += len(update.prompt_token_ids)
    session.model_intermediate_buffer = update.model_intermediate_buffer
    # The first two appended rows close unit 80.
    pending = len(update.prompt_token_ids) - 2
    state.pending_window_unit = make_unit(81, size, pending, pending)
    ctrl = _rollback_update(runtime)
    control = ctrl.model_intermediate_buffer["duplex"]
    control["seq"] = 82
    control["payload"]["rollback_after_seq"] = 19
    policy().prepare_append(
        _rollback_scheduler(None), session, ctrl, segment_output_ids=[], completed_terminator=rt.listen_token_id
    )
    rollback = control["stage0_window"]["tail_rollback"]
    assert rollback["first_rolled_evicted_seq"] == 20
    rt._build_tail_rollback_prefill(state, rollback, seq=82, append_identity=(0, 82), start_time=0.0)
    assert state.generated_tokens == [19]


def test_opening_budget_includes_the_entire_selected_run():
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import _aligned_span_gaps

    units = [{"length": 128, "input_seq": i, "score": float(i in (2, 3, 7))} for i in range(1, 65)]
    gaps = _aligned_span_gaps(None, units, prefix=16, computed=8206, projected=8334, low=8000, high=8210, block_size=16)
    # Extending units 2-7 with unit 1 would cost 896 tokens.
    assert gaps == [(16, 144)]


def test_dual_span_is_opt_in_and_respects_media_discontinuities():
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.dual_span import choose_gaps
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import MiniCPMO45DuplexWindowConfig as Config

    assert "basic_dual_span" not in Config().as_dict()
    for invalid in ({"basic_dual_span": "false"}, {"basic_dual_span": True, "sliding_window_mode": "context"}):
        with pytest.raises(ValueError, match="basic_dual_span"):
            Config.from_mapping(invalid)
    units = [{"length": 100, "input_seq": i * 2, "score": 1.0} for i in range(81)]
    gaps = choose_gaps(units, 0, 8000, 8100, 6000)
    assert gaps and gaps[0][0] == 100
    assert choose_gaps(units, 0, 8000, 8100, 1000) == []


def test_dual_span_prefers_sustained_evidence_over_two_isolated_peaks():
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.dual_span import choose_gaps

    # Two old units survive a previous trim. The next three score 2.4/3
    # versus 2/3 for the older fragment. Both runs cannot fit together.
    units = [{"length": 260, "input_seq": i, "score": 1.0} for i in (1, 2)]
    units += [{"length": 260, "input_seq": i, "score": 0.8 if i < 13 else 0.0} for i in range(10, 38)]
    gaps = choose_gaps(units, prefix=0, computed=7800, projected=8050, low=6000)
    assert gaps[0] == (0, 520)
    assert gaps[1][0] == 1300


def test_score_unit_stamps_scores_and_consumes_each_observation_once():
    """Pin the salience engine the whole option rests on.

    ``score_unit`` is the only producer of the scores ``choose_gaps`` ranks by,
    and it reads the observation off the *session* buffer, not the update. A
    session without one must be a no-op rather than an exception, a repeated
    ``seq`` must not consume the observation twice, and a new ``seq`` must
    re-observe against the history built so far.
    """
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.dual_span import score_unit

    # No observation on the session: the guard returns before touching the unit.
    bare = SimpleNamespace()
    untouched: dict = {}
    score_unit(bare, untouched)
    assert untouched == {}

    session = SimpleNamespace(model_intermediate_buffer={"duplex": {"seq": 1, "span_observation": (bytes(16), 1.0)}})
    unit: dict = {}
    score_unit(session, unit)
    assert unit["input_seq"] == 1
    first = unit["score"]
    # An empty history cannot rank a positive value, so the first look is 0.0.
    assert first == 0.0

    # Same seq: the observation is already consumed, so the stamp is unchanged.
    score_unit(session, unit)
    assert unit["score"] == first
    assert unit["input_seq"] == 1

    # New seq: the audio energy outranks the single earlier observation.
    session.model_intermediate_buffer["duplex"] = {"seq": 2, "span_observation": (bytes(16), 2.0)}
    score_unit(session, unit)
    assert unit["input_seq"] == 2
    assert unit["score"] == 1.0
    assert unit["score"] != first


@pytest.mark.parametrize("first_trim", [True, False])
def test_dual_span_extends_opening_only_before_any_units_are_removed(monkeypatch, first_trim):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import dual_span
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import _aligned_span_gaps

    units = [{"length": 100, "input_seq": i + 1} for i in range(80)]
    if not first_trim:
        for unit in units[5:]:
            unit["input_seq"] += 10
    # Two 400-token runs. Extending the first makes the second exceed the budget.
    monkeypatch.setattr(dual_span, "choose_gaps", lambda *args: [(0, 100), (500, 900), (1300, 2900)])
    gaps = _aligned_span_gaps(None, units, prefix=0, computed=8000, projected=8100, low=6000, high=8000, block_size=1)
    expected = [(500, 2900)] if first_trim else [(0, 100), (500, 900), (1300, 2100)]
    assert gaps == expected


def test_span_observation_preserves_the_other_modality_on_decode_failure():
    from base64 import b64encode
    from io import BytesIO
    from struct import pack

    from PIL import Image

    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import _span_observation

    payload = {"format": "pcm_f32le", "sample_rate_hz": 16000}
    audio = b64encode(pack("<f", 0.5) * 320).decode()
    assert _span_observation({**payload, "video_frames": ["!"], "audio": audio}) == (b"", 0.25)

    image = BytesIO()
    Image.new("RGB", (16, 16), "red").save(image, format="PNG")
    frame = b64encode(image.getvalue()).decode()
    observed, energy = _span_observation({**payload, "video_frames": [frame], "audio": "!"})
    assert observed == bytes([255, 0, 0]) * 256
    assert energy == 0.0


def test_dual_span_falls_back_when_aligned_tail_exceeds_high_watermark():
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import _aligned_span_gaps

    units = [{"length": 128, "input_seq": i + 2, "score": float(1 <= i <= 3)} for i in range(64)]
    units[0]["input_seq"] = 1  # Unit 2 was evicted on a previous trim.
    basic = PositionReanchor(delta=384, moved_from=400, sink_blocks=1)
    gaps = _aligned_span_gaps(
        basic, units, prefix=16, computed=8208, projected=8336, low=8000, high=8100, block_size=16
    )
    # Aligning at 400 drops only [16, 144), leaving 8208 tokens.
    assert gaps == [(16, 144), (528, 784)]
    assert 8336 - sum(b - a for a, b in gaps) <= 8100


def _make_duplex_mgr(
    req_id: str,
    blocks: list[int],
    *,
    num_cached: int | None = None,
    null_block: int | None = -1,
    block_pool=None,
    remove_fn=None,
):
    mgr = MiniCPMO45DuplexWindowManager.__new__(MiniCPMO45DuplexWindowManager)
    mgr.enable_caching = False
    mgr.block_size = 16
    if null_block is not None:
        mgr._null_block = null_block
    mgr.req_to_blocks = {req_id: list(blocks)}
    if num_cached is not None:
        mgr.num_cached_block = {req_id: num_cached}
    if block_pool is not None:
        mgr.block_pool = block_pool
    if remove_fn is not None:
        mgr._remove_blocks_in_range = remove_fn
    return mgr


def test_truncate_tail_blocks_frees_unplayed_pages_and_clamps_cached_count():
    removed_ranges: list[tuple[str, int, int]] = []
    mgr = _make_duplex_mgr("req-tail", [10, 11, 12, 13, 14], num_cached=5)

    def _remove(req_id: str, start: int, end: int) -> None:
        removed_ranges.append((req_id, start, end))
        for idx in range(start, end):
            mgr.req_to_blocks[req_id][idx] = -1

    mgr._remove_blocks_in_range = _remove

    freed = mgr.truncate_tail_blocks("req-tail", keep_tokens=34)
    assert freed == 2
    assert removed_ranges == [("req-tail", 3, 5)]
    assert mgr.req_to_blocks["req-tail"] == [10, 11, 12]
    assert mgr.num_cached_block["req-tail"] == 2

    unsupported = _make_duplex_mgr("req-tail", [10, 11, 12], null_block=None)
    with pytest.raises(RuntimeError, match="block removal support"):
        unsupported.truncate_tail_blocks("req-tail", keep_tokens=16)
    assert unsupported.req_to_blocks["req-tail"] == [10, 11, 12]


def _rollback_scheduler(duplex_manager, *, max_model_len=40960):
    cache_manager = (
        SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[duplex_manager]))
        if duplex_manager is not None
        else None
    )
    model_config = SimpleNamespace(max_model_len=max_model_len)
    return SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16),
        model_config=model_config,
        vllm_config=SimpleNamespace(model_config=model_config),
        max_model_len=max_model_len,
        kv_cache_manager=cache_manager,
    )


def _rollback_update(runtime_config):
    return SimpleNamespace(
        prompt_token_ids=[0] * 4,
        model_intermediate_buffer={
            "duplex": {
                "data_plane": True,
                "seq": 4,
                "payload": {"type": "text", "force_listen": True, "duplex_interruption": True, "rollback_after_seq": 1},
                "runtime_config": runtime_config,
            }
        },
    )


@pytest.fixture
def rollback_runtime():
    runtime = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    runtime.unit_token_id = 151683
    runtime.unit_end_token_id = 151684
    runtime.listen_token_id = 151705
    runtime.turn_eos_token_id = 151717
    runtime.chunk_eos_token_id = 151718
    runtime.chunk_tts_eos_token_id = 151721
    runtime._embed_token = lambda tok: torch.full((1, 8), float(tok % 97))
    return runtime


@pytest.mark.parametrize("idle", [True, False])
def test_dual_span_late_eviction_respects_playback(rollback_runtime, idle):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_plan import record_window_eviction

    rt = rollback_runtime
    session = SimpleNamespace(
        request_id="duplex-s.dGVzdA.e.0.r.stage0",
        num_prompt_tokens=6,
        _minicpmo45_window_open_start=5,
        _minicpmo45_window_units=[{"seq": 27, "length": 4, "input_length": 1, "generated_token_ids": [27]}],
        model_intermediate_buffer={"duplex": {"seq": 28}},
    )

    def unit(seq, ids):
        return _MiniCPMO45WindowUnit(
            [rt._embed_token(t) for t in ids], ids, seq=seq, input_len=1, history_before=[seq - 1]
        )

    worker = _MiniCPMO45Stage0SessionState(
        session_id="test",
        window_enabled=True,
        context_embeds=[rt._embed_token(8)],
        context_token_ids=[8],
        window_units=[unit(27, [11, 27, rt.chunk_eos_token_id, rt.unit_end_token_id])],
        pending_window_unit=unit(28, [12]),
    )

    def evict(seqs, floor, gaps):
        record_window_eviction(session, [{"seq": seq} for seq in seqs], floor, gaps)
        rt._retain_evicted_history(
            worker,
            [unit(seq, [seq]) for seq in seqs],
            {"playback_rollback_floor_seq": floor, "playback_rollback_idle_ranges": gaps},
        )

    # Unit 18 survives the first trim. Idle decisions are delivered only once.
    evict(range(19, 25), 17, [(18, 19)] if idle else [])
    evict([18, 25, 26], 17, [])
    if not idle:
        assert 18 in session._minicpmo45_evicted_previous and 18 in worker.evicted_sampling_history
        evict([], 18, [])
    assert list(session._minicpmo45_evicted_previous) == list(worker.evicted_sampling_history) == list(range(19, 27))

    ctrl = _rollback_update(
        {"duplex_window_config": {"sliding_window_mode": "basic"}, "duplex_first_append_context_tokens": 1}
    )
    control = ctrl.model_intermediate_buffer["duplex"]
    control["seq"] = 29
    control["payload"]["rollback_after_seq"] = 17 if idle else 18
    MiniCPMO45SchedulerWindowPolicy().prepare_append(
        _rollback_scheduler(None), session, ctrl, segment_output_ids=[28], completed_terminator=rt.chunk_eos_token_id
    )
    rollback = control["stage0_window"]["tail_rollback"]
    assert rollback["first_rolled_evicted_seq"] == 19
    rt._build_tail_rollback_prefill(worker, rollback, seq=29, append_identity=(0, 29), start_time=0.0)
    assert worker.generated_tokens == [18]


def test_long_passive_listen_releases_evicted_scheduler_and_worker_checkpoints():
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_plan import record_window_eviction

    session = SimpleNamespace()
    worker = _MiniCPMO45Stage0SessionState(session_id="passive")
    for seq in range(1, 301):
        idle_stop = max(3, seq - 127)
        idle_ranges = [(idle_stop - 1, idle_stop)] if idle_stop > 3 else []
        record_window_eviction(session, [{"seq": seq}], 0, idle_ranges)
        MiniCPMO45Stage0DuplexRuntime._retain_evicted_history(
            worker,
            [_MiniCPMO45WindowUnit([], [], seq=seq, history_before=[seq])],
            {
                "playback_rollback_floor_seq": 0,
                "playback_rollback_idle_ranges": idle_ranges,
            },
        )
    expected = [1, 2, *range(173, 301)]
    assert list(session._minicpmo45_evicted_previous) == list(worker.evicted_sampling_history) == expected
    assert worker.evicted_sampling_history[1] == [1]


@pytest.mark.parametrize("keep_seq,baseline,use_manager", [(0, [90, 91], False), (0, [], True), (1, [90, 91], False)])
@pytest.mark.parametrize("mode", ["basic", "context"])
def test_rollback_across_eviction_restores_previous_and_sampling_history(
    rollback_runtime, mocker, keep_seq, baseline, use_manager, mode
):
    rt = rollback_runtime
    baseline = baseline if mode == "context" else []
    previous_len = 1 + len(baseline) if baseline else 0
    cfg = {
        "duplex_window_config": {
            "sliding_window_mode": mode,
            "basic_window_high_tokens": 9,
            "basic_window_low_tokens": 6,
            "context_max_units": 1,
            "context_previous_max_tokens": 2,
        },
        "duplex_first_append_context_tokens": 1,
        "duplex_window_previous_marker_token_ids": [7],
    }
    first = {"seq": 1, "length": 4, "input_length": 1, "generated_token_ids": [21], "turn_closed": False}
    session = SimpleNamespace(
        request_id="duplex-s.dGVzdA.e.0.r.stage0",
        num_prompt_tokens=6 + previous_len,
        _minicpmo45_window_open_start=5 + previous_len,
        _minicpmo45_window_units=[first],
        _minicpmo45_window_previous_token_ids=baseline,
        _minicpmo45_window_previous_len=previous_len,
        model_intermediate_buffer={"duplex": {"seq": 2, "silence_continuation": True}},
    )
    duplex = {
        "data_plane": True,
        "seq": 3,
        "silence_continuation": True,
        "runtime_config": cfg,
        "playback_rollback_floor_seq": keep_seq,
    }
    append = SimpleNamespace(prompt_token_ids=[0] * 3, model_intermediate_buffer={"duplex": duplex})
    assert prepare_stage0_window(session, append, segment_output_ids=[22])

    def unit(seq, ids, history):
        return _MiniCPMO45WindowUnit(
            [rt._embed_token(t) for t in ids], ids, seq=seq, input_len=1, history_before=history
        )

    worker = _MiniCPMO45Stage0SessionState(
        session_id="test",
        window_enabled=True,
        context_embeds=[rt._embed_token(8)],
        context_token_ids=[8],
        context_prefix_embeds=[rt._embed_token(8)],
        context_prefix_token_ids=[8],
        window_units=[
            unit(1, [11, 21, rt.chunk_eos_token_id, rt.unit_end_token_id], [80]),
            unit(2, [12, 22, rt.chunk_eos_token_id, rt.unit_end_token_id], [80, 21]),
        ],
        pending_window_unit=unit(3, [13], [80, 21, 22]),
        generated_tokens=[80, 21, 22, 23],
    )
    rt._window_replacement_parts(worker, duplex["stage0_window"])
    compacted = [*baseline, 21][-2:] if mode == "context" else []
    assert worker.window_previous_ids == compacted
    rt._window_replacement_parts(
        worker,
        {
            "replace": True,
            "recompute": True,
            "mode": mode,
            "previous_token_ids": compacted,
            "previous_marker_token_ids": [7],
            "replacement_prompt_len": len(append.prompt_token_ids),
        },
    )
    session.num_prompt_tokens = len(append.prompt_token_ids)
    session.model_intermediate_buffer = append.model_intermediate_buffer
    ctrl = _rollback_update(cfg)
    ctrl.model_intermediate_buffer["duplex"]["payload"]["rollback_after_seq"] = keep_seq
    policy = MiniCPMO45SchedulerWindowPolicy()
    manager = mocker.Mock(spec=MiniCPMO45DuplexWindowManager) if use_manager else None
    policy.prepare_append(
        _rollback_scheduler(manager), session, ctrl, segment_output_ids=[23], completed_terminator=rt.chunk_eos_token_id
    )
    plan = ctrl.model_intermediate_buffer["duplex"]["stage0_window"]["tail_rollback"]
    result = rt._build_tail_rollback_prefill(worker, plan, seq=4, append_identity=(0, 4), start_time=0.0)

    if manager is not None:
        if mode == "context":
            manager.truncate_tail_blocks.assert_not_called()
        else:
            manager.truncate_tail_blocks.assert_called_once()
    previous = baseline if keep_seq == 0 else compacted
    previous_with_marker = [7, *previous] if previous else []
    assert session._minicpmo45_window_previous_len == len(previous_with_marker)
    assert session._minicpmo45_window_previous_token_ids == worker.window_previous_ids == previous
    assert worker.generated_tokens == ([80] if keep_seq == 0 else [80, 21])
    assert not getattr(session, "_minicpmo45_evicted_previous", {}) and not worker.evicted_sampling_history
    expected_ids = [8, *previous_with_marker, rt.unit_token_id]
    assert result["input_token_ids"] == (expected_ids[1:] if plan["in_place"] else expected_ids)
    assert session._minicpmo45_window_open_start + 1 == len(expected_ids)
    assert len(ctrl.prompt_token_ids) == len(result["input_token_ids"])


def _rollback_request(runtime, prefix_len, closed_generated, open_generated, *, synthetic_seq=None):
    units = []
    for seq, generated in enumerate(closed_generated, start=1):
        units.append(
            {
                "seq": seq,
                "length": 11 + len(generated) + 2,
                "input_length": 11,
                "generated_token_ids": generated,
                "silence_continuation": seq == synthetic_seq,
                "turn_closed": False,
                "is_interruption": False,
            }
        )
    open_start = prefix_len + sum(unit["length"] for unit in units)
    prompt = [0] * (open_start + 11)
    output = [*open_generated, runtime.chunk_eos_token_id]
    return SimpleNamespace(
        request_id="duplex-s.dGVzdA.e.0.r.stage0",
        prompt_token_ids=prompt,
        _all_token_ids=prompt + output,
        _output_token_ids=output,
        num_prompt_tokens=len(prompt),
        num_computed_tokens=len(prompt) + len(open_generated),
        num_in_flight_tokens=0,
        num_tokens=len(prompt) + len(output),
        block_hashes=[1, 2, 3, 4],
        _minicpmo45_window_open_start=open_start,
        _minicpmo45_window_units=units,
        model_intermediate_buffer={
            "duplex": {"data_plane": True, "seq": 3, "payload": {"type": "audio", "audio": "AAAA", "is_speech": True}}
        },
        _minicpmo45_settled={"seq": 3},
    )


def _rollback_worker_unit(runtime, seq, input_embeds, history, generated=None):
    input_len = input_embeds.shape[0]
    suffix = [] if generated is None else [*generated, runtime.chunk_eos_token_id, runtime.unit_end_token_id]
    return _MiniCPMO45WindowUnit(
        embeds=[input_embeds, *(runtime._embed_token(token) for token in suffix)],
        token_ids=[runtime.unit_token_id, *([10 + seq] * (input_len - 1)), *suffix],
        seq=seq,
        input_len=input_len,
        history_before=history,
    )


@pytest.mark.parametrize(
    "in_place,invalid_cache",
    [
        (True, None),
        (False, None),
        (True, "missing_unit"),
        (True, "short_ids"),
        (True, "short_embeds"),
        (True, "short_closed_embeds"),
        (True, "input_len"),
        (True, "history"),
    ],
)
def test_tail_rollback_in_place_and_fallback_symmetry_between_scheduler_and_worker(
    in_place: bool, invalid_cache: str | None, mocker, rollback_runtime
):
    prefix_tokens = 20
    unit_end_id = rollback_runtime.unit_end_token_id
    listen_id = rollback_runtime.listen_token_id
    turn_eos_id = rollback_runtime.turn_eos_token_id
    chunk_eos_id = rollback_runtime.chunk_eos_token_id

    u1_in_embeds = torch.full((11, 8), 1.5)
    u1_gen_ids = [201, 202, 203]

    u2_in_embeds = torch.full((11, 8), 0.0)
    u2_gen_ids = [301, 302, 303, 304]

    u3_in_embeds = torch.full((11, 8), 9.25)
    u3_gen_ids = [401, 402]

    session = _rollback_request(
        rollback_runtime,
        prefix_tokens,
        [u1_gen_ids, u2_gen_ids],
        u3_gen_ids,
        synthetic_seq=None if invalid_cache in {"short_closed_embeds", "input_len"} else 2,
    )
    duplex_mgr = (
        _make_duplex_mgr(session.request_id, [0, 1, 2, 3, 4], num_cached=4, block_pool=mocker.Mock())
        if in_place
        else None
    )
    scheduler = _rollback_scheduler(duplex_mgr)

    runtime_cfg = {
        "duplex_first_append_context_tokens": prefix_tokens,
        "duplex_window_prefix_tokens": prefix_tokens,
        "duplex_scheduler_token_id": 0,
        "duplex_boundary_token_ids": {
            "turn_eos_token_id": turn_eos_id,
            "listen_token_id": listen_id,
        },
        "duplex_window_config": {
            "sliding_window_mode": "basic",
            "basic_window_high_tokens": 8000,
            "basic_window_low_tokens": 6000,
        },
    }
    update = _rollback_update(runtime_cfg)

    policy = MiniCPMO45SchedulerWindowPolicy()
    replacement_len = policy.prepare_append(
        scheduler,
        session,
        update,
        segment_output_ids=u3_gen_ids,
        completed_terminator=chunk_eos_id,
    )

    worker_state = _MiniCPMO45Stage0SessionState(
        session_id="sess-rb",
        window_enabled=True,
        audio_chunk_idx=3,
        context_embeds=[torch.full((prefix_tokens, 8), 0.5)],
        context_token_ids=[1] * prefix_tokens,
        window_units=[
            _rollback_worker_unit(rollback_runtime, 1, u1_in_embeds, [], u1_gen_ids),
            _rollback_worker_unit(rollback_runtime, 2, u2_in_embeds, list(u1_gen_ids), u2_gen_ids),
        ],
        pending_window_unit=_rollback_worker_unit(rollback_runtime, 3, u3_in_embeds, [*u1_gen_ids, *u2_gen_ids]),
        generated_tokens=[*u1_gen_ids, *u2_gen_ids, *u3_gen_ids],
    )

    duplex_info = update.model_intermediate_buffer["duplex"]
    assert isinstance(duplex_info, dict)
    stage0_window = duplex_info["stage0_window"]
    assert isinstance(stage0_window, dict)
    tail_rb = stage0_window["tail_rollback"]
    assert isinstance(tail_rb, dict)
    if invalid_cache:
        media = worker_state.pending_window_unit
        assert media is not None and media.input_len is not None
        if invalid_cache == "missing_unit":
            media.seq = None
        elif invalid_cache == "short_ids":
            media.token_ids.pop()
        elif invalid_cache == "short_embeds":
            media.embeds = [u3_in_embeds[:-1]]
        elif invalid_cache == "short_closed_embeds":
            worker_state.window_units[1].embeds[0] = u2_in_embeds[:-1]
        elif invalid_cache == "input_len":
            worker_state.window_units[1].input_len = 10
        else:
            worker_state.window_units[1].history_before = None
        rollback_runtime._configure_streaming_processor = lambda state: None
        rollback_runtime._require_special_token_ids = lambda: None
        result = rollback_runtime._stage_prefill_embeddings_only(
            worker_state, None, seq=4, interruption=True, force_listen=True, stage0_window=stage0_window
        )
        assert result["success"] is False
        assert "tail rollback" in result["request_error"]
        assert worker_state.generated_tokens == [*u1_gen_ids, *u2_gen_ids, *u3_gen_ids]
        assert worker_state.pending_window_unit is media
        assert [unit.seq for unit in worker_state.window_units] == [1, 2]
        return

    result = rollback_runtime._build_tail_rollback_prefill(
        worker_state,
        tail_rb,
        seq=4,
        append_identity=(0, 4),
        start_time=0.0,
    )

    inputs_embeds = result["inputs_embeds"]
    input_token_ids = result["input_token_ids"]
    assert isinstance(inputs_embeds, torch.Tensor)
    assert isinstance(input_token_ids, list)
    assert len(update.prompt_token_ids) == inputs_embeds.shape[0] == len(input_token_ids)
    if in_place:
        assert replacement_len is None
        assert session.num_computed_tokens == 34
        assert session.num_prompt_tokens == 34
        assert duplex_mgr is not None
        assert duplex_mgr.req_to_blocks[session.request_id] == [0, 1, 2]
        assert len(update.prompt_token_ids) == 17
        assert result["stage0_window_replaced"] is False

        req_state = SimpleNamespace(mrope_positions=torch.arange(66 * 3).view(3, 66))
        runner = SimpleNamespace(
            input_batch=SimpleNamespace(req_ids=[session.request_id], num_reqs=1),
            model_intermediate_buffer={session.request_id: update.model_intermediate_buffer},
            requests={session.request_id: req_state},
        )
        MiniCPMO45DuplexWorkerHelper.maybe_apply_reanchor(runner)
        assert req_state.mrope_positions.shape == (3, 34)
        assert not hasattr(runner, "_applied_stage0_rollback_ids")
        assert req_state._last_applied_stage0_rollback_id == tail_rb["rollback_id"]
        req_state.mrope_positions = torch.arange(50 * 3).view(3, 50)
        MiniCPMO45DuplexWorkerHelper.maybe_apply_reanchor(runner)
        assert req_state.mrope_positions.shape == (3, 50)
    else:
        assert replacement_len == 51
        assert len(update.prompt_token_ids) == 51
        assert result["stage0_window_replaced"] is True

    assert [u.seq for u in worker_state.window_units] == [1, 3]
    assert [len(u.token_ids) for u in worker_state.window_units] == [17, 13]
    assert worker_state.window_units[0].token_ids[-3:] == [turn_eos_id, listen_id, unit_end_id]
    assert worker_state.window_units[1].token_ids[-2:] == [listen_id, unit_end_id]
    replayed_u3_tensor = torch.cat(worker_state.window_units[1].embeds, dim=0)
    assert torch.equal(replayed_u3_tensor[:11], u3_in_embeds)
    assert worker_state.generated_tokens == list(u1_gen_ids)
    assert worker_state.current_turn_ended is True
    assert worker_state.pending_speech_context is True

    # Feed the real rollback result through Stage 0's preprocess hook. The
    # in-place result is a suffix; the fallback result replaces the full prompt.
    _assert_tail_rollback_token_log(mocker, rollback_runtime, worker_state, session, duplex_info, result, in_place)

    policy.before_book(
        {session.request_id: session},
        SimpleNamespace(num_scheduled_tokens={session.request_id: len(update.prompt_token_ids)}),
    )
    assert session._minicpmo45_settled is None


def _assert_tail_rollback_token_log(mocker, runtime, state, session, duplex, result, in_place):
    from vllm_omni.engine.duplex.token_log import TokenLogConfig
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import stage0
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration

    sink = mocker.patch.object(stage0, "log_token_record")
    mocker.patch(
        "vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni.get_tensor_model_parallel_rank",
        return_value=0,
    )
    runtime.stage_padding_token_id = lambda: 99
    runtime.take_staged_prefill = lambda *_: result
    model = SimpleNamespace(
        model_stage="llm",
        _duplex_data_plane_helper=lambda: runtime,
        _minicpmo45_duplex_session_state=lambda *_: state,
        _minicpmo45_duplex_prefill_kwargs=lambda *_: {"epoch": 0, "seq": 4, "force_listen": True},
        _commit_minicpmo45_duplex_pending_samples=lambda **_: None,
        _minicpmo45_duplex_request_session_map=lambda: {},
        get_input_embeddings=lambda ids: torch.zeros((len(ids), 8)),
    )
    token_offset = session.num_computed_tokens if in_place else 0
    expected_ids = result["input_token_ids"]

    def preprocess():
        return MiniCPMO45OmniForConditionalGeneration.preprocess(
            model,
            torch.zeros(len(expected_ids), dtype=torch.long),
            req_id=session.request_id,
            duplex={**duplex, "session_id": state.session_id},
            _omni_prompt_len=token_offset + len(expected_ids),
            _omni_num_computed_tokens=token_offset,
        )

    plain_ids, plain_embeds, plain_update = preprocess()
    sink.assert_not_called()
    state.token_log = TokenLogConfig(max_ids=0)
    logged_ids, logged_embeds, logged_update = preprocess()
    assert plain_ids.tolist() == logged_ids.tolist() == expected_ids
    torch.testing.assert_close(plain_embeds, logged_embeds, rtol=0, atol=0)
    torch.testing.assert_close(logged_embeds, result["inputs_embeds"], rtol=0, atol=0)
    assert plain_update == logged_update

    sink.assert_called_once()
    record = sink.call_args.kwargs
    assert record["direction"] == "input"
    assert record["token_ids"] == expected_ids
    assert runtime.listen_token_id in record["token_ids"]
    assert not {301, 302, 303, 304, 401, 402}.intersection(record["token_ids"])
    assert record["fields"]["carried_terminator"] is None
    assert record["fields"]["window_replaced"] is (not in_place)
    preprocess()
    sink.assert_called_once()


def test_tail_rollback_restores_exact_history_evicts_over_watermark_and_preserves_speech_latch(rollback_runtime):
    prefix_tokens = 16
    unit_id, unit_end_id = rollback_runtime.unit_token_id, rollback_runtime.unit_end_token_id
    listen_id = rollback_runtime.listen_token_id
    turn_eos_id = rollback_runtime.turn_eos_token_id
    chunk_eos_id = rollback_runtime.chunk_eos_token_id
    chunk_tts_eos_id = rollback_runtime.chunk_tts_eos_token_id

    u1_in_embeds = torch.full((11, 8), 1.0)
    u1_gen_ids = [201, 202, 203]

    u2_in_embeds = torch.full((11, 8), 2.0)
    u2_gen_ids = [301, 302, 303]

    u3_in_embeds = torch.full((11, 8), 3.0)
    u3_gen_ids = [401, 402]

    exact_history_before_u2 = list(range(1000, 1512))
    capped_current_history = [*exact_history_before_u2[5:], *u2_gen_ids, *u3_gen_ids]
    assert len(exact_history_before_u2) == len(capped_current_history) == 512

    session = _rollback_request(rollback_runtime, prefix_tokens, [u1_gen_ids, u2_gen_ids], u3_gen_ids)
    duplex_mgr = _make_duplex_mgr(session.request_id, [0, 1, 2, 3, 4], num_cached=4)

    runtime_cfg = {
        "duplex_first_append_context_tokens": prefix_tokens,
        "duplex_window_prefix_tokens": prefix_tokens,
        "duplex_scheduler_token_id": 0,
        "duplex_window_special_token_ids": [
            unit_id,
            unit_end_id,
            listen_id,
            turn_eos_id,
            chunk_eos_id,
            chunk_tts_eos_id,
        ],
        "duplex_boundary_token_ids": {
            "unit_token_id": unit_id,
            "unit_end_token_id": unit_end_id,
            "listen_token_id": listen_id,
            "turn_eos_token_id": turn_eos_id,
            "chunk_eos_token_id": chunk_eos_id,
            "chunk_tts_eos_token_id": chunk_tts_eos_id,
        },
        "duplex_window_config": {
            "sliding_window_mode": "basic",
            "basic_window_high_tokens": 40,
            "basic_window_low_tokens": 30,
        },
    }
    update = _rollback_update(runtime_cfg)

    policy = MiniCPMO45SchedulerWindowPolicy()
    replacement_len = policy.prepare_append(
        _rollback_scheduler(duplex_mgr, max_model_len=40),
        session,
        update,
        segment_output_ids=u3_gen_ids,
        completed_terminator=chunk_eos_id,
    )
    assert replacement_len == 30
    assert [u["seq"] for u in session._minicpmo45_window_units] == [3]
    duplex_buf = update.model_intermediate_buffer["duplex"]
    assert isinstance(duplex_buf, dict)
    stage0_win = duplex_buf["stage0_window"]
    assert isinstance(stage0_win, dict)
    tail_rb = stage0_win["tail_rollback"]
    assert isinstance(tail_rb, dict)
    assert tail_rb["in_place"] is False
    assert tail_rb["drop_units"] == 2
    assert tail_rb["replayed_has_speech_context"] is True

    worker_state = _MiniCPMO45Stage0SessionState(
        session_id="sess-rb-wm",
        window_enabled=True,
        audio_chunk_idx=3,
        context_embeds=[torch.full((prefix_tokens, 8), 0.5)],
        context_token_ids=[1] * prefix_tokens,
        window_units=[
            _rollback_worker_unit(rollback_runtime, 1, u1_in_embeds, exact_history_before_u2[:-3], u1_gen_ids),
            _rollback_worker_unit(rollback_runtime, 2, u2_in_embeds, list(exact_history_before_u2), u2_gen_ids),
        ],
        pending_window_unit=_rollback_worker_unit(
            rollback_runtime, 3, u3_in_embeds, [*exact_history_before_u2[3:], *u2_gen_ids]
        ),
        generated_tokens=list(capped_current_history),
    )

    result = rollback_runtime._build_tail_rollback_prefill(
        worker_state,
        tail_rb,
        seq=4,
        append_identity=(0, 4),
        start_time=0.0,
    )
    inputs_embeds = result["inputs_embeds"]
    assert isinstance(inputs_embeds, torch.Tensor)
    assert inputs_embeds.shape[0] == replacement_len == 30
    assert [u.seq for u in worker_state.window_units] == [3]
    assert worker_state.generated_tokens == exact_history_before_u2
    assert worker_state.pending_speech_context is True

    session.model_intermediate_buffer = update.model_intermediate_buffer
    session.prompt_token_ids = [0] * replacement_len
    session._all_token_ids = [*([0] * replacement_len), listen_id]
    session.num_prompt_tokens = replacement_len
    session.num_computed_tokens = replacement_len
    session.num_tokens = replacement_len + 1
    session._minicpmo45_settled = None
    policy.observe_progress(session)
    assert session._minicpmo45_settled is not None
    assert session._minicpmo45_settled["turn"].pending_speech_context is True


@pytest.mark.parametrize("keep_seq", [0, 1])
@pytest.mark.parametrize("header", [96, 100])
def test_basic_kv_sink_cannot_pin_an_unheard_unit(rollback_runtime, mocker, header, keep_seq):
    rt = rollback_runtime
    cfg = {
        "duplex_window_prefix_tokens": 95,
        "duplex_first_append_context_tokens": header,
        "duplex_window_config": {
            "sliding_window_mode": "basic",
            "basic_window_high_tokens": 256,
            "basic_window_low_tokens": 208,
        },
    }
    lengths = [128 - header, *([16] * 9)]
    records = [
        {"seq": i, "length": n, "input_length": 9, "generated_token_ids": [i], "silence_continuation": True}
        for i, n in enumerate(lengths, 1)
    ]
    opened = header + sum(lengths)
    session = SimpleNamespace(
        request_id="r",
        num_prompt_tokens=opened + 9,
        num_computed_tokens=opened + 9,
        prompt_token_ids=[0] * (opened + 9),
        _all_token_ids=[0] * (opened + 9),
        _minicpmo45_window_open_start=opened,
        _minicpmo45_window_units=records,
        model_intermediate_buffer={"duplex": {"seq": 11, "silence_continuation": True}},
    )
    manager = mocker.Mock(spec=MiniCPMO45DuplexWindowManager)
    manager.compact_request_blocks.side_effect = lambda rid, *, sink_blocks, num_blocks: 16 * num_blocks
    policy = MiniCPMO45SchedulerWindowPolicy()
    scheduler = _rollback_scheduler(manager)
    duplex = {
        "seq": 12,
        "data_plane": True,
        "silence_continuation": True,
        "runtime_config": cfg,
        "playback_rollback_floor_seq": 0,
    }
    append = SimpleNamespace(prompt_token_ids=[0] * 11, model_intermediate_buffer={"duplex": duplex})
    replacement = policy.prepare_append(
        scheduler, session, append, segment_output_ids=[80], completed_terminator=rt.listen_token_id
    )
    assert ("stage0_reanchor" in duplex) == (header == 96)
    assert (replacement is not None) == (header == 100)
    assert not any(u.get("partial_fragment") or u.get("partial_head") for u in session._minicpmo45_window_units)
    session.num_prompt_tokens = session.num_computed_tokens = replacement or (
        session.num_prompt_tokens + len(append.prompt_token_ids)
    )
    session.model_intermediate_buffer = append.model_intermediate_buffer
    ctrl = _rollback_update(cfg)
    control = ctrl.model_intermediate_buffer["duplex"]
    control.update(seq=13)
    control["payload"]["rollback_after_seq"] = keep_seq
    policy.prepare_append(scheduler, session, ctrl, segment_output_ids=[81], completed_terminator=rt.listen_token_id)
    plan = control["stage0_window"]["tail_rollback"]
    assert (plan["keep_seq"], plan["first_rolled_evicted_seq"]) == (keep_seq, keep_seq + 1)


@pytest.mark.parametrize("evicted_before_decisions", [False, True])
def test_disjoint_listen_ranges_reach_scheduler_and_worker(evicted_before_decisions):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_plan import record_window_eviction

    session = SimpleNamespace()
    worker = _MiniCPMO45Stage0SessionState(session_id="idle")

    def advance(seqs, gaps):
        record_window_eviction(session, [{"seq": seq} for seq in seqs], 0, gaps)
        MiniCPMO45Stage0DuplexRuntime._retain_evicted_history(
            worker,
            [_MiniCPMO45WindowUnit([], [], seq=seq, history_before=[seq]) for seq in seqs],
            {"playback_rollback_floor_seq": 0, "playback_rollback_idle_ranges": gaps},
        )

    gaps = [(2, 261), (262, 521)]
    if evicted_before_decisions:
        advance(range(1, 522), [])
        advance([], gaps)
    else:
        advance([], gaps)
        advance(range(1, 522), [])
    assert list(session._minicpmo45_evicted_previous) == list(worker.evicted_sampling_history) == [1, 261, 521]


@pytest.mark.parametrize("reason", ["replay_disabled", "chunk_manager", "caching_enabled", "no_remove", "zero_cut_pos"])
def test_tail_rollback_respects_replay_opt_out_and_in_place_fallback_guards(reason, mocker, rollback_runtime):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import ChunkWindowManager

    prefix_tokens = 0 if reason == "zero_cut_pos" else 20
    session = _rollback_request(rollback_runtime, prefix_tokens, [[201, 202]], [301])
    if reason == "zero_cut_pos":
        session._minicpmo45_window_units = []
        session._minicpmo45_window_open_start = 0
        session.prompt_token_ids = [0] * 11
        session._all_token_ids = [0] * 11 + [301, rollback_runtime.chunk_eos_token_id]
        session.num_prompt_tokens = 11
        session.num_computed_tokens = 12
        session.num_tokens = 13
        session.model_intermediate_buffer["duplex"]["seq"] = 1

    runtime_cfg = {
        "duplex_first_append_context_tokens": prefix_tokens,
        "duplex_window_prefix_tokens": prefix_tokens,
        "duplex_scheduler_token_id": 0,
        "duplex_boundary_token_ids": {
            "turn_eos_token_id": rollback_runtime.turn_eos_token_id,
            "listen_token_id": rollback_runtime.listen_token_id,
        },
        "duplex_window_config": {
            "sliding_window_mode": "basic",
            "basic_window_high_tokens": 8000,
            "basic_window_low_tokens": 6000,
        },
    }
    update = _rollback_update(runtime_cfg)
    if reason == "replay_disabled":
        update.model_intermediate_buffer["duplex"]["session_window_replay"] = False
    if reason == "zero_cut_pos":
        update.model_intermediate_buffer["duplex"]["seq"] = 2
        update.model_intermediate_buffer["duplex"]["payload"]["rollback_after_seq"] = 0

    if reason == "chunk_manager":
        mgr = ChunkWindowManager.__new__(ChunkWindowManager)
    elif reason == "caching_enabled":
        mgr = _make_duplex_mgr(session.request_id, [0, 1, 2, 3], block_pool=mocker.Mock())
        mgr.enable_caching = True
    elif reason == "no_remove":
        mgr = _make_duplex_mgr(session.request_id, [0, 1, 2, 3], null_block=None)
    else:
        mgr = _make_duplex_mgr(session.request_id, [0, 1, 2, 3], block_pool=mocker.Mock())

    policy = MiniCPMO45SchedulerWindowPolicy()
    replacement_len = policy.prepare_append(
        _rollback_scheduler(mgr),
        session,
        update,
        segment_output_ids=[301],
        completed_terminator=rollback_runtime.chunk_eos_token_id,
    )
    duplex = update.model_intermediate_buffer["duplex"]
    if reason == "replay_disabled":
        assert replacement_len is None
        assert "tail_rollback" not in duplex.get("stage0_window", {})
        return

    assert replacement_len is not None
    tail_rb = duplex["stage0_window"]["tail_rollback"]
    assert tail_rb["in_place"] is False
    assert update.model_intermediate_buffer["meta"]["replace_streaming_prompt"] is True


@pytest.mark.parametrize("case", ["missing_kept", "short_reclose"])
def test_tail_rollback_worker_fails_closed_on_missing_or_short_kept_unit(case, rollback_runtime):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import _UnrecoverableWindowError

    rt = rollback_runtime
    kept_unit = _MiniCPMO45WindowUnit(
        embeds=[torch.ones((2, 8))] if case == "short_reclose" else [torch.ones((14, 8))],
        token_ids=[1, 2] if case == "short_reclose" else [1] * 14,
        seq=1,
        input_len=11,
        history_before=[],
    )
    worker_state = _MiniCPMO45Stage0SessionState(
        session_id="sess-kept-check",
        window_enabled=True,
        audio_chunk_idx=3,
        context_embeds=[torch.ones((20, 8))],
        context_token_ids=[1] * 20,
        window_units=[kept_unit],
        pending_window_unit=_rollback_worker_unit(rt, 3, torch.ones((11, 8)), [201]),
        generated_tokens=[201, 301],
    )
    tail_rb = {
        "mode": "basic",
        "keep_seq": 2 if case == "missing_kept" else 1,
        "cut_pos": 32,
        "kept_unit_count": 2 if case == "missing_kept" else 1,
        "reclose_last_kept": True,
        "rolled_unit_inputs": [(3, 11)],
        "replayed_has_speech_context": True,
        "new_tail_len": 17,
        "in_place": True,
    }
    with pytest.raises(_UnrecoverableWindowError):
        rt._build_tail_rollback_prefill(worker_state, tail_rb, seq=4, append_identity=(0, 4), start_time=0.0)

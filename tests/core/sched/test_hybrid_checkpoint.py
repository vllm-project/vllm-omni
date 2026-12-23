# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU L1 unit tests for PR 2 Hybrid (KV + GDN/Mamba) State Checkpoint & Rollback."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from vllm.v1.request import RequestStatus

from vllm_omni.core.sched.hybrid_checkpoint import (
    HybridCheckpointCoordinator,
    HybridCheckpointError,
    truncate_hybrid_kv_blocks,
)
from vllm_omni.worker_v2.model_states.omni_mamba_hybrid import (
    HybridCheckpointPool,
    apply_hybrid_checkpoint_ops,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass
class _FakeBlock:
    block_id: int
    block_hash: str | None = None


class _FakeBlockPool:
    def __init__(self) -> None:
        self.freed_order: list[int] = []
        self.uncached_ids: list[int] = []

    def free_blocks(self, blocks) -> None:
        for b in blocks:
            self.freed_order.append(b.block_id)

    def _remove_cached_block_hashes(self, block: _FakeBlock) -> None:
        if block.block_hash is None:
            return
        block.block_hash = None
        self.uncached_ids.append(block.block_id)


class _FakeFullAttentionManager:
    def __init__(self, block_size: int, pool: _FakeBlockPool) -> None:
        self.block_size = block_size
        self.block_pool = pool
        self.req_to_blocks: dict[str, list[_FakeBlock]] = {}
        self.num_cached_block: dict[str, int] = {}
        self._partial_hit_reqs: dict[str, object] = {}


class _FakeMambaManager:
    def __init__(self, pool: _FakeBlockPool) -> None:
        self.block_size = 1
        self.block_pool = pool
        self.req_to_blocks: dict[str, list[_FakeBlock]] = {}


class _FakeStagedVec:
    def __init__(self, n: int) -> None:
        self.values = [0] * n
        self.pending: dict[int, int] = {}
        self.applied = 0

    def stage_write_elem(self, idx: int, val: int) -> None:
        self.pending[idx] = val

    def apply(self) -> None:
        for k, v in self.pending.items():
            self.values[k] = v
        self.pending.clear()
        self.applied += 1


class _FakeReqStates:
    def __init__(self, req_id: str, req_idx: int = 0) -> None:
        self.req_id_to_index = {req_id: req_idx}
        self.num_computed_tokens = _FakeStagedVec(4)
        self.num_computed_prefill_tokens = [0] * 4
        self.draft_tokens = torch.ones((4, 3), dtype=torch.long)

    def apply_staged_writes(self) -> None:
        self.num_computed_tokens.apply()


class _FakeBlockTable:
    def __init__(self, max_reqs: int = 4, max_blocks: int = 8) -> None:
        self.num_blocks_per_row = [0] * max_reqs
        self.block_table_np = np.zeros((max_reqs, max_blocks), dtype=np.int32)
        self.staged_rows: list[int] = []

    def stage_write_row(self, req_idx: int) -> None:
        self.staged_rows.append(req_idx)


@dataclass
class _FakeRequest:
    request_id: str
    prompt_token_ids: list[int]
    status: RequestStatus = RequestStatus.RUNNING
    num_computed_tokens: int = 0
    num_cached_tokens: int = 0
    num_output_placeholders: int = 0
    num_in_flight_tokens: int = 0
    spec_token_ids: list[int] = field(default_factory=list)
    block_hashes: list[str] = field(default_factory=list)
    hybrid_checkpoint: object | None = None
    drop_stale_output: bool = False
    num_stale_output_tokens: int = 0
    mm_features: list[Any] = field(default_factory=list)
    num_computed_encoder_tokens: int = 0
    arrival_time: float = 0.0
    sampling_params: Any = None
    output_token_ids: list[int] = field(default_factory=list)
    model_intermediate_buffer: dict[str, Any] | None = None
    additional_information: dict[str, Any] | None = None
    client_index: int = 0
    streaming_queue: list[Any] | None = None

    def __hash__(self) -> int:
        return hash(self.request_id)

    def is_finished(self) -> bool:
        return RequestStatus.is_finished(self.status)

    def __post_init__(self) -> None:
        self._all_token_ids = list(self.prompt_token_ids)
        self._output_token_ids: list[int] = []
        self.num_prompt_tokens = len(self.prompt_token_ids)


def _toy_gdn_step(ssm_state: torch.Tensor, conv_state: torch.Tensor, token_ids: list[int]) -> torch.Tensor:
    """Deterministic nonlinear GDN-like recurrent transition over token_ids."""
    out = None
    for tok in token_ids:
        x = torch.sin(torch.arange(ssm_state.numel(), dtype=torch.float32) * 0.1 + float(tok) * 0.37).view_as(ssm_state)
        gate = torch.sigmoid(torch.tensor(0.25 + (tok % 7) * 0.1))
        ssm_state.mul_(gate).add_(x * (1.0 - gate))
        conv_state.roll(shifts=-1, dims=-1)
        conv_state[..., -1] = float(tok % 19) * 0.05
        out = ssm_state.sum() + conv_state.sum()
    assert out is not None
    return out


def test_save_draft_pause_restore_matches_recompute_bit_for_bit():
    # Live GDN state pool for 2 physical slots, 2 layers: ssm [slots, 2, 4, 4], conv [slots, 2, 4, 3].
    live_ssm = torch.zeros((2, 2, 4, 4), dtype=torch.float32)
    live_conv = torch.zeros((2, 2, 4, 3), dtype=torch.float32)
    live_tensors = [live_ssm, live_conv]

    pool = _FakeBlockPool()
    attn_mgr = _FakeFullAttentionManager(block_size=16, pool=pool)
    mamba_mgr = _FakeMambaManager(pool=pool)
    kv_mgr = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[attn_mgr, mamba_mgr]))

    req_id = "sess-1"
    floor_tokens = list(range(1, 27))  # 26 tokens (1 full block + 10 tokens in block 1)
    draft_tail = list(range(101, 121))  # 20 drafted tokens (triggers block 2 allocation)
    resumed_tokens = list(range(201, 214))  # 13 new 1s audio tokens after user_turn_resumed

    req = _FakeRequest(request_id=req_id, prompt_token_ids=list(floor_tokens), num_computed_tokens=26)
    attn_mgr.req_to_blocks[req_id] = [_FakeBlock(10, "h0"), _FakeBlock(11, "h1")]
    mamba_mgr.req_to_blocks[req_id] = [_FakeBlock(1)]  # physical GDN slot 1

    coord = HybridCheckpointCoordinator(max_slots=4)
    worker_pool = HybridCheckpointPool(max_slots=4)
    req_states = _FakeReqStates(req_id, req_idx=0)
    bt_attn = _FakeBlockTable()
    bt_attn.num_blocks_per_row[0] = 3
    bt_attn.block_table_np[0, :3] = [10, 11, 12]
    bt_flushed = [0]
    mtp_cleared: list[int] = []
    dp_resets: list[tuple[str, int]] = []
    mtp_stub = SimpleNamespace(clear_request=lambda idx: mtp_cleared.append(idx))
    dp_stub = SimpleNamespace(reset_request_checkpoint=lambda rid, tok: dp_resets.append((rid, tok)))

    # 1. Prefill floor_tokens (26 tokens) and SAVE C_floor on the final prefill step.
    coord.arm_save(req_id, tag="floor", encoder_cursor=26)
    _toy_gdn_step(live_ssm[1], live_conv[1], floor_tokens)
    save_op = coord.emit_save_op_if_segment_prefill_complete(req, post_step_computed_tokens=26)
    assert save_op is not None and save_op.op == "save" and save_op.target_tokens == 26
    ops = coord.drain_ops()
    assert (
        apply_hybrid_checkpoint_ops(
            worker_pool,
            ops,
            phase="post_forward",
            live_state_tensors=live_tensors,
            mamba_block_idx_for_req=lambda _: 1,
        )
        == 1
    )

    # 2. Simulate eager_end drafting 20 steps with MTP drafts & extra KV block 12.
    req.prompt_token_ids = list(floor_tokens) + list(draft_tail)
    req._all_token_ids = list(req.prompt_token_ids)
    req.num_prompt_tokens = len(req.prompt_token_ids)
    req.num_computed_tokens = 46
    req.num_output_placeholders = 1
    req.num_in_flight_tokens = 2
    req.spec_token_ids = [999, 998]
    attn_mgr.req_to_blocks[req_id].append(_FakeBlock(12, "h2"))
    _toy_gdn_step(live_ssm[1], live_conv[1], draft_tail)

    # 3. user_turn_resumed -> pause_and_park -> drain 1 in-flight step -> park quiescently.
    assert coord.request_pause_and_park(req, discard_uncommitted=True) is False
    assert req.drop_stale_output is True and req.num_stale_output_tokens == 2
    assert req.spec_token_ids == []
    # Quiescent barrier must reject restore while placeholder > 0.
    with pytest.raises(HybridCheckpointError, match="WAITING_FOR_STREAMING_REQ"):
        coord.prepare_restore(req, kv_mgr, tag="floor", new_prompt_token_ids=resumed_tokens)
    req.num_output_placeholders = 0
    assert coord.finalize_parked_if_quiescent(req) is False  # in-flight tokens still draining
    req.num_in_flight_tokens = 0
    assert coord.finalize_parked_if_quiescent(req) is True
    assert req.status == RequestStatus.WAITING_FOR_STREAMING_REQ

    # 4. Atomic RESTORE C_floor + append resumed_tokens on quiescent barrier.
    restore_op = coord.prepare_restore(
        req,
        kv_mgr,
        tag="floor",
        new_prompt_token_ids=resumed_tokens,
        expected_generation=1,
    )
    assert restore_op.op == "restore"
    assert restore_op.target_tokens == 26
    assert restore_op.keep_num_blocks == 2  # ceil(26 / 16)
    assert req.prompt_token_ids == floor_tokens + resumed_tokens
    assert req.num_computed_tokens == 26
    assert pool.freed_order == [12]  # block 12 freed
    assert pool.uncached_ids == [11]  # half-block 11 (26 % 16 == 10 != 0) uncached!
    assert len(mamba_mgr.req_to_blocks[req_id]) == 1  # Mamba slot preserved in place

    # Worker executes restore pre_forward, then prefills resumed_tokens.
    applied = apply_hybrid_checkpoint_ops(
        worker_pool,
        coord.drain_ops(),
        phase="pre_forward",
        live_state_tensors=live_tensors,
        mamba_block_idx_for_req=lambda _: 1,
        req_states=req_states,
        full_attn_block_tables=[bt_attn],
        apply_block_table_writes=lambda: bt_flushed.__setitem__(0, bt_flushed[0] + 1),
        mtp_state=mtp_stub,
        data_plane=dp_stub,
    )
    assert applied == 1
    assert req_states.num_computed_tokens.values[0] == 26
    assert req_states.num_computed_prefill_tokens[0] == 26
    assert torch.equal(req_states.draft_tokens[0], torch.zeros(3, dtype=torch.long))
    assert bt_attn.num_blocks_per_row[0] == 2
    assert bt_attn.block_table_np[0, 2] == 0
    assert bt_flushed[0] == 1
    assert mtp_cleared == [0]
    assert dp_resets == [(req_id, 26)]

    restored_logit = _toy_gdn_step(live_ssm[1], live_conv[1], resumed_tokens)

    # 5. Reference recompute from scratch over floor_tokens + resumed_tokens must be bit-identical!
    ref_ssm = torch.zeros_like(live_ssm[1])
    ref_conv = torch.zeros_like(live_conv[1])
    ref_logit = _toy_gdn_step(ref_ssm, ref_conv, floor_tokens + resumed_tokens)
    assert torch.equal(live_ssm[1], ref_ssm)
    assert torch.equal(live_conv[1], ref_conv)
    assert torch.equal(restored_logit, ref_logit)


def test_c_turn_half_block_uncache_and_exact_block_boundary():
    pool = _FakeBlockPool()
    attn_mgr = _FakeFullAttentionManager(block_size=16, pool=pool)
    mamba_mgr = _FakeMambaManager(pool=pool)
    kv_mgr = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[attn_mgr, mamba_mgr]))

    # Case A: Non-block-aligned L=37 -> keep 3 blocks, free [4, 3] in reverse, uncache block 2.
    req = _FakeRequest(
        request_id="r-a", prompt_token_ids=list(range(80)), status=RequestStatus.WAITING_FOR_STREAMING_REQ
    )
    attn_mgr.req_to_blocks["r-a"] = [_FakeBlock(i, f"h{i}") for i in range(5)]
    attn_mgr.num_cached_block["r-a"] = 5
    mamba_mgr.req_to_blocks["r-a"] = [_FakeBlock(99)]

    keep = truncate_hybrid_kv_blocks(kv_mgr, req, target_tokens=37)
    assert keep == 3
    assert [b.block_id for b in attn_mgr.req_to_blocks["r-a"]] == [0, 1, 2]
    assert pool.freed_order == [4, 3]
    assert pool.uncached_ids == [2]
    assert attn_mgr.num_cached_block["r-a"] == 2
    assert mamba_mgr.req_to_blocks["r-a"][0].block_id == 99

    # Case B: Exact block boundary L=32 -> keep 2 blocks, NO uncache of block 1.
    pool2 = _FakeBlockPool()
    attn_mgr2 = _FakeFullAttentionManager(block_size=16, pool=pool2)
    kv_mgr2 = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[attn_mgr2]))
    req2 = _FakeRequest(
        request_id="r-b", prompt_token_ids=list(range(64)), status=RequestStatus.WAITING_FOR_STREAMING_REQ
    )
    attn_mgr2.req_to_blocks["r-b"] = [_FakeBlock(i, f"h{i}") for i in range(4)]
    attn_mgr2.num_cached_block["r-b"] = 4

    keep2 = truncate_hybrid_kv_blocks(kv_mgr2, req2, target_tokens=32)
    assert keep2 == 2
    assert pool2.freed_order == [3, 2]
    assert pool2.uncached_ids == []
    assert attn_mgr2.num_cached_block["r-b"] == 2


def test_quiescent_barrier_and_preemption_fail_safe():
    coord = HybridCheckpointCoordinator(max_slots=2)
    worker_pool = HybridCheckpointPool(max_slots=2)
    kv_mgr = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[]))
    live = [torch.randn((2, 2, 4))]

    req = _FakeRequest(
        request_id="r-preempt",
        prompt_token_ids=[1, 2, 3, 4],
        status=RequestStatus.WAITING_FOR_STREAMING_REQ,
        num_computed_tokens=4,
    )
    coord.arm_save("r-preempt", tag="turn")
    op = coord.emit_save_op_if_segment_prefill_complete(req, post_step_computed_tokens=4)
    assert op is not None
    assert coord.allocator.num_free == 1
    apply_hybrid_checkpoint_ops(
        worker_pool,
        coord.drain_ops(),
        phase="post_forward",
        live_state_tensors=live,
        mamba_block_idx_for_req=lambda _: 0,
    )
    assert worker_pool.has_slot(op.slot_id) is True

    # Reject wrong tag, wrong generation, and non-zero async placeholders.
    with pytest.raises(HybridCheckpointError, match="tag mismatch"):
        coord.prepare_restore(req, kv_mgr, tag="floor")
    with pytest.raises(HybridCheckpointError, match="generation mismatch"):
        coord.prepare_restore(req, kv_mgr, tag="turn", expected_generation=99)
    req.num_output_placeholders = 1
    with pytest.raises(HybridCheckpointError, match="placeholders"):
        coord.prepare_restore(req, kv_mgr, tag="turn")
    req.num_output_placeholders = 0

    # Preemption immediately frees slot & emits worker release op.
    rel_op = coord.on_request_preempted_or_finished(req)
    assert rel_op is not None and rel_op.op == "release"
    assert coord.allocator.num_free == 2
    assert req.hybrid_checkpoint is None
    assert coord.get_record("r-preempt") is None
    apply_hybrid_checkpoint_ops(
        worker_pool,
        coord.drain_ops(),
        phase="pre_forward",
        live_state_tensors=live,
        mamba_block_idx_for_req=lambda _: 0,
    )
    assert worker_pool.has_slot(op.slot_id) is False
    # Stale restore after preemption must fail cleanly.
    with pytest.raises(HybridCheckpointError, match="No active hybrid checkpoint"):
        coord.prepare_restore(req, kv_mgr, tag="turn")


@dataclass
class _FakeMMPosition:
    offset: int
    length: int


@dataclass
class _FakeMMFeature:
    identifier: str
    mm_position: _FakeMMPosition


def test_two_tick_pause_and_park_deferred_restore_and_mm_features_truncation():
    from vllm_omni.core.sched.hybrid_checkpoint import DeferredCheckpointRestore

    pool = _FakeBlockPool()
    attn_mgr = _FakeFullAttentionManager(block_size=16, pool=pool)
    mamba_mgr = _FakeMambaManager(pool=pool)
    kv_mgr = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[attn_mgr, mamba_mgr]))
    coord = HybridCheckpointCoordinator(max_slots=2)

    req = _FakeRequest(
        request_id="r-mm",
        prompt_token_ids=list(range(20)),
        status=RequestStatus.RUNNING,
        num_computed_tokens=20,
    )
    req.mm_features = [
        _FakeMMFeature("audio-0", _FakeMMPosition(offset=2, length=13)),  # [2, 15) <= 20 -> KEEP
    ]
    req.num_computed_encoder_tokens = 13
    attn_mgr.req_to_blocks["r-mm"] = [_FakeBlock(0), _FakeBlock(1)]
    mamba_mgr.req_to_blocks["r-mm"] = [_FakeBlock(0)]

    # Save C_floor at target_len = 20.
    coord.arm_save("r-mm", tag="floor", encoder_cursor=13)
    assert coord.emit_save_op_if_segment_prefill_complete(req, post_step_computed_tokens=20) is not None
    coord.drain_ops()

    # Eager-end adds a sub-1s tail audio feature at [21, 29) and starts drafting (1 in-flight placeholder).
    req.prompt_token_ids = list(range(35))
    req._all_token_ids = list(req.prompt_token_ids)
    req.num_prompt_tokens = 35
    req.num_computed_tokens = 35
    req.num_output_placeholders = 1
    req.num_in_flight_tokens = 1
    req.mm_features.append(_FakeMMFeature("audio-draft-tail", _FakeMMPosition(offset=21, length=8)))
    req.num_computed_encoder_tokens = 21
    attn_mgr.req_to_blocks["r-mm"].append(_FakeBlock(2))

    # Tick 1: user_turn_resumed arrives while in-flight step is running -> request_pause_and_park returns False
    # and coordinator queues DeferredCheckpointRestore instead of crashing.
    assert coord.request_pause_and_park(req, discard_uncommitted=True) is False
    assert coord.is_pause_pending("r-mm") is True
    new_audio = [_FakeMMFeature("audio-resumed-1s", _FakeMMPosition(offset=1, length=13))]
    coord.defer_restore(
        "r-mm",
        DeferredCheckpointRestore(
            tag="floor",
            new_prompt_token_ids=list(range(500, 515)),
            new_mm_features=new_audio,
        ),
    )
    assert coord.has_deferred_restore("r-mm") is True

    # In-flight step finishes -> Tick 2 drains and parks quiescently, then applies deferred restore.
    req.num_output_placeholders = 0
    req.num_in_flight_tokens = 0
    assert coord.finalize_parked_if_quiescent(req) is True
    assert req.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    deferred = coord.pop_deferred_restore("r-mm")
    assert deferred is not None
    op = coord.prepare_restore(
        req,
        kv_mgr,
        tag=deferred.tag,
        new_prompt_token_ids=deferred.new_prompt_token_ids,
        new_mm_features=deferred.new_mm_features,
    )
    assert op.op == "restore" and op.target_tokens == 20
    # Draft tail mm_feature dropped; prefix kept at offset=2; resumed feature re-offset to 20+1=21!
    assert [f.identifier for f in req.mm_features] == ["audio-0", "audio-resumed-1s"]
    assert req.mm_features[0].mm_position == _FakeMMPosition(offset=2, length=13)
    assert req.mm_features[1].mm_position == _FakeMMPosition(offset=21, length=13)
    assert req.num_computed_encoder_tokens == 13


def test_omni_mamba_hybrid_auto_binds_live_gdn_tensors_without_prefix_caching():
    from vllm_omni.worker_v2.model_states.omni_mamba_hybrid import OmniMambaHybridModelState

    class _FakeMambaSpec:
        pass

    class _FakeFullAttentionSpec:
        pass

    conv0 = torch.randn((4, 8, 3))
    ssm0 = torch.randn((4, 2, 4, 4))
    conv1 = torch.randn((4, 8, 3))
    ssm1 = torch.randn((4, 2, 4, 4))
    fwd_ctx = {
        "layer.0.linear_attn": SimpleNamespace(kv_cache=[(conv0, ssm0)]),
        "layer.1.linear_attn": SimpleNamespace(kv_cache=[(conv1, ssm1)]),
        "layer.3.self_attn": SimpleNamespace(kv_cache=[torch.randn((2, 4, 16, 2, 8))]),
    }
    kv_cfg = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=_FakeFullAttentionSpec(), layer_names=["layer.3.self_attn"]),
            SimpleNamespace(
                kv_cache_spec=_FakeMambaSpec(),
                layer_names=["layer.0.linear_attn", "layer.1.linear_attn"],
            ),
        ]
    )

    state = OmniMambaHybridModelState.__new__(OmniMambaHybridModelState)
    state.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=fwd_ctx),
    )
    state.hybrid_checkpoint_pool = HybridCheckpointPool(max_slots=4)
    state._mamba_live_state_tensors = []
    state._mamba_kv_group_ids = []

    bound = state._discover_and_bind_mamba_state_tensors(kv_cfg)
    assert bound == 4
    assert state._mamba_kv_group_ids == [1]
    assert state._mamba_live_state_tensors == [conv0, ssm0, conv1, ssm1]


def test_omni_mamba_hybrid_auto_binds_kv_cache_specs_dict():
    """Verify real vLLM KVCacheGroup.kv_cache_specs dict (upstream #61452) binds all GDN tensors."""
    from vllm_omni.worker_v2.model_states.omni_mamba_hybrid import OmniMambaHybridModelState

    class _MambaSpec:
        pass

    class _FullAttentionSpec:
        pass

    conv0 = torch.randn((4, 8, 3))
    ssm0 = torch.randn((4, 2, 4, 4))
    conv1 = torch.randn((4, 8, 3))
    ssm1 = torch.randn((4, 2, 4, 4))
    fwd_ctx = {
        "language_model.model.layers.0.linear_attn": SimpleNamespace(kv_cache=[(conv0, ssm0)]),
        "language_model.model.layers.1.linear_attn": SimpleNamespace(kv_cache=[(conv1, ssm1)]),
        "language_model.model.layers.3.self_attn": SimpleNamespace(kv_cache=[torch.randn((2, 4, 16, 2, 8))]),
    }
    kv_cfg = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_specs={"language_model.model.layers.3.self_attn": _FullAttentionSpec()},
                layer_names=["language_model.model.layers.3.self_attn"],
            ),
            SimpleNamespace(
                kv_cache_specs={
                    "language_model.model.layers.0.linear_attn": _MambaSpec(),
                    "language_model.model.layers.1.linear_attn": _MambaSpec(),
                },
                layer_names=[
                    "language_model.model.layers.0.linear_attn",
                    "language_model.model.layers.1.linear_attn",
                ],
            ),
        ]
    )

    state = OmniMambaHybridModelState.__new__(OmniMambaHybridModelState)
    state.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=fwd_ctx),
    )
    state.hybrid_checkpoint_pool = HybridCheckpointPool(max_slots=4)
    state._mamba_live_state_tensors = []
    state._mamba_tensor_group_ids = []
    state._mamba_kv_group_ids = []

    bound = state._discover_and_bind_mamba_state_tensors(kv_cfg)
    assert bound == 4
    assert state._mamba_kv_group_ids == [1]
    assert state._mamba_tensor_group_ids == [1, 1, 1, 1]
    assert state._mamba_live_state_tensors == [conv0, ssm0, conv1, ssm1]


def test_queued_turn_save_does_not_overwrite_active_floor_prefill(monkeypatch):
    from vllm_omni.core.sched.hybrid_checkpoint import CHECKPOINT_SAVE_TAG_KEY
    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler, OmniSchedulerMixin

    sched = OmniARScheduler.__new__(OmniARScheduler)
    sched.requests = {}
    sched._window_policy = None
    coord = sched._hybrid_checkpoint_coordinator = HybridCheckpointCoordinator(max_slots=2)
    queued = []

    def admit_or_queue(self, req):
        if req.request_id in self.requests:
            queued.append(req)
        else:
            self.requests[req.request_id] = req

    monkeypatch.setattr(OmniSchedulerMixin, "add_request", admit_or_queue)
    floor = _FakeRequest("r", [1, 2], model_intermediate_buffer={CHECKPOINT_SAVE_TAG_KEY: "floor"})
    turn = _FakeRequest("r", [3], model_intermediate_buffer={CHECKPOINT_SAVE_TAG_KEY: "turn"})
    sched.add_request(floor)
    assert coord.emit_save_op_if_segment_prefill_complete(floor, post_step_computed_tokens=1) is None
    sched.add_request(turn)
    assert queued == [turn]
    op = coord.emit_save_op_if_segment_prefill_complete(floor, post_step_computed_tokens=2)
    assert op is not None and op.tag == "floor"
    coord.on_request_preempted_or_finished(floor)
    coord.arm_save("r", tag="floor")
    after_resume = coord.emit_save_op_if_segment_prefill_complete(floor, post_step_computed_tokens=2)
    assert after_resume is not None and after_resume.generation > op.generation


def test_scheduler_pause_and_park_preempts_running_and_avoids_double_enqueue():
    """Active-draft rollback preempts RUNNING drafts in add_request() and never double-enqueues."""
    from vllm_omni.core.sched.hybrid_checkpoint import (
        CHECKPOINT_PAUSE_AND_PARK_KEY,
        CHECKPOINT_RESTORE_TAG_KEY,
    )
    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler

    class _MiniQueue(list):
        def add_request(self, req: Any) -> None:
            self.append(req)

        def remove_requests(self, reqs: Any) -> None:
            for r in reqs:
                if r in self:
                    self.remove(r)

    pool = _FakeBlockPool()
    attn_mgr = _FakeFullAttentionManager(block_size=16, pool=pool)
    mamba_mgr = _FakeMambaManager(pool=pool)
    attn_mgr.req_to_blocks["r-draft"] = [_FakeBlock(0), _FakeBlock(1)]
    mamba_mgr.req_to_blocks["r-draft"] = [_FakeBlock(99)]
    kv_mgr = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[attn_mgr, mamba_mgr]))
    req = _FakeRequest(request_id="r-draft", prompt_token_ids=list(range(20)))
    req.arrival_time = 0.0
    req.sampling_params = None

    coord = HybridCheckpointCoordinator(max_slots=4)
    coord.arm_save("r-draft", tag="floor")
    req.num_computed_tokens = 20
    assert coord.emit_save_op_if_segment_prefill_complete(req, post_step_computed_tokens=20) is not None
    coord.drain_ops()

    # Draft is RUNNING with 1 in-flight step.
    req.status = RequestStatus.RUNNING
    req.num_in_flight_tokens = 1
    req.num_output_placeholders = 1
    req.output_token_ids = [99, 100]
    req._all_token_ids = list(range(20)) + [99, 100]

    sched = OmniARScheduler.__new__(OmniARScheduler)
    sched.requests = {"r-draft": req}
    sched.running = [req]
    sched.waiting = _MiniQueue()
    sched.kv_holding_waiting = _MiniQueue()
    sched.deferred_waiting = set()
    sched.num_waiting_for_streaming_input = 0
    sched._window_policy = None
    sched._overflowed_streaming_requests = set()
    sched._hybrid_checkpoint_coordinator = coord
    sched.kv_cache_manager = kv_mgr
    sched.vllm_config = SimpleNamespace(model_config=SimpleNamespace(stage_id=0))
    sched.chunk_transfer_adapter = None
    sched._new_prompt_len_snapshot = {}

    enqueued: list[Any] = []

    def _enqueue(r: Any) -> None:
        enqueued.append(r)
        sched.waiting.add_request(r)

    sched._enqueue_waiting_request = _enqueue  # type: ignore[method-assign]

    # Case 1: pause_and_park + restore arrives in add_request() while RUNNING with in-flight step.
    incoming = _FakeRequest(
        request_id="r-draft",
        prompt_token_ids=[500, 501],
    )
    incoming.arrival_time = 1.0
    incoming.sampling_params = None
    incoming.model_intermediate_buffer = {
        CHECKPOINT_PAUSE_AND_PARK_KEY: True,
        CHECKPOINT_RESTORE_TAG_KEY: "floor",
    }
    incoming.additional_information = None
    OmniARScheduler.add_request(sched, incoming)  # type: ignore[arg-type]

    # Preempted immediately into pending pause + deferred restore without double enqueue.
    assert coord.is_pause_pending("r-draft") is True
    assert coord.has_deferred_restore("r-draft") is True
    assert len(enqueued) == 0

    # Tick 2: in-flight step finishes -> finalize_parked_if_quiescent + deferred restore -> enqueued ONCE.
    req.num_in_flight_tokens = 0
    req.num_output_placeholders = 0
    assert coord.finalize_parked_if_quiescent(req) is True
    sched.running.remove(req)
    sched.num_waiting_for_streaming_input += 1
    deferred = coord.pop_deferred_restore("r-draft")
    assert deferred is not None
    OmniARScheduler._apply_hybrid_checkpoint_restore(
        sched,
        req,
        restore_tag=deferred.tag,
        expected_gen=deferred.expected_generation,
        save_tag=deferred.save_tag_after,
        enc_cursor=deferred.encoder_cursor,
        new_prompt_token_ids=deferred.new_prompt_token_ids,
        new_mm_features=deferred.new_mm_features,
        arrival_time=deferred.arrival_time,
        sampling_params=deferred.sampling_params,
        perf_chunk=deferred.perf_chunk,
        enqueue=True,
    )
    assert len(enqueued) == 1
    assert req.status == RequestStatus.WAITING
    assert req.prompt_token_ids == list(range(20)) + [500, 501]

    # Case 2: _update_request_as_session on a non-kv_holding (stopped) path does NOT enqueue inside
    # _apply_hybrid_checkpoint_restore, preventing double-enqueue when _handle_stopped_request runs.
    enqueued.clear()
    sched.waiting.clear()
    req.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    req.num_output_placeholders = 0
    req.num_in_flight_tokens = 0
    update = SimpleNamespace(
        prompt_token_ids=[600],
        mm_features=None,
        arrival_time=2.0,
        sampling_params=None,
        model_intermediate_buffer={CHECKPOINT_RESTORE_TAG_KEY: "floor"},
        additional_information=None,
    )
    applied = OmniARScheduler._update_request_as_session(sched, req, update)  # type: ignore[arg-type]
    assert applied is True
    assert len(enqueued) == 0  # _handle_stopped_request owns the single enqueue!


def test_scheduler_missing_checkpoint_restore_fails_only_its_own_session():
    """Missing/preempted checkpoint restore must fail only that session, never crash Stage 0."""
    from vllm.v1.engine import FinishReason

    from vllm_omni.core.sched.hybrid_checkpoint import (
        CHECKPOINT_PAUSE_AND_PARK_KEY,
        CHECKPOINT_RESTORE_TAG_KEY,
    )
    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler

    class _MiniQueue(list):
        def add_request(self, req: Any) -> None:
            self.append(req)

        def remove_requests(self, reqs: Any) -> None:
            for r in reqs:
                if r in self:
                    self.remove(r)

    def _make_scheduler() -> tuple[OmniARScheduler, _FakeRequest, list[tuple[tuple[str, ...], RequestStatus]]]:
        pool = _FakeBlockPool()
        attn_mgr = _FakeFullAttentionManager(block_size=16, pool=pool)
        mamba_mgr = _FakeMambaManager(pool=pool)
        kv_mgr = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[attn_mgr, mamba_mgr]))

        healthy = _FakeRequest(request_id="r-healthy", prompt_token_ids=[1, 2, 3])
        healthy.status = RequestStatus.RUNNING
        healthy.client_index = 0

        sched = OmniARScheduler.__new__(OmniARScheduler)
        sched.requests = {"r-healthy": healthy}
        sched.running = [healthy]
        sched.waiting = _MiniQueue()
        sched.kv_holding_waiting = _MiniQueue()
        sched.deferred_waiting = set()
        sched.num_waiting_for_streaming_input = 0
        sched._window_policy = None
        sched._streaming_context_overflow = {}
        sched._overflowed_streaming_requests = set()
        sched._hybrid_checkpoint_coordinator = HybridCheckpointCoordinator(max_slots=4)
        sched.kv_cache_manager = kv_mgr
        sched.vllm_config = SimpleNamespace(model_config=SimpleNamespace(stage_id=0))
        sched.chunk_transfer_adapter = None
        sched._new_prompt_len_snapshot = {}

        finished_calls: list[tuple[tuple[str, ...], RequestStatus]] = []

        def _fake_finish(request_ids: Any, finished_status: RequestStatus) -> list[Any]:
            ids = (request_ids,) if isinstance(request_ids, str) else tuple(request_ids)
            finished_calls.append((ids, finished_status))
            done = []
            for rid in ids:
                req = sched.requests.pop(rid, None)
                if req is None:
                    continue
                if req.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                    sched.num_waiting_for_streaming_input -= 1
                sched.waiting.remove_requests((req,))
                sched.kv_holding_waiting.remove_requests((req,))
                if req in sched.running:
                    sched.running.remove(req)
                req.status = finished_status
                done.append(req)
            return done

        sched.finish_requests = _fake_finish  # type: ignore[method-assign]
        return sched, healthy, finished_calls

    # Case 1: Parked session after KV preemption (checkpoint dropped while session stays open).
    sched, healthy, finished_calls = _make_scheduler()
    preempted = _FakeRequest(request_id="r-preempted", prompt_token_ids=[10, 11, 12])
    preempted.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    preempted.client_index = 2
    preempted.streaming_queue = ["stale-queued-update"]
    preempted.arrival_time = 0.0
    preempted.sampling_params = None
    sched.requests["r-preempted"] = preempted
    sched.kv_holding_waiting.add_request(preempted)
    sched.num_waiting_for_streaming_input = 1

    coord = sched._hybrid_checkpoint_coordinator
    coord.arm_save("r-preempted", tag="turn")
    preempted.num_computed_tokens = 3
    assert coord.emit_save_op_if_segment_prefill_complete(preempted, post_step_computed_tokens=3) is not None
    coord.on_request_preempted_or_finished(preempted)

    update = SimpleNamespace(
        prompt_token_ids=[20],
        mm_features=None,
        arrival_time=1.0,
        sampling_params=None,
        model_intermediate_buffer={CHECKPOINT_RESTORE_TAG_KEY: "turn"},
        additional_information=None,
    )
    applied = OmniARScheduler._update_request_as_session(sched, preempted, update)  # type: ignore[arg-type]
    assert applied is False
    assert finished_calls == [(("r-preempted",), RequestStatus.FINISHED_ERROR)]
    assert sched.num_waiting_for_streaming_input == 0
    assert preempted.streaming_queue == []
    assert "r-preempted" in sched._overflowed_streaming_requests
    assert "r-healthy" in sched.requests and healthy in sched.running

    outputs: dict[int, list[Any]] = {}
    sched._emit_streaming_context_overflow_outputs(outputs)
    assert len(outputs[2]) == 1
    assert outputs[2][0].request_id == "r-preempted"
    assert outputs[2][0].finish_reason == FinishReason.ERROR
    assert "No active hybrid checkpoint" in str(outputs[2][0].stop_reason)
    assert 0 not in outputs

    # Case 2: Running session receives pause_and_park + restore without a saved turn checkpoint.
    sched2, healthy2, finished_calls2 = _make_scheduler()
    barge = _FakeRequest(request_id="r-barge", prompt_token_ids=[30, 31])
    barge.status = RequestStatus.RUNNING
    barge.num_in_flight_tokens = 0
    barge.num_output_placeholders = 0
    barge.client_index = 1
    barge.arrival_time = 0.0
    barge.sampling_params = None
    sched2.requests["r-barge"] = barge
    sched2.running.append(barge)

    incoming = _FakeRequest(request_id="r-barge", prompt_token_ids=[40])
    incoming.arrival_time = 1.0
    incoming.sampling_params = None
    incoming.model_intermediate_buffer = {
        CHECKPOINT_PAUSE_AND_PARK_KEY: True,
        CHECKPOINT_RESTORE_TAG_KEY: "turn",
    }
    incoming.additional_information = None
    OmniARScheduler.add_request(sched2, incoming)  # type: ignore[arg-type]

    assert finished_calls2 == [(("r-barge",), RequestStatus.FINISHED_ERROR)]
    assert sched2.num_waiting_for_streaming_input == 0
    assert "r-barge" in sched2._streaming_context_overflow
    assert "r-healthy" in sched2.requests and healthy2 in sched2.running

    # Case 3: Stopped-request path leaves single free to _handle_stopped_request (no double free).
    sched3, healthy3, finished_calls3 = _make_scheduler()
    stopped = _FakeRequest(request_id="r-stopped", prompt_token_ids=[50, 51])
    stopped.status = RequestStatus.FINISHED_STOPPED
    stopped.num_in_flight_tokens = 0
    stopped.num_output_placeholders = 0
    stopped.client_index = 3
    stopped.arrival_time = 0.0
    stopped.sampling_params = None
    sched3.requests["r-stopped"] = stopped

    stopped_update = SimpleNamespace(
        prompt_token_ids=[60],
        mm_features=None,
        arrival_time=1.0,
        sampling_params=None,
        model_intermediate_buffer={
            CHECKPOINT_PAUSE_AND_PARK_KEY: True,
            CHECKPOINT_RESTORE_TAG_KEY: "turn",
        },
        additional_information=None,
    )
    applied3 = OmniARScheduler._update_request_as_session(sched3, stopped, stopped_update)  # type: ignore[arg-type]
    assert applied3 is False
    assert finished_calls3 == []
    assert sched3.num_waiting_for_streaming_input == 0
    assert "r-stopped" in sched3._streaming_context_overflow
    assert "r-healthy" in sched3.requests and healthy3 in sched3.running

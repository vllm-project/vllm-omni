# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Scheduler-side Hybrid (KV + GDN/Mamba) State Checkpoint & Rollback Protocol.

Provides a zero-recompute, quiescent-barrier checkpoint/rollback primitive for
hybrid attention + recurrent (Gated DeltaNet / Mamba) streaming sessions such as
Fish Audio Realtime1-Mini-Thinker:

- **Quiescent barrier**: ``save`` / ``restore`` execute only at the
  ``WAITING_FOR_STREAMING_REQ`` barrier once all in-flight steps and async
  placeholders have drained (``num_output_placeholders == 0``), eliminating
  races with ``async_scheduling`` and MTP speculative verification.
- **Mutually exclusive 1-slot pool**: each active duplex session owns at most
  one checkpoint slot because ``C_floor`` (eager-end integer-second boundary)
  and ``C_turn`` (post-user-turn boundary before ``<|im_start|>assistant``)
  never overlap in lifetime.
- **KV + GDN split**: ``truncate_hybrid_kv_blocks`` shrinks Full-Attention KV
  blocks to ``ceil(L / block_size)`` (uncaching a partial tail block if prefix
  caching is active) while preserving the physical Mamba/GDN state slot in place.
- **Fail-safe preemption**: if a checkpointed request is preempted or finished,
  its checkpoint slot is immediately released so the session never resumes from
  stale recurrent state.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, is_dataclass, replace
from typing import Any, Literal

from vllm.v1.request import RequestStatus

HybridCheckpointTag = Literal["floor", "turn"]
HybridCheckpointOpKind = Literal["save", "restore", "release"]

CHECKPOINT_SAVE_TAG_KEY = "hybrid_checkpoint_save_tag"
CHECKPOINT_RESTORE_TAG_KEY = "hybrid_checkpoint_restore_tag"
CHECKPOINT_GENERATION_KEY = "hybrid_checkpoint_generation"
CHECKPOINT_ENCODER_CURSOR_KEY = "hybrid_checkpoint_encoder_cursor"
CHECKPOINT_PAUSE_AND_PARK_KEY = "hybrid_checkpoint_pause_and_park"
ORDERED_CONTROL_BARRIER_KEY = "ordered_control_barrier"


@dataclass
class HybridCheckpointRecord:
    """Scheduler-owned metadata for one active session's saved hybrid checkpoint."""

    tag: HybridCheckpointTag
    generation: int
    slot_id: int
    saved_num_computed_tokens: int
    saved_prompt_len: int
    saved_encoder_cursor: int = 0


@dataclass(frozen=True, slots=True)
class HybridCheckpointOp:
    """Atomic scheduler -> MRv2 worker checkpoint op piggybacked on ``OmniSchedulerOutput``."""

    op: HybridCheckpointOpKind
    request_id: str
    slot_id: int
    tag: HybridCheckpointTag | None = None
    generation: int = 0
    target_tokens: int = 0
    keep_num_blocks: int = 0
    append_token_ids: tuple[int, ...] = ()
    max_tokens: int = 0


class HybridCheckpointError(RuntimeError):
    """Raised when a checkpoint save/restore violates the quiescent-barrier contract."""


@dataclass
class DeferredCheckpointRestore:
    """Restore directive queued while a RUNNING request drains its <=1 in-flight step."""

    tag: HybridCheckpointTag
    expected_generation: int | None = None
    save_tag_after: HybridCheckpointTag | None = None
    encoder_cursor: int = 0
    new_prompt_token_ids: list[int] | None = None
    new_mm_features: list[Any] | None = None
    arrival_time: float | None = None
    sampling_params: Any | None = None
    perf_chunk: Any | None = None


def _shift_mm_feature(feat: Any, delta: int) -> Any:
    """Return a shallow copy of a vLLM ``MultiModalFeatureSpec`` with ``mm_position.offset += delta``."""
    pos = getattr(feat, "mm_position", None)
    if pos is None or delta == 0:
        return feat
    new_offset = int(getattr(pos, "offset", 0)) + int(delta)
    if is_dataclass(pos) and not isinstance(pos, type):
        new_pos: Any = replace(pos, offset=new_offset)
    elif isinstance(pos, dict):
        new_pos = {**pos, "offset": new_offset}
    else:
        import copy

        new_pos = copy.copy(pos)
        new_pos.offset = new_offset
    if is_dataclass(feat) and not isinstance(feat, type):
        return replace(feat, mm_position=new_pos)
    import copy

    new_feat = copy.copy(feat)
    new_feat.mm_position = new_pos
    return new_feat


def _truncate_and_append_mm_features(
    request: Any,
    target_len: int,
    new_mm_features: Sequence[Any] | None = None,
) -> None:
    """Truncate ``request.mm_features`` to ``[0, target_len)`` and append re-offset suffix features."""
    mm_features = getattr(request, "mm_features", None)
    if isinstance(mm_features, list):
        kept: list[Any] = []
        for feat in mm_features:
            pos = getattr(feat, "mm_position", None)
            if pos is None:
                continue
            offset = int(pos["offset"] if isinstance(pos, dict) else getattr(pos, "offset", 0))
            length = int(pos["length"] if isinstance(pos, dict) else getattr(pos, "length", 0))
            if offset + length <= target_len:
                kept.append(feat)
        if new_mm_features:
            for feat in new_mm_features:
                kept.append(_shift_mm_feature(feat, target_len))
        request.mm_features = kept
        if hasattr(request, "num_computed_encoder_tokens"):
            try:
                computed_enc = sum(
                    int(
                        f.mm_position["length"]
                        if isinstance(f.mm_position, dict)
                        else getattr(f.mm_position, "length", 0)
                    )
                    for f in kept
                    if int(
                        f.mm_position["offset"]
                        if isinstance(f.mm_position, dict)
                        else getattr(f.mm_position, "offset", 0)
                    )
                    < target_len
                )
                request.num_computed_encoder_tokens = min(
                    int(getattr(request, "num_computed_encoder_tokens", computed_enc)),
                    computed_enc,
                )
            except (AttributeError, TypeError):
                pass
    mm_positions = getattr(request, "mm_positions", None)
    if isinstance(mm_positions, list):
        kept_pos = [
            p
            for p in mm_positions
            if int(p["offset"] if isinstance(p, dict) else getattr(p, "offset", 0))
            + int(p["length"] if isinstance(p, dict) else getattr(p, "length", 0))
            <= target_len
        ]
        if new_mm_features:
            for feat in new_mm_features:
                shifted = _shift_mm_feature(feat, target_len)
                pos = getattr(shifted, "mm_position", None)
                if pos is not None:
                    kept_pos.append(pos)
        request.mm_positions = kept_pos


class HybridCheckpointSlotAllocator:
    """Fixed-capacity slot allocator with one active slot per (request, tag)."""

    def __init__(self, max_slots: int) -> None:
        if max_slots < 0:
            raise ValueError(f"max_slots must be >= 0, got {max_slots}")
        self.max_slots = int(max_slots)
        self._free: list[int] = list(range(self.max_slots - 1, -1, -1))
        self._req_to_slot: dict[str, int] = {}

    @property
    def num_free(self) -> int:
        return len(self._free)

    def get(self, request_id: str) -> int | None:
        return self._req_to_slot.get(request_id)

    def acquire(self, request_id: str) -> int:
        existing = self._req_to_slot.get(request_id)
        if existing is not None:
            return existing
        if not self._free:
            raise HybridCheckpointError(
                f"No free hybrid checkpoint slots (capacity={self.max_slots}) for request {request_id}"
            )
        slot_id = self._free.pop()
        self._req_to_slot[request_id] = slot_id
        return slot_id

    def release(self, request_id: str) -> int | None:
        slot_id = self._req_to_slot.pop(request_id, None)
        if slot_id is not None:
            self._free.append(slot_id)
        return slot_id


def _is_mamba_manager(manager: Any) -> bool:
    cls_name = type(manager).__name__
    if "Mamba" in cls_name or "Linear" in cls_name:
        return True
    kv_spec = getattr(manager, "kv_cache_spec", None)
    if kv_spec is not None and "Mamba" in type(kv_spec).__name__:
        return True
    return False


def _uncache_partial_tail_block(block_pool: Any, tail_block: Any) -> None:
    """Remove any prefix-cache hash binding from a partially overwritten tail block."""
    if tail_block is None:
        return
    block_hash = getattr(tail_block, "block_hash", None)
    if block_hash is None:
        return
    remove_hashes = getattr(block_pool, "_remove_cached_block_hashes", None)
    if callable(remove_hashes):
        # Upstream vLLM BlockPool._remove_cached_block_hashes(block) takes a single KVCacheBlock.
        try:
            remove_hashes(tail_block)
            return
        except (TypeError, AttributeError):
            pass
    # Fallback for custom/mocked block pools: clear the hash attribute directly.
    evict = getattr(block_pool, "evict_blocks", None)
    if callable(evict):
        try:
            evict([tail_block])
        except (TypeError, AttributeError, KeyError):
            pass
    if hasattr(tail_block, "reset_hash"):
        tail_block.reset_hash()
    else:
        try:
            tail_block.block_hash = None
        except AttributeError:
            pass


def truncate_hybrid_kv_blocks(
    kv_cache_manager: Any,
    request: Any,
    target_tokens: int,
) -> int:
    """Truncate Full-Attention KV blocks to ``ceil(target_tokens / block_size)``.

    - Full-Attention / non-Mamba KV managers free ``blocks[keep_blocks:]`` in
      reverse order. If ``target_tokens % block_size != 0``, the kept tail block
      is uncached from prefix-hash tables so no concurrent request can read
      partially overwritten KV entries.
    - Mamba / GDN managers keep their physical state slot untouched in place.

    Returns ``keep_blocks`` for the primary Full-Attention KV group (0 if none).
    """
    if target_tokens < 0:
        raise ValueError(f"target_tokens must be >= 0, got {target_tokens}")
    req_id = request.request_id
    coordinator = getattr(kv_cache_manager, "coordinator", None)
    managers = getattr(coordinator, "single_type_managers", None) if coordinator is not None else None
    if managers is None:
        # Allow passing a single manager directly in unit tests.
        managers = [kv_cache_manager] if hasattr(kv_cache_manager, "req_to_blocks") else []

    primary_keep_blocks = 0
    for mgr in managers:
        if _is_mamba_manager(mgr):
            # Mamba/GDN recurrent state lives in a single physical slot; keep it in place.
            continue
        req_to_blocks = getattr(mgr, "req_to_blocks", None)
        if not isinstance(req_to_blocks, dict) or req_id not in req_to_blocks:
            continue
        blocks = req_to_blocks[req_id]
        block_size = int(getattr(mgr, "block_size", getattr(kv_cache_manager, "block_size", 16)))
        keep_blocks = math.ceil(target_tokens / block_size) if target_tokens > 0 else 0
        if keep_blocks > len(blocks):
            raise HybridCheckpointError(
                f"Cannot truncate request {req_id} to {target_tokens} tokens "
                f"(keep_blocks={keep_blocks} > allocated={len(blocks)})"
            )
        tail_to_free = blocks[keep_blocks:]
        if tail_to_free:
            block_pool = getattr(mgr, "block_pool", getattr(kv_cache_manager, "block_pool", None))
            if block_pool is not None:
                block_pool.free_blocks(reversed(tail_to_free))
            req_to_blocks[req_id] = blocks[:keep_blocks]

        # Guard against dirty half-block hits when prefix caching is enabled.
        is_partial_tail = target_tokens > 0 and (target_tokens % block_size) != 0
        if is_partial_tail and keep_blocks > 0:
            block_pool = getattr(mgr, "block_pool", getattr(kv_cache_manager, "block_pool", None))
            _uncache_partial_tail_block(block_pool, req_to_blocks[req_id][keep_blocks - 1])
            max_cached = keep_blocks - 1
        else:
            max_cached = keep_blocks

        num_cached_block = getattr(mgr, "num_cached_block", None)
        if isinstance(num_cached_block, dict) and req_id in num_cached_block:
            num_cached_block[req_id] = min(int(num_cached_block[req_id]), max_cached)
        partial_hits = getattr(mgr, "_partial_hit_reqs", None)
        if isinstance(partial_hits, dict):
            partial_hits.pop(req_id, None)

        if primary_keep_blocks == 0:
            primary_keep_blocks = keep_blocks

    # Keep request-level block hashes consistent with truncated prefix length.
    block_hashes = getattr(request, "block_hashes", None)
    if isinstance(block_hashes, list) and len(block_hashes) > primary_keep_blocks:
        del block_hashes[primary_keep_blocks:]
    return primary_keep_blocks


_EMPTY_CHECKPOINT_DIRECTIVE: tuple[HybridCheckpointTag | None, HybridCheckpointTag | None, int | None, int, bool] = (
    None,
    None,
    None,
    0,
    False,
)


def _extract_scalar(info: dict[str, Any], key: str) -> Any:
    val = info.get(key)
    if isinstance(val, list) and len(val) == 1:
        return val[0]
    return val


def extract_checkpoint_directive(
    info: Any,
) -> tuple[HybridCheckpointTag | None, HybridCheckpointTag | None, int | None, int, bool]:
    """Read optional checkpoint directives from ``model_intermediate_buffer`` or ``additional_information``."""
    if info is None:
        return _EMPTY_CHECKPOINT_DIRECTIVE
    if not isinstance(info, dict):
        if hasattr(info, "entries"):
            from vllm_omni.engine.serialization import deserialize_additional_information

            info = deserialize_additional_information(info)
        if not isinstance(info, dict):
            return _EMPTY_CHECKPOINT_DIRECTIVE
    if type(info) is dict and (
        CHECKPOINT_SAVE_TAG_KEY not in info
        and CHECKPOINT_RESTORE_TAG_KEY not in info
        and CHECKPOINT_GENERATION_KEY not in info
        and CHECKPOINT_ENCODER_CURSOR_KEY not in info
        and CHECKPOINT_PAUSE_AND_PARK_KEY not in info
    ):
        return _EMPTY_CHECKPOINT_DIRECTIVE

    save_tag = _extract_scalar(info, CHECKPOINT_SAVE_TAG_KEY)
    restore_tag = _extract_scalar(info, CHECKPOINT_RESTORE_TAG_KEY)
    gen = _extract_scalar(info, CHECKPOINT_GENERATION_KEY)
    cursor = _extract_scalar(info, CHECKPOINT_ENCODER_CURSOR_KEY)
    pause_and_park = bool(_extract_scalar(info, CHECKPOINT_PAUSE_AND_PARK_KEY) or False)
    if save_tag is not None and save_tag not in ("floor", "turn"):
        raise ValueError(f"Invalid {CHECKPOINT_SAVE_TAG_KEY}: {save_tag!r}")
    if restore_tag is not None and restore_tag not in ("floor", "turn"):
        raise ValueError(f"Invalid {CHECKPOINT_RESTORE_TAG_KEY}: {restore_tag!r}")
    return (
        save_tag,
        restore_tag,
        None if gen is None else int(gen),
        0 if cursor is None else int(cursor),
        pause_and_park,
    )


class HybridCheckpointCoordinator:
    """Scheduler-side state machine enforcing the quiescent-barrier checkpoint protocol."""

    def __init__(self, max_slots: int = 64) -> None:
        self.allocator = HybridCheckpointSlotAllocator(max_slots=max_slots)
        self._records: dict[str, dict[HybridCheckpointTag, HybridCheckpointRecord]] = {}
        self._latest_tag: dict[str, HybridCheckpointTag] = {}
        self._armed_saves: dict[str, tuple[HybridCheckpointTag, int]] = {}
        self._pending_pause_and_park: set[str] = set()
        self._deferred_restores: dict[str, DeferredCheckpointRestore] = {}
        self._pending_ops: list[HybridCheckpointOp] = []

    @staticmethod
    def _slot_key(request_id: str, tag: HybridCheckpointTag) -> str:
        return f"{request_id}:{tag}"

    def get_record(
        self,
        request_id: str,
        tag: HybridCheckpointTag | None = None,
    ) -> HybridCheckpointRecord | None:
        req_records = self._records.get(request_id)
        if not req_records:
            return None
        if tag is not None:
            return req_records.get(tag)
        latest = self._latest_tag.get(request_id)
        if latest is not None and latest in req_records:
            return req_records[latest]
        return next(iter(req_records.values()))

    def is_pause_pending(self, request_id: str) -> bool:
        return request_id in self._pending_pause_and_park

    def pending_pause_request_ids(self) -> tuple[str, ...]:
        return tuple(self._pending_pause_and_park)

    def defer_restore(self, request_id: str, deferred: DeferredCheckpointRestore) -> None:
        """Queue a restore directive to execute atomically once ``request_id`` parks quiescently."""
        self._deferred_restores[request_id] = deferred

    def has_deferred_restore(self, request_id: str) -> bool:
        return request_id in self._deferred_restores

    def pop_deferred_restore(self, request_id: str) -> DeferredCheckpointRestore | None:
        return self._deferred_restores.pop(request_id, None)

    def request_pause_and_park(self, request: Any, *, discard_uncommitted: bool = True) -> bool:
        """Pause a RUNNING request cleanly so it parks in ``WAITING_FOR_STREAMING_REQ``.

        If the request has an in-flight step (``num_output_placeholders > 0`` or
        ``num_in_flight_tokens > 0``), marks it to discard late outputs once that
        single in-flight step completes and returns False. If already quiescent
        (zero placeholders and zero in-flight tokens), transitions it directly
        to ``WAITING_FOR_STREAMING_REQ`` and returns True.
        """
        req_id = request.request_id
        in_flight = int(getattr(request, "num_in_flight_tokens", 0) or 0)
        placeholders = int(getattr(request, "num_output_placeholders", 0) or 0)
        if discard_uncommitted and in_flight > 0:
            request.drop_stale_output = True
            request.num_stale_output_tokens = in_flight
            if placeholders > 0:
                request.num_computed_tokens = max(
                    0, int(getattr(request, "num_computed_tokens", 0) or 0) - placeholders
                )
                request.num_output_placeholders = 0
                if hasattr(request, "num_output_placeholder_steps"):
                    request.num_output_placeholder_steps = 0
        request.spec_token_ids = []
        if in_flight == 0 and int(getattr(request, "num_output_placeholders", 0) or 0) == 0:
            request.drop_stale_output = False
            request.num_stale_output_tokens = 0
            request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
            self._pending_pause_and_park.discard(req_id)
            return True
        self._pending_pause_and_park.add(req_id)
        return False

    def finalize_parked_if_quiescent(self, request: Any) -> bool:
        """Complete a pending ``pause_and_park`` once in-flight placeholders & tokens reach zero."""
        req_id = request.request_id
        if req_id not in self._pending_pause_and_park:
            return False
        if int(getattr(request, "num_in_flight_tokens", 0) or 0) > 0:
            return False
        if int(getattr(request, "num_output_placeholders", 0) or 0) > 0:
            return False
        request.drop_stale_output = False
        request.num_stale_output_tokens = 0
        request.spec_token_ids = []
        request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
        self._pending_pause_and_park.discard(req_id)
        return True

    def arm_save(
        self,
        request_id: str,
        *,
        tag: HybridCheckpointTag,
        encoder_cursor: int = 0,
    ) -> None:
        """Arm a checkpoint save to fire on the final prefill step of the current segment."""
        self._armed_saves[request_id] = (tag, int(encoder_cursor))

    def emit_save_op_if_segment_prefill_complete(
        self,
        request: Any,
        *,
        post_step_computed_tokens: int,
    ) -> HybridCheckpointOp | None:
        """Emit a ``save`` op if ``request`` has an armed save and finishes prefill this step."""
        req_id = request.request_id
        armed = self._armed_saves.get(req_id)
        if armed is None:
            return None
        prompt_len = int(getattr(request, "num_prompt_tokens", len(request.prompt_token_ids)))
        if post_step_computed_tokens < prompt_len:
            return None
        tag, encoder_cursor = self._armed_saves.pop(req_id)
        slot_id = self.allocator.acquire(self._slot_key(req_id, tag))
        # Preemption can discard the slots without ending the request. Keep
        # the counter on its owner, not in a permanent map of past sessions.
        generation = getattr(request, "_hybrid_checkpoint_generation", 0) + 1
        request._hybrid_checkpoint_generation = generation
        record = HybridCheckpointRecord(
            tag=tag,
            generation=generation,
            slot_id=slot_id,
            saved_num_computed_tokens=prompt_len,
            saved_prompt_len=prompt_len,
            saved_encoder_cursor=encoder_cursor,
        )
        self._records.setdefault(req_id, {})[tag] = record
        self._latest_tag[req_id] = tag
        request.hybrid_checkpoint = record
        op = HybridCheckpointOp(
            op="save",
            request_id=req_id,
            slot_id=slot_id,
            tag=tag,
            generation=generation,
            target_tokens=prompt_len,
        )
        self._pending_ops.append(op)
        return op

    def prepare_restore(
        self,
        request: Any,
        kv_cache_manager: Any,
        *,
        tag: HybridCheckpointTag,
        new_prompt_token_ids: list[int] | None = None,
        new_mm_features: Sequence[Any] | None = None,
        expected_generation: int | None = None,
    ) -> HybridCheckpointOp:
        """Atomically truncate scheduler token/KV ledgers to the saved checkpoint and enqueue restore op.

        Strictly enforces the quiescent barrier:
        - ``request.status == RequestStatus.WAITING_FOR_STREAMING_REQ``
        - ``request.num_output_placeholders == 0``
        - Active ``HybridCheckpointRecord`` exists with matching ``tag`` (and ``generation``).
        """
        req_id = request.request_id
        if getattr(request, "status", None) != RequestStatus.WAITING_FOR_STREAMING_REQ:
            raise HybridCheckpointError(
                f"Cannot restore checkpoint for {req_id} in status {getattr(request, 'status', None)}; "
                "request must be parked in WAITING_FOR_STREAMING_REQ"
            )
        placeholders = int(getattr(request, "num_output_placeholders", 0) or 0)
        if placeholders != 0:
            raise HybridCheckpointError(
                f"Cannot restore checkpoint for {req_id} with {placeholders} in-flight async placeholders"
            )
        req_records = self._records.get(req_id)
        if not req_records:
            raise HybridCheckpointError(f"No active hybrid checkpoint for request {req_id}")
        record = req_records.get(tag)
        if record is None:
            active_tag = self._latest_tag.get(req_id) or next(iter(req_records))
            raise HybridCheckpointError(
                f"Checkpoint tag mismatch for {req_id}: requested {tag!r}, active is {active_tag!r}"
            )
        if expected_generation is not None and record.generation != expected_generation:
            raise HybridCheckpointError(
                f"Checkpoint generation mismatch for {req_id}: "
                f"requested {expected_generation}, active is {record.generation}"
            )
        # Rolling back to C_floor invalidates any speculative C_turn saved during an eager draft.
        if tag == "floor" and "turn" in req_records:
            stale_turn = req_records.pop("turn")
            stale_slot = self.allocator.release(self._slot_key(req_id, "turn"))
            if stale_slot is not None:
                self._pending_ops.append(
                    HybridCheckpointOp(
                        op="release",
                        request_id=req_id,
                        slot_id=stale_slot,
                        tag="turn",
                        generation=stale_turn.generation,
                    )
                )
            self._latest_tag[req_id] = "floor"
            request.hybrid_checkpoint = record

        target_len = record.saved_num_computed_tokens
        append_ids = list(new_prompt_token_ids) if new_prompt_token_ids else []

        # 1. Truncate token & multimodal ledgers back to L IN PLACE so vLLM
        #    ConstantList views (all_token_ids / output_token_ids) stay bound.
        base_tokens = list(request.prompt_token_ids[:target_len])
        updated_prompt = base_tokens + append_ids
        if isinstance(request.prompt_token_ids, list):
            request.prompt_token_ids[:] = updated_prompt
        else:
            request.prompt_token_ids = updated_prompt
        if hasattr(request, "_all_token_ids") and isinstance(request._all_token_ids, list):
            request._all_token_ids[:] = updated_prompt
        elif hasattr(request, "_all_token_ids"):
            request._all_token_ids = list(updated_prompt)
        if hasattr(request, "_output_token_ids") and isinstance(request._output_token_ids, list):
            request._output_token_ids.clear()
        elif hasattr(request, "_output_token_ids"):
            request._output_token_ids = []
        if hasattr(request, "num_prompt_tokens"):
            request.num_prompt_tokens = len(updated_prompt)
        if hasattr(request, "num_tokens"):
            try:
                request.num_tokens = len(updated_prompt)
            except AttributeError:
                pass
        _truncate_and_append_mm_features(request, target_len, new_mm_features)

        # 2. Truncate Full-Attention KV blocks (preserving Mamba/GDN slot in place).
        keep_blocks = truncate_hybrid_kv_blocks(kv_cache_manager, request, target_len)

        # 3. Reset scheduling counters and clear any speculative drafts.
        request.num_computed_tokens = target_len
        if hasattr(request, "num_cached_tokens"):
            request.num_cached_tokens = 0
        if hasattr(request, "drop_stale_output"):
            request.drop_stale_output = False
        if hasattr(request, "num_stale_output_tokens"):
            request.num_stale_output_tokens = 0
        if hasattr(request, "num_output_placeholder_steps"):
            request.num_output_placeholder_steps = 0
        request.spec_token_ids = []
        self._pending_pause_and_park.discard(req_id)

        op = HybridCheckpointOp(
            op="restore",
            request_id=req_id,
            slot_id=record.slot_id,
            tag=record.tag,
            generation=record.generation,
            target_tokens=target_len,
            keep_num_blocks=keep_blocks,
            append_token_ids=tuple(append_ids),
            max_tokens=int(getattr(getattr(request, "sampling_params", None), "max_tokens", 0) or 0),
        )
        self._pending_ops.append(op)
        return op

    def on_request_preempted_or_finished(self, request: Any) -> HybridCheckpointOp | None:
        """Fail-safe cleanup on preemption, finish, or abort: release all slots & drop records."""
        req_id = request.request_id
        self._armed_saves.pop(req_id, None)
        self._pending_pause_and_park.discard(req_id)
        self._deferred_restores.pop(req_id, None)
        self._latest_tag.pop(req_id, None)
        req_records = self._records.pop(req_id, None) or {}
        if hasattr(request, "hybrid_checkpoint"):
            request.hybrid_checkpoint = None
        last_op: HybridCheckpointOp | None = None
        for tag, record in req_records.items():
            slot_id = self.allocator.release(self._slot_key(req_id, tag))
            if slot_id is None:
                continue
            op = HybridCheckpointOp(
                op="release",
                request_id=req_id,
                slot_id=slot_id,
                tag=record.tag,
                generation=record.generation,
            )
            self._pending_ops.append(op)
            last_op = op
        return last_op

    def drain_ops(self) -> list[HybridCheckpointOp]:
        """Return and clear all checkpoint ops queued for the current ``OmniSchedulerOutput``."""
        if not self._pending_ops:
            return []
        ops = list(self._pending_ops)
        self._pending_ops.clear()
        return ops


__all__ = [
    "CHECKPOINT_ENCODER_CURSOR_KEY",
    "CHECKPOINT_GENERATION_KEY",
    "CHECKPOINT_PAUSE_AND_PARK_KEY",
    "CHECKPOINT_RESTORE_TAG_KEY",
    "CHECKPOINT_SAVE_TAG_KEY",
    "DeferredCheckpointRestore",
    "HybridCheckpointCoordinator",
    "HybridCheckpointError",
    "HybridCheckpointOp",
    "HybridCheckpointOpKind",
    "HybridCheckpointRecord",
    "HybridCheckpointSlotAllocator",
    "HybridCheckpointTag",
    "ORDERED_CONTROL_BARRIER_KEY",
    "extract_checkpoint_directive",
    "truncate_hybrid_kv_blocks",
]

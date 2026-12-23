# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Position and block accounting for the MiniCPM-o 4.5 duplex KV window.

MiniCPM-o's native duplex streaming has a bounded attention budget: once a
session's context passes the window, the oldest content has to go. The HF
reference implementation does that by trimming the cached K/V tensors and
re-RoPE-ing the survivors (``slide_trigger_seconds`` / ``slide_stride_seconds``
in the streaming processor, which is a *separate* window living in the audio
CNN). This module is the same rule, in the units a paged KV cache schedules in:
tokens, blocks and watermarks.

Why trimming and renumbering are one event, not two
---------------------------------------------------
The alternative is to keep every position and only mask the out-of-window
range, which is what vLLM's sliding-window cache types do. Neither fits a
duplex session:

* ``SlidingWindowSpec`` masks a *contiguous* tail window -- the kernel is handed
  ``window_size=(W-1, 0)`` -- so it cannot keep a head prefix attended while
  dropping what sits right after it.
* ``RSWASpec`` can, that being its whole shape, but it defines its sink as
  ``num_prompt_tokens``, which for a session that grows by appends is the first
  append rather than the head context the duplex protocol preserves. It also
  needs a backend that can express the mask: FA4's ``rswa_mask_mod``, Triton or
  FlexAttention. On a FlashAttention-3 Stage 0 the branch is skipped and the
  zeroed gap blocks are attended as ordinary context.

Renumbering removes the gap outright instead. The retained span is a contiguous
``[0, prefix + window)`` range, plain causal attention over it is what the model
was trained to do, and no backend has to know a window exists. The price is one
rotation of the retained keys, which is what :class:`PositionReanchor` plans.

Everything here is pure integer arithmetic so the invariants are testable
without a GPU, a checkpoint, or a vLLM engine. ``window_kv.py`` is the vLLM
tier that consumes it.

Paged KV Retention Semantics vs. Unpaged Reference
--------------------------------------------------
In the unpaged HuggingFace reference implementation (OpenBMB MiniCPM-o 4.5), KV
tensors are dense PyTorch tensors. The reference basic window drops whole units
immediately after the exact preserved prefix length:
`retained = [0, prefix_tokens) + [unit_end, total)`.

In vLLM, KV memory is paged into physical blocks of size `block_size` (e.g. 16 or 128).
To achieve zero-copy in-place KV reuse without allocating new blocks or shifting
physical slot rows across pages:
1. The sink region is aligned up to whole blocks:
   `sink_end = cdiv(prefix_tokens, block_size) * block_size`.
2. Any tokens in `[prefix_tokens, sink_end)` reside in the physical sink block and
   remain resident in-place (up to `block_size - 1` tokens).
3. The dropped interval is `[sink_end, moved_from)`.
4. The retained tail `[moved_from, total)` is translated down by `delta = moved_from - sink_end`,
   where `delta` is an exact multiple of `block_size`.

This guarantees that physical pages in the block table require no data movement or
reallocation, at the cost of retaining up to `block_size - 1` tokens of the oldest
unit in the sink page.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

try:
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import INTERRUPTION_KEY
except (ImportError, ModuleNotFoundError):
    INTERRUPTION_KEY = "duplex_interruption"

if TYPE_CHECKING:
    from vllm.v1.request import Request, StreamingUpdate

# The Stage-0 window policy owns interruption handoff. Managed sessions keep
# a settled input snapshot until their replacement claims it or the session
# closes. External replicas use the bounded, completed-unit offer below.
#: Maximum concurrent externally held completed-unit offers.
CARRIED_WINDOW_MAX_SESSIONS = 32
#: Seconds the scheduler offers an aborted request's window to the session's
#: next Stage-0 request. The next append normally follows within a second.
CARRIED_WINDOW_OFFER_TTL_S = 10.0


def align_up(value: int, unit: int) -> int:
    if unit <= 0:
        raise ValueError(f"unit must be positive, got {unit}")
    return -((-int(value)) // unit) * unit


def cdiv(value: int, divisor: int) -> int:
    return -((-int(value)) // int(divisor))


@dataclass(frozen=True)
class DuplexWindowGeometry:
    """Window policy for one duplex session, in tokens.

    Attributes:
        prefix_tokens: The head context that outlives every trim (system
            instructions, reference audio, suffix). It stays at position 0.
        window_tokens: Low watermark -- how much appended content survives a
            trim, so a trim lands the session on ``prefix_tokens +
            window_tokens``.
        block_size: KV cache block size.
        max_model_len: Position budget of the stage. A windowed session is not
            supposed to run against this; it bounds the degenerate case where
            the window is the whole context.
        sample_room: Tokens that must stay free after the prompt to decode.
        high_watermark_tokens: Trigger point -- a trim is planned once the
            projected content passes this. Defaults to the low watermark, i.e.
            hold the budget exactly; the reference implementation's
            trigger/stride pair is the same knob measured in seconds.
    """

    prefix_tokens: int
    window_tokens: int
    block_size: int
    max_model_len: int
    sample_room: int = 1
    high_watermark_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.prefix_tokens < 0 or self.window_tokens <= 0:
            raise ValueError(f"invalid window geometry: prefix={self.prefix_tokens} window={self.window_tokens}")
        if self.block_size <= 0 or self.max_model_len <= 0:
            raise ValueError(
                f"invalid window geometry: block_size={self.block_size} max_model_len={self.max_model_len}"
            )
        if self.sample_room < 0:
            raise ValueError(f"sample_room must be non-negative, got {self.sample_room}")
        if self.high_watermark_tokens is not None and self.high_watermark_tokens < self.window_tokens:
            raise ValueError(
                f"high_watermark_tokens {self.high_watermark_tokens} is below window_tokens {self.window_tokens}"
            )

    @property
    def trigger_tokens(self) -> int:
        """Content tokens at which a trim becomes due, before the prefix."""
        return self.window_tokens if self.high_watermark_tokens is None else self.high_watermark_tokens


def unit_starts(geometry: DuplexWindowGeometry, unit_tokens: list[int]) -> list[int]:
    """Absolute position of each unit's first token, after the fixed prefix.

    ``unit_tokens`` is one entry per accepted append: every processor chunk and
    internal closure token that append wrote into the KV cache. The positions
    are read after the last trim, so the caller owns the history this is derived
    from; a session that has already re-anchored reports shifted lengths.
    """
    starts: list[int] = []
    position = geometry.prefix_tokens
    for unit in unit_tokens:
        starts.append(position)
        position += int(unit)
    return starts


@dataclass(frozen=True)
class PositionReanchor:
    """A renumbering of the retained tail, and the rotation it implies.

    Attributes:
        delta: Total tokens removed. Basic trimming removes whole blocks
            by updating the block table. Dual-span trimming moves individual
            KV rows without changing the table, so the count need not be
            block-aligned.
        moved_from: Start of the tail shifted by the full delta. Earlier
            retained spans shift only by the gaps preceding them.
        sink_blocks: Table prefix that stays in place for a basic trim.
    """

    delta: int
    moved_from: int
    sink_blocks: int

    @property
    def sink_end(self) -> int:
        """Position the retained tail lands on, i.e. the end of the sink."""
        return self.moved_from - self.delta


def plan_position_reanchor(
    geometry: DuplexWindowGeometry,
    *,
    computed_tokens: int,
    pending_tokens: int,
    target_tokens: int | None = None,
    unit_tokens: list[int] | None = None,
) -> PositionReanchor | None:
    """Plan the trim that keeps the next append inside the window.

    Args:
        computed_tokens: Positions written so far, after the last trim.
        pending_tokens: What the next append is expected to add.
        target_tokens: Where the sequence should land; defaults to the sink plus
            the low-watermark window.
        unit_tokens: Per-append committed lengths. When given, the cut snaps down
            to a unit start, so a unit is either fully kept or fully gone --
            dropping half a unit would be a behaviour change against a window
            that drops whole ones.

    Returns ``None`` while the session is inside the trigger watermark.
    """
    projected = int(computed_tokens) + int(pending_tokens)
    if projected <= geometry.prefix_tokens + geometry.trigger_tokens:
        return None
    sink_end_block = cdiv(geometry.prefix_tokens, geometry.block_size)
    sink_end = sink_end_block * geometry.block_size
    target = geometry.prefix_tokens + geometry.window_tokens if target_tokens is None else int(target_tokens)
    target = max(sink_end + geometry.block_size, target)
    if target >= projected:
        # Nothing to reclaim: the caller must finish the session with
        # context_length_exceeded instead of moving the window start backwards.
        return None

    drop_needed = projected - target
    if unit_tokens:
        boundaries = unit_starts(geometry, unit_tokens)
        # To avoid splitting units in half, moved_from must land on an exact unit start
        # that is ALSO a page boundary (b % block_size == 0) and at or after sink_end.
        # We need moved_from >= sink_end + drop_needed so post-trim length <= target.
        min_cut = sink_end + drop_needed
        candidates = [b for b in boundaries if b >= min_cut and b % geometry.block_size == 0 and b < projected]
        if not candidates:
            # No page-aligned whole-unit boundary satisfies the drop budget without
            # slicing into a unit. Return None so caller routes to fallback.
            return None
        moved_from = min(candidates)
        delta = moved_from - sink_end
    else:
        delta = align_up(drop_needed, geometry.block_size)
        moved_from = sink_end + delta
        if moved_from >= projected:
            return None

    return PositionReanchor(
        delta=delta,
        moved_from=moved_from,
        sink_blocks=sink_end_block,
    )


def stage0_unit_closure_tokens(duplex: dict[str, object]) -> int:
    """Count the deferred terminator and </unit>, plus an interrupt's turn EOS."""
    payload = duplex.get("payload")
    return 2 + int(
        isinstance(payload, dict)
        and payload.get(INTERRUPTION_KEY) is True
        and not duplex.get("interruption_turn_closed")
    )


def carried_unit_record(unit: dict[str, Any]) -> dict[str, Any]:
    carried = {"length": unit["length"], "generated_token_ids": unit["generated_token_ids"], "turn_closed": True}
    if unit.get("tool_lengths"):
        carried["tool_lengths"] = unit["tool_lengths"]
    return carried


def closed_unit_record(
    *,
    session: object,
    current_duplex: dict[str, object],
    runtime_config: dict[str, object],
    open_start: int,
    unit_len: int,
    generated_ids: list[int],
    completed_terminator: int | None,
    special_ids: set[int],
) -> dict[str, object]:
    """Build the scheduler-side window unit record when closing the previous open unit."""
    prev_info = getattr(session, "model_intermediate_buffer", None)
    prev_duplex = prev_info.get("duplex") if isinstance(prev_info, dict) else None
    prev_duplex = prev_duplex if isinstance(prev_duplex, dict) else {}
    cur_seq = int(current_duplex.get("seq", 0) or 0)
    raw_prev_seq = prev_duplex.get("seq")
    prev_seq = int(raw_prev_seq) if isinstance(raw_prev_seq, int) and raw_prev_seq > 0 else max(0, cur_seq - 1)
    prev_payload = prev_duplex.get("payload")
    prev_cfg = prev_duplex.get("runtime_config")
    prev_cfg = prev_cfg if isinstance(prev_cfg, dict) else {}
    is_interruption = isinstance(prev_payload, dict) and prev_payload.get(INTERRUPTION_KEY) is True
    is_silence = bool(prev_duplex.get("silence_continuation", False))
    has_audio = isinstance(prev_payload, dict) and bool(prev_payload.get("audio") or prev_payload.get("data"))
    has_speech_context = (
        not is_silence
        and not is_interruption
        and isinstance(prev_payload, dict)
        and bool(
            prev_payload.get("is_speech") is True
            or (bool(prev_payload.get("video_frames")) and not has_audio)
            or bool(prev_payload.get("text"))
            or bool(prev_payload.get("text_token_ids"))
            or bool(prev_payload.get("prepend_text_token_ids"))
            or bool(prev_cfg.get("duplex_append_text_token_ids"))
        )
    )
    old_prompt_tokens = int(getattr(session, "num_prompt_tokens", 0) or 0)
    input_length = max(0, old_prompt_tokens - int(open_start))

    ids = runtime_config.get("duplex_boundary_token_ids")
    ids = ids if isinstance(ids, dict) else {}
    turn_eos = int(ids.get("turn_eos_token_id", 151717))
    listen = int(ids.get("listen_token_id", 151705))
    current_payload = current_duplex.get("payload")
    closed_by_interruption = isinstance(current_payload, dict) and current_payload.get(INTERRUPTION_KEY) is True
    turn_closed = bool(
        closed_by_interruption
        or is_interruption
        or (generated_ids and generated_ids[-1] == turn_eos)
        or (not generated_ids and completed_terminator == listen)
    )
    return {
        "seq": prev_seq,
        "length": int(unit_len),
        "input_length": input_length,
        "generated_token_ids": [int(token_id) for token_id in generated_ids if token_id not in special_ids],
        "silence_continuation": is_silence,
        "has_speech_context": has_speech_context,
        "turn_closed": turn_closed,
        "is_interruption": is_interruption,
    }


@dataclass(frozen=True)
class TailRollbackPlan:
    """In-place tail KV truncation and media-as-listen replay plan on interruption."""

    keep_seq: int
    cut_pos: int
    kept_unit_count: int
    reclose_last_kept: bool
    rolled_unit_inputs: tuple[tuple[int, int | None], ...]
    new_tail_len: int
    resulting_units: tuple[dict[str, object], ...]
    new_open_start: int
    replayed_has_speech_context: bool = False


def plan_tail_rollback(
    *,
    keep_seq: int,
    first_unit_start: int,
    closed_units: list[dict[str, object]],
    open_unit: dict[str, object],
    min_cut_pos: int = 0,
) -> TailRollbackPlan | None:
    keep = max(0, int(keep_seq))
    open_seq = open_unit.get("seq")
    open_input_len = open_unit.get("input_length")
    if (
        not isinstance(open_seq, int)
        or open_seq <= 0
        or not isinstance(open_input_len, int)
        or open_input_len <= 0
        or open_unit.get("is_interruption") is True
    ):
        return None

    min_split_idx = 0
    for idx, u in enumerate(closed_units):
        u_seq = u.get("seq")
        is_compacted_prefix = u.get("partial_head") is True or u.get("partial_fragment") is True
        if is_compacted_prefix:
            min_split_idx = idx + 1
        if (u.get("is_interruption") is True or is_compacted_prefix) and isinstance(u_seq, int):
            keep = max(keep, u_seq)

    while min_split_idx > 0 and closed_units[min_split_idx - 1].get("partial_fragment") is True:
        if min_split_idx >= len(closed_units):
            return None
        next_u = closed_units[min_split_idx]
        min_split_idx += 1
        next_seq = next_u.get("seq")
        if isinstance(next_seq, int):
            keep = max(keep, next_seq)

    if keep >= open_seq:
        return None

    split_idx = len(closed_units)
    for idx, u in enumerate(closed_units):
        if idx < min_split_idx:
            continue
        u_seq = u.get("seq")
        if not isinstance(u_seq, int) or u_seq <= 0:
            continue
        if u_seq > keep:
            split_idx = idx
            break

    rolled_closed = closed_units[split_idx:]
    kept_closed = [dict(u) for u in closed_units[:split_idx]]
    kept_span_end = int(first_unit_start) + sum(int(u["length"]) for u in kept_closed)
    reclose_last_kept = False
    cut_pos = kept_span_end
    if kept_closed:
        last_kept = kept_closed[-1]
        if last_kept.get("partial_fragment") is True:
            return None
        if last_kept.get("turn_closed") is not True:
            if int(last_kept["length"]) <= 2:
                return None
            cut_pos = kept_span_end - 2
            reclose_last_kept = True
            kept_closed[-1] = {
                **last_kept,
                "length": int(last_kept["length"]) + 1,
                "turn_closed": True,
            }

    if cut_pos < max(int(first_unit_start), int(min_cut_pos)):
        return None

    rolled_all = [*rolled_closed, open_unit]
    replayed_media: list[dict[str, object]] = []
    rolled_inputs: list[tuple[int, int | None]] = []
    for u in rolled_all:
        unit_seq, in_len = u.get("seq"), u.get("input_length")
        if not isinstance(unit_seq, int) or not isinstance(in_len, int) or in_len <= 0:
            return None
        if u.get("silence_continuation") is True:
            rolled_inputs.append((unit_seq, None))
            continue
        rolled_inputs.append((unit_seq, in_len))
        replayed_media.append(
            {
                "seq": unit_seq,
                "length": in_len + 2,
                "input_length": in_len,
                "generated_token_ids": [],
                "silence_continuation": False,
                "has_speech_context": bool(u.get("has_speech_context", False)),
                "turn_closed": True,
                "is_interruption": False,
            }
        )

    reclose_tokens = 3 if reclose_last_kept else 0
    replayed_tokens = sum(int(u["length"]) for u in replayed_media if isinstance(u.get("length"), int))
    control_open_tokens = 1
    new_tail_len = reclose_tokens + replayed_tokens + control_open_tokens
    resulting_units = tuple([*kept_closed, *replayed_media])
    new_open_start = int(first_unit_start) + sum(
        int(u["length"]) for u in resulting_units if isinstance(u.get("length"), int)
    )
    return TailRollbackPlan(
        keep_seq=keep,
        cut_pos=cut_pos,
        kept_unit_count=len(kept_closed),
        reclose_last_kept=reclose_last_kept,
        rolled_unit_inputs=tuple(rolled_inputs),
        new_tail_len=new_tail_len,
        resulting_units=resulting_units,
        new_open_start=new_open_start,
        replayed_has_speech_context=any(bool(u.get("has_speech_context")) for u in replayed_media),
    )


def basic_window_eviction(
    units: list[dict[str, Any]], projected_len: int, window: dict[str, Any]
) -> tuple[int, int] | None:
    try:
        high = int(window.get("basic_window_high_tokens", 8000))
        low = int(window.get("basic_window_low_tokens", 6000))
    except (TypeError, ValueError):
        return None
    drop_count = dropped_len = 0
    if projected_len > high:
        while drop_count < len(units) and projected_len - dropped_len > low:
            dropped_len += int(units[drop_count]["length"])
            drop_count += 1
    return drop_count, dropped_len


_Checkpoint = TypeVar("_Checkpoint")


class EvictionCheckpoints(dict[int, _Checkpoint]):
    """Sampling or context history still reachable by a playback rollback."""

    def __init__(self) -> None:
        super().__init__()
        self._pending_idle: set[int] = set()
        self._floor = 0

    def clear(self) -> None:
        super().clear()
        self._pending_idle.clear()
        self._floor = 0

    def prune(self, floor: int, idle_ranges: list[tuple[int, int]]) -> None:
        # Dual-span trims can evict an older retained unit after newer ones.
        if floor > self._floor:
            for seq in list(self):
                if seq <= floor:
                    del self[seq]
            self._pending_idle = {seq for seq in self._pending_idle if seq > floor}
            self._floor = floor

        for start, stop in idle_ranges:
            for seq in range(max(start, floor + 1), stop):
                if seq in self:
                    del self[seq]
                else:
                    # Idle decisions may arrive before the unit leaves the window.
                    self._pending_idle.add(seq)

    def record(self, seq: int, value: _Checkpoint, floor: int) -> None:
        if seq in self._pending_idle:
            self._pending_idle.remove(seq)
        elif seq > floor:
            self[seq] = value


def record_window_eviction(
    session: Request,
    evicted: list[dict[str, Any]],
    floor: int,
    idle_ranges: list[tuple[int, int]],
    *,
    previous_max: int | None = None,
) -> list[int]:
    """Retain rollback boundaries for evicted units still owned by playback."""
    previous = list(getattr(session, "_minicpmo45_window_previous_token_ids", ())) if previous_max is not None else []
    checkpoints = getattr(session, "_minicpmo45_evicted_previous", None)
    if checkpoints is None:
        checkpoints = session._minicpmo45_evicted_previous = EvictionCheckpoints()
    checkpoints.prune(floor, idle_ranges)
    for unit in evicted:
        unit_seq = unit.get("seq")
        if isinstance(unit_seq, int):
            checkpoints.record(unit_seq, previous, floor)
        if previous_max is not None:
            previous = (previous + unit["generated_token_ids"])[-previous_max:] if previous_max > 0 else []
    return previous


def prepare_stage0_window(
    session: Request,
    update: StreamingUpdate,
    *,
    segment_output_ids: list[int],
    completed_terminator: int | None = None,
    defer_up_to: int = 0,
) -> bool:
    """Plan an official-style MiniCPM Stage-0 window at unit boundaries.

    vLLM owns a paged KV cache, so deleting a middle span and rotating the
    retained K tensors in place is not a safe model hook.  Instead, record
    completed unit lengths in the scheduler and request a full prompt
    replacement when a watermark fires.  The worker rebuilds matching
    embeddings from its unit history, which recomputes RoPE at the new
    contiguous positions.

    A basic trim is only marked as due while the untrimmed prompt is at most
    ``defer_up_to`` tokens long.
    """
    session._minicpmo45_trim_due = False
    info = getattr(update, "model_intermediate_buffer", None)
    if not isinstance(info, dict):
        return False
    duplex = info.get("duplex")
    if not isinstance(duplex, dict) or duplex.get("data_plane") is not True:
        return False
    runtime_config = duplex.get("runtime_config")
    runtime_config = runtime_config if isinstance(runtime_config, dict) else {}
    window = runtime_config.get("duplex_window_config")
    mode = window.get("sliding_window_mode", "off") if isinstance(window, dict) else "off"
    if mode not in {"basic", "context"}:
        # Without a window the worker keeps no unit history to carry.
        session._minicpmo45_carried_window = None

    try:
        seq = int(duplex.get("seq", 0) or 0)
        preserve_len = int(runtime_config.get("duplex_first_append_context_tokens", 0) or 0)
    except (TypeError, ValueError):
        return False
    previous_tool_lengths = getattr(session, "_duplex_open_tool_lengths", ())
    session._duplex_open_tool_lengths = tuple(runtime_config.get("duplex_tool_frame_lengths", ()))
    if seq <= 1:
        return False

    # The sampled terminator is discarded by the normal session update and
    # re-injected at the head of this append, followed by </unit>.
    # generated_ids contains only the confirmed output span retained by
    # the streaming update, excluding its final uncomputed sample.
    generated_ids = segment_output_ids
    # Sampler-side history can contain speculative or stale async output.
    # The worker must rebuild from the same accepted ids used for lengths.
    duplex["stage0_window"] = {"completed_token_ids": list(generated_ids)}
    if completed_terminator is not None:
        duplex["stage0_window"]["completed_terminator_token_id"] = int(completed_terminator)
    # The worker drops its carried units at the first plan it gets, placed or
    # not, so the carry is taken here, before any return below, and none is
    # handed to this request afterwards.
    carry = getattr(session, "_minicpmo45_carried_window", None)
    session._minicpmo45_carried_window = None
    session._minicpmo45_window_planned = True
    # Boundary reconciliation is required even with an unbounded context:
    # async lookahead can overwrite the worker's pending terminator after
    # the scheduler accepted the segment stop. Window retention is optional.
    if not isinstance(window, dict) or (
        mode not in {"basic", "context"}
        and (
            not runtime_config.get("duplex_boundary_token_ids")
            or duplex.get("session_window_owned") is False
            or duplex.get("session_window_replay") is False
        )
    ):
        return False
    base_len = int(getattr(session, "num_prompt_tokens", 0) or 0) + len(generated_ids)
    boundary = base_len + stage0_unit_closure_tokens(duplex)
    # A legitimate open_start of 0 (an empty context prefix) must not fall
    # back to preserve_len, which would double-count the suffix below.
    recorded_open_start = getattr(session, "_minicpmo45_window_open_start", None)
    open_start = preserve_len if recorded_open_start is None else int(recorded_open_start)
    unit_len = boundary - open_start
    if unit_len <= 0:
        return False

    special_ids = {
        int(token_id)
        for token_id in runtime_config.get("duplex_window_special_token_ids", ())
        if isinstance(token_id, int)
    }
    units = list(getattr(session, "_minicpmo45_window_units", ()))
    units.append(
        closed_unit_record(
            session=session,
            current_duplex=duplex,
            runtime_config=runtime_config,
            open_start=open_start,
            unit_len=unit_len,
            generated_ids=generated_ids,
            completed_terminator=completed_terminator,
            special_ids=special_ids,
        )
    )
    if previous_tool_lengths:
        units[-1]["tool_lengths"] = previous_tool_lengths
    if window.get("basic_dual_span"):
        from .dual_span import score_unit

        score_unit(session, units[-1])
    projected_len = base_len + len(update.prompt_token_ids)
    carried_units: list[dict[str, Any]] = []
    if carry is not None:
        # This request replaced one a barge-in aborted. Its first plan puts
        # that request's completed units back ahead of this one's own, with
        # the text the context window had already moved out of them.
        carried_units = [carried_unit_record(unit) for unit in carry.get("units", ())]
        units = [*carried_units, *units]
        projected_len += sum(int(unit["length"]) for unit in carried_units)
        if mode == "context":
            session._minicpmo45_window_previous_token_ids = list(carry.get("previous", ()))
    drop_count = 0
    dropped_len = 0
    previous_max = None

    if mode == "basic":
        eviction = basic_window_eviction(units, projected_len, window)
        if eviction is None:
            return False
        drop_count, dropped_len = eviction
        if drop_count and not carried_units and projected_len <= defer_up_to:
            session._minicpmo45_trim_due = True
            drop_count = dropped_len = 0
    elif mode == "context":
        try:
            max_units = int(window.get("context_max_units", 24))
            previous_max = int(window.get("context_previous_max_tokens", 500))
        except (TypeError, ValueError):
            return False
        drop_count = max(0, len(units) - max_units)
        dropped_len = sum(int(unit["length"]) for unit in units[:drop_count])
    floor = duplex.get("playback_rollback_floor_seq")
    idle_ranges = duplex.get("playback_rollback_idle_ranges", [])
    if mode in {"basic", "context"}:
        previous = record_window_eviction(
            session,
            units[:drop_count],
            seq if floor is None else floor,
            idle_ranges,
            previous_max=previous_max,
        )
        if floor is not None and not drop_count and not carried_units:
            duplex["stage0_window"].update(
                playback_rollback_floor_seq=floor,
                playback_rollback_idle_ranges=idle_ranges,
            )
    if mode == "context":
        marker = [
            int(token_id)
            for token_id in runtime_config.get("duplex_window_previous_marker_token_ids", ())
            if isinstance(token_id, int)
        ]
        previous_with_marker = marker + previous if previous else []
        old_previous_len = int(getattr(session, "_minicpmo45_window_previous_len", 0) or 0)
        session._minicpmo45_window_previous_token_ids = previous
        session._minicpmo45_window_previous_len = len(previous_with_marker)
        projected_len += len(previous_with_marker) - old_previous_len

    retained_units = units[drop_count:]
    session._minicpmo45_window_units = retained_units
    if drop_count == 0 and not carried_units:
        session._minicpmo45_window_open_start = boundary
        return False

    archive = list(getattr(session, "_duplex_archived_tool_lengths", ()))
    old_length = sum(archive)
    archive.extend(size for unit in units[:drop_count] for size in unit.get("tool_lengths", ()))
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import retained_tool_lengths

    session._duplex_archived_tool_lengths = retained_tool_lengths(archive)
    archive_length = sum(session._duplex_archived_tool_lengths)
    replacement_len = projected_len - dropped_len + archive_length - old_length
    if replacement_len <= 0:
        return False
    scheduler_token_id = runtime_config.get("duplex_scheduler_token_id", 0)
    try:
        scheduler_token_id = max(0, int(scheduler_token_id))
    except (TypeError, ValueError):
        scheduler_token_id = 0
    update.prompt_token_ids = [scheduler_token_id] * replacement_len
    meta = info.setdefault("meta", {})
    if isinstance(meta, dict):
        meta["replace_streaming_prompt"] = True
    previous_ids = list(getattr(session, "_minicpmo45_window_previous_token_ids", ()))
    # The worker embeds the marker ids the window plan carries: it must not
    # re-tokenize the marker with its own tokenizer, which could differ
    # from the ids this length is computed from.
    marker_ids = [
        int(token_id)
        for token_id in runtime_config.get("duplex_window_previous_marker_token_ids", ())
        if isinstance(token_id, int)
    ]
    duplex["stage0_window"] = {
        "completed_token_ids": list(generated_ids),
        "replace": True,
        "mode": mode,
        "drop_units": drop_count,
        "dropped_tokens": dropped_len,
        "previous_token_ids": previous_ids,
        "previous_marker_token_ids": marker_ids,
        "replacement_prompt_len": replacement_len,
    }
    if floor is not None:
        duplex["stage0_window"]["playback_rollback_floor_seq"] = floor
        duplex["stage0_window"]["playback_rollback_idle_ranges"] = idle_ranges
    if carried_units:
        duplex["stage0_window"]["carried_units"] = len(carried_units)
        duplex["stage0_window"]["carried_unit_lengths"] = [int(unit["length"]) for unit in carried_units]
    if completed_terminator is not None:
        duplex["stage0_window"]["completed_terminator_token_id"] = int(completed_terminator)
    recorded_prefix_len = runtime_config.get("duplex_window_prefix_tokens")
    prefix_len = preserve_len if recorded_prefix_len is None else int(recorded_prefix_len)
    suffix_len = len(runtime_config.get("duplex_window_suffix_token_ids", ()) or ())
    previous_len = int(getattr(session, "_minicpmo45_window_previous_len", 0) or 0)
    new_preserve_len = prefix_len + previous_len + suffix_len if mode == "context" else preserve_len
    session._minicpmo45_window_open_start = (
        new_preserve_len + archive_length + sum(int(unit["length"]) for unit in retained_units)
    )
    return True

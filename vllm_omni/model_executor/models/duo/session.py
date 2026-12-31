# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-session PendingBlock state machine, video input buffer, segment-local H50 ledger, and data plane."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch

from vllm_omni.engine.duplex.contracts import duplex_resource_request_belongs_to_session
from vllm_omni.engine.duplex.pcm_reservation import commit_ordered_reservation
from vllm_omni.engine.duplex.plugin import (
    DefaultDuplexModelSessionState,
    DuplexDataPlane,
    DuplexDataPlaneContext,
    PcmAppendBuffer,
    PcmAppendReservation,
)
from vllm_omni.model_executor.models.duo.intent import H50_SIDECAR_KEYS, IDS_KEY
from vllm_omni.model_executor.models.duo.media import FRAMES_PER_BLOCK, SAMPLE_RATE, av_chunk_timing, sample_boundary

_RESERVED_AV_KEYS = frozenset(
    "supported synchronized_av model_speak data_plane_request_id completed_child_request_id text end_of_turn "
    "audio_complete model_turn_id runtime_impl uses_model_runner_scheduler runner_kv_backed audio_duration_ms".split()
)
_STATIC_AV = {
    "supported": True,
    "synchronized_av": True,
    "runtime_impl": "duo",
    "uses_model_runner_scheduler": True,
    "runner_kv_backed": True,
}


class BlockPhase(str, Enum):
    READY = "ready"
    PREPARING = "preparing"
    INTENT = "intent"
    REALIZATION = "realization"
    CODEC = "codec"
    FINISHED = "finished"
    CLOSED = "closed"


class H50Connector:
    """Segment-local computed-row H50 ledger (O(1 block) steady-state memory)."""

    def __init__(self, request_id: str, fence: int, *, width: int = 5120, max_rows: int = 32768) -> None:
        if not request_id or type(fence) is not int or fence < 0 or type(max_rows) is not int or max_rows < 1:
            raise ValueError("Invalid H50 connector identity/limit")
        self.request_id, self.fence, self.width, self.max_rows = request_id, fence, width, max_rows
        self._seg: tuple[torch.Tensor, torch.Tensor] | None = None
        self._base = self.computed_rows = self.snapshot_rows = 0
        self._digest = hashlib.sha256()
        self._dtype: torch.dtype | None = None
        self._pwidth: int | None = None
        self._shared: tuple[tuple[int, ...], list[int], torch.Tensor] | None = None
        self.closed = False

    def _check(self, h: Any, ids: Any, pos: Any, *, allow_empty: bool = False) -> int:
        if not all(isinstance(t, torch.Tensor) for t in (h, ids, pos)):
            raise ValueError("H50 sidecar fields must be tensors")
        n = ids.numel()
        ok_s = h.shape == (n, self.width) and ids.shape == (n,) and pos.shape in ((n, 1), (n, 3))
        ok_t = h.is_floating_point() and ids.dtype == pos.dtype == torch.long
        ok_p = self._dtype in (None, h.dtype) and self._pwidth in (None, pos.shape[1])
        if not ((allow_empty or n > 0) and ok_s and ok_t and ok_p and (n == 0 or torch.isfinite(h).all())):
            raise ValueError("Malformed or inconsistent scheduled H50 handoff")
        return n

    def append(self, payload: Mapping[str, Any], *, request_id: str, fence: int) -> None:
        if self.closed or (request_id, fence) != (self.request_id, self.fence):
            raise ValueError("Closed or stale H50 connector")
        h, ids, pos = (payload[k] for k in H50_SIDECAR_KEYS)
        n = self._check(h, ids, pos)
        if self.computed_rows + n > self.max_rows:
            raise BufferError("H50 row ledger capacity exceeded")
        self._dtype, self._pwidth = h.dtype, pos.shape[1]
        cur = (h.detach().to(device="cpu", copy=True), ids.detach().to(device="cpu", copy=True))
        self._seg = cur if self._seg is None else (torch.cat((self._seg[0], cur[0])), torch.cat((self._seg[1], cur[1])))
        self._digest.update(cur[1].numpy().tobytes())
        self.computed_rows += n

    def append_snapshot(self, payload: Mapping[str, Any], *, request_id: str, fence: int) -> int:
        if self.closed or (request_id, fence) != (self.request_id, self.fence):
            raise ValueError("Closed or stale H50 connector")
        from vllm_omni.data_entry_keys import flatten_payload

        flat = flatten_payload(payload)
        ts = {k: flat[k] for k in H50_SIDECAR_KEYS}
        total = self._check(*(ts[k] for k in H50_SIDECAR_KEYS), allow_empty=True)
        if total < self.snapshot_rows:
            raise ValueError("H50 cumulative snapshot moved backwards")
        if self.snapshot_rows > 0:
            pref = ts[IDS_KEY][: self.snapshot_rows].detach().to(device="cpu").numpy().tobytes()
            if hashlib.sha256(pref).digest() != self._digest.digest():
                raise ValueError("H50 cumulative snapshot mutated previously committed prefix")
        if total == self.snapshot_rows:
            return 0
        self.append({k: v[self.snapshot_rows :] for k, v in ts.items()}, request_id=request_id, fence=fence)
        added, self.snapshot_rows = total - self.snapshot_rows, total
        return added

    def select(self, offsets: Sequence[int], expected: Sequence[int], *, clone: bool = True) -> torch.Tensor:
        offs = tuple(offsets)
        ok_r = all(type(i) is int and self._base <= i < self.computed_rows for i in offs)
        if self.closed or self._seg is None or not offs or len(offs) != len(expected) or not ok_r:
            raise ValueError("Invalid H50 row selection")
        if any(a >= b for a, b in zip(offs, offs[1:])):
            raise ValueError("H50 offsets must strictly increase")
        loc = [i - self._base for i in offs]
        ids, exp = self._seg[1][loc], torch.tensor(expected, dtype=torch.long)
        if not torch.equal(ids, exp):
            i = int((ids != exp).nonzero()[0])
            raise ValueError(f"H50 token mismatch at row {offs[i]}: {int(ids[i])} vs {int(exp[i])}")
        return self._seg[0][loc].clone() if clone else self._seg[0][:0]

    def validate_token_ids(self, offsets: Sequence[int], expected: Sequence[int]) -> None:
        self.select(offsets, expected, clone=False)

    def select_shared_once(self, offsets: Sequence[int] | None, expected: Sequence[int] | None) -> torch.Tensor:
        if self._shared is None:
            if offsets is None or expected is None:
                raise ValueError("Missing initial shared H50 rows")
            self._shared = (tuple(offsets), list(expected), self.select(offsets, expected))
        elif offsets is not None and (self._shared[0] != tuple(offsets) or self._shared[1] != list(expected or ())):
            raise ValueError("Shared H50 identity changed within session")
        return self._shared[2].clone()

    def release_segment(self) -> None:
        self._seg, self._base = None, self.computed_rows

    def close(self) -> None:
        self.closed, self._seg, self._shared = True, None, None


class _VideoRes(PcmAppendReservation):
    def __init__(self, owner: DuoInputBuffer, op_id: str, *, is_commit: bool) -> None:
        self.owner, self.operation_id, self._is_commit = owner, op_id, is_commit
        self.frames, self.version, self._active = owner._frames, owner._ver, True
        self.payload = {"video_frames": self.frames, "is_speech": False} if (is_commit and self.frames) else None

    @property
    def active(self) -> bool:
        return self._active

    @property
    def byte_count(self) -> int:
        return sum(map(len, self.frames)) if self._is_commit else 0

    def commit(self) -> None:
        if self._is_commit:
            commit_ordered_reservation(self.owner._res, self, head_only=False)
        else:
            self._active = False

    def rollback(self) -> None:
        if not self._active:
            return
        if not self._is_commit:
            self.owner._frames, self.owner._ver = self.frames, self.version
        elif not self.owner._frames and self.owner._ver == self.version:
            self.owner._frames = self.frames
        self.commit()


class DuoInputBuffer(PcmAppendBuffer):
    """Transactional video-only 17-frame buffer preserving PcmAppendBuffer."""

    def __init__(self, *, max_frames: int = FRAMES_PER_BLOCK) -> None:
        self._max_frames, self._ver = max_frames, 0
        self._frames: list[Any] = []
        self._res: list[_VideoRes] = []

    @property
    def pending_byte_count(self) -> int:
        return sum(map(len, self._frames))

    def has_pending(self) -> bool:
        return bool(self._frames)

    def has_reserved(self) -> bool:
        return bool(self._res)

    def clear_force_listen(self) -> None:
        pass

    def clear(self) -> None:
        self._frames, self._ver = [], self._ver + 1
        for r in self._res:
            r._active = False
        self._res.clear()

    def prepare_append(self, payload: dict[str, object], *, operation_id: str, chunk_period_ms: int, allow_emit: bool):
        del chunk_period_ms, allow_emit
        r = _VideoRes(self, operation_id, is_commit=False)
        if isinstance(fs := payload.get("video_frames"), list) and fs:
            self._ver += 1
            self._frames = (self._frames + fs)[-self._max_frames :]
        return r

    def prepare_commit(self, *, operation_id: str, chunk_period_ms: int):
        del chunk_period_ms
        r = _VideoRes(self, operation_id, is_commit=True)
        self._frames = []
        self._res.append(r)
        return r

    def flush(self, *, chunk_period_ms: int) -> dict[str, object] | None:
        r = self.prepare_commit(operation_id="flush", chunk_period_ms=chunk_period_ms)
        r.commit()
        return r.payload


@dataclass
class PendingBlock:
    block: int
    fragment: Any
    expected_token_ids: list[int]
    prefilled_wait: bool
    max_body_tokens: int
    pending_user_texts: dict[object, str]
    proposed_last_frames: Any
    proposed_wait_flags: tuple[bool, bool, bool, tuple[bool, int | None]]
    producer_turn_id: int | None = None
    child_request_id: str | None = None
    action: str = "wait"
    display_text: str = ""
    final: bool = False


@dataclass
class DuoSessionState(DefaultDuplexModelSessionState):
    request_id: str | None = None
    fence: int = -1
    incarnation: int = 0
    connector: H50Connector | None = None
    serializer: Any = None
    next_block: int = 0
    ledger_len: int = 0
    reference: Any = None
    generation_seed: int | None = None
    sampled_rows: int = 0
    last_frames: Any = None
    session_id: str | None = None
    tenant: str = "official-duplex"
    consumed_user_texts: dict[object, str] = field(default_factory=dict)
    first_utterance_seen: bool = False
    first_utterance_complete: bool = False
    waiting_for_user: bool = False
    blank_wait: Any = None
    phase: BlockPhase = BlockPhase.READY
    pending: PendingBlock | None = None

    def close(self) -> None:
        self.pending = self.last_frames = None
        self.consumed_user_texts.clear()
        if self.connector is not None:
            self.connector.close()
        self.ledger_len = 0
        self.waiting_for_user = self.first_utterance_seen = self.first_utterance_complete = False
        self.phase = BlockPhase.CLOSED


@dataclass
class DuoChunkState:
    request_id: str
    owner: DuoSessionState
    next_block: int

    @property
    def parent_request_id(self) -> str:
        return self.owner.request_id or self.request_id


class DuoDataPlane(DuplexDataPlane):
    def __init__(self) -> None:
        self.codec_stage_id = 2
        self.requests: set[str] = set()
        self.states: dict[str, Any] = {}

    def begin_request(self, request_id: str) -> None:
        self.requests.add(request_id)

    def bind_state(self, request_id: str, state: Any) -> None:
        self.states[request_id] = state
        self.requests.add(request_id)

    def is_terminal(self, request_id: str | None) -> bool:
        return request_id is not None and request_id not in self.requests

    def mark_terminal(self, request_id: str) -> None:
        self.close_stream(request_id)

    def owner_request_id(self, request_id: str) -> str:
        return getattr(self.states.get(request_id), "parent_request_id", request_id)

    def close_stream(self, request_id: str) -> None:
        self.requests.discard(request_id)
        state = self.states.pop(request_id, None)
        if state is None or isinstance(state, DuoChunkState):
            return
        state.close()
        for cid in [k for k, v in self.states.items() if getattr(v, "owner", None) is state]:
            self.requests.discard(cid)
            self.states.pop(cid, None)

    def close_session(self, session_id: str, *, active_request_id: str | None = None) -> None:
        del active_request_id
        for rid in list(self.requests | set(self.states)):
            if duplex_resource_request_belongs_to_session(rid, session_id):
                self.close_stream(rid)

    def project(self, result: Any, *, context: DuplexDataPlaneContext | None = None):
        if not isinstance(result, Mapping):
            return
        ctx = context or DuplexDataPlaneContext()
        for out in result.get("data_plane_outputs", ()):
            chunk = self.states.get(out.request_id)
            if out.stage_id != self.codec_stage_id or not isinstance(chunk, DuoChunkState):
                continue
            owner, blk = chunk.owner, chunk.owner.pending
            if owner.phase != BlockPhase.CODEC or blk is None or blk.child_request_id != out.request_id:
                continue
            mm = getattr(out, "custom_output", None)
            media, pkt = (mm.get("metadata"), mm.get("payload")) if isinstance(mm, Mapping) else (None, None)
            if not (isinstance(media, Mapping) and isinstance(pkt, Mapping)):
                raise ValueError("Missing Duo codec metadata or payload")
            f, b = media.get("fence"), media.get("block")
            same = (media.get("session_id"), f, b) == (owner.session_id, ctx.epoch, owner.next_block)
            if type(f) is not int or type(b) is not int or not same or b != chunk.next_block:
                raise ValueError("Stale or out-of-order Duo codec output")
            vid = pkt.get("video")
            ok_a = (
                isinstance(pkt.get("audio_data"), str)
                and bool(pkt["audio_data"])
                and pkt.get("audio_format") == "pcm16"
                and pkt.get("sample_rate_hz") == SAMPLE_RATE
                and type(pkt.get("channels")) is int
                and pkt["channels"] == 2
            )
            timing = av_chunk_timing(b)
            ok_v = (
                isinstance(vid, Mapping)
                and all(
                    type(vid.get(k)) is type(v)
                    and vid.get(k) == v
                    and (not isinstance(v, list) or all(type(x) is int for x in vid[k]))
                    for k, v in timing.items()
                )
                and vid.get("codec") == "jpeg"
                and isinstance(vid.get("frames"), list)
                and len(vid["frames"]) == FRAMES_PER_BLOCK
                and all(isinstance(x, str) and x for x in vid["frames"])
            )
            if not (ok_a and ok_v and not (set(pkt) & _RESERVED_AV_KEYS)):
                raise ValueError("Malformed Duo codec AV payload")
            assert isinstance(vid, Mapping)
            dur = sample_boundary(b + 1) * 1000 // SAMPLE_RATE - sample_boundary(b) * 1000 // SAMPLE_RATE
            fb_turn = ctx.active_response_turn_id if ctx.active_response_turn_id is not None else ctx.turn_id
            turn = blk.producer_turn_id if blk.producer_turn_id is not None else fb_turn
            dyn = {
                "video": {**vid, "action": blk.action},
                "audio_duration_ms": dur,
                "model_speak": blk.action == "speak",
                "data_plane_request_id": chunk.parent_request_id,
                "completed_child_request_id": out.request_id,
                "text": "" if blk.action == "wait" else blk.display_text,
                "end_of_turn": blk.final,
                "audio_complete": blk.final,
                "model_turn_id": turn,
            }
            event = {**_STATIC_AV, **pkt, **dyn}
            owner.next_block += 1
            owner.pending = None
            owner.phase = BlockPhase.FINISHED if blk.final else BlockPhase.READY
            yield event

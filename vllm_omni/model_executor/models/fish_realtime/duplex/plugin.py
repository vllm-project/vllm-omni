# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Decoupled Control-Plane + Streaming Thinker Duplex Session Coordinator for Fish Realtime1-Mini.

Connects:
- Control plane: ``FishAtdTurnController`` (320 ms sidecar surviving across barge-ins)
- Audio capture: 2.0 s ``LookbackPcmRingBuffer`` + 1.0 s (16,000-sample = 100-frame)
  Thinker incremental prefill accumulator
- Hybrid state checkpoints: ``C_floor`` (eager-end rollback) and ``C_turn``
  (post-turn ``<think>`` stripping and barge-in ``Y_played`` truncation)
- Output Hold Gate: ``EagerDraftGate`` + ``FishRealtimeOutputRouter``
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pybase64 as base64
import torch
from vllm import SamplingParams

from vllm_omni.core.sched.hybrid_checkpoint import (
    CHECKPOINT_ENCODER_CURSOR_KEY,
    CHECKPOINT_PAUSE_AND_PARK_KEY,
    CHECKPOINT_RESTORE_TAG_KEY,
    CHECKPOINT_SAVE_TAG_KEY,
)
from vllm_omni.engine.duplex.config import (
    DuplexCapabilities,
    DuplexSessionConfig,
    DuplexTurnState,
)
from vllm_omni.engine.duplex.contracts import (
    DuplexAppendPlan,
    DuplexFence,
    DuplexOutputAction,
    DuplexOutputDecision,
    DuplexStagePort,
    DuplexStageRequestContext,
    duplex_resource_request_belongs_to_session,
    duplex_resource_request_id,
    duplex_session_id_from_request_id,
    duplex_turn_controller_request_id,
    duplex_turn_id_from_request_id,
)
from vllm_omni.engine.duplex.plugin import (
    DefaultDuplexModelSessionState,
    DuplexDataPlane,
    DuplexModelPlugin,
    EncodeAudio,
    PartialStageForward,
    PcmAppendBuffer,
    PcmAppendReservation,
)
from vllm_omni.engine.duplex.turn_controller import (
    EagerDraftGate,
    EagerDraftRelease,
    LookbackPcmRingBuffer,
    TurnController,
    TurnControllerEvent,
    TurnControllerOutput,
)

from ..audio_frontend import MelCalibration, StreamingLogMel
from ..decode_chain import DEFAULT_TURN_TOKEN_IDS
from ..processing import encode_audio_stream_id
from .output_router import FishRealtimeOutputRouter, RoutedThinkerDelta, TTSStreamMode
from .turn_controller import FishAtdTurnController

_XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>([\s\S]*?)</function>")
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>([\s\S]*?)</parameter>")
logger = logging.getLogger(__name__)

THINKER_BLOCK_SAMPLES = 16000  # 1.0 s @ 16 kHz -> 100 mel frames -> 13 audio tokens

DuplexActionKind = Literal[
    "prefill_audio_block",
    "start_eager_draft",
    "promote_eager_draft",
    "rollback_eager_draft",
    "commit_user_turn",
    "continue_output",
    "barge_in",
    "strip_think_history",
]


@dataclass(frozen=True, slots=True)
class FishRealtimeDuplexAction:
    """Typed control action produced by ``FishRealtimeDuplexSession`` for the runner/stage port."""

    kind: DuplexActionKind
    epoch: int
    pcm: np.ndarray | None = None
    advance_encoder_cache: bool = True
    checkpoint_directives: dict[str, Any] = field(default_factory=dict)
    promoted_release: EagerDraftRelease | None = None
    history_text: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class FishRealtimeDuplexSession:
    """Per-session coordinator implementing the Decoupled Control-Plane Full-Duplex paradigm."""

    def __init__(
        self,
        turn_controller: TurnController,
        *,
        tts_mode: TTSStreamMode = "streamed_text",
        sample_rate: int = 16000,
        lookback_ms: int = 2000,
        block_samples: int = THINKER_BLOCK_SAMPLES,
    ) -> None:
        self.turn_controller = turn_controller
        self.sample_rate = int(sample_rate)
        self.block_samples = int(block_samples)
        self.lookback = LookbackPcmRingBuffer(sample_rate=sample_rate, capacity_ms=lookback_ms)
        self.eager_gate = EagerDraftGate()
        self.output_router = FishRealtimeOutputRouter(starts_in_think=True, tts_mode=tts_mode)

        self.turn_state: DuplexTurnState = DuplexTurnState.IDLE
        self.epoch: int = 0
        self.assistant_playing: bool = False
        self._encoder_cursor: int = 0
        self._user_pcm_buf: np.ndarray = np.zeros(0, dtype=np.float32)
        self._draft_counter: int = 0

    def set_assistant_playing(self, playing: bool) -> None:
        """Reverse playback feedback fed into ATD on every 320 ms chunk."""
        self.assistant_playing = bool(playing)
        if playing and self.turn_state == DuplexTurnState.ASSISTANT_GENERATING:
            self.turn_state = DuplexTurnState.ASSISTANT_PLAYING

    def _drain_full_1s_blocks(self) -> list[FishRealtimeDuplexAction]:
        actions: list[FishRealtimeDuplexAction] = []
        while self._user_pcm_buf.size >= self.block_samples:
            block = self._user_pcm_buf[: self.block_samples].copy()
            self._user_pcm_buf = self._user_pcm_buf[self.block_samples :]
            self._encoder_cursor += 13  # 100 mel frames -> 13 Thinker audio tokens
            actions.append(
                FishRealtimeDuplexAction(
                    kind="prefill_audio_block",
                    epoch=self.epoch,
                    pcm=block,
                    advance_encoder_cache=True,
                    checkpoint_directives={
                        CHECKPOINT_SAVE_TAG_KEY: "floor",
                        CHECKPOINT_ENCODER_CURSOR_KEY: self._encoder_cursor,
                    },
                )
            )
        return actions

    async def on_client_audio(
        self,
        pcm: np.ndarray,
        *,
        played_text_on_barge_in: str | None = None,
    ) -> tuple[list[TurnControllerOutput], list[FishRealtimeDuplexAction]]:
        """Process one incoming 16 kHz float32 PCM frame through ATD + Thinker state machine."""
        arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
        self.lookback.append(arr)

        # Feed ATD sidecar with live reverse assistant_playing signal.
        tc_outputs = await self.turn_controller.step(arr, assistant_playing=self.assistant_playing)
        actions: list[FishRealtimeDuplexAction] = []

        # While the user already holds the floor, buffer audio for 1s Thinker incremental prefills.
        if self.turn_state == DuplexTurnState.USER_SPEAKING and arr.size > 0:
            self._user_pcm_buf = np.concatenate((self._user_pcm_buf, arr))
            actions.extend(self._drain_full_1s_blocks())

        for out in tc_outputs:
            ev = out.event

            # 1. Backchannel / third-party during playback -> CONTINUE_OUTPUT, zero buffer pollution.
            if out.is_continue_output and self.assistant_playing:
                actions.append(
                    FishRealtimeDuplexAction(
                        kind="continue_output",
                        epoch=self.epoch,
                        metadata={"event": ev.value, "chunk_index": out.chunk_index},
                    )
                )
                continue

            # 2. User takes floor (either fresh onset or Barge-in during playback).
            if ev == TurnControllerEvent.TAKEN:
                is_barge_in = self.assistant_playing or self.turn_state in (
                    DuplexTurnState.ASSISTANT_GENERATING,
                    DuplexTurnState.ASSISTANT_PLAYING,
                    DuplexTurnState.EAGER_DRAFTING,
                )
                # Capture spoken text BEFORE resetting output_router so fallback Y_played is never empty!
                prev_spoken = self.output_router.spoken_full
                self.epoch += 1
                self.eager_gate.discard()
                self.output_router.reset(starts_in_think=True)
                self.assistant_playing = False
                self.turn_state = DuplexTurnState.USER_SPEAKING

                recovered = self.lookback.slice_lookback(out.onset_lookback_ms or 640)
                self._user_pcm_buf = recovered.copy()

                if is_barge_in:
                    y_played = played_text_on_barge_in if played_text_on_barge_in is not None else prev_spoken
                    actions.append(
                        FishRealtimeDuplexAction(
                            kind="barge_in",
                            epoch=self.epoch,
                            pcm=recovered,
                            advance_encoder_cache=True,
                            checkpoint_directives={
                                CHECKPOINT_PAUSE_AND_PARK_KEY: True,
                                CHECKPOINT_RESTORE_TAG_KEY: "turn",
                            },
                            history_text=self.output_router.format_clean_assistant_history_turn(y_played),
                            metadata={"onset_lookback_ms": out.onset_lookback_ms},
                        )
                    )
                actions.extend(self._drain_full_1s_blocks())
                continue

            # 3. Eager turn end -> hold draft behind EagerDraftGate, DO NOT advance encoder cache on tail.
            if ev == TurnControllerEvent.EAGER_END:
                if self.turn_state == DuplexTurnState.USER_SPEAKING:
                    self._draft_counter += 1
                    draft_id = f"draft-{self.epoch}-{self._draft_counter}"
                    self.eager_gate.start_draft(draft_id=draft_id, epoch=self.epoch)
                    self.output_router.reset(starts_in_think=True)
                    self.turn_state = DuplexTurnState.EAGER_DRAFTING
                    tail_pcm = self._user_pcm_buf.copy()
                    actions.append(
                        FishRealtimeDuplexAction(
                            kind="start_eager_draft",
                            epoch=self.epoch,
                            pcm=tail_pcm,
                            # Critical C_floor invariant: do NOT mutate encoder ring KV on sub-1s tail!
                            advance_encoder_cache=False,
                            metadata={"draft_id": draft_id, "encoder_cursor": self._encoder_cursor},
                        )
                    )
                continue

            # 4. User resumed during eager draft -> silently discard gate & roll back Thinker to C_floor.
            if ev == TurnControllerEvent.RESUMED:
                if self.turn_state == DuplexTurnState.EAGER_DRAFTING:
                    dropped = self.eager_gate.discard()
                    self.output_router.reset(starts_in_think=True)
                    self.turn_state = DuplexTurnState.USER_SPEAKING
                    actions.append(
                        FishRealtimeDuplexAction(
                            kind="rollback_eager_draft",
                            epoch=self.epoch,
                            checkpoint_directives={
                                CHECKPOINT_PAUSE_AND_PARK_KEY: True,
                                CHECKPOINT_RESTORE_TAG_KEY: "floor",
                                CHECKPOINT_ENCODER_CURSOR_KEY: self._encoder_cursor,
                            },
                            metadata={"dropped_items": dropped},
                        )
                    )
                continue

            # 5. Confirmed turn end -> promote eager draft immediately OR commit final tail & save C_turn.
            if ev == TurnControllerEvent.TURN_END:
                if self.turn_state == DuplexTurnState.EAGER_DRAFTING and self.eager_gate.is_holding:
                    release = self.eager_gate.promote()
                    self.turn_state = DuplexTurnState.ASSISTANT_GENERATING
                    tail_pcm = self._user_pcm_buf.copy()
                    self._user_pcm_buf = np.zeros(0, dtype=np.float32)
                    actions.append(
                        FishRealtimeDuplexAction(
                            kind="promote_eager_draft",
                            epoch=self.epoch,
                            pcm=tail_pcm,
                            advance_encoder_cache=True,
                            promoted_release=release,
                            checkpoint_directives={CHECKPOINT_SAVE_TAG_KEY: "turn"},
                        )
                    )
                elif self.turn_state == DuplexTurnState.USER_SPEAKING:
                    self.turn_state = DuplexTurnState.ASSISTANT_GENERATING
                    tail_pcm = self._user_pcm_buf.copy()
                    self._user_pcm_buf = np.zeros(0, dtype=np.float32)
                    actions.append(
                        FishRealtimeDuplexAction(
                            kind="commit_user_turn",
                            epoch=self.epoch,
                            pcm=tail_pcm,
                            advance_encoder_cache=True,
                            checkpoint_directives={CHECKPOINT_SAVE_TAG_KEY: "turn"},
                        )
                    )

        return tc_outputs, actions

    def on_thinker_delta(
        self,
        text_delta: str,
        *,
        token_ids: list[int] | None = None,
        is_final: bool = False,
    ) -> tuple[RoutedThinkerDelta, bool]:
        """Route one Thinker text delta through ``OutputRouter`` and ``EagerDraftGate``.

        Returns ``(routed_delta, held_in_gate)``. When ``held_in_gate`` is True,
        the caller must NOT emit text/TTS audio to the client yet; it will flush
        atomically on ``promote_eager_draft``.
        """
        routed = self.output_router.feed(text_delta, is_final=is_final)
        held = False
        if self.eager_gate.is_holding:
            held = True
            if routed.spoken_delta:
                self.eager_gate.push_text(routed.spoken_delta)
            if token_ids:
                self.eager_gate.push_tokens(token_ids)
        return routed, held

    def on_tts_audio_chunk(self, pcm_bytes: bytes, *, sample_rate_hz: int = 24000) -> bool:
        """Returns True if audio was held behind ``EagerDraftGate``; False if ready to emit live."""
        return self.eager_gate.push_audio(pcm_bytes, sample_rate_hz=sample_rate_hz)

    def on_assistant_turn_complete(self) -> FishRealtimeDuplexAction:
        """Emit background ``C_turn`` rollback + clean ``<think>``-stripped assistant prefill."""
        spoken = self.output_router.spoken_full
        self.eager_gate.finish()
        self.assistant_playing = False
        self.turn_state = DuplexTurnState.IDLE
        return FishRealtimeDuplexAction(
            kind="strip_think_history",
            epoch=self.epoch,
            checkpoint_directives={
                CHECKPOINT_RESTORE_TAG_KEY: "turn",
            },
            history_text=self.output_router.format_clean_assistant_history_turn(spoken),
        )


class _FishRealtimePcmReservation(PcmAppendReservation):
    """Single-payload reservation handed back to ``DuplexSessionRunner``."""

    def __init__(self, operation_id: str, payload: dict[str, object] | None, byte_count: int) -> None:
        self.operation_id = operation_id
        self.payload = payload
        self._byte_count = byte_count
        self._active = payload is not None

    @property
    def active(self) -> bool:
        return self._active

    @property
    def byte_count(self) -> int:
        return self._byte_count

    def commit(self) -> None:
        self._active = False

    def rollback(self) -> None:
        self._active = False


class FishRealtimePcmBuffer(PcmAppendBuffer):
    """Minimal transactional PCM buffer for Fish Realtime1-Mini control-plane paced turns."""

    def __init__(self) -> None:
        self._pending: list[dict[str, object]] = []
        self._pending_bytes: int = 0
        self._reserved: _FishRealtimePcmReservation | None = None

    @property
    def pending_byte_count(self) -> int:
        return self._pending_bytes

    def clear(self) -> None:
        self._pending.clear()
        self._pending_bytes = 0
        self._reserved = None

    def clear_force_listen(self) -> None:
        for item in self._pending:
            item.pop("force_listen", None)

    def has_pending(self) -> bool:
        return bool(self._pending)

    def has_reserved(self) -> bool:
        return self._reserved is not None and self._reserved.active

    def prepare_append(
        self,
        payload: dict[str, object],
        *,
        operation_id: str,
        chunk_period_ms: int,
        allow_emit: bool,
    ) -> PcmAppendReservation | None:
        del chunk_period_ms
        raw_audio = payload.get("audio")
        if isinstance(raw_audio, (str, bytes, bytearray)):
            nbytes = len(raw_audio)
        elif isinstance(raw_audio, np.ndarray):
            nbytes = int(raw_audio.nbytes)
        else:
            nbytes = 0
        if allow_emit:
            res = _FishRealtimePcmReservation(operation_id, dict(payload), nbytes)
            self._reserved = res
            return res
        self._pending.append(dict(payload))
        self._pending_bytes += nbytes
        return None

    def prepare_commit(self, *, operation_id: str, chunk_period_ms: int) -> PcmAppendReservation:
        del chunk_period_ms
        merged = self.flush(chunk_period_ms=320) or {
            "type": "audio",
            "audio": "",
            "format": "pcm_f32le",
            "sample_rate_hz": 16000,
        }
        res = _FishRealtimePcmReservation(operation_id, merged, 0)
        self._reserved = res
        return res

    def flush(self, *, chunk_period_ms: int) -> dict[str, object] | None:
        del chunk_period_ms
        if not self._pending:
            return None
        items = list(self._pending)
        self._pending.clear()
        self._pending_bytes = 0
        if len(items) == 1:
            return dict(items[0])

        merged: dict[str, object] = dict(items[-1])
        merged_actions: list[object] = []
        has_actions_key = False
        b64_raw_chunks: list[bytes] = []
        bytes_chunks: list[bytes] = []
        nd_chunks: list[np.ndarray] = []
        saw_str = False
        saw_bytes = False
        saw_ndarray = False

        for item in items:
            if "fish_realtime_actions" in item:
                has_actions_key = True
                act = item.get("fish_realtime_actions")
                if isinstance(act, list):
                    merged_actions.extend(act)
            raw = item.get("audio")
            if isinstance(raw, str):
                saw_str = True
                if raw:
                    b64_raw_chunks.append(base64.b64decode(raw))
            elif isinstance(raw, (bytes, bytearray)):
                saw_bytes = True
                if raw:
                    bytes_chunks.append(bytes(raw))
            elif isinstance(raw, np.ndarray):
                saw_ndarray = True
                if raw.size > 0:
                    nd_chunks.append(raw.reshape(-1))

        if saw_ndarray and not saw_str and not saw_bytes:
            merged["audio"] = np.concatenate(nd_chunks) if nd_chunks else np.zeros(0, dtype=np.float32)
        elif saw_bytes and not saw_str and not saw_ndarray:
            merged["audio"] = b"".join(bytes_chunks)
        elif saw_str and not saw_bytes and not saw_ndarray:
            merged["audio"] = base64.b64encode(b"".join(b64_raw_chunks)).decode("ascii") if b64_raw_chunks else ""
        elif saw_str or saw_bytes or saw_ndarray:
            # Mixed encodings: normalize all chunks to float32 PCM ndarray.
            norm_chunks = [_decode_audio_to_f32(item) for item in items]
            non_empty = [c for c in norm_chunks if c.size > 0]
            merged["audio"] = np.concatenate(non_empty) if non_empty else np.zeros(0, dtype=np.float32)
            merged["format"] = "pcm_f32le"

        if has_actions_key:
            merged["fish_realtime_actions"] = merged_actions
        return merged


class FishRealtimeSessionState(DefaultDuplexModelSessionState):
    """Per-session state hosted inside ``DuplexSessionRunner`` for Fish Realtime1-Mini."""

    def __init__(self, *, tts_mode: TTSStreamMode = "streamed_text", atd_timeout_s: float = 2.0) -> None:
        super().__init__(audio_buffer=FishRealtimePcmBuffer())
        # Control-plane ATD sidecar bookkeeping (epoch-independent).
        self.turn_controller_request_id: str | None = None
        self.turn_controller_submitted: bool = False
        self.atd_timeout_s: float = max(0.05, float(atd_timeout_s))
        self._atd_reset_generation: int = 0
        self._atd_chunk_seq: int = 0
        self._atd_inflight: dict[str, deque[tuple[int, asyncio.Future[torch.Tensor]]]] = {}
        self._atd_dropped_count: dict[str, int] = {}
        self._atd_mel = StreamingLogMel(MelCalibration())
        self.coordinator = FishRealtimeDuplexSession(
            turn_controller=FishAtdTurnController(
                scorer=self._score_atd_chunk_via_stage,
                on_context_reset=self._on_atd_context_reset,
            ),
            tts_mode=tts_mode,
        )
        self._active_stage_port: DuplexStagePort | None = None
        self._active_session: Any | None = None
        self._pending_post_turn_actions: list[FishRealtimeDuplexAction] = []

    def _cancel_inflight_atd(self, req_id: str | None) -> None:
        if not req_id:
            return
        pending = self._atd_inflight.pop(req_id, None)
        self._atd_dropped_count.pop(req_id, None)
        if pending:
            for _, fut in pending:
                if not fut.done():
                    fut.cancel()

    async def _on_atd_context_reset(self, reason: str) -> None:
        """Close the sidecar ATD request so KV+GDN state resets cleanly on 906/2000-chunk policy."""
        del reason
        old_req_id = self.turn_controller_request_id
        was_submitted = self.turn_controller_submitted
        self.turn_controller_request_id = None
        self.turn_controller_submitted = False
        self._atd_reset_generation += 1
        self._cancel_inflight_atd(old_req_id)
        self._atd_mel = StreamingLogMel(MelCalibration())
        stage_port = self._active_stage_port
        if was_submitted and old_req_id and stage_port is not None:
            await stage_port.close_turn_controller(old_req_id, abort=True)

    async def _score_atd_chunk_via_stage(
        self,
        mel_window: np.ndarray,
        assistant_playing: bool,
        chunk_index: int,
    ) -> torch.Tensor:
        """Submit one 320 ms mel window to the persistent ATD sidecar stage and await 8-way logits."""
        del chunk_index
        stage_port = self._active_stage_port
        session = self._active_session
        if stage_port is None or session is None:
            return torch.zeros(len(DEFAULT_TURN_TOKEN_IDS), dtype=torch.float32)
        tc_stage_id = stage_port.turn_controller_stage_id()
        if tc_stage_id is None:
            return torch.zeros(len(DEFAULT_TURN_TOKEN_IDS), dtype=torch.float32)
        if self.turn_controller_request_id is None:
            if self._atd_reset_generation == 0:
                self.turn_controller_request_id = duplex_turn_controller_request_id(session.session_id)
            else:
                self.turn_controller_request_id = duplex_resource_request_id(
                    DuplexFence(session_id=session.session_id, epoch=self._atd_reset_generation, turn_id=0),
                    "turn_controller",
                )
        req_id = self.turn_controller_request_id
        tag = "<|asst_playing|>" if assistant_playing else "<|asst_idle|>"
        prompt = {
            "prompt": f"<|audio_start|><|audio_pad|><|audio_end|>{tag}",
            "multi_modal_data": {"audio": [(mel_window, 16000)]},
        }
        loop = asyncio.get_running_loop()
        seq = self._atd_chunk_seq
        self._atd_chunk_seq += 1
        fut: asyncio.Future[torch.Tensor] = loop.create_future()
        queue = self._atd_inflight.setdefault(req_id, deque())
        queue.append((seq, fut))
        ctx = DuplexStageRequestContext(
            request_id=req_id,
            session_id=session.session_id,
            fence=DuplexFence(session_id=session.session_id, epoch=0, turn_id=self._atd_reset_generation),
            stage_id=tc_stage_id,
            final_stage_id=tc_stage_id,
            config_generation=self._atd_reset_generation,
            sampling_params=stage_port.sampling_defaults(),
        )
        submitted = False
        try:
            await stage_port.submit_turn_controller(
                ctx,
                prompt,
                already_submitted=self.turn_controller_submitted,
            )
            self.turn_controller_submitted = True
            submitted = True
            return await asyncio.wait_for(fut, timeout=self.atd_timeout_s)
        except asyncio.TimeoutError:
            logger.warning(
                "Fish ATD sidecar timed out after %.2fs for req=%s seq=%d; dropping stale frame",
                self.atd_timeout_s,
                req_id,
                seq,
            )
            self._remove_inflight_entry(req_id, seq)
            if not fut.done():
                fut.cancel()
            if submitted and req_id == self.turn_controller_request_id:
                self._atd_dropped_count[req_id] = self._atd_dropped_count.get(req_id, 0) + 1
            return torch.zeros(len(DEFAULT_TURN_TOKEN_IDS), dtype=torch.float32)
        except BaseException:
            self._remove_inflight_entry(req_id, seq)
            if not fut.done():
                fut.cancel()
            if submitted and req_id == self.turn_controller_request_id:
                self._atd_dropped_count[req_id] = self._atd_dropped_count.get(req_id, 0) + 1
            raise

    def _remove_inflight_entry(self, req_id: str, seq: int) -> None:
        queue = self._atd_inflight.get(req_id)
        if not queue:
            return
        for idx, (entry_seq, _) in enumerate(queue):
            if entry_seq == seq:
                del queue[idx]
                break

    def resolve_atd_output(self, output: Any, *, request_id: str | None = None) -> None:
        """Deliver 8-way ATD logprobs to the correlated chunk future, dropping stale outputs."""
        rid = request_id or getattr(output, "request_id", None) or self.turn_controller_request_id
        if not isinstance(rid, str) or rid != self.turn_controller_request_id:
            # Output belongs to a reset/previous ATD generation: discard unconditionally.
            return
        dropped = self._atd_dropped_count.get(rid, 0)
        if dropped > 0:
            if dropped == 1:
                self._atd_dropped_count.pop(rid, None)
            else:
                self._atd_dropped_count[rid] = dropped - 1
            return
        queue = self._atd_inflight.get(rid)
        if not queue:
            return
        fut: asyncio.Future[torch.Tensor] | None = None
        while queue:
            _, cand = queue.popleft()
            if not cand.done():
                fut = cand
                break
        if fut is None:
            return
        logits = torch.full((len(DEFAULT_TURN_TOKEN_IDS),), -1e4, dtype=torch.float32)
        outputs = getattr(output, "outputs", None)
        if outputs:
            logprobs = getattr(outputs[0], "logprobs", None)
            lp_map = logprobs[0] if logprobs else None
            if isinstance(lp_map, Mapping):
                for idx, tid in enumerate(DEFAULT_TURN_TOKEN_IDS):
                    entry = lp_map.get(tid)
                    if entry is not None:
                        val = getattr(entry, "logprob", entry)
                        if isinstance(val, (int, float)) and math.isfinite(float(val)):
                            logits[idx] = float(val)
        fut.set_result(logits)


class FishRealtimeDataPlane(DuplexDataPlane):
    """Projects Thinker text deltas and downstream TTS audio into internal duplex events."""

    def __init__(self, encode_audio: EncodeAudio) -> None:
        self._encode_audio = encode_audio
        self._terminal: set[str] = set()
        self._routers: dict[str, FishRealtimeOutputRouter] = {}
        self._partial_routers: dict[str, FishRealtimeOutputRouter] = {}
        self._seen_raw_len: dict[str, int] = {}
        self._session_states: dict[str, FishRealtimeSessionState] = {}
        self._pending_promoted_releases: dict[str, list[EagerDraftRelease]] = {}
        self.thinker_stage_id: int = 0
        self.audio_stage_id: int = 3
        self.default_audio_sample_rate_hz: int = 44100

    def bind_session_state(self, session_id: str, state: FishRealtimeSessionState) -> None:
        self._session_states[session_id] = state

    def queue_promoted_release(self, session_id: str, release: EagerDraftRelease) -> None:
        self._pending_promoted_releases.setdefault(session_id, []).append(release)

    def begin_request(self, request_id: str) -> None:
        self._terminal.discard(request_id)
        self._routers[request_id] = FishRealtimeOutputRouter(starts_in_think=True)
        self._seen_raw_len[request_id] = 0

    def is_terminal(self, request_id: str | None) -> bool:
        return bool(request_id and request_id in self._terminal)

    def mark_terminal(self, request_id: str) -> None:
        self._terminal.add(request_id)

    def close_stream(self, request_id: str) -> None:
        self._terminal.add(request_id)
        self._routers.pop(request_id, None)
        self._partial_routers.pop(request_id, None)
        self._seen_raw_len.pop(request_id, None)

    def close_session(self, session_id: str, *, active_request_id: str | None = None) -> None:
        if active_request_id:
            self._routers.pop(active_request_id, None)
            self._partial_routers.pop(active_request_id, None)
            self._seen_raw_len.pop(active_request_id, None)
            self._terminal.discard(active_request_id)
        self._terminal = {
            rid for rid in self._terminal if not duplex_resource_request_belongs_to_session(rid, session_id)
        }
        for rid in [r for r in self._routers if duplex_resource_request_belongs_to_session(r, session_id)]:
            self._routers.pop(rid, None)
        for rid in [r for r in self._partial_routers if duplex_resource_request_belongs_to_session(r, session_id)]:
            self._partial_routers.pop(rid, None)
        for rid in [r for r in self._seen_raw_len if duplex_resource_request_belongs_to_session(r, session_id)]:
            self._seen_raw_len.pop(rid, None)
        state = self._session_states.pop(session_id, None)
        if state is not None:
            state._cancel_inflight_atd(state.turn_controller_request_id)
        self._pending_promoted_releases.pop(session_id, None)

    def build_promoted_release_event(
        self,
        release: EagerDraftRelease,
        *,
        request_id: str,
        model_turn_id: int | None = None,
        response_format: str = "pcm16",
        speed: float | None = None,
        modalities: Iterable[object] = ("text", "audio"),
    ) -> dict[str, object] | None:
        """Convert a promoted ``EagerDraftRelease`` into a standard ``ModelChannel`` event."""
        joined_text = "".join(release.text_chunks)
        joined_audio_b64 = ""
        dur_ms = 0.0
        sr = int(release.sample_rate_hz) if int(release.sample_rate_hz) > 0 else self.default_audio_sample_rate_hz
        if release.audio_chunks:
            raw_pcm16 = b"".join(release.audio_chunks)
            pcm_f32 = np.frombuffer(raw_pcm16, dtype=np.int16).astype(np.float32) / 32768.0
            dur_ms = pcm_f32.size * 1000.0 / float(sr)
            joined_audio_b64 = self._encode_audio(pcm_f32, sr, response_format, speed) or "" if pcm_f32.size > 0 else ""
        if not joined_text and not joined_audio_b64:
            return None
        return self._build_channel_event(
            request_id=request_id,
            model_turn_id=model_turn_id,
            text=joined_text,
            audio_data=joined_audio_b64,
            audio_format=response_format,
            audio_duration_ms=dur_ms,
            sample_rate_hz=sr,
            end_of_turn=False,
            audio_complete=False,
            modalities=modalities,
        )

    @staticmethod
    def _extract_audio_and_rate(
        output: Any,
        completion: Any,
        *,
        default_rate: int = 24000,
    ) -> tuple[np.ndarray | None, int]:
        mm = getattr(output, "multimodal_output", None)
        if not isinstance(mm, Mapping) or not any(k in mm for k in ("audio", "model_outputs")):
            mm = getattr(completion, "multimodal_output", None)
        if not isinstance(mm, Mapping):
            return None, default_rate
        audio = mm.get("audio")
        if audio is None:
            audio = mm.get("model_outputs")
        if audio is None:
            return None, default_rate
        rate_raw = mm.get("sr", mm.get("sample_rate", mm.get("sample_rate_hz", default_rate)))
        if isinstance(rate_raw, (list, tuple)):
            rate_raw = next((v for v in rate_raw if v is not None), default_rate)
        if hasattr(rate_raw, "item"):
            try:
                rate_raw = rate_raw.item()
            except (TypeError, ValueError):
                rate_raw = default_rate
        rate = int(rate_raw) if isinstance(rate_raw, (int, float)) and int(rate_raw) > 0 else default_rate
        chunks = audio if isinstance(audio, (list, tuple)) else [audio]
        arrays = [
            np.asarray(
                chunk.detach().float().cpu().numpy() if hasattr(chunk, "detach") else chunk,
                dtype=np.float32,
            ).reshape(-1)
            for chunk in chunks
            if chunk is not None
        ]
        if not arrays:
            return None, rate
        return np.concatenate(arrays), rate

    def _build_channel_event(
        self,
        *,
        request_id: str,
        model_turn_id: int | None,
        text: str,
        audio_data: str,
        audio_format: str,
        audio_duration_ms: float,
        sample_rate_hz: int,
        end_of_turn: bool,
        audio_complete: bool,
        modalities: Iterable[object],
        tool_call: str | None = None,
        model_context_text: str | None = None,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "supported": True,
            "data_plane_request_id": request_id,
            "text": text,
            "audio_data": audio_data,
            "audio_format": audio_format,
            "audio_duration_ms": audio_duration_ms if audio_data else 0,
            "audio_text_mark": False,
            "text_requires_complete_audio": "audio" in set(modalities),
            "audio_complete": audio_complete,
            "sample_rate_hz": sample_rate_hz,
            "end_of_turn": end_of_turn,
            "runtime_impl": "fish_realtime_duplex",
            "uses_model_runner_scheduler": True,
            "runner_kv_backed": True,
        }
        if model_turn_id is not None:
            payload["model_turn_id"] = model_turn_id
        if tool_call:
            payload["tool_call"] = tool_call
        if model_context_text is not None:
            payload["model_context_text"] = model_context_text
        return payload

    def project(self, result: object, *, context: object | None = None) -> Iterable[dict[str, object]]:
        if not isinstance(result, Mapping):
            return ()
        ctx: Mapping[str, object] = context if isinstance(context, Mapping) else {}
        modalities_raw = ctx.get("modalities", ("text", "audio"))
        modalities: tuple[object, ...] = (
            tuple(modalities_raw) if isinstance(modalities_raw, (list, tuple, set, frozenset)) else ("text", "audio")
        )
        response_format = str(ctx.get("response_format", "pcm16") or "pcm16")
        speed_raw = ctx.get("speed")
        speed: float | None = float(speed_raw) if isinstance(speed_raw, (int, float)) else None
        active_turn_raw = ctx.get("active_response_turn_id", ctx.get("turn_id"))
        ctx_turn_id: int | None = int(active_turn_raw) if isinstance(active_turn_raw, int) else None

        outputs = result.get("data_plane_outputs")
        if isinstance(outputs, list):
            events: list[dict[str, object]] = []
            for output in outputs:
                rid = getattr(output, "request_id", None)
                if not isinstance(rid, str) or not rid or self.is_terminal(rid):
                    continue
                session_id = duplex_session_id_from_request_id(rid)
                state = self._session_states.get(session_id) if session_id is not None else None
                model_turn_id = duplex_turn_id_from_request_id(rid)
                if model_turn_id is None:
                    model_turn_id = ctx_turn_id

                # Flush any EagerDraftGate release promoted for this session before live deltas.
                if session_id is not None and session_id in self._pending_promoted_releases:
                    for rel in self._pending_promoted_releases.pop(session_id):
                        promoted_ev = self.build_promoted_release_event(
                            rel,
                            request_id=rid,
                            model_turn_id=model_turn_id,
                            response_format=response_format,
                            speed=speed,
                            modalities=modalities,
                        )
                        if promoted_ev is not None:
                            events.append(promoted_ev)

                stage_id_raw = getattr(output, "stage_id", None)
                stage_id = int(stage_id_raw) if isinstance(stage_id_raw, int) else self.thinker_stage_id
                completion = next(iter(getattr(output, "outputs", ()) or ()), None)
                finished = bool(getattr(output, "finished", False))

                emitted_text = ""
                tool_call_xml: str | None = None
                model_context_text: str | None = None
                held_by_gate = False

                if stage_id == self.thinker_stage_id:
                    raw_text = str(getattr(completion, "text", "") or getattr(output, "text", "") or "")
                    seen = self._seen_raw_len.get(rid, 0)
                    delta = raw_text[seen:] if len(raw_text) >= seen else raw_text
                    self._seen_raw_len[rid] = len(raw_text)
                    token_ids_raw = getattr(completion, "token_ids", None)
                    token_ids = list(token_ids_raw) if isinstance(token_ids_raw, (list, tuple)) else None
                    if state is not None:
                        routed, held_by_gate = state.coordinator.on_thinker_delta(
                            delta,
                            token_ids=token_ids,
                            is_final=finished,
                        )
                        spoken_full = state.coordinator.output_router.spoken_full
                    else:
                        router = self._routers.setdefault(rid, FishRealtimeOutputRouter(starts_in_think=True))
                        routed = router.feed(delta, is_final=finished)
                        spoken_full = router.spoken_full
                    if not held_by_gate:
                        emitted_text = routed.spoken_delta
                        if routed.tool_calls:
                            tool_call_xml = routed.tool_calls[-1]
                        if finished and spoken_full:
                            model_context_text = spoken_full

                encoded_audio = ""
                audio_duration_ms = 0.0
                sample_rate_hz = self.default_audio_sample_rate_hz
                audio_arr, sample_rate_hz = self._extract_audio_and_rate(
                    output,
                    completion,
                    default_rate=self.default_audio_sample_rate_hz,
                )
                if audio_arr is not None and audio_arr.size > 0 and "audio" in modalities:
                    pcm16_bytes = (np.clip(audio_arr, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                    if state is not None and state.coordinator.on_tts_audio_chunk(
                        pcm16_bytes, sample_rate_hz=sample_rate_hz
                    ):
                        held_by_gate = True
                    else:
                        audio_duration_ms = audio_arr.size * 1000.0 / float(sample_rate_hz)
                        encoded_audio = self._encode_audio(audio_arr, sample_rate_hz, response_format, speed) or ""

                is_final_stage = stage_id == self.audio_stage_id or self.audio_stage_id == self.thinker_stage_id
                end_of_turn = bool(finished and is_final_stage)
                audio_complete = bool(finished and stage_id == self.audio_stage_id and "audio" in modalities)

                if end_of_turn and state is not None:
                    state._pending_post_turn_actions.append(state.coordinator.on_assistant_turn_complete())

                if not held_by_gate and (
                    emitted_text or encoded_audio or tool_call_xml or model_context_text is not None or end_of_turn
                ):
                    events.append(
                        self._build_channel_event(
                            request_id=rid,
                            model_turn_id=model_turn_id,
                            text=emitted_text,
                            audio_data=encoded_audio,
                            audio_format=response_format,
                            audio_duration_ms=audio_duration_ms,
                            sample_rate_hz=sample_rate_hz,
                            end_of_turn=end_of_turn,
                            audio_complete=audio_complete,
                            modalities=modalities,
                            tool_call=tool_call_xml,
                            model_context_text=model_context_text,
                        )
                    )
            return events

        # Direct flat-dict fallback (for lightweight unit tests).
        flat_events: list[dict[str, object]] = []
        rid_val = str(result.get("data_plane_request_id") or result.get("request_id") or "flat")
        text = result.get("text")
        audio = result.get("audio")
        sr_raw = result.get("sample_rate_hz", result.get("sample_rate", 24000))
        sr = int(sr_raw) if isinstance(sr_raw, (int, float)) and int(sr_raw) > 0 else 24000
        encoded_b64 = ""
        dur_ms = 0.0
        if audio is not None:
            audio_np = np.asarray(audio, dtype=np.float32).reshape(-1)
            dur_ms = audio_np.size * 1000.0 / float(sr)
            encoded_b64 = self._encode_audio(audio, sr, response_format, speed) or ""
        if (isinstance(text, str) and text) or encoded_b64:
            flat_events.append(
                self._build_channel_event(
                    request_id=rid_val,
                    model_turn_id=ctx_turn_id,
                    text=text if isinstance(text, str) else "",
                    audio_data=encoded_b64,
                    audio_format=response_format,
                    audio_duration_ms=dur_ms,
                    sample_rate_hz=sr,
                    end_of_turn=bool(result.get("end_of_turn", False)),
                    audio_complete=bool(result.get("audio_complete", False)),
                    modalities=modalities,
                )
            )
        return flat_events


def _decode_audio_to_f32(event: Mapping[str, object]) -> np.ndarray:
    raw = event.get("audio")
    if isinstance(raw, np.ndarray):
        return raw.astype(np.float32, copy=False).reshape(-1)
    if isinstance(raw, str) and raw:
        raw = base64.b64decode(raw)
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        return np.zeros(0, dtype=np.float32)
    fmt = str(event.get("format", "pcm_f32le")).lower()
    if fmt in ("pcm16", "pcm_s16le", "s16le"):
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return np.frombuffer(raw, dtype=np.float32).copy()


class FishRealtimeDuplexPlugin(DuplexModelPlugin):
    """Formal ``DuplexModelPlugin`` for Fish Audio Realtime1-Mini (ATD ∥ Thinker -> TTS)."""

    plugin_id = "fish_realtime_duplex"
    projects_intermediate_outputs = True

    def __init__(self, encode_audio: EncodeAudio) -> None:
        super().__init__(encode_audio)
        self._fish_data_plane = FishRealtimeDataPlane(encode_audio)
        self.data_plane: DuplexDataPlane = self._fish_data_plane
        self.thinker_stage_id: int = 0
        self.turn_controller_stage_id: int | None = 1
        self.tts_stage_id: int | None = 2
        self.audio_stage_id: int = 3
        self._tts_backend: str = "s2_pro"
        self._tts_mode: TTSStreamMode = "sentence"
        self._tts_model_path: str | None = None
        self._session_states: dict[str, FishRealtimeSessionState] = {}

    def _register_tts_model_path(self, model_path: str | None) -> None:
        if isinstance(model_path, str) and model_path.strip():
            self._tts_model_path = model_path.strip()
            from vllm_omni.model_executor.stage_input_processors.fish_realtime import (
                set_default_tts_model_path,
            )

            set_default_tts_model_path(self._tts_backend, self._tts_model_path)

    def configure_pipeline(self, pipeline_config: Any) -> None:
        super().configure_pipeline(pipeline_config)
        stages = getattr(pipeline_config, "stages", ())
        by_stage = {s.model_stage: int(s.stage_id) for s in stages}
        stage_by_id = {int(s.stage_id): s for s in stages}
        self.thinker_stage_id = by_stage.get("thinker", 0)
        self.turn_controller_stage_id = next(
            (int(s.stage_id) for s in stages if getattr(s, "duplex_plane_role", "data") == "turn_controller"),
            by_stage.get("turn_controller"),
        )
        if "fish_speech_slow_ar" in by_stage:
            self.tts_stage_id = by_stage["fish_speech_slow_ar"]
            self.audio_stage_id = by_stage.get("dac_decoder", self.tts_stage_id)
            self._tts_backend = "s2_pro"
            self._tts_mode = "sentence"
            self._fish_data_plane.default_audio_sample_rate_hz = 44100
        elif "drama3_tts" in by_stage or "fish_omni" in by_stage:
            self.tts_stage_id = by_stage.get("drama3_tts", by_stage.get("fish_omni"))
            self.audio_stage_id = by_stage.get("dac_decoder", self.tts_stage_id or 2)
            self._tts_backend = "drama3"
            self._tts_mode = "sentence"
            self._fish_data_plane.default_audio_sample_rate_hz = 44100
        else:
            self.tts_stage_id = by_stage.get("qwen3_tts")
            self.audio_stage_id = by_stage.get("code2wav", self.tts_stage_id or 0)
            self._tts_backend = "qwen3_tts"
            self._tts_mode = "streamed_text"
            self._fish_data_plane.default_audio_sample_rate_hz = 24000
        if self.tts_stage_id is not None and self.tts_stage_id in stage_by_id:
            self._register_tts_model_path(getattr(stage_by_id[self.tts_stage_id], "model", None))
        self._fish_data_plane.thinker_stage_id = self.thinker_stage_id
        self._fish_data_plane.audio_stage_id = self.audio_stage_id

    def configure_resolved_stages(self, stages: Any, *, local_full_pipeline: bool) -> None:
        del local_full_pipeline
        if self.tts_stage_id is None:
            return
        for stage in stages:
            sid = getattr(stage, "stage_id", None)
            if sid != self.tts_stage_id:
                continue
            model_cfg = getattr(stage, "model_config", None)
            engine_args = getattr(stage, "engine_args", None)
            model_path = (
                getattr(model_cfg, "model", None)
                or (
                    engine_args.get("model")
                    if isinstance(engine_args, Mapping)
                    else getattr(engine_args, "model", None)
                )
                or getattr(stage, "model", None)
            )
            self._register_tts_model_path(model_path)
            break

    def capabilities(self, *, max_sessions: int) -> DuplexCapabilities:
        supports_multi_session = max_sessions > 1
        return DuplexCapabilities(
            supported_output_modalities=frozenset({"text", "audio"}),
            default_output_modalities=("text", "audio"),
            required_input_modalities=frozenset({"audio"}),
            optional_input_modalities=frozenset(),
            supports_external_turn_signal=True,
            supports_barge_in=True,
            supports_playback_ack=True,
            supports_input_append=True,
            supports_rollback_to_checkpoint=True,
            supports_turn_commit_only=False,
            supports_core_resumable_request=True,
            supports_scheduler_native_append=True,
            supports_independent_io_streams=True,
            supports_realtime_endpoint=True,
            supports_multi_session=supports_multi_session,
            supports_multi_session_same_replica=supports_multi_session,
            supports_session_lease=True,
            supports_audio_truncate=True,
            supports_text_only_turn=True,
            tool_mode="declared",
            function_call_output_continuation="client_response_create",
            max_tools=None,
            clears_function_call_block_on_user_commit=True,
            chunk_period_ms=320,
            target_barge_in_latency_ms=320,
        )

    def create_session_state(self) -> FishRealtimeSessionState:
        return FishRealtimeSessionState(tts_mode=self._tts_mode)

    def draining_stage_ids(self, *, stage_count: int) -> frozenset[int]:
        if self.tts_stage_id is None or stage_count <= self.tts_stage_id:
            return frozenset()
        return frozenset(range(self.tts_stage_id, stage_count))

    def configure_sampling_params(
        self,
        *,
        runtime_config: dict[str, object],
        defaults: tuple[object, ...],
    ) -> tuple[object, ...]:
        del runtime_config
        configured = list(defaults)
        if len(configured) > self.thinker_stage_id:
            thinker_sp = configured[self.thinker_stage_id]
            if isinstance(thinker_sp, SamplingParams):
                sp = thinker_sp.clone()
                if not sp.stop_token_ids:
                    sp.stop_token_ids = [248046]
                sp.skip_special_tokens = False
                configured[self.thinker_stage_id] = sp
        if self.turn_controller_stage_id is not None and len(configured) > self.turn_controller_stage_id:
            tc_sp = configured[self.turn_controller_stage_id]
            if isinstance(tc_sp, SamplingParams):
                atd_sp = tc_sp.clone()
                atd_sp.temperature = 0.0
                atd_sp.max_tokens = 1
                atd_sp.logprobs = 8
                configured[self.turn_controller_stage_id] = atd_sp
        return tuple(configured)

    async def prepare_runtime_config(
        self,
        config: DuplexSessionConfig,
        *,
        model_config: Any | None,
    ) -> dict[str, object]:
        del model_config
        cfg: dict[str, object] = {
            "tts_mode": self._tts_mode,
            "voice": getattr(config, "voice", None) or "Vivian",
            "instructions": getattr(config, "instructions", None) or "",
        }
        if self._tts_model_path:
            cfg["tts_model"] = self._tts_model_path
        return cfg

    def runtime_config_for_update(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
    ) -> dict[str, object]:
        updated = dict(current)
        if getattr(config, "voice", None):
            updated["voice"] = config.voice
        if getattr(config, "instructions", None) is not None:
            updated["instructions"] = config.instructions
        return updated

    async def step_control_plane_audio(
        self,
        state: FishRealtimeSessionState,
        stage_port: DuplexStagePort,
        event: Mapping[str, object],
        *,
        assistant_playing: bool,
        session: Any,
    ) -> dict[str, object]:
        """Run 320 ms ATD sidecar step with live reverse ``assistant_playing`` feedback."""
        state._active_stage_port = stage_port
        state._active_session = session
        session_id = getattr(session, "session_id", None)
        if isinstance(session_id, str) and session_id:
            self._session_states[session_id] = state
            self._fish_data_plane.bind_session_state(session_id, state)
        state.coordinator.set_assistant_playing(assistant_playing)
        pcm = _decode_audio_to_f32(event)
        played_text = None
        if hasattr(session, "playback_for_response") and getattr(session, "active_response_id", None):
            cursor = session.playback_for_response(session.active_response_id)
            played_text = getattr(cursor, "played_text", None)
        tc_outputs, new_actions = await state.coordinator.on_client_audio(
            pcm,
            played_text_on_barge_in=played_text,
        )
        actions: list[FishRealtimeDuplexAction] = []
        if state._pending_post_turn_actions:
            actions.extend(state._pending_post_turn_actions)
            state._pending_post_turn_actions.clear()
        actions.extend(new_actions)
        promoted_model_events: list[dict[str, object]] = []
        active_req_id = getattr(session, "active_request_id", None)
        active_turn_id = getattr(session, "turn_id", None)
        if isinstance(session_id, str) and session_id:
            for act in actions:
                if act.kind == "promote_eager_draft" and act.promoted_release is not None:
                    if isinstance(active_req_id, str) and active_req_id:
                        ev = self._fish_data_plane.build_promoted_release_event(
                            act.promoted_release,
                            request_id=active_req_id,
                            model_turn_id=int(active_turn_id) if isinstance(active_turn_id, int) else None,
                        )
                        if ev is not None:
                            promoted_model_events.append(ev)
                    else:
                        self._fish_data_plane.queue_promoted_release(session_id, act.promoted_release)
        result: dict[str, object] = {"fish_realtime_actions": actions}
        if promoted_model_events:
            result["promoted_model_events"] = promoted_model_events
        if tc_outputs:
            result["turn_controller_event"] = tc_outputs[-1].event.value
        return result

    def on_turn_controller_output(
        self,
        state: FishRealtimeSessionState,
        output: Any,
        *,
        request_id: str | None = None,
    ) -> None:
        """Deliver sidecar ATD stage outputs into the session's correlated future."""
        state.resolve_atd_output(output, request_id=request_id)

    def plan_append(
        self,
        *,
        request_id: str,
        fence: DuplexFence,
        session_config: dict[str, object],
        runtime_config: dict[str, object],
        seq: int,
        turn_seq: int,
        payload: object,
        final: bool,
        sampling_params: object,
    ) -> DuplexAppendPlan:
        del request_id, session_config, seq, turn_seq, sampling_params
        addl: dict[str, Any] = {
            "session_id": fence.session_id,
            "epoch": fence.epoch,
            "turn_id": fence.turn_id,
            "tts_speaker": runtime_config.get("voice", "Vivian"),
        }
        tts_model = runtime_config.get("tts_model") or self._tts_model_path
        if isinstance(tts_model, str) and tts_model.strip():
            addl["tts_model"] = tts_model.strip()
        prompt_text = ""
        mm_audio: list[tuple[np.ndarray, int]] = []
        ckpt_buf: dict[str, Any] = {}
        advance_encoder_cache = True
        reset_encoder_cache = False
        if isinstance(payload, Mapping):
            has_actions_key = "fish_realtime_actions" in payload
            actions = payload.get("fish_realtime_actions")
            if isinstance(actions, list):
                for action in actions:
                    if isinstance(action, FishRealtimeDuplexAction):
                        addl.update(action.checkpoint_directives)
                        ckpt_buf.update(action.checkpoint_directives)
                        if action.kind in ("barge_in", "strip_think_history"):
                            reset_encoder_cache = True
                        if action.history_text:
                            prompt_text += action.history_text
                        if action.pcm is not None and action.pcm.size > 0:
                            mm_audio.append((action.pcm, 16000))
                            prompt_text += "<|audio_start|><|audio_pad|><|audio_end|>"
                            advance_encoder_cache = action.advance_encoder_cache
            if not has_actions_key and not mm_audio and payload.get("audio") is not None:
                pcm = _decode_audio_to_f32(payload)
                if pcm.size > 0:
                    mm_audio.append((pcm, 16000))
                    prompt_text += "<|audio_start|><|audio_pad|><|audio_end|>"
            if isinstance(payload.get("text"), str) and payload["text"]:
                prompt_text += str(payload["text"])
        if final and prompt_text and not prompt_text.endswith("<|im_start|>assistant\n<think>\n"):
            prompt_text += "<|im_end|>\n<|im_start|>assistant\n<think>\n"
        prompt: dict[str, object] = {
            "prompt": prompt_text or "<|im_start|>user\n",
            "additional_information": addl,
        }
        if ckpt_buf:
            prompt["model_intermediate_buffer"] = ckpt_buf
        if mm_audio:
            prompt["multi_modal_data"] = {"audio": mm_audio}
            prompt["mm_processor_kwargs"] = {
                "audio_stream_id": encode_audio_stream_id(fence.session_id),
                "audio_advance_cache": advance_encoder_cache,
                "audio_reset_cache": reset_encoder_cache,
            }
        return DuplexAppendPlan(prompt=prompt)

    def decide_output(
        self,
        *,
        stage_id: int,
        final_stage_id: int,
        segment_finished: bool,
        segment_token_ids: tuple[int, ...],
        segment_output_metadata: dict[str, object],
        output: object,
        streaming_context: object | None = None,
    ) -> DuplexOutputDecision | None:
        del segment_token_ids, segment_output_metadata, streaming_context
        if stage_id == self.turn_controller_stage_id:
            return DuplexOutputDecision(
                action=DuplexOutputAction.DIRECT_RESPONSE,
                metadata={"control_plane": True},
                final_output_type="text",
            )
        if stage_id == self.thinker_stage_id and final_stage_id == self.thinker_stage_id and segment_finished:
            return DuplexOutputDecision(
                action=DuplexOutputAction.DIRECT_RESPONSE,
                metadata={"thinker_only": True},
                final_output_type="text",
            )
        return None

    def plan_partial_stage_output(
        self,
        orchestrator: object,
        stage_id: int,
        replica_id: int,
        output: object,
        req_state: object,
    ) -> PartialStageForward | None:
        """Stream spoken text clauses from Thinker to TTS while stripping ``<think>`` blocks."""
        del orchestrator, replica_id
        if stage_id != self.thinker_stage_id or self.tts_stage_id is None:
            return None
        outputs = getattr(output, "outputs", None)
        if not outputs:
            return None
        raw_text = str(getattr(outputs[0], "text", "") or "")
        finished = bool(getattr(output, "finished", False))
        if not raw_text and not finished:
            return None
        req_id = getattr(req_state, "request_id", "")
        router = self._fish_data_plane._partial_routers.setdefault(
            req_id,
            FishRealtimeOutputRouter(starts_in_think=True, tts_mode=self._tts_mode),
        )
        # Compute incremental delta against previously seen raw length stored on router.
        seen = int(getattr(router, "_seen_raw_len", 0))
        delta = raw_text[seen:] if len(raw_text) >= seen else raw_text
        setattr(router, "_seen_raw_len", len(raw_text))
        routed = router.feed(delta, is_final=finished)
        if not routed.tts_chunks and not finished:
            return None
        spoken_chunk = "".join(routed.tts_chunks)
        if not spoken_chunk and not finished:
            return None
        return PartialStageForward(
            output={"text": spoken_chunk, "request_id": req_id},
            is_final_update=finished,
            close_only=finished and not spoken_chunk,
            source_stage_id=self.thinker_stage_id,
            target_stage_id=self.tts_stage_id,
        )

    def parse_function_call(self, model_result: Mapping[str, object]) -> dict[str, str] | None:
        raw = model_result.get("tool_call") or model_result.get("text")
        if not isinstance(raw, str) or "<tool_call>" not in raw:
            return None
        start = raw.find("<tool_call>") + len("<tool_call>")
        end = raw.find("</tool_call>", start)
        if end < 0:
            return None
        body = raw[start:end].strip()
        # 1. Fish Realtime1-Mini-Thinker XML format:
        #    <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>
        func_match = _XML_FUNC_RE.search(body)
        if func_match is not None:
            func_name = func_match.group(1).strip()
            func_body = func_match.group(2)
            if not func_name:
                return None
            parsed_args: dict[str, Any] = {}
            for param_match in _XML_PARAM_RE.finditer(func_body):
                key = param_match.group(1).strip()
                raw_val = param_match.group(2)
                if raw_val.startswith("\n"):
                    raw_val = raw_val[1:]
                if raw_val.endswith("\n"):
                    raw_val = raw_val[:-1]
                try:
                    parsed_val: Any = json.loads(raw_val)
                except (json.JSONDecodeError, ValueError):
                    parsed_val = raw_val
                parsed_args[key] = parsed_val
            return {
                "call_id": "call_0",
                "name": func_name,
                "arguments": json.dumps(parsed_args, ensure_ascii=False),
            }
        # 2. JSON fallback: {"name": ..., "arguments": ...}
        try:
            doc = json.loads(body)
        except (json.JSONDecodeError, ValueError):
            return None
        if not isinstance(doc, Mapping) or not doc.get("name"):
            return None
        args = doc.get("arguments", {})
        return {
            "call_id": str(doc.get("id") or doc.get("call_id") or "call_0"),
            "name": str(doc["name"]),
            "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
        }


__all__ = [
    "DuplexActionKind",
    "FishRealtimeDataPlane",
    "FishRealtimeDuplexAction",
    "FishRealtimeDuplexPlugin",
    "FishRealtimeDuplexSession",
    "FishRealtimePcmBuffer",
    "FishRealtimeSessionState",
    "THINKER_BLOCK_SAMPLES",
]

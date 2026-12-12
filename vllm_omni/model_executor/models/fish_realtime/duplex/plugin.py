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
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pybase64 as base64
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
    duplex_turn_controller_request_id,
)
from vllm_omni.engine.duplex.plugin import (
    DuplexDataPlane,
    DuplexModelPlugin,
    DuplexModelSessionState,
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
from .output_router import FishRealtimeOutputRouter, RoutedThinkerDelta, TTSStreamMode
from .turn_controller import FishAtdTurnController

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

    def on_tts_audio_chunk(self, pcm_bytes: bytes) -> bool:
        """Returns True if audio was held behind ``EagerDraftGate``; False if ready to emit live."""
        return self.eager_gate.push_audio(pcm_bytes)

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
        nbytes = len(raw_audio) if isinstance(raw_audio, (str, bytes)) else 0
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
        last = dict(self._pending[-1])
        self._pending.clear()
        self._pending_bytes = 0
        return last


class FishRealtimeSessionState(DuplexModelSessionState):
    """Per-session state hosted inside ``DuplexSessionRunner`` for Fish Realtime1-Mini."""

    def __init__(self, *, tts_mode: TTSStreamMode = "streamed_text") -> None:
        self.audio_buffer: PcmAppendBuffer = FishRealtimePcmBuffer()
        self.input_since_commit = False
        self.speech_since_commit = False
        self.context_locked = False
        self.committed_audio_payload = None
        self.committed_audio_operation_id = None
        self.committed_audio_reserved_bytes = 0
        self.committed_audio_consume_started = False
        self.deferred_response_create = False
        self.deferred_precreate_response = False
        self.explicit_response_create_id = None
        self.continuation_owner_id = None
        self.continuation_units = 0
        self.pending_silence_task = None
        self.pending_silence_owner_id = None
        self.last_native_input_submit_s = None
        self.next_silence_deadline_s = None

        # Control-plane ATD sidecar bookkeeping (epoch-independent).
        self.turn_controller_request_id: str | None = None
        self.turn_controller_submitted: bool = False
        self._pending_atd_future: asyncio.Future[np.ndarray] | None = None
        self._atd_mel = StreamingLogMel(MelCalibration())
        self.coordinator = FishRealtimeDuplexSession(
            turn_controller=FishAtdTurnController(scorer=self._score_atd_chunk_via_stage),
            tts_mode=tts_mode,
        )
        self._active_stage_port: DuplexStagePort | None = None
        self._active_session: Any | None = None

    async def _score_atd_chunk_via_stage(
        self,
        mel_window: np.ndarray,
        assistant_playing: bool,
        chunk_index: int,
    ) -> np.ndarray:
        """Submit one 320 ms mel window to the persistent ATD sidecar stage and await 8-way logits."""
        del chunk_index
        stage_port = self._active_stage_port
        session = self._active_session
        if stage_port is None or session is None:
            return np.zeros(len(DEFAULT_TURN_TOKEN_IDS), dtype=np.float32)
        tc_stage_id = stage_port.turn_controller_stage_id()
        if tc_stage_id is None:
            return np.zeros(len(DEFAULT_TURN_TOKEN_IDS), dtype=np.float32)
        if self.turn_controller_request_id is None:
            self.turn_controller_request_id = duplex_turn_controller_request_id(session.session_id)
        tag = "<|asst_playing|>" if assistant_playing else "<|asst_idle|>"
        prompt = {
            "prompt": f"<|audio_start|><|audio_pad|><|audio_end|>{tag}",
            "multi_modal_data": {"audio": [(mel_window, 16000)]},
        }
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[np.ndarray] = loop.create_future()
        self._pending_atd_future = fut
        ctx = DuplexStageRequestContext(
            request_id=self.turn_controller_request_id,
            session_id=session.session_id,
            fence=DuplexFence(session_id=session.session_id, epoch=0, turn_id=0),
            stage_id=tc_stage_id,
            final_stage_id=tc_stage_id,
            config_generation=0,
            sampling_params=stage_port.sampling_defaults(),
        )
        await stage_port.submit_turn_controller(
            ctx,
            prompt,
            already_submitted=self.turn_controller_submitted,
        )
        self.turn_controller_submitted = True
        return await fut

    def resolve_atd_output(self, output: Any) -> None:
        """Deliver 8-way ATD logprobs from the sidecar stage to the awaiting turn controller."""
        fut = self._pending_atd_future
        self._pending_atd_future = None
        if fut is None or fut.done():
            return
        logits = np.full(len(DEFAULT_TURN_TOKEN_IDS), -1e4, dtype=np.float32)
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
        self.audio_stage_id: int = 3

    def begin_request(self, request_id: str) -> None:
        self._terminal.discard(request_id)
        self._routers[request_id] = FishRealtimeOutputRouter(starts_in_think=True)

    def is_terminal(self, request_id: str | None) -> bool:
        return bool(request_id and request_id in self._terminal)

    def mark_terminal(self, request_id: str) -> None:
        self._terminal.add(request_id)

    def close_stream(self, request_id: str) -> None:
        self._terminal.add(request_id)
        self._routers.pop(request_id, None)

    def close_session(self, session_id: str, *, active_request_id: str | None = None) -> None:
        del session_id
        if active_request_id:
            self.close_stream(active_request_id)

    def project(self, result: object, *, context: object | None = None) -> Iterable[dict[str, object]]:
        del context
        if not isinstance(result, Mapping):
            return ()
        events: list[dict[str, object]] = []
        text = result.get("text")
        if isinstance(text, str) and text:
            events.append({"type": "text_delta", "text": text})
        audio = result.get("audio")
        if audio is not None:
            sr = int(result.get("sample_rate", 24000))
            encoded = self._encode_audio(audio, sr, "pcm16", None)
            if encoded:
                events.append({"type": "audio_delta", "audio": encoded, "sample_rate": sr})
        return events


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
        self.data_plane = FishRealtimeDataPlane(encode_audio)
        self.thinker_stage_id: int = 0
        self.turn_controller_stage_id: int | None = 1
        self.tts_stage_id: int | None = 2
        self.audio_stage_id: int = 3
        self._tts_mode: TTSStreamMode = "streamed_text"
        self._session_states: dict[str, FishRealtimeSessionState] = {}

    def configure_pipeline(self, pipeline_config: Any) -> None:
        super().configure_pipeline(pipeline_config)
        stages = getattr(pipeline_config, "stages", ())
        by_stage = {s.model_stage: int(s.stage_id) for s in stages}
        self.thinker_stage_id = by_stage.get("thinker", 0)
        self.turn_controller_stage_id = next(
            (int(s.stage_id) for s in stages if getattr(s, "duplex_plane_role", "data") == "turn_controller"),
            by_stage.get("turn_controller"),
        )
        if "drama3_tts" in by_stage or "fish_omni" in by_stage:
            self.tts_stage_id = by_stage.get("drama3_tts", by_stage.get("fish_omni"))
            self.audio_stage_id = by_stage.get("dac_decoder", self.tts_stage_id or 2)
            self._tts_mode = "clause_buffered"
        else:
            self.tts_stage_id = by_stage.get("qwen3_tts")
            self.audio_stage_id = by_stage.get("code2wav", self.tts_stage_id or 0)
            self._tts_mode = "streamed_text"
        self.data_plane.audio_stage_id = self.audio_stage_id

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
        if len(configured) > self.thinker_stage_id and isinstance(configured[self.thinker_stage_id], SamplingParams):
            sp = configured[self.thinker_stage_id].clone()
            if not sp.stop_token_ids:
                sp.stop_token_ids = [248046]
            sp.skip_special_tokens = False
            configured[self.thinker_stage_id] = sp
        if (
            self.turn_controller_stage_id is not None
            and len(configured) > self.turn_controller_stage_id
            and isinstance(configured[self.turn_controller_stage_id], SamplingParams)
        ):
            atd_sp = configured[self.turn_controller_stage_id].clone()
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
        return {
            "tts_mode": self._tts_mode,
            "voice": getattr(config, "voice", None) or "Vivian",
            "instructions": getattr(config, "instructions", None) or "",
        }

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
        state.coordinator.set_assistant_playing(assistant_playing)
        pcm = _decode_audio_to_f32(event)
        played_text = None
        if hasattr(session, "playback_for_response") and getattr(session, "active_response_id", None):
            cursor = session.playback_for_response(session.active_response_id)
            played_text = getattr(cursor, "played_text", None)
        tc_outputs, actions = await state.coordinator.on_client_audio(
            pcm,
            played_text_on_barge_in=played_text,
        )
        result: dict[str, object] = {}
        if tc_outputs:
            result["turn_controller_event"] = tc_outputs[-1].event.value
        if actions:
            result["fish_realtime_actions"] = actions
        return result

    def on_turn_controller_output(self, state: FishRealtimeSessionState, output: Any) -> None:
        """Deliver sidecar ATD stage outputs into the session's awaiting future."""
        state.resolve_atd_output(output)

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
        prompt_text = ""
        mm_audio: list[tuple[np.ndarray, int]] = []
        ckpt_buf: dict[str, Any] = {}
        if isinstance(payload, Mapping):
            actions = payload.get("fish_realtime_actions")
            if isinstance(actions, list):
                for action in actions:
                    if isinstance(action, FishRealtimeDuplexAction):
                        addl.update(action.checkpoint_directives)
                        ckpt_buf.update(action.checkpoint_directives)
                        if action.history_text:
                            prompt_text += action.history_text
                        if action.pcm is not None and action.pcm.size > 0:
                            mm_audio.append((action.pcm, 16000))
                            prompt_text += "<|audio_start|><|audio_pad|><|audio_end|>"
            if not mm_audio and payload.get("audio"):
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
        router = self.data_plane._routers.setdefault(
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
        )

    def parse_function_call(self, model_result: Mapping[str, object]) -> dict[str, str] | None:
        raw = model_result.get("tool_call") or model_result.get("text")
        if not isinstance(raw, str) or "<tool_call>" not in raw:
            return None
        start = raw.find("<tool_call>") + len("<tool_call>")
        end = raw.find("</tool_call>", start)
        if end < 0:
            return None
        try:
            doc = json.loads(raw[start:end].strip())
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

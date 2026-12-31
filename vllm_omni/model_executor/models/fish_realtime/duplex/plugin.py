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
import uuid
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pybase64 as base64
import regex as re
import torch
from vllm import SamplingParams

from vllm_omni.core.sched.hybrid_checkpoint import (
    CHECKPOINT_ENCODER_CURSOR_KEY,
    CHECKPOINT_PAUSE_AND_PARK_KEY,
    CHECKPOINT_RESTORE_TAG_KEY,
    CHECKPOINT_SAVE_TAG_KEY,
    ORDERED_CONTROL_BARRIER_KEY,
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
from vllm_omni.engine.duplex.pcm_reservation import commit_ordered_reservation
from vllm_omni.engine.duplex.plugin import (
    DefaultDuplexModelSessionState,
    DuplexDataPlane,
    DuplexModelPlugin,
    DuplexRuntimeConfigError,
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
from vllm_omni.outputs.duplex import get_duplex_output_decision
from vllm_omni.protocol.duplex import base64_decoded_size

from ..audio_frontend import CHUNK_OVERHANG_SAMPLES
from ..decode_chain import DEFAULT_TURN_TOKEN_IDS
from ..processing import encode_audio_stream_id
from .output_router import FishRealtimeOutputRouter, RoutedThinkerDelta, TTSStreamMode
from .turn_controller import FishAtdTurnController

_XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>([\s\S]*?)</function>")
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>([\s\S]*?)</parameter>")
logger = logging.getLogger(__name__)


def _estimate_spoken_duration_ms(text: str) -> float:
    """Conservative duration estimate used only while audio is still streaming mid-utterance."""
    total = 0.0
    for ch in text:
        if ch.isspace():
            total += 40.0
        elif "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf":
            total += 220.0
        elif ch in "，。！？；：、,.!?;:":
            total += 120.0
        else:
            total += 65.0
    return total


def _normalize_fish_tools(raw_tools: object) -> list[dict[str, Any]]:
    """Normalize flat Realtime or OpenAI-nested tool definitions into chat-template tool dicts."""
    if not isinstance(raw_tools, list):
        return []
    normalized: list[dict[str, Any]] = []
    for tool in raw_tools:
        if not isinstance(tool, Mapping):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), Mapping):
            normalized.append(dict(tool))
        elif isinstance(tool.get("name"), str) and tool["name"].strip():
            fn: dict[str, Any] = {
                "name": tool["name"].strip(),
                "description": str(tool.get("description") or ""),
                "parameters": (
                    dict(tool["parameters"])
                    if isinstance(tool.get("parameters"), Mapping)
                    else {"type": "object", "properties": {}}
                ),
            }
            normalized.append({"type": "function", "function": fn})
    return normalized


def _render_fish_system_prompt(instructions: str, tools: list[dict[str, Any]]) -> str:
    """Render initial system prompt matching ``FISH_REALTIME_THINKER_CHAT_TEMPLATE``."""
    if not tools:
        return f"<|im_start|>system\n{instructions}<|im_end|>\n" if instructions else ""
    tool_lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
    body = (
        "# Tools\n\n"
        "You have access to the following functions:\n\n"
        f"<tools>\n{tool_lines}\n</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n<function=example_function_name>\n"
        "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
        "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n"
        "<IMPORTANT>\nReminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> "
        "block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language "
        "BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your "
        "current knowledge and do not tell the user about function calls\n</IMPORTANT>"
    )
    if instructions:
        body = f"{body}\n\n{instructions}"
    return f"<|im_start|>system\n{body}<|im_end|>\n"


def _render_fish_tool_response(entry: Mapping[str, Any]) -> str:
    """Frame one queued tool result for the Thinker, echoing the call identity.

    ``FISH_REALTIME_THINKER_CHAT_TEMPLATE`` renders tool responses as user
    content wrapped in ``<tool_response>``/``</tool_response>`` markers. With parallel calls of
    the same tool the bare result text cannot say which call it answers, so
    the block repeats the ledger-authoritative name/arguments in the model's
    own ``<function=...>``/``<parameter=...>`` format before the verbatim
    output. Parameter values serialize exactly like the template renders call
    arguments: mappings and sequences as JSON, scalars as strings. Entries
    without a name keep the plain anonymous block."""
    name = entry.get("name")
    arguments = entry.get("arguments")
    parsed: Any = arguments
    if isinstance(arguments, str) and arguments.strip():
        try:
            parsed = json.loads(arguments)
        except ValueError:
            parsed = None
    echo_lines: list[str] = []
    if isinstance(parsed, Mapping) and isinstance(name, str) and name.strip():
        echo_lines.append(f"<function={name.strip()}>")
        for arg_name, arg_value in parsed.items():
            serialized = (
                json.dumps(arg_value, ensure_ascii=False) if isinstance(arg_value, dict | list) else str(arg_value)
            )
            echo_lines.append(f"<parameter={arg_name}>\n{serialized}\n</parameter>")
        echo_lines.append("</function>")
    output = str(entry.get("output", ""))
    if echo_lines:
        echo = "\n".join(echo_lines)
        return f"\n<tool_response>\n{echo}\n{output}\n</tool_response>\n"
    return f"\n<tool_response>\n{output}\n</tool_response>\n"


THINKER_BLOCK_SAMPLES = 16000  # 1.0 s @ 16 kHz -> 100 mel frames -> 13 audio tokens

DuplexActionKind = Literal[
    "open_user_turn",
    "prefill_audio_block",
    "save_turn_boundary",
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
        self._eager_pending_pcm: list[np.ndarray] = []
        self._eager_pending_tool_calls: list[str] = []
        self._generated_audio_ms: float = 0.0
        self._audio_turn_complete: bool = False
        self._has_floor_checkpoint: bool = False
        self._draft_counter: int = 0

    def _reset_playback_marks(self) -> None:
        self._generated_audio_ms = 0.0
        self._audio_turn_complete = False

    def mark_audio_turn_complete(self) -> None:
        self._audio_turn_complete = True

    def truncate_spoken_for_playback(
        self,
        *,
        played_ms: int = 0,
        committed_ms: int = 0,
        generated_ms: int = 0,
        sent_ms: int = 0,
    ) -> str:
        """Estimate heard text from ``DuplexPlaybackView`` ms counters via duration/rate proportionality."""
        spoken = self.output_router.spoken_full
        if not spoken:
            return ""
        heard_ms = max(0, int(committed_ms)) if int(committed_ms) > 0 else max(0, int(played_ms))
        if heard_ms <= 0:
            return ""
        measured_ms = max(float(generated_ms), float(sent_ms), self._generated_audio_ms)
        if self._audio_turn_complete:
            if measured_ms <= 0.0 or float(heard_ms) >= measured_ms:
                return spoken
            total_ms = measured_ms
        else:
            # While audio is still streaming, Thinker text runs ahead of DAC audio;
            # never let a single short audio chunk claim the entire spoken text was heard.
            total_ms = max(measured_ms, _estimate_spoken_duration_ms(spoken))
            if total_ms <= 0.0:
                return ""
        ratio = max(0.0, min(1.0, float(heard_ms) / total_ms))
        cut = int(round(len(spoken) * ratio))
        return spoken[: max(0, min(len(spoken), cut))]

    def set_assistant_playing(self, playing: bool) -> None:
        """Reverse playback feedback fed into ATD on every 320 ms chunk."""
        self.assistant_playing = bool(playing)
        if playing and self.turn_state == DuplexTurnState.ASSISTANT_GENERATING:
            self.turn_state = DuplexTurnState.ASSISTANT_PLAYING

    def _drain_full_1s_blocks(self) -> list[FishRealtimeDuplexAction]:
        actions: list[FishRealtimeDuplexAction] = []
        # Include the 240-sample (15 ms) non-centered STFT overhang from real
        # subsequent audio so every intermediate 1.0 s block produces exactly
        # 100 mel frames (13 tokens) seam-aligned with whole-clip STFT.
        need = self.block_samples + CHUNK_OVERHANG_SAMPLES
        while self._user_pcm_buf.size >= need:
            block = self._user_pcm_buf[:need].copy()
            self._user_pcm_buf = self._user_pcm_buf[self.block_samples :]
            self._encoder_cursor += 13  # 100 mel frames -> 13 Thinker audio tokens
            self._has_floor_checkpoint = True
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
                    metadata={"is_streaming_block": True},
                )
            )
        return actions

    async def on_client_audio(
        self,
        pcm: np.ndarray,
        *,
        played_text_on_barge_in: str | None = None,
    ) -> tuple[list[TurnControllerOutput], list[FishRealtimeDuplexAction]]:
        """Apply decisions at their STFT boundaries, independent of client packet size."""
        arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if not isinstance(self.turn_controller, FishAtdTurnController):
            return await self._step_audio(arr, played_text_on_barge_in)

        outputs: list[TurnControllerOutput] = []
        actions: list[FishRealtimeDuplexAction] = []
        while arr.size:
            # Append only through the next decision to the lookback ring. A
            # TAKEN near the beginning of a long packet must recover its own
            # onset, and TURN_END must not consume the start of the next turn.
            count = self.turn_controller.samples_to_decision
            if count <= 0:
                raise RuntimeError("ATD did not advance its audio clock")
            decisions, units = await self._step_audio(arr[:count], played_text_on_barge_in)
            outputs.extend(decisions)
            for unit in units:
                # A pause and resumption in one client packet never reached
                # the scheduler. Do not launch a draft just to roll it back.
                if unit.kind == "rollback_eager_draft" and actions and actions[-1].kind == "start_eager_draft":
                    actions.pop()
                else:
                    actions.append(unit)
            arr = arr[count:]
        return outputs, actions

    async def _step_audio(
        self, arr: np.ndarray, played_text_on_barge_in: str | None
    ) -> tuple[list[TurnControllerOutput], list[FishRealtimeDuplexAction]]:
        self.lookback.append(arr)

        # Feed ATD sidecar with live reverse assistant_playing signal.
        tc_outputs = await self.turn_controller.step(arr, assistant_playing=self.assistant_playing)
        actions: list[FishRealtimeDuplexAction] = []

        # While the user holds the floor, buffer audio for 1s Thinker incremental prefills.
        # While eager drafting, stash incoming PCM separately so RESUMED never drops a frame.
        if self.turn_state == DuplexTurnState.USER_SPEAKING and arr.size > 0:
            self._user_pcm_buf = np.concatenate((self._user_pcm_buf, arr))
            actions.extend(self._drain_full_1s_blocks())
        elif self.turn_state == DuplexTurnState.EAGER_DRAFTING and arr.size > 0:
            self._eager_pending_pcm.append(arr.copy())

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

            # 2. User takes floor (fresh onset, SPEAK from IDLE, or Barge-in during playback).
            if (
                ev == TurnControllerEvent.SPEAK
                and self.turn_state == DuplexTurnState.IDLE
                and not self.assistant_playing
            ):
                # Fish ATD's TurnStateMachine allows a turn to open with BG_SPEAK
                # (without emitting EV_TAKEN) and later close with EAGER_END/TURN_END.
                # Transition IDLE -> USER_SPEAKING and recover onset lookback audio.
                self._eager_pending_pcm.clear()
                self._eager_pending_tool_calls.clear()
                self._reset_playback_marks()
                self.output_router.reset(starts_in_think=True)
                self.turn_state = DuplexTurnState.USER_SPEAKING
                self._encoder_cursor = 0
                self._has_floor_checkpoint = False
                recovered = self.lookback.slice_lookback(out.onset_lookback_ms or 640)
                self._user_pcm_buf = recovered.copy()
                actions.extend(self._drain_full_1s_blocks())
                continue

            if ev == TurnControllerEvent.TAKEN:
                if self.turn_state == DuplexTurnState.USER_SPEAKING and not self.assistant_playing:
                    # BG_SPEAK may have opened this same turn before ATD
                    # confirms TAKEN. The current frame is already buffered;
                    # rewinding by 640 ms would duplicate or cut prior audio.
                    continue
                is_barge_in = self.assistant_playing or self.turn_state in (
                    DuplexTurnState.ASSISTANT_GENERATING,
                    DuplexTurnState.ASSISTANT_PLAYING,
                    DuplexTurnState.EAGER_DRAFTING,
                )
                # Capture spoken text BEFORE resetting output_router so fallback Y_played is never empty!
                prev_spoken = self.output_router.spoken_full
                self.epoch += 1
                self.eager_gate.discard()
                self._eager_pending_pcm.clear()
                self._eager_pending_tool_calls.clear()
                self._reset_playback_marks()
                self.output_router.reset(starts_in_think=True)
                self.assistant_playing = False
                self.turn_state = DuplexTurnState.USER_SPEAKING
                self._encoder_cursor = 0
                self._has_floor_checkpoint = False

                recovered = self.lookback.slice_lookback(out.onset_lookback_ms or 640)

                # Restore played history immediately, but keep the onset on the
                # same STFT clock as the following speech, not as a final clip.
                self._user_pcm_buf = recovered.copy()
                if is_barge_in:
                    y_played = played_text_on_barge_in if played_text_on_barge_in is not None else prev_spoken
                    barge_directives: dict[str, Any] = {
                        CHECKPOINT_PAUSE_AND_PARK_KEY: True,
                        CHECKPOINT_RESTORE_TAG_KEY: "turn",
                    }
                    actions.append(
                        FishRealtimeDuplexAction(
                            kind="barge_in",
                            epoch=self.epoch,
                            checkpoint_directives=barge_directives,
                            history_text=self.output_router.format_clean_assistant_history_turn(y_played),
                            metadata={"onset_lookback_ms": out.onset_lookback_ms},
                        )
                    )
                actions.extend(self._drain_full_1s_blocks())
                continue

            # 3. Eager turn end -> hold draft behind EagerDraftGate, DO NOT advance encoder cache on tail.
            if ev == TurnControllerEvent.EAGER_END:
                if self.turn_state == DuplexTurnState.IDLE and not self.assistant_playing:
                    # Ultra-short utterance where ATD jumped straight from BG_SPEAK/IDLE to EAGER_END.
                    self._reset_playback_marks()
                    self.output_router.reset(starts_in_think=True)
                    self.turn_state = DuplexTurnState.USER_SPEAKING
                    self._encoder_cursor = 0
                    self._has_floor_checkpoint = False
                    self._user_pcm_buf = self.lookback.slice_lookback(out.onset_lookback_ms or 640).copy()
                if self.turn_state == DuplexTurnState.USER_SPEAKING:
                    if not self._has_floor_checkpoint:
                        # A short draft still needs a restore point *before*
                        # its uncommitted tail, even on the very first turn.
                        actions.append(
                            FishRealtimeDuplexAction(
                                kind="open_user_turn",
                                epoch=self.epoch,
                                checkpoint_directives={CHECKPOINT_SAVE_TAG_KEY: "floor"},
                            )
                        )
                        self._has_floor_checkpoint = True
                    self._draft_counter += 1
                    draft_id = f"draft-{self.epoch}-{self._draft_counter}"
                    self.eager_gate.start_draft(draft_id=draft_id, epoch=self.epoch)
                    self._eager_pending_pcm.clear()
                    self._eager_pending_tool_calls.clear()
                    self._reset_playback_marks()
                    self.output_router.reset(starts_in_think=True)
                    self.turn_state = DuplexTurnState.EAGER_DRAFTING
                    tail_pcm = self._user_pcm_buf.copy()
                    actions.append(
                        FishRealtimeDuplexAction(
                            kind="start_eager_draft",
                            epoch=self.epoch,
                            pcm=tail_pcm,
                            # Critical C_floor invariant: do NOT mutate encoder ring KV on sub-1s tail!
                            # Save C_turn in its own slot right before draft decode so promote_eager_draft
                            # never needs a second Thinker RPC and strip_think_history / barge_in always
                            # have a valid C_turn even while C_floor stays preserved for RESUMED.
                            advance_encoder_cache=False,
                            checkpoint_directives={CHECKPOINT_SAVE_TAG_KEY: "turn"},
                            metadata={"draft_id": draft_id, "encoder_cursor": self._encoder_cursor},
                        )
                    )
                continue

            # 4. User resumed during eager draft -> silently discard gate & roll back Thinker to C_floor.
            if ev == TurnControllerEvent.RESUMED:
                if self.turn_state == DuplexTurnState.EAGER_DRAFTING:
                    dropped = self.eager_gate.discard()
                    self._reset_playback_marks()
                    self.output_router.reset(starts_in_think=True)
                    self.turn_state = DuplexTurnState.USER_SPEAKING
                    rollback_directives: dict[str, Any] = {
                        CHECKPOINT_PAUSE_AND_PARK_KEY: True,
                        CHECKPOINT_ENCODER_CURSOR_KEY: self._encoder_cursor,
                        CHECKPOINT_RESTORE_TAG_KEY: "floor",
                    }
                    actions.append(
                        FishRealtimeDuplexAction(
                            kind="rollback_eager_draft",
                            epoch=self.epoch,
                            checkpoint_directives=rollback_directives,
                            metadata={"dropped_items": dropped},
                        )
                    )
                    self._eager_pending_tool_calls.clear()
                    if self._eager_pending_pcm:
                        resumed_pcm = np.concatenate(self._eager_pending_pcm)
                        self._eager_pending_pcm.clear()
                        self._user_pcm_buf = (
                            np.concatenate((self._user_pcm_buf, resumed_pcm))
                            if self._user_pcm_buf.size > 0
                            else resumed_pcm
                        )
                        actions.extend(self._drain_full_1s_blocks())
                continue

            # 5. Confirmed turn end -> promote eager draft immediately OR commit final tail & save C_turn.
            if ev == TurnControllerEvent.TURN_END:
                self._eager_pending_pcm.clear()
                if self.turn_state == DuplexTurnState.EAGER_DRAFTING and self.eager_gate.is_holding:
                    promoted_tools = tuple(self._eager_pending_tool_calls)
                    self._eager_pending_tool_calls.clear()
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
                            metadata={"promoted_tool_calls": promoted_tools} if promoted_tools else {},
                        )
                    )
                    if promoted_tools and not self.output_router.spoken_full:
                        self.eager_gate.finish()
                        self.assistant_playing = False
                        self.turn_state = DuplexTurnState.IDLE
                    elif release.is_complete:
                        self.mark_audio_turn_complete()
                        if self.output_router.tool_calls_full:
                            self.eager_gate.finish()
                            self.assistant_playing = False
                            self.turn_state = DuplexTurnState.IDLE
                        else:
                            actions.append(self.on_assistant_turn_complete())
                elif self.turn_state == DuplexTurnState.USER_SPEAKING or (
                    self.turn_state == DuplexTurnState.IDLE and not self.assistant_playing
                ):
                    self._eager_pending_tool_calls.clear()
                    if self.turn_state == DuplexTurnState.IDLE:
                        self._user_pcm_buf = self.lookback.slice_lookback(out.onset_lookback_ms or 640).copy()
                    self._reset_playback_marks()
                    self.output_router.reset(starts_in_think=True)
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
        routed = self.output_router.feed(
            text_delta,
            is_final=is_final,
        )
        held = False
        if self.eager_gate.is_holding:
            held = True
            if routed.spoken_delta:
                self.eager_gate.push_text(routed.spoken_delta)
            if routed.tool_calls:
                self._eager_pending_tool_calls.extend(routed.tool_calls)
            if token_ids:
                self.eager_gate.push_tokens(token_ids)
        return routed, held

    def on_tts_audio_chunk(self, pcm_bytes: bytes, *, sample_rate_hz: int = 24000) -> bool:
        """Returns True if audio was held behind ``EagerDraftGate``; False if ready to emit live."""
        if pcm_bytes and sample_rate_hz > 0:
            num_samples = len(pcm_bytes) // 2
            self._generated_audio_ms += num_samples * 1000.0 / float(sample_rate_hz)
        return self.eager_gate.push_audio(pcm_bytes, sample_rate_hz=sample_rate_hz)

    def on_assistant_turn_complete(self) -> FishRealtimeDuplexAction:
        """Emit background ``C_turn`` rollback + clean ``<think>``-stripped assistant prefill."""
        spoken = self.output_router.spoken_full
        self.eager_gate.finish()
        # Keep _generated_audio_ms / _audio_turn_complete / output_router.spoken_full
        # intact until the next user turn starts so post-completion barge-in during
        # client audio playback can accurately truncate Y_played via playback.ack.
        self.assistant_playing = False
        self.turn_state = DuplexTurnState.IDLE
        self._has_floor_checkpoint = False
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

    def __init__(
        self,
        owner: FishRealtimePcmBuffer,
        operation_id: str,
        payload: dict[str, object] | None,
        byte_count: int,
        *,
        buffered_units: int = 0,
    ) -> None:
        self._owner = owner
        self._buffered_units = buffered_units
        self.operation_id = operation_id
        self.payload = payload
        self._byte_count = byte_count
        self._active = True
        if buffered_units:
            owner._buffered_append = self
        else:
            owner._reservations.append(self)

    @property
    def active(self) -> bool:
        return self._active

    @property
    def byte_count(self) -> int:
        return self._byte_count

    def commit(self) -> None:
        if not self._active:
            return
        if self._buffered_units:
            self._active = False
            self._owner._buffered_append = None
            return
        commit_ordered_reservation(self._owner._reservations, self, head_only=True)

    def rollback(self) -> None:
        if not self._active:
            return
        if self._buffered_units:
            # The runner accepts/rejects the pending-byte delta synchronously
            # before another append can mutate the queue.
            for _ in range(self._buffered_units):
                _, size = self._owner._action_backlog.pop()
                self._owner._pending_bytes -= size
            self._owner._buffered_append = None
            self._active = False
            return
        reservations = self._owner._reservations
        index = reservations.index(self)
        for item in reversed(reservations[index:]):
            item._active = False
            assert item.payload is not None
            self._owner._action_backlog.appendleft((item.payload, item.byte_count))
            self._owner._pending_bytes += item.byte_count
        del reservations[index:]


class FishRealtimePcmBuffer(PcmAppendBuffer):
    """Minimal transactional PCM buffer for Fish Realtime1-Mini control-plane paced turns."""

    def __init__(self) -> None:
        self._pending: list[dict[str, object]] = []
        self._action_backlog: deque[tuple[dict[str, object], int]] = deque()
        self._pending_bytes: int = 0
        self._reservations: list[_FishRealtimePcmReservation] = []
        self._buffered_append: _FishRealtimePcmReservation | None = None

    @property
    def pending_byte_count(self) -> int:
        return self._pending_bytes

    def clear(self) -> None:
        self._pending.clear()
        self._action_backlog.clear()
        self._pending_bytes = 0
        if self._buffered_append is not None:
            self._buffered_append._active = False
            self._buffered_append = None
        for reservation in self._reservations:
            reservation._active = False
        self._reservations.clear()

    def clear_force_listen(self) -> None:
        for item in self._pending:
            item.pop("force_listen", None)
        for item, _ in self._action_backlog:
            item.pop("force_listen", None)

    def has_pending(self) -> bool:
        return bool(self._pending or self._action_backlog)

    def has_reserved(self) -> bool:
        return bool(self._reservations)

    @staticmethod
    def _split_thinker_action_units(
        payload: dict[str, object],
        actions_key: str,
        thinker_actions: list[FishRealtimeDuplexAction],
    ) -> list[dict[str, object]]:
        """Split Thinker actions with distinct checkpoint boundaries into ordered single-boundary units.

        - Prevents a same-chunk ``prefill_audio_block (SAVE floor)`` + ``start_eager_draft (SAVE turn)``
          from overwriting ``floor`` with ``turn`` in one append.
        - Splits ``start_eager_draft`` / ``commit_user_turn`` carrying ``SAVE turn`` into:
          (1) ``save_turn_boundary`` (tail audio + ``<|im_end|>\\n``, prefill-only, saves ``C_turn``
              at the exact ``chat_template.jinja`` boundary before ``<|im_start|>assistant\\n``), and
          (2) the generating ``start_eager_draft`` / ``commit_user_turn`` unit starting at
              ``<|im_start|>assistant\\n<think>\\n``.
        """
        units: list[dict[str, object]] = []
        base = dict(payload)
        base.pop("control_plane_actions", None)
        base.pop("fish_realtime_actions", None)
        # The actions own their PCM. Do not retain the whole client input on
        # every split boundary (or replay it again on a control-only append).
        base.pop("audio", None)
        base.pop("data", None)

        def _wrap(act: FishRealtimeDuplexAction) -> dict[str, object]:
            unit = dict(base)
            unit[actions_key] = [act]
            return unit

        for act in thinker_actions:
            if (
                act.kind in ("start_eager_draft", "commit_user_turn")
                and act.checkpoint_directives.get(CHECKPOINT_SAVE_TAG_KEY) == "turn"
            ):
                boundary_act = FishRealtimeDuplexAction(
                    kind="save_turn_boundary",
                    epoch=act.epoch,
                    pcm=act.pcm,
                    advance_encoder_cache=act.advance_encoder_cache,
                    checkpoint_directives=dict(act.checkpoint_directives),
                    metadata=dict(act.metadata),
                )
                gen_meta = dict(act.metadata)
                gen_meta["turn_boundary_closed"] = True
                gen_act = FishRealtimeDuplexAction(
                    kind=act.kind,
                    epoch=act.epoch,
                    pcm=None,
                    advance_encoder_cache=act.advance_encoder_cache,
                    checkpoint_directives={},
                    metadata=gen_meta,
                )
                units.append(_wrap(boundary_act))
                units.append(_wrap(gen_act))
            else:
                units.append(_wrap(act))
        return units

    def prepare_backlog(self, *, operation_id: str, chunk_period_ms: int) -> PcmAppendReservation | None:
        del chunk_period_ms
        if not self._action_backlog:
            return None
        unit, size = self._action_backlog.popleft()
        self._pending_bytes -= size
        return _FishRealtimePcmReservation(self, operation_id, unit, size)

    def prepare_commit_prefix(self, *, operation_id: str, chunk_period_ms: int) -> PcmAppendReservation | None:
        if len(self._action_backlog) + bool(self._pending) <= 1:
            return None
        return self.prepare_backlog(operation_id=operation_id, chunk_period_ms=chunk_period_ms)

    def prepare_append(
        self,
        payload: dict[str, object],
        *,
        operation_id: str,
        chunk_period_ms: int,
        allow_emit: bool,
    ) -> PcmAppendReservation | None:
        if payload.get("resident_interruption") is True:
            if allow_emit:
                return _FishRealtimePcmReservation(self, operation_id, dict(payload), 0)
            self._action_backlog.append((dict(payload), 0))
            return None
        raw_audio = payload.get("audio", payload.get("data"))
        if isinstance(raw_audio, str):
            nbytes = base64_decoded_size(raw_audio) or 0
        elif isinstance(raw_audio, (bytes, bytearray, memoryview)):
            nbytes = memoryview(raw_audio).nbytes
        elif isinstance(raw_audio, np.ndarray):
            nbytes = int(raw_audio.nbytes)
        else:
            nbytes = 0
        # In control-plane ATD mode, only submit to Thinker when ATD actually
        # emitted a Thinker-bound action (1s audio block prefill, eager draft,
        # commit, rollback, barge-in, or history strip). Empty/listen chunks and
        # promote_eager_draft (whose held audio was already released by the
        # control-plane hook) must NOT prematurely trigger Thinker generation.
        actions_key = (
            "control_plane_actions"
            if "control_plane_actions" in payload
            else ("fish_realtime_actions" if "fish_realtime_actions" in payload else None)
        )
        if actions_key is not None:
            actions = payload.get(actions_key)
            thinker_actions = [
                a
                for a in (actions if isinstance(actions, list) else ())
                if isinstance(a, FishRealtimeDuplexAction)
                and a.kind
                in (
                    "open_user_turn",
                    "prefill_audio_block",
                    "save_turn_boundary",
                    "start_eager_draft",
                    "rollback_eager_draft",
                    "commit_user_turn",
                    "barge_in",
                    "strip_think_history",
                )
            ]
            if not thinker_actions:
                return None
            units = self._split_thinker_action_units(payload, actions_key, thinker_actions)
            # Charge the input once, not the overlapping lookahead or the
            # synthetic boundary/generate units. Deferred units retain PCM
            # from earlier appends which the runner has already released.
            for idx, unit in enumerate(units):
                size = nbytes if idx == 0 else 0
                if not allow_emit:
                    unit_actions = unit[actions_key]
                    assert isinstance(unit_actions, list)
                    pcm = unit_actions[0].pcm
                    size = pcm.nbytes if pcm is not None else 0
                self._action_backlog.append((unit, size))
                self._pending_bytes += size
            if allow_emit:
                return self.prepare_backlog(operation_id=operation_id, chunk_period_ms=chunk_period_ms)
            return _FishRealtimePcmReservation(self, operation_id, None, 0, buffered_units=len(units))
        if allow_emit:
            return _FishRealtimePcmReservation(self, operation_id, dict(payload), nbytes)
        self._pending.append(dict(payload))
        self._pending_bytes += nbytes
        return None

    def prepare_commit(self, *, operation_id: str, chunk_period_ms: int) -> PcmAppendReservation:
        if self._action_backlog:
            reservation = self.prepare_backlog(operation_id=operation_id, chunk_period_ms=chunk_period_ms)
            assert reservation is not None
            return reservation
        pending_bytes = self._pending_bytes
        merged = self.flush(chunk_period_ms=chunk_period_ms) or {
            "type": "audio",
            "audio": "",
            "format": "pcm_f32le",
            "sample_rate_hz": 16000,
        }
        return _FishRealtimePcmReservation(self, operation_id, merged, pending_bytes)

    def flush(self, *, chunk_period_ms: int) -> dict[str, object] | None:
        del chunk_period_ms
        if self._action_backlog:
            unit, size = self._action_backlog.popleft()
            self._pending_bytes -= size
            return unit
        if not self._pending:
            return None
        items = list(self._pending)
        self._pending.clear()
        self._pending_bytes = 0
        if len(items) == 1:
            return dict(items[0])

        merged: dict[str, object] = dict(items[-1])
        b64_raw_chunks: list[bytes] = []
        bytes_chunks: list[bytes] = []
        nd_chunks: list[np.ndarray] = []
        saw_str = False
        saw_bytes = False
        saw_ndarray = False

        for item in items:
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

        return merged


class FishRealtimeSessionState(DefaultDuplexModelSessionState):
    """Per-session state hosted inside ``DuplexSessionRunner`` for Fish Realtime1-Mini."""

    def __init__(self, *, tts_mode: TTSStreamMode = "streamed_text", atd_timeout_s: float = 0.5) -> None:
        super().__init__(audio_buffer=FishRealtimePcmBuffer())
        # Control-plane ATD sidecar bookkeeping (epoch-independent).
        self.turn_controller_request_id: str | None = None
        self.turn_controller_submitted: bool = False
        self.atd_timeout_s: float = max(0.05, float(atd_timeout_s))
        self._atd_reset_generation: int = 0
        self._atd_close_pending = False
        self._atd_chunk_seq: int = 0
        self._atd_inflight: dict[str, deque[tuple[int, asyncio.Future[torch.Tensor]]]] = {}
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
        self._user_turn_open: bool = False
        self._pending_encoder_reset = False
        self._audio_start_open = False

    def _cancel_inflight_atd(self, req_id: str | None) -> None:
        if not req_id:
            return
        pending = self._atd_inflight.pop(req_id, None)
        if pending:
            for _, fut in pending:
                if not fut.done():
                    fut.cancel()

    async def _on_atd_context_reset(self, reason: str) -> None:
        """Close the sidecar ATD request so KV+GDN state resets cleanly on 906/2000-chunk policy."""
        old_req_id = self.turn_controller_request_id
        self.turn_controller_request_id = None
        self.turn_controller_submitted = False
        self._atd_reset_generation += 1
        self._cancel_inflight_atd(old_req_id)
        stage_port = self._active_stage_port
        # The orchestrator registers ownership before awaiting the first
        # submit, so even a cancelled/failed initial submit needs cleanup.
        if old_req_id and stage_port is not None:
            try:
                await asyncio.wait_for(stage_port.close_turn_controller(old_req_id, abort=True), self.atd_timeout_s)
            except BaseException:
                # Keep the failed ID available for retry or final teardown,
                # but never reuse it for a fresh score.
                self.turn_controller_request_id = old_req_id
                self._atd_close_pending = True
                raise
            self._atd_close_pending = False

    async def _score_atd_chunk_via_stage(
        self,
        mel_window: np.ndarray,
        assistant_playing: bool,
        chunk_index: int,
    ) -> torch.Tensor:
        """Submit one 320 ms mel window to the persistent ATD sidecar stage and await 8-way logits."""
        stage_port = self._active_stage_port
        session = self._active_session
        if stage_port is None or session is None:
            return torch.zeros(len(DEFAULT_TURN_TOKEN_IDS), dtype=torch.float32)
        tc_stage_id = stage_port.turn_controller_stage_id()
        if tc_stage_id is None:
            return torch.zeros(len(DEFAULT_TURN_TOKEN_IDS), dtype=torch.float32)
        if self._atd_close_pending:
            try:
                await self._on_atd_context_reset("retry")
            except Exception:
                logger.warning("ATD cleanup still pending; skipping chunk %s", chunk_index, exc_info=True)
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
        # Exact Fish ATD 8-token chunk layout (feedback="none"):
        # chunk 0 starts with <|background_user_silent|>; chunks >= 1 start with <|turn_slot|>.
        lead_tok = "<|turn_slot|>" if self.turn_controller_submitted else "<|background_user_silent|>"
        prompt = {
            "prompt": f"{lead_tok}<|audio_start|><|audio_pad|><|audio_end|>{tag}",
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

        async def _submit_and_wait() -> torch.Tensor:
            await stage_port.submit_turn_controller(
                ctx,
                prompt,
                already_submitted=self.turn_controller_submitted,
            )
            self.turn_controller_submitted = True
            return await fut

        try:
            return await asyncio.wait_for(_submit_and_wait(), timeout=self.atd_timeout_s)
        except asyncio.TimeoutError:
            logger.warning(
                "Fish ATD sidecar timed out after %.2fs for req=%s seq=%d; rotating sidecar generation",
                self.atd_timeout_s,
                req_id,
                seq,
            )
            if req_id == self.turn_controller_request_id:
                try:
                    await self._on_atd_context_reset("timeout")
                except Exception:
                    logger.warning("Timed-out ATD request %s still needs cleanup", req_id, exc_info=True)
            return torch.zeros(len(DEFAULT_TURN_TOKEN_IDS), dtype=torch.float32)
        except BaseException:
            if req_id == self.turn_controller_request_id:
                try:
                    await self._on_atd_context_reset("submission_failed")
                except Exception:
                    logger.exception("Could not close failed ATD request %s", req_id)
            raise
        finally:
            self._remove_inflight_entry(req_id, seq)
            if not fut.done():
                fut.cancel()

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
            # Resumable ATD requests accumulate logprobs across chunks; read the latest chunk.
            lp_map = logprobs[-1] if logprobs else None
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
        self._partial_seen_raw_len: dict[str, int] = {}
        self._partial_emits: dict[str, int] = {}
        self._seen_raw_len: dict[str, int] = {}
        self._seen_audio_samples: dict[str, int] = {}
        self._segment_queue: dict[str, deque[str]] = {}
        self._downstream_suppressed: set[str] = set()
        self._session_states: dict[str, FishRealtimeSessionState] = {}
        self._pending_promoted_releases: dict[str, list[tuple[EagerDraftRelease, tuple[str, ...]]]] = {}
        self.thinker_stage_id: int = 0
        self.audio_stage_id: int = 3
        self.default_audio_sample_rate_hz: int = 44100

    def bind_session_state(self, session_id: str, state: FishRealtimeSessionState) -> None:
        self._session_states[session_id] = state

    def queue_promoted_release(
        self,
        session_id: str,
        release: EagerDraftRelease,
        *,
        tool_calls: tuple[str, ...] = (),
    ) -> None:
        self._pending_promoted_releases.setdefault(session_id, []).append((release, tuple(tool_calls)))

    def begin_request(self, request_id: str) -> None:
        # ModelChannel calls begin_request() on EVERY accepted append of a resumable
        # request. Preserve cumulative text/audio cursors across appends; only
        # close_stream() / close_session() tears down per-request cursor state.
        self._terminal.discard(request_id)
        self._routers.setdefault(request_id, FishRealtimeOutputRouter(starts_in_think=True))
        self._seen_raw_len.setdefault(request_id, 0)
        self._seen_audio_samples.setdefault(request_id, 0)

    def is_terminal(self, request_id: str | None) -> bool:
        return bool(request_id and request_id in self._terminal)

    def mark_terminal(self, request_id: str) -> None:
        self._terminal.add(request_id)

    def _enqueue_segment_kind(self, request_id: str, kind: str) -> None:
        self._segment_queue.setdefault(request_id, deque()).append(kind)

    def _peek_segment_kind(self, request_id: str) -> str | None:
        q = self._segment_queue.get(request_id)
        return q[0] if q else None

    def _pop_segment_kind(self, request_id: str) -> str | None:
        q = self._segment_queue.get(request_id)
        if not q:
            return None
        kind = q.popleft()
        if not q:
            self._segment_queue.pop(request_id, None)
        return kind

    def _drop_superseded_generate_segments(self, request_id: str) -> None:
        """Drop in-flight generate entries when pause_and_park aborts a draft without an interruption barrier."""
        q = self._segment_queue.get(request_id)
        if not q or "interruption" in q:
            return
        kept = deque(k for k in q if k != "generate")
        if kept:
            self._segment_queue[request_id] = kept
        else:
            self._segment_queue.pop(request_id, None)

    def reset_turn_parsers(self, request_id: str) -> None:
        """Reset per-turn output/partial-clause parsers on rollback or cancel while preserving cumulative cursors."""
        router = self._routers.get(request_id)
        if router is not None:
            router.reset(starts_in_think=True)
        partial_router = self._partial_routers.get(request_id)
        if partial_router is not None:
            partial_router.reset(starts_in_think=True)
        self._partial_emits[request_id] = 0
        self._seen_audio_samples.pop(request_id, None)

    def close_stream(self, request_id: str) -> None:
        self._terminal.add(request_id)
        self._routers.pop(request_id, None)
        self._partial_routers.pop(request_id, None)
        self._partial_seen_raw_len.pop(request_id, None)
        self._partial_emits.pop(request_id, None)
        self._seen_raw_len.pop(request_id, None)
        self._seen_audio_samples.pop(request_id, None)
        self._segment_queue.pop(request_id, None)
        self._downstream_suppressed.discard(request_id)

    def close_session(self, session_id: str, *, active_request_id: str | None = None) -> None:
        if active_request_id:
            self._routers.pop(active_request_id, None)
            self._partial_routers.pop(active_request_id, None)
            self._partial_seen_raw_len.pop(active_request_id, None)
            self._partial_emits.pop(active_request_id, None)
            self._seen_raw_len.pop(active_request_id, None)
            self._seen_audio_samples.pop(active_request_id, None)
            self._segment_queue.pop(active_request_id, None)
            self._downstream_suppressed.discard(active_request_id)
            self._terminal.discard(active_request_id)
        self._terminal = {
            rid for rid in self._terminal if not duplex_resource_request_belongs_to_session(rid, session_id)
        }
        self._downstream_suppressed = {
            rid
            for rid in self._downstream_suppressed
            if not duplex_resource_request_belongs_to_session(rid, session_id)
        }
        for rid in [r for r in self._segment_queue if duplex_resource_request_belongs_to_session(r, session_id)]:
            self._segment_queue.pop(rid, None)
        for rid in [r for r in self._routers if duplex_resource_request_belongs_to_session(r, session_id)]:
            self._routers.pop(rid, None)
        for rid in [r for r in self._partial_routers if duplex_resource_request_belongs_to_session(r, session_id)]:
            self._partial_routers.pop(rid, None)
        for rid in [r for r in self._partial_seen_raw_len if duplex_resource_request_belongs_to_session(r, session_id)]:
            self._partial_seen_raw_len.pop(rid, None)
        for rid in [r for r in self._partial_emits if duplex_resource_request_belongs_to_session(r, session_id)]:
            self._partial_emits.pop(rid, None)
        for rid in [r for r in self._seen_raw_len if duplex_resource_request_belongs_to_session(r, session_id)]:
            self._seen_raw_len.pop(rid, None)
        for rid in [r for r in self._seen_audio_samples if duplex_resource_request_belongs_to_session(r, session_id)]:
            self._seen_audio_samples.pop(rid, None)
        state = self._session_states.pop(session_id, None)
        if state is not None:
            state._cancel_inflight_atd(state.turn_controller_request_id)
            state._active_session = None
            state._active_stage_port = None
        self._pending_promoted_releases.pop(session_id, None)

    @staticmethod
    def _ctx_get(context: object | None, key: str, default: Any = None) -> Any:
        if isinstance(context, Mapping):
            return context.get(key, default)
        if context is not None:
            return getattr(context, key, default)
        return default

    @staticmethod
    def _normalize_audio_format(fmt: object) -> str:
        raw = str(fmt or "pcm").strip().lower()
        if raw in ("", "pcm16", "pcm_16", "pcm_s16le", "s16le"):
            return "pcm"
        return raw

    def build_promoted_release_events(
        self,
        release: EagerDraftRelease,
        *,
        request_id: str,
        model_turn_id: int | None = None,
        response_format: str = "pcm",
        speed: float | None = None,
        modalities: Iterable[object] = ("text", "audio"),
        tool_calls: Iterable[str] = (),
    ) -> list[dict[str, object]]:
        """Build ordered ModelChannel events for a promoted draft without letting tool_call shadow text/audio."""
        out: list[dict[str, object]] = []
        base_ev = self.build_promoted_release_event(
            release,
            request_id=request_id,
            model_turn_id=model_turn_id,
            response_format=response_format,
            speed=speed,
            modalities=modalities,
        )
        if base_ev is not None:
            out.append(base_ev)
        norm_fmt = self._normalize_audio_format(response_format)
        mods = tuple(modalities) or ("text", "audio")
        sr = int(release.sample_rate_hz) if int(release.sample_rate_hz) > 0 else self.default_audio_sample_rate_hz
        for tc_xml in tool_calls:
            if isinstance(tc_xml, str) and tc_xml:
                out.append(
                    self._build_channel_event(
                        request_id=request_id,
                        model_turn_id=model_turn_id,
                        text="",
                        audio_data="",
                        audio_format=norm_fmt,
                        audio_duration_ms=0.0,
                        sample_rate_hz=sr,
                        end_of_turn=False,
                        audio_complete=False,
                        modalities=mods,
                        tool_call=tc_xml,
                    )
                )
        return out

    def build_promoted_release_event(
        self,
        release: EagerDraftRelease,
        *,
        request_id: str,
        model_turn_id: int | None = None,
        response_format: str = "pcm",
        speed: float | None = None,
        modalities: Iterable[object] = ("text", "audio"),
        tool_call: str | None = None,
    ) -> dict[str, object] | None:
        """Convert a promoted ``EagerDraftRelease`` into a standard ``ModelChannel`` event."""
        norm_fmt = self._normalize_audio_format(response_format)
        mods = tuple(modalities) or ("text", "audio")
        joined_text = "".join(release.text_chunks)
        joined_audio_b64 = ""
        dur_ms = 0.0
        sr = int(release.sample_rate_hz) if int(release.sample_rate_hz) > 0 else self.default_audio_sample_rate_hz
        if release.audio_chunks and "audio" in set(mods):
            raw_pcm16 = b"".join(release.audio_chunks)
            pcm_f32 = np.frombuffer(raw_pcm16, dtype=np.int16).astype(np.float32) / 32768.0
            dur_ms = pcm_f32.size * 1000.0 / float(sr)
            joined_audio_b64 = self._encode_audio(pcm_f32, sr, norm_fmt, speed) or "" if pcm_f32.size > 0 else ""
        if not joined_text and not joined_audio_b64 and not tool_call and not release.is_complete:
            return None
        return self._build_channel_event(
            request_id=request_id,
            model_turn_id=model_turn_id,
            text=joined_text,
            audio_data=joined_audio_b64,
            audio_format=norm_fmt,
            audio_duration_ms=dur_ms,
            sample_rate_hz=sr,
            end_of_turn=bool(release.is_complete),
            audio_complete=bool(release.is_complete and "audio" in set(mods)),
            modalities=mods,
            tool_call=tool_call,
            model_context_text=joined_text if (release.is_complete and joined_text) else None,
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
        modalities_raw = self._ctx_get(context, "modalities", ("text", "audio"))
        modalities: tuple[object, ...] = (
            tuple(modalities_raw)
            if isinstance(modalities_raw, (list, tuple, set, frozenset)) and len(modalities_raw) > 0
            else ("text", "audio")
        )
        response_format = self._normalize_audio_format(self._ctx_get(context, "response_format", "pcm"))
        speed_raw = self._ctx_get(context, "speed", None)
        speed: float | None = float(speed_raw) if isinstance(speed_raw, (int, float)) else None
        active_turn_raw = self._ctx_get(context, "model_turn_id", None)
        if active_turn_raw is None:
            active_turn_raw = self._ctx_get(context, "active_response_turn_id", None)
        if active_turn_raw is None:
            active_turn_raw = self._ctx_get(context, "turn_id", None)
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
                    for rel, rel_tools in self._pending_promoted_releases.pop(session_id):
                        events.extend(
                            self.build_promoted_release_events(
                                rel,
                                request_id=rid,
                                model_turn_id=model_turn_id,
                                response_format=response_format,
                                speed=speed,
                                modalities=modalities,
                                tool_calls=rel_tools,
                            )
                        )

                stage_id_raw = getattr(output, "stage_id", None)
                stage_id = int(stage_id_raw) if isinstance(stage_id_raw, int) else self.thinker_stage_id
                completion = next(iter(getattr(output, "outputs", ()) or ()), None)
                finished = bool(getattr(output, "finished", False) or getattr(output, "is_segment_finished", False))
                decision = get_duplex_output_decision(output)
                decision_meta = getattr(decision, "metadata", None) if decision is not None else None
                is_prefill_only_decision = bool(
                    isinstance(decision_meta, Mapping) and decision_meta.get("prefill_only")
                )
                is_interruption_completed = bool(
                    isinstance(decision_meta, Mapping) and decision_meta.get("interruption_completed")
                )

                # Always deliver the framework's ordered resident interruption
                # completion signal even while the user is actively speaking.
                if is_interruption_completed:
                    if stage_id == self.thinker_stage_id:
                        raw_text = str(getattr(completion, "text", "") or getattr(output, "text", "") or "")
                        self._seen_raw_len[rid] = len(raw_text)
                    inter_ev: dict[str, object] = {
                        "interruption_completed": True,
                        "data_plane_request_id": rid,
                    }
                    if model_turn_id is not None:
                        inter_ev["model_turn_id"] = model_turn_id
                    events.append(inter_ev)
                    continue

                # Isolate late downstream Talker/DAC outputs from a cancelled,
                # barged-in, or rolled-back turn until the next generating turn starts.
                if stage_id != self.thinker_stage_id and rid in self._downstream_suppressed:
                    if finished:
                        self._seen_audio_samples.pop(rid, None)
                    continue

                # Isolate cancelled/rolled-back draft outputs once the user has resumed
                # speaking or barged in: never play late audio or flip turn_state to IDLE.
                if state is not None and state.coordinator.turn_state == DuplexTurnState.USER_SPEAKING:
                    if stage_id == self.thinker_stage_id:
                        raw_text = str(getattr(completion, "text", "") or getattr(output, "text", "") or "")
                        self._seen_raw_len[rid] = len(raw_text)
                    elif finished:
                        self._seen_audio_samples.pop(rid, None)
                    continue

                emitted_text = ""
                routed_tool_calls: tuple[str, ...] = ()
                model_context_text: str | None = None
                held_by_gate = False

                if stage_id == self.thinker_stage_id:
                    raw_text = str(getattr(completion, "text", "") or getattr(output, "text", "") or "")
                    head_kind = self._peek_segment_kind(rid)
                    if is_prefill_only_decision or head_kind in ("prefill", "interruption"):
                        # Track the exact raw_text length (supports both cumulative growth
                        # and post-checkpoint-restore length reset) without leaking dummy tokens.
                        self._seen_raw_len[rid] = len(raw_text)
                        if not is_prefill_only_decision and finished and head_kind in ("prefill", "interruption"):
                            self._pop_segment_kind(rid)
                        continue
                    seen = self._seen_raw_len.get(rid, 0)
                    delta = raw_text[seen:] if len(raw_text) >= seen else raw_text
                    # Never reset _seen_raw_len back to 0 on a resumable Stage 0 request:
                    # vLLM's RequestOutput.outputs[0].text is cumulative across segments.
                    self._seen_raw_len[rid] = len(raw_text)
                    token_ids_raw = getattr(completion, "token_ids", None)
                    token_ids = list(token_ids_raw) if isinstance(token_ids_raw, (list, tuple)) else None
                    is_clean_stop = getattr(completion, "finish_reason", None) == "stop"
                    thinker_finished = finished or is_clean_stop
                    if state is not None:
                        routed, held_by_gate = state.coordinator.on_thinker_delta(
                            delta,
                            token_ids=token_ids,
                            is_final=thinker_finished,
                        )
                        spoken_full = state.coordinator.output_router.spoken_full
                    else:
                        router = self._routers.setdefault(rid, FishRealtimeOutputRouter(starts_in_think=True))
                        routed = router.feed(
                            delta,
                            is_final=thinker_finished,
                        )
                        spoken_full = router.spoken_full
                        if thinker_finished:
                            router.reset(starts_in_think=True)
                    if not held_by_gate:
                        emitted_text = routed.spoken_delta
                        if routed.tool_calls:
                            routed_tool_calls = tuple(routed.tool_calls)
                        if thinker_finished and spoken_full:
                            model_context_text = spoken_full
                        if (
                            thinker_finished
                            and state is not None
                            and state.coordinator.output_router.tool_calls_full
                            and not spoken_full
                        ):
                            state.coordinator.assistant_playing = False
                            state.coordinator.turn_state = DuplexTurnState.IDLE

                encoded_audio = ""
                audio_duration_ms = 0.0
                sample_rate_hz = self.default_audio_sample_rate_hz
                audio_arr, sample_rate_hz = self._extract_audio_and_rate(
                    output,
                    completion,
                    default_rate=self.default_audio_sample_rate_hz,
                )
                if audio_arr is not None and audio_arr.size > 0 and "audio" in modalities:
                    # Downstream DAC stages deliver cumulative waveforms across streaming
                    # steps (matching CumulativeAudioTextDataPlane); slice only new samples
                    # so each wire delta carries incremental audio rather than repeating 0..N.
                    seen_samples = self._seen_audio_samples.get(rid, 0)
                    if audio_arr.size >= seen_samples:
                        delta_audio = audio_arr[seen_samples:]
                    else:
                        delta_audio = audio_arr
                    self._seen_audio_samples[rid] = int(audio_arr.size)
                    if delta_audio.size > 0:
                        pcm16_bytes = (np.clip(delta_audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                        if state is not None and state.coordinator.on_tts_audio_chunk(
                            pcm16_bytes, sample_rate_hz=sample_rate_hz
                        ):
                            held_by_gate = True
                        else:
                            audio_duration_ms = delta_audio.size * 1000.0 / float(sample_rate_hz)
                            encoded_audio = (
                                self._encode_audio(delta_audio, sample_rate_hz, response_format, speed) or ""
                            )

                is_final_stage = stage_id == self.audio_stage_id or self.audio_stage_id == self.thinker_stage_id
                end_of_turn = bool(finished and is_final_stage)
                audio_complete = bool(finished and stage_id == self.audio_stage_id and "audio" in modalities)
                if end_of_turn:
                    self._seen_audio_samples.pop(rid, None)

                is_holding = bool(state is not None and state.coordinator.eager_gate.is_holding)
                if end_of_turn and state is not None:
                    state.coordinator.mark_audio_turn_complete()
                    if is_holding:
                        # Generation finished before ATD confirmed TURN_END: keep the
                        # held release intact and defer completion until promote/discard!
                        state.coordinator.eager_gate.mark_complete()
                        held_by_gate = True
                    else:
                        if state.coordinator.output_router.tool_calls_full:
                            state.coordinator.eager_gate.finish()
                            state.coordinator.assistant_playing = False
                            state.coordinator.turn_state = DuplexTurnState.IDLE
                        else:
                            state._pending_post_turn_actions.append(state.coordinator.on_assistant_turn_complete())

                if not held_by_gate and not is_holding:
                    if emitted_text or encoded_audio or model_context_text is not None or end_of_turn:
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
                                model_context_text=model_context_text,
                            )
                        )
                    for tc_xml in routed_tool_calls:
                        events.append(
                            self._build_channel_event(
                                request_id=rid,
                                model_turn_id=model_turn_id,
                                text="",
                                audio_data="",
                                audio_format=response_format,
                                audio_duration_ms=0.0,
                                sample_rate_hz=sample_rate_hz,
                                end_of_turn=False,
                                audio_complete=False,
                                modalities=modalities,
                                tool_call=tc_xml,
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
    private_runtime_config_keys = frozenset({"fish_tool_pending", "fish_system_prompt_sent"})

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
            supports_text_only_turn=False,
            tool_mode="declared",
            function_call_output_continuation="client_response_create",
            max_tools=None,
            clears_function_call_block_on_user_commit=True,
            chunk_period_ms=320,
            target_barge_in_latency_ms=320,
        )

    def create_session_state(self) -> FishRealtimeSessionState:
        return FishRealtimeSessionState(tts_mode=self._tts_mode)

    def interruption_payload(self) -> dict[str, object] | None:
        """Preserve the resident Stage 0 Thinker KV+GDN request on barge-in (ordered resident interruption)."""
        return {"type": "control", "resident_interruption": True}

    isolate_draining_requests = True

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
        extra = getattr(config, "extra_body", None)
        raw_tools = extra.get("realtime_tools") if isinstance(extra, Mapping) else None
        cfg: dict[str, object] = {
            "tts_mode": self._tts_mode,
            "voice": getattr(config, "voice", None) or "Vivian",
            "instructions": getattr(config, "instructions", None) or "",
            "realtime_tools": _normalize_fish_tools(raw_tools),
            "fish_tool_pending": [],
            "fish_system_prompt_sent": False,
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
        extra = getattr(config, "extra_body", None)
        new_tools = _normalize_fish_tools(extra.get("realtime_tools") if isinstance(extra, Mapping) else None)
        prev_tools = current.get("realtime_tools") if isinstance(current.get("realtime_tools"), list) else []
        if new_tools != prev_tools:
            if bool(current.get("fish_system_prompt_sent")):
                raise DuplexRuntimeConfigError(
                    "session.update cannot change tools after the Fish Realtime system prompt is initialized",
                    code="tools_update_unsupported",
                )
            updated["realtime_tools"] = new_tools
        return updated

    def has_pending_tool_followup(self, runtime_config: Mapping[str, object]) -> bool:
        pending = runtime_config.get("fish_tool_pending")
        return isinstance(pending, list) and len(pending) > 0

    def runtime_config_for_function_output(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
        item: Mapping[str, object],
        *,
        history_len: int | None = None,
    ) -> dict[str, object]:
        del config, history_len
        call_id = item.get("call_id")
        output = item.get("output")
        if not isinstance(call_id, str) or not call_id:
            raise DuplexRuntimeConfigError(
                "function_call_output requires call_id",
                code="invalid_function_call_output",
            )
        if not isinstance(output, str):
            raise DuplexRuntimeConfigError(
                "function_call_output requires string output",
                code="invalid_function_call_output",
            )
        updated = dict(current)
        prev = current.get("fish_tool_pending")
        pending = list(prev) if isinstance(prev, list) else []
        pending.append(
            {"call_id": call_id, "name": item.get("name"), "arguments": item.get("arguments"), "output": output}
        )
        updated["fish_tool_pending"] = pending
        return updated

    def runtime_patch_for_submitted_prompt(self, prompt: dict[str, object]) -> Mapping[str, object] | None:
        patch: dict[str, object] = {}
        if prompt.pop("_fish_tool_pending_consumed", False):
            patch["fish_tool_pending"] = []
        if prompt.pop("_fish_system_prompt_sent", False):
            patch["fish_system_prompt_sent"] = True
        return patch or None

    def retire_pending_function_output(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
        *,
        pending_call_ids: frozenset[str] | None = None,
    ) -> dict[str, object] | None:
        del config
        if not current.get("fish_tool_pending"):
            return None
        updated = dict(current)
        updated["fish_tool_pending"] = []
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
            self._fish_data_plane.bind_session_state(session_id, state)
        state.coordinator.set_assistant_playing(assistant_playing)
        pcm = _decode_audio_to_f32(event)
        played_text: str | None = None
        pb_resp_id = getattr(session, "active_response_id", None) or getattr(session, "last_response_id", None)
        if hasattr(session, "playback_for_response") and pb_resp_id:
            cursor = session.playback_for_response(pb_resp_id)
            if cursor is not None:
                explicit_played_text = getattr(cursor, "played_text", None)
                if isinstance(explicit_played_text, str):
                    played_text = explicit_played_text
                else:
                    played_text = state.coordinator.truncate_spoken_for_playback(
                        played_ms=int(getattr(cursor, "played_ms", 0) or 0),
                        committed_ms=int(getattr(cursor, "committed_ms", 0) or 0),
                        generated_ms=int(getattr(cursor, "generated_ms", 0) or 0),
                        sent_ms=int(getattr(cursor, "sent_ms", 0) or 0),
                    )
        tc_outputs, new_actions = await state.coordinator.on_client_audio(
            pcm,
            played_text_on_barge_in=played_text,
        )
        # When a promoted eager draft was already complete, defer strip_think_history
        # into _pending_post_turn_actions just like normal streaming completion so it
        # never races with an imminent barge-in while the client plays the promoted audio.
        promoted_complete = any(a.kind == "promote_eager_draft" for a in new_actions) and any(
            a.kind == "strip_think_history" for a in new_actions
        )
        if promoted_complete:
            state._pending_post_turn_actions.extend(a for a in new_actions if a.kind == "strip_think_history")
            new_actions = [a for a in new_actions if a.kind != "strip_think_history"]
        actions: list[FishRealtimeDuplexAction] = []
        if state._pending_post_turn_actions:
            # A barge-in supersedes any queued full-turn strip_think_history with
            # its truncated Y_played rollback. While assistant audio is still playing
            # (or was just promoted in this same tick and has not reached the client),
            # keep strip_think_history deferred so barge-in can cleanly supersede it.
            if any(a.kind == "barge_in" for a in new_actions):
                state._pending_post_turn_actions.clear()
            elif not assistant_playing and not promoted_complete:
                actions.extend(state._pending_post_turn_actions)
                state._pending_post_turn_actions.clear()
        actions.extend(new_actions)
        promoted_model_events: list[dict[str, object]] = []
        active_req_id = getattr(session, "active_request_id", None)
        # While an eager reply is held, no visible response may own the
        # resident request yet. Rollback must still retire its codec workers.
        if not active_req_id and isinstance(getattr(session, "fence", None), DuplexFence):
            candidate = duplex_resource_request_id(session.fence, f"stage{self.thinker_stage_id}")
            if session.stage_request_submitted(self.thinker_stage_id, candidate):
                active_req_id = candidate
        active_turn_id = getattr(session, "turn_id", None)
        sess_cfg = getattr(session, "config", None)
        sess_fmt = self._fish_data_plane._normalize_audio_format(getattr(sess_cfg, "response_format", "pcm"))
        sess_speed = getattr(sess_cfg, "speed", None)
        sess_mods = getattr(sess_cfg, "modalities", ("text", "audio")) or ("text", "audio")
        if isinstance(session_id, str) and session_id:
            for act in actions:
                if act.kind in ("rollback_eager_draft", "barge_in"):
                    if isinstance(active_req_id, str) and active_req_id:
                        self._fish_data_plane.reset_turn_parsers(active_req_id)
                        self._fish_data_plane._downstream_suppressed.add(active_req_id)
                        abort_ds = getattr(stage_port, "abort_downstream_stages", None)
                        if callable(abort_ds) and self.tts_stage_id is not None:
                            await abort_ds(active_req_id, from_stage_id=self.tts_stage_id)
                elif act.kind == "promote_eager_draft" and act.promoted_release is not None:
                    raw_promoted_tools = (
                        act.metadata.get("promoted_tool_calls") if isinstance(act.metadata, Mapping) else None
                    )
                    promoted_tools = (
                        tuple(t for t in raw_promoted_tools if isinstance(t, str) and t)
                        if isinstance(raw_promoted_tools, (list, tuple))
                        else ()
                    )
                    if isinstance(active_req_id, str) and active_req_id:
                        turn_id_val = int(active_turn_id) if isinstance(active_turn_id, int) else None
                        promoted_model_events.extend(
                            self._fish_data_plane.build_promoted_release_events(
                                act.promoted_release,
                                request_id=active_req_id,
                                model_turn_id=turn_id_val,
                                response_format=sess_fmt,
                                speed=float(sess_speed) if isinstance(sess_speed, (int, float)) else None,
                                modalities=sess_mods,
                                tool_calls=promoted_tools,
                            )
                        )
                    else:
                        self._fish_data_plane.queue_promoted_release(
                            session_id,
                            act.promoted_release,
                            tool_calls=promoted_tools,
                        )
        result: dict[str, object] = {
            "control_plane_payload": {"control_plane_actions": actions},
            "fish_realtime_actions": actions,
        }
        if promoted_model_events:
            result["promoted_model_events"] = promoted_model_events
        if any(action.kind == "barge_in" for action in actions):
            # An intervening SPEAK/SILENT in the same append must not mask
            # the interruption when the runner chooses its overlap policy.
            result["turn_controller_event"] = TurnControllerEvent.TAKEN.value
        elif tc_outputs:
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
        del session_config, turn_seq, seq
        state = self._fish_data_plane._session_states.get(fence.session_id)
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
        mm_advance_flags: list[bool] = []
        mm_reset_flags: list[bool] = []
        mm_streaming_block_flags: list[bool] = []
        ckpt_buf: dict[str, Any] = {}
        pending_reset = state._pending_encoder_reset if state is not None else False
        has_actions_key = False
        is_generating = bool(final)

        instructions = str(runtime_config.get("instructions") or "").strip()
        raw_tools = runtime_config.get("realtime_tools")
        tools_list = raw_tools if isinstance(raw_tools, list) else []
        rendered_sys = _render_fish_system_prompt(instructions, tools_list)
        # The runtime flag flips only after a stage accepts the append that
        # carried the system block (``runtime_patch_for_submitted_prompt``),
        # so a refused, cancelled or failed first append leaves the block
        # renderable on retry and tool updates admissible until the model
        # context really exists. It also replaces the planning-time
        # ``state._system_prompt_sent`` latch, which a failed first append
        # set permanently and which a speculative first append never set,
        # re-rendering the block once the worker state bound.
        sent_system_prompt_now = not bool(runtime_config.get("fish_system_prompt_sent"))
        if sent_system_prompt_now and rendered_sys:
            prompt_text += rendered_sys

        def _ensure_user_turn_open() -> None:
            nonlocal prompt_text
            if state is not None:
                if not state._user_turn_open:
                    prompt_text += "<|im_start|>user\n"
                    state._user_turn_open = True
            elif "<|im_start|>user\n" not in prompt_text:
                prompt_text += "<|im_start|>user\n"

        is_interruption = False
        has_pause_park = False
        turn_boundary_closed = False
        if isinstance(payload, Mapping):
            if payload.get("resident_interruption") is True:
                # Ordered resident barge-in / response.cancel control frame from
                # DuplexSessionRunner: run a 1-token control barrier (WITHOUT
                # pause_and_park, which would park without emitting an output) so
                # Stage 0 immediately emits `interruption_completed` and clears
                # `pending_interruptions`. Also reset turn parsers and suppress any
                # late Stage 2/3 audio from the cancelled response.
                addl[ORDERED_CONTROL_BARRIER_KEY] = True
                ckpt_buf[ORDERED_CONTROL_BARRIER_KEY] = True
                self._fish_data_plane.reset_turn_parsers(request_id)
                self._fish_data_plane._downstream_suppressed.add(request_id)
                if state is not None:
                    state.coordinator.eager_gate.discard()
                    state.coordinator.output_router.reset(starts_in_think=True)
                    state.coordinator.assistant_playing = False
                    state._pending_post_turn_actions.clear()
                    if state.coordinator.turn_state != DuplexTurnState.USER_SPEAKING:
                        state.coordinator.turn_state = DuplexTurnState.IDLE
                        state._audio_start_open = False
                        state._user_turn_open = False
                        pending_reset = True
                is_interruption = True
                has_actions_key = True
                is_generating = False
            else:
                has_actions_key = "control_plane_actions" in payload or "fish_realtime_actions" in payload
            actions = (
                payload.get("control_plane_actions")
                if "control_plane_actions" in payload
                else payload.get("fish_realtime_actions")
            )
            if isinstance(actions, list):
                for action in actions:
                    if isinstance(action, FishRealtimeDuplexAction):
                        addl.update(action.checkpoint_directives)
                        ckpt_buf.update(action.checkpoint_directives)
                        if action.checkpoint_directives.get(CHECKPOINT_PAUSE_AND_PARK_KEY):
                            has_pause_park = True
                        if action.kind in ("start_eager_draft", "commit_user_turn"):
                            is_generating = True
                            if action.metadata.get("turn_boundary_closed"):
                                turn_boundary_closed = True
                        if action.kind in ("barge_in", "strip_think_history"):
                            pending_reset = True
                            if state is not None:
                                state._user_turn_open = False
                                state._audio_start_open = False
                        if action.kind == "open_user_turn":
                            _ensure_user_turn_open()
                        if action.kind == "rollback_eager_draft" and state is not None:
                            # C_floor is inside the current user message. A
                            # restore prefill needs a real token; consume the
                            # next audio opener here, never a second user role.
                            prompt_text += "<|audio_start|>"
                            state._user_turn_open = True
                            state._audio_start_open = True
                        if action.history_text:
                            prompt_text += action.history_text
                        if action.pcm is not None and action.pcm.size > 0:
                            _ensure_user_turn_open()
                            mm_audio.append((action.pcm, 16000))
                            mm_advance_flags.append(bool(action.advance_encoder_cache))
                            mm_reset_flags.append(pending_reset)
                            mm_streaming_block_flags.append(bool(action.metadata.get("is_streaming_block", False)))
                            pending_reset = False
                            if state is not None and state._audio_start_open:
                                state._audio_start_open = False
                            else:
                                prompt_text += "<|audio_start|>"
                            prompt_text += "<|audio_pad|><|audio_end|>"
                        if action.kind == "save_turn_boundary":
                            if state is not None and state._audio_start_open:
                                # An empty explicit commit can close a resumed
                                # turn before a new block has arrived.
                                prompt_text += "<|audio_end|>"
                                state._audio_start_open = False
                            # Close user turn right before `<|im_start|>assistant\n` so
                            # C_turn aligns verbatim with chat_template.jinja:103.
                            prompt_text += "<|im_end|>\n"
                            if state is not None:
                                state._user_turn_open = False
            if not has_actions_key and not mm_audio and payload.get("audio") is not None:
                pcm = _decode_audio_to_f32(payload)
                if pcm.size > 0:
                    _ensure_user_turn_open()
                    mm_audio.append((pcm, 16000))
                    mm_advance_flags.append(True)
                    mm_reset_flags.append(pending_reset)
                    mm_streaming_block_flags.append(False)
                    pending_reset = False
                    prompt_text += "<|audio_start|><|audio_pad|><|audio_end|>"
            consumed_tool_pending = False
            if (
                payload.get("type") == "conversation"
                and isinstance(runtime_config.get("fish_tool_pending"), list)
                and runtime_config["fish_tool_pending"]
            ):
                pending_items = runtime_config["fish_tool_pending"]
                tool_blocks = "".join(
                    _render_fish_tool_response(entry) for entry in pending_items if isinstance(entry, Mapping)
                )
                # Append after Thinker's prior <|im_end|> matching FISH_REALTIME_THINKER_CHAT_TEMPLATE.
                prompt_text += f"\n<|im_start|>user{tool_blocks}<|im_end|>\n<|im_start|>assistant\n<think>\n"
                if state is not None:
                    state._user_turn_open = False
                    state._audio_start_open = False
                    state.coordinator.output_router.reset(starts_in_think=True)
                    state.coordinator.turn_state = DuplexTurnState.ASSISTANT_GENERATING
                is_generating = True
                consumed_tool_pending = True
            if isinstance(payload.get("text"), str) and payload["text"]:
                _ensure_user_turn_open()
                prompt_text += str(payload["text"])
                is_generating = True

        if is_generating:
            self._fish_data_plane._downstream_suppressed.discard(request_id)
            if not has_actions_key and state is not None:
                state.coordinator.output_router.reset(starts_in_think=True)
            if prompt_text and not prompt_text.endswith("<|im_start|>assistant\n<think>\n"):
                prompt_text += "<|im_end|>\n<|im_start|>assistant\n<think>\n"
            elif not prompt_text:
                if turn_boundary_closed or (state is not None and not state._user_turn_open):
                    prompt_text = "<|im_start|>assistant\n<think>\n"
                else:
                    prompt_text = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
            if state is not None:
                state._user_turn_open = False
            self._fish_data_plane._enqueue_segment_kind(request_id, "generate")
            sp_override: object | None = None
        else:
            # Prefill-only step (1s streaming audio block, eager rollback, barge-in
            # or clean history strip): sample 1 discarded token and park in
            # WAITING_FOR_STREAMING_REQ without triggering TTS or WS output.
            addl["fish_prefill_only"] = True
            if has_pause_park:
                self._fish_data_plane._drop_superseded_generate_segments(request_id)
            self._fish_data_plane._enqueue_segment_kind(request_id, "interruption" if is_interruption else "prefill")
            if isinstance(sampling_params, SamplingParams):
                sp_override = sampling_params.clone()
                sp_override.max_tokens = 1
                sp_override.temperature = 0.0
            else:
                sp_override = None

        prompt: dict[str, object] = {
            "prompt": prompt_text or "<|im_start|>user\n",
            "additional_information": addl,
        }
        if isinstance(payload, Mapping) and locals().get("consumed_tool_pending"):
            prompt["_fish_tool_pending_consumed"] = True
        if sent_system_prompt_now:
            prompt["_fish_system_prompt_sent"] = True
        if ckpt_buf:
            prompt["model_intermediate_buffer"] = ckpt_buf
        if mm_audio:
            prompt["multi_modal_data"] = {"audio": mm_audio}
            prompt["mm_processor_kwargs"] = {
                "audio_stream_id": encode_audio_stream_id(fence.session_id),
                "audio_advance_cache": mm_advance_flags if len(mm_advance_flags) > 1 else mm_advance_flags[0],
                "audio_reset_cache": mm_reset_flags if len(mm_reset_flags) > 1 else mm_reset_flags[0],
                "audio_is_streaming_block": (
                    mm_streaming_block_flags if len(mm_streaming_block_flags) > 1 else mm_streaming_block_flags[0]
                ),
            }
        if state is not None:
            # History restoration and the first audio of the next user turn
            # can be separate appends, including after a barge-in.
            state._pending_encoder_reset = pending_reset
        return DuplexAppendPlan(prompt=prompt, sampling_params=sp_override)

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
        req_id = getattr(output, "request_id", None)
        if stage_id == self.thinker_stage_id and isinstance(req_id, str):
            seg_kind = self._fish_data_plane._peek_segment_kind(req_id)
            if seg_kind in ("prefill", "interruption"):
                inter_completed = False
                if segment_finished:
                    popped = self._fish_data_plane._pop_segment_kind(req_id)
                    inter_completed = popped == "interruption"
                return DuplexOutputDecision(
                    action=DuplexOutputAction.DIRECT_RESPONSE,
                    metadata={
                        "prefill_only": True,
                        "segment_finished": bool(segment_finished),
                        "interruption_completed": inter_completed,
                    },
                    final_output_type="text",
                )
            if seg_kind == "generate" and segment_finished:
                self._fish_data_plane._pop_segment_kind(req_id)
        if stage_id == self.audio_stage_id and segment_finished:
            return DuplexOutputDecision(
                action=DuplexOutputAction.DIRECT_RESPONSE,
                metadata={"audio_turn_complete": True},
                final_output_type="audio",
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
        req_id = getattr(req_state, "request_id", "")
        outputs = getattr(output, "outputs", None)
        if not outputs:
            return None
        raw_text = str(getattr(outputs[0], "text", "") or "")
        router = self._fish_data_plane._partial_routers.setdefault(
            req_id,
            FishRealtimeOutputRouter(starts_in_think=True, tts_mode=self._tts_mode),
        )
        session_id = duplex_session_id_from_request_id(req_id) if isinstance(req_id, str) else None
        state = self._fish_data_plane._session_states.get(session_id) if session_id is not None else None
        if (
            self._fish_data_plane._peek_segment_kind(req_id) in ("prefill", "interruption")
            or req_id in self._fish_data_plane._downstream_suppressed
            or (state is not None and state.coordinator.turn_state == DuplexTurnState.USER_SPEAKING)
        ):
            # Advance cumulative cursor without forwarding dummy prefill tokens or
            # cancelled eager-draft / interrupted tokens to Talker/DAC.
            self._fish_data_plane._partial_seen_raw_len[req_id] = len(raw_text)
            if hasattr(req_state, "skip_legacy_stage_forward"):
                req_state.skip_legacy_stage_forward = True
            return None
        streaming_state = getattr(req_state, "streaming", None)
        seg_fn = getattr(streaming_state, "segment", None)
        seg_finished = bool(getattr(seg_fn(stage_id), "finished", False)) if callable(seg_fn) else False
        finished = bool(
            getattr(output, "finished", False) or getattr(output, "is_segment_finished", False) or seg_finished
        )
        if not raw_text and not finished:
            return None
        prior_emits = self._fish_data_plane._partial_emits.get(req_id, 0)
        seen = self._fish_data_plane._partial_seen_raw_len.get(req_id, 0)
        delta = raw_text[seen:] if len(raw_text) >= seen else raw_text
        self._fish_data_plane._partial_seen_raw_len[req_id] = len(raw_text)
        routed = router.feed(
            delta,
            is_final=finished,
        )
        spoken_chunk = "".join(routed.tts_chunks)
        close_only = False
        if finished:
            router.reset(starts_in_think=True)
            # Keep _partial_seen_raw_len separated from per-turn parser state.
            self._fish_data_plane._partial_seen_raw_len[req_id] = len(raw_text)
            self._fish_data_plane._partial_emits[req_id] = 0
        if not spoken_chunk:
            if not finished:
                return None
            if prior_emits > 0:
                close_only = True
            else:
                if hasattr(req_state, "skip_legacy_stage_forward"):
                    req_state.skip_legacy_stage_forward = True
                return None
        elif not finished:
            self._fish_data_plane._partial_emits[req_id] = prior_emits + 1

        # Follow AURA's sentence-TTS termination protocol: if a final chunk follows
        # earlier clauses on an already-running Talker, queue a separate close-only
        # sentinel so the final clause is not discarded as an end sentinel.
        queue_close_after = bool(spoken_chunk) and finished and not close_only and prior_emits > 0
        view = SimpleNamespace(
            request_id=req_id,
            finished=finished and not queue_close_after,
            close_only=close_only,
            from_partial_router=True,
            outputs=[SimpleNamespace(text=spoken_chunk)],
        )
        return PartialStageForward(
            output=view,
            is_final_update=finished and not queue_close_after,
            close_only=close_only,
            queue_close_after=queue_close_after,
            source_stage_id=self.thinker_stage_id,
            target_stage_id=self.tts_stage_id,
        )

    def partial_stage_followup(
        self,
        plan: PartialStageForward,
        req_state: object,
    ) -> PartialStageForward | None:
        """Emit the close-only sentinel after the final clause of a multi-clause turn."""
        if not getattr(plan, "queue_close_after", False) or self.tts_stage_id is None:
            return None
        req_id = getattr(req_state, "request_id", "")
        view = SimpleNamespace(
            request_id=req_id,
            finished=True,
            close_only=True,
            outputs=[SimpleNamespace(text="")],
        )
        return PartialStageForward(
            output=view,
            is_final_update=True,
            close_only=True,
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
                "call_id": f"call_{uuid.uuid4().hex[:12]}",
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
            "call_id": str(doc.get("id") or doc.get("call_id") or f"call_{uuid.uuid4().hex[:12]}"),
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

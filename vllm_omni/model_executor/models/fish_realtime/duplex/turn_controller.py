# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fish Audio Realtime1-Mini-ATD implementation of the control-plane ``TurnController``."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

import numpy as np
import torch

from vllm_omni.engine.duplex.turn_controller import (
    TurnController,
    TurnControllerEvent,
    TurnControllerOutput,
)

from ..audio_frontend import (
    CHUNK_FRAMES,
    CHUNK_SAMPLES,
    MelCalibration,
    StreamingLogMel,
    chunk_available_at_samples,
)
from ..decode_chain import (
    BG_SILENT,
    BG_SPEAK,
    BG_THIRD_PARTY,
    EV_BACKCHANNEL,
    EV_EAGER,
    EV_RESUMED,
    EV_TAKEN,
    EV_TURN_END,
    TURN_TOKEN_ORDER,
    AggregatorParams,
    SessionResetPolicy,
    TurnStateMachine,
    TwoChunkAggregator,
)

_ATD_TOKEN_TO_EVENT: dict[str, TurnControllerEvent] = {
    BG_SILENT: TurnControllerEvent.SILENT,
    BG_SPEAK: TurnControllerEvent.SPEAK,
    BG_THIRD_PARTY: TurnControllerEvent.THIRD_PARTY,
    EV_TAKEN: TurnControllerEvent.TAKEN,
    EV_BACKCHANNEL: TurnControllerEvent.BACKCHANNEL,
    EV_EAGER: TurnControllerEvent.EAGER_END,
    EV_RESUMED: TurnControllerEvent.RESUMED,
    EV_TURN_END: TurnControllerEvent.TURN_END,
}

# Async callback scoring one [128, 300] normalized log-mel window + playback state -> 8 fp32 turn logits.
AtdChunkScorer = Callable[[torch.Tensor, bool, int], Awaitable[torch.Tensor]]


class FishAtdTurnController(TurnController):
    """Streaming 320 ms GPU sidecar TurnController backed by Fish Realtime1-Mini-ATD.

    Survives across data-plane ``DuplexFence.epoch`` resets (barge-in never wipes
    ATD's session state). Context resets occur solely via ``SessionResetPolicy``
    (soft 906 chunks / hard 2000 chunks) or explicit session close.
    """

    def __init__(
        self,
        scorer: AtdChunkScorer,
        *,
        calibration: MelCalibration = MelCalibration(),
        aggregator_params: AggregatorParams = AggregatorParams(),
        k_confirm: int = 2,
        max_silent_chunks: int = 6,
        confirm_extra_chunks: int = 1,
        soft_reset_chunks: int = 906,
        hard_reset_chunks: int = 2000,
        reset_quiet_chunks: int = 6,
        enc_frames: int = 300,
        onset_lookback_ms: int = 640,
        preroll_chunks: int = 4,
        on_context_reset: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self._scorer = scorer
        self._calibration = calibration
        self._enc_frames = int(enc_frames)
        self._onset_lookback_ms = int(onset_lookback_ms)
        self._preroll_chunks = max(0, int(preroll_chunks))
        self._on_context_reset = on_context_reset

        self._mel = StreamingLogMel(calibration, device="cpu")
        if self._preroll_chunks > 0:
            self._mel.append(np.zeros(self._preroll_chunks * CHUNK_SAMPLES, dtype=np.float32))
        self._aggregator = TwoChunkAggregator(TURN_TOKEN_ORDER, aggregator_params)
        self._state_machine = TurnStateMachine(
            k_confirm=k_confirm,
            max_silent_chunks=max_silent_chunks,
            confirm_extra_chunks=confirm_extra_chunks,
        )
        self._reset_policy = SessionResetPolicy(
            hard_limit=hard_reset_chunks,
            soft_limit=soft_reset_chunks,
            quiet_chunks=reset_quiet_chunks,
        )
        self._next_chunk = 0
        self._mel_start_frame = 0
        self._ctx_chunk = 0
        self._preroll_remaining = self._preroll_chunks

    @property
    def next_chunk(self) -> int:
        return self._next_chunk

    @property
    def ctx_chunk(self) -> int:
        return self._ctx_chunk

    @property
    def samples_to_decision(self) -> int:
        """Remaining caller PCM to finalize the next ATD decision, including lookahead."""
        target_chunk = max(self._next_chunk, self._preroll_chunks)
        return chunk_available_at_samples(target_chunk) - self._mel.samples_seen

    async def reset(self) -> None:
        self._mel = StreamingLogMel(self._calibration, device="cpu")
        if self._preroll_chunks > 0:
            self._mel.append(np.zeros(self._preroll_chunks * CHUNK_SAMPLES, dtype=np.float32))
        self._aggregator.reset()
        self._state_machine.reset()
        self._reset_policy.reset()
        self._next_chunk = 0
        self._mel_start_frame = 0
        self._ctx_chunk = 0
        self._preroll_remaining = self._preroll_chunks
        if self._on_context_reset is not None:
            await self._on_context_reset("explicit_reset")

    async def step(
        self,
        pcm: np.ndarray,
        *,
        assistant_playing: bool,
    ) -> list[TurnControllerOutput]:
        """Append 16 kHz PCM and emit one ``TurnControllerOutput`` per finalized 320 ms chunk."""
        self._mel.append(pcm)
        outputs: list[TurnControllerOutput] = []

        while self._next_chunk < self._mel.chunks_final:
            chunk_idx = self._next_chunk
            window = self._mel.history_window(
                chunk_idx,
                frames=self._enc_frames,
                start_frame=self._mel_start_frame,
            )
            if window is None:
                break

            if self._preroll_remaining > 0:
                # Match Fish ATD's 4-chunk digital silence preroll: warm the sidecar KV/GDN
                # context before caller chunk 0 without emitting turn decisions.
                await self._scorer(window, False, self._ctx_chunk)
                self._next_chunk += 1
                self._ctx_chunk += 1
                self._preroll_remaining -= 1
                self._reset_policy.ctx_chunks = self._ctx_chunk
                continue

            logits = await self._scorer(window, bool(assistant_playing), self._ctx_chunk)
            probs_t = torch.softmax(torch.as_tensor(logits, dtype=torch.float32).reshape(-1), dim=-1)
            probs = probs_t.tolist()
            raw_tok = TURN_TOKEN_ORDER[int(torch.argmax(probs_t).item())]
            agg_tok, agg_rule = self._aggregator.step(raw_tok, probs)
            decoded_tok, sm_rule = self._state_machine.step(agg_tok)

            self._next_chunk += 1
            self._ctx_chunk += 1

            due = self._reset_policy.check_after_chunk(
                decoded_tok,
                floor_idle=not self._state_machine.turn and not self._state_machine.pending,
                n_no_onset=self._state_machine.n_no_onset,
            )
            reset_reason = due.reason if due is not None else None
            if due is not None:
                self._ctx_chunk = 0
                self._mel_start_frame = self._next_chunk * CHUNK_FRAMES
                self._aggregator.reset()
                self._state_machine.reset()
                self._reset_policy.reset()
                if self._on_context_reset is not None:
                    await self._on_context_reset(due.reason)

            ev = _ATD_TOKEN_TO_EVENT[decoded_tok]
            caller_chunk_idx = chunk_idx - self._preroll_chunks
            outputs.append(
                TurnControllerOutput(
                    event=ev,
                    chunk_index=caller_chunk_idx,
                    probabilities={tok: float(p) for tok, p in zip(TURN_TOKEN_ORDER, probs, strict=True)},
                    onset_lookback_ms=self._onset_lookback_ms if ev == TurnControllerEvent.TAKEN else 0,
                    reset_reason=reset_reason,
                    metadata={
                        "raw": raw_tok,
                        "aggregated": agg_tok,
                        "decoded": decoded_tok,
                        "aggregator_rule": agg_rule,
                        "state_machine_rule": sm_rule,
                        "assistant_playing": bool(assistant_playing),
                    },
                )
            )

        # Only discard after draining all completed chunks: a single client
        # append can contain several windows. Keep the next partial chunk too.
        next_start = (self._next_chunk + 1) * CHUNK_FRAMES - self._enc_frames
        self._mel.discard_before(max(self._mel_start_frame, next_start))
        return outputs


__all__ = [
    "AtdChunkScorer",
    "FishAtdTurnController",
]

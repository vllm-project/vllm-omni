# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One batch of local E/PD lookahead, submitted by the synchronous Thinker worker."""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.logger import init_logger

from vllm_omni.core.sched.duplex_stage_work import DuplexInputWork, duplex_input_work
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import INTERRUPTION_KEY
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    _MiniCPMO45AudioEncodeRequest,
    _MiniCPMO45Stage0SessionState,
)

if TYPE_CHECKING:
    from .stage0 import MiniCPMO55Stage0DuplexRuntime

logger = init_logger(__name__)


@dataclass
class _Unit:
    state: _MiniCPMO45Stage0SessionState
    identity: tuple[int | None, int]
    waveform: np.ndarray
    chunk: np.ndarray
    frames: tuple[object, ...]
    work: DuplexInputWork | None
    vision: list[list[torch.Tensor]] | None = None
    audio: torch.Tensor | None = None
    ready: torch.Event | None = None


class EncoderLookahead:
    """Keep the audio cache and graph buffers on their existing owner stream.

    Only the decoder-side transfer stream changes. Copying to the Thinker's
    current stream would put the next batch behind this batch's forward, and
    put this batch's sampling behind the next batch's encoders.
    """

    def __init__(self, runtime: MiniCPMO55Stage0DuplexRuntime, limit: int):
        self.runtime = runtime
        self.limit = limit
        self.copy_stream = torch.Stream(device=runtime.decoder_device)
        self.selected: list[tuple[str, dict]] = []
        self.pending: dict[str, _Unit] = {}
        self.hits = 0
        logger.info("MiniCPM-o 5.5 encoder lookahead enabled for up to %d waiting sessions", limit)

    def select(self, inputs: Iterable[tuple[str, dict]]) -> None:
        """Snapshot only accepted updates left waiting after the scheduling pass."""
        self.selected.clear()
        room = self.limit - len(self.pending)
        if room <= 0:
            return
        owners = self.runtime.stage_model._minicpmo45_duplex_request_session_map()
        seen = set(self.pending)
        for request_id, buffer in inputs:
            duplex = buffer.get("duplex")
            if not isinstance(duplex, dict) or duplex.get("data_plane") is not True:
                continue
            session = owners.get(request_id)
            if session is None or session in seen or session != duplex.get("session_id"):
                continue
            self.runtime.prefetch_vision_cpu(buffer)
            seen.add(session)
            self.selected.append((session, buffer))
            if len(self.selected) == room:
                break

    def _prepare(self, session: str, buffer: dict) -> tuple[_Unit, list[Any]] | None:
        helper = self.runtime
        duplex = buffer["duplex"]
        key = helper._vision_prefetch_key(duplex)
        payload = duplex.get("payload")
        if key is None or not isinstance(payload, dict) or payload.get(INTERRUPTION_KEY):
            return None
        state = helper.sessions.get(session)
        if (
            state is None
            or state.encoder_error
            or state.audio_encoder_chunk_idx == 0
            or state.streaming_processor is None
            or state.prepared_append_identity != (key[1], key[2] - 1)
            or state.attempted_append_identity != state.prepared_append_identity
        ):
            return None
        try:
            waveform = helper._decode_audio_payload(payload)
            size = helper._streaming_chunk_size(state.streaming_processor)
        except (TypeError, ValueError):
            return None
        if not len(waveform) or len(state.audio_buffer) + len(waveform) < size:
            return None
        frames = payload.get("video_frames") or []
        prepared = []
        if frames:
            if not isinstance(frames, list):
                return None
            future = helper._take_early_vision_frames(key, tuple(frames))
            if future is None:
                return None
            try:
                prepared = future.result(timeout=0.004)
            except TimeoutError:
                return None
            if not prepared or len(prepared) != len(frames):
                return None
        chunk = np.concatenate((state.audio_buffer, waveform))[:size]
        return _Unit(state, key[1:], waveform, chunk, tuple(frames), duplex_input_work(buffer)), prepared

    @torch.inference_mode()
    def launch(self) -> None:
        """Enqueue E(n+1) once PD(n) has been submitted, before sampling synchronizes."""
        selected, self.selected = self.selected, []
        batch = [row for session, buf in selected if (row := self._prepare(session, buf)) is not None]
        if not batch:
            return
        helper = self.runtime
        start = time.monotonic_ns()
        with self.copy_stream:
            frames = [frame for _, prepared in batch for frame in prepared]
            if frames:
                encoded = helper._encode_processed_vision_batch(frames)
                if encoded is None or len(encoded) != len(frames):
                    return
                offset = 0
                for unit, prepared in batch:
                    if prepared:
                        unit.vision = encoded[offset : offset + len(prepared)]
                        offset += len(prepared)
            requests = []
            active = []
            for unit, _ in batch:
                state = unit.state
                try:
                    feature = helper._streaming_audio_feature(
                        unit.chunk, state.audio_encoder_chunk_idx, state.streaming_processor
                    )
                except Exception as exc:
                    state.encoder_error = str(exc) or "MiniCPM-o streaming feature preparation failed"
                    continue
                active.append(unit)
                requests.append(_MiniCPMO45AudioEncodeRequest(feature, state))
            if not requests:
                return
            embeddings = helper._stage_audio_embeddings_batch(requests)
            ready = self.copy_stream.record_event()
        end = time.monotonic_ns()
        for unit, embedding in zip(active, embeddings, strict=True):
            if embedding is None:
                unit.state.encoder_error = "MiniCPM-o pipelined streaming audio returned empty"
                continue
            unit.audio, unit.ready = embedding, ready
            self.pending[unit.state.session_id] = unit
            if unit.work is not None:
                unit.work.spans.add((start, end))

    def vision(self, duplex: dict) -> list[list[torch.Tensor]] | None:
        key = self.runtime._vision_prefetch_key(duplex)
        if key is None:
            return None
        unit = self.pending.get(key[0])
        if unit is None or unit.identity != key[1:] or unit.vision is None:
            return None
        if self.runtime.sessions.get(key[0]) is not unit.state:
            return None
        payload = duplex.get("payload")
        frames = payload.get("video_frames") if isinstance(payload, dict) else None
        return unit.vision if isinstance(frames, list) and tuple(frames) == unit.frames else None

    def release(self, session_id: str) -> None:
        self.pending.pop(session_id, None)
        if not self.runtime.sessions and self.hits:
            logger.info("MiniCPM-o 5.5 encoder lookahead drained after %d reused units", self.hits)

    def consume(self, state, identity, waveform, kwargs) -> None:
        unit = self.pending.pop(state.session_id, None)
        if unit is None or unit.state is not state:
            return
        if (
            unit.identity != identity
            or not np.array_equal(unit.waveform, waveform)
            or unit.vision is not kwargs.get("encoded_frames")
            or kwargs.get("pending_frames")
            or kwargs.get("prepared_frames")
            or kwargs.get("video_frames")
        ):
            state.encoder_error = "MiniCPM-o pipelined input no longer matches the accepted append"
            return
        assert unit.ready is not None and unit.audio is not None
        owner = torch.accelerator.current_stream(self.runtime.decoder_device)
        owner.wait_event(unit.ready)
        unit.audio.record_stream(owner)
        for blocks in unit.vision or ():
            for block in blocks:
                block.record_stream(owner)
        kwargs["first_audio"] = (len(unit.chunk), unit.audio)
        self.hits += 1
        if self.hits == 1 or self.hits % 500 == 0:
            logger.info("MiniCPM-o 5.5 reused %d pipelined encoder units", self.hits)

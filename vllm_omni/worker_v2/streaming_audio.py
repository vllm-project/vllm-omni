# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-owned PCM accumulation for a stage that decodes audio in place."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import torch

from vllm_omni.data_entry_keys import FIRST_AUDIO_REQUIRED_KEY


class StreamingAudioSnapshot(Protocol):
    """Audio output copied asynchronously, then materialized per request on the host."""

    def to_cpu(
        self, copy_stream: torch.cuda.Stream, copy_tensor: Callable[[torch.Tensor], torch.Tensor]
    ) -> StreamingAudioSnapshot: ...

    def get_output(self) -> list[dict[str, torch.Tensor] | None]: ...


@dataclass
class AudioRequest:
    samples_per_frame: int
    chunk_frames: int
    chunk_ramp: tuple[int, ...] = ()
    active: bool = True
    emitted: bool = False
    emitted_chunks: int = 0
    direct_first_pending: bool = False
    first_audio_required: bool = False
    pending: list[torch.Tensor | np.ndarray] = field(default_factory=list)
    pending_samples: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def accept_first_audio(self) -> None:
        with self.lock:
            if self.active:
                self.direct_first_pending = True

    def _next_threshold(self) -> int:
        if self.chunk_ramp:
            if self.emitted_chunks < len(self.chunk_ramp):
                return self.chunk_ramp[self.emitted_chunks]
            return self.chunk_frames
        return 1 if not self.emitted else self.chunk_frames

    def push(self, pcm: torch.Tensor | np.ndarray, ended: bool) -> torch.Tensor | None:
        with self.lock:
            if not self.active:
                return None
            size = pcm.numel() if isinstance(pcm, torch.Tensor) else pcm.size
            if self.direct_first_pending:
                self.direct_first_pending = False
                if size:
                    # Direct-first delivery already emitted the initial 1-frame chunk,
                    # so strip that frame and advance past ramp[0] (expected to be 1).
                    pcm = pcm[self.samples_per_frame :]
                    size = max(0, size - self.samples_per_frame)
                    self.emitted = True
                    self.emitted_chunks += 1
                    self.first_audio_required = True
            if size:
                self.pending.append(pcm)
                self.pending_samples += size
            frames = self.pending_samples // self.samples_per_frame
            out = None
            if frames and (ended or frames >= self._next_threshold()):
                if all(isinstance(part, np.ndarray) for part in self.pending):
                    array = np.concatenate(self.pending) if len(self.pending) > 1 else self.pending[0]
                    out = torch.from_numpy(array)
                else:
                    parts = [torch.from_numpy(part) if isinstance(part, np.ndarray) else part for part in self.pending]
                    out = torch.cat(parts) if len(parts) > 1 else parts[0]
                self.pending.clear()
                self.pending_samples = 0
                self.emitted = True
                self.emitted_chunks += 1
            if ended:
                self.active = False
                self.pending.clear()
                self.pending_samples = 0
            return out

    def finish(self) -> None:
        with self.lock:
            self.active = False
            self.pending.clear()
            self.pending_samples = 0


class StreamingAudioBuffer:
    def __init__(
        self,
        samples_per_frame: int,
        chunk_frames: int,
        chunk_ramp: Iterable[int] | None = None,
    ) -> None:
        self.samples_per_frame = samples_per_frame
        self.chunk_frames = chunk_frames
        self.chunk_ramp = tuple(int(x) for x in chunk_ramp if int(x) > 0) if chunk_ramp else ()
        self.requests: dict[str, AudioRequest] = {}

    def add(self, request_id: str) -> AudioRequest:
        if request_id not in self.requests:
            self.requests[request_id] = AudioRequest(self.samples_per_frame, self.chunk_frames, self.chunk_ramp)
        return self.requests[request_id]

    def finish(self, request_ids: Iterable[str]) -> None:
        for request_id in request_ids:
            state = self.requests.pop(request_id, None)
            if state is not None:
                # Already queued outputs retain this object, never a fresh lookup
                # by ID. A late copy cannot resurrect a cancelled request.
                state.finish()


@dataclass
class StreamingAudioOutput:
    wav: torch.Tensor
    valid: torch.Tensor
    sample_rate: torch.Tensor
    event: torch.cuda.Event | None
    query_start_loc: np.ndarray
    requests: list[AudioRequest | None]
    length_end: np.ndarray
    row_indices: list[int | None] | None = None

    def to_cpu(
        self,
        copy_stream: torch.cuda.Stream,
        copy_tensor: Callable[[torch.Tensor], torch.Tensor],
    ) -> StreamingAudioOutput:
        if self.event is not None:
            if isinstance(self.event, torch.cuda.Event):
                # torch.Stream.wait_event(torch.cuda.Event) is a no-op in PyTorch 2.14+
                # when vLLM 0.35 supplies a generic torch.Stream as output_copy_stream.
                self.event.wait(copy_stream)
            else:
                copy_stream.wait_event(self.event)
        return StreamingAudioOutput(
            copy_tensor(self.wav),
            copy_tensor(self.valid),
            self.sample_rate,
            None,
            self.query_start_loc,
            self.requests,
            self.length_end,
            self.row_indices,
        )

    def get_output(self) -> list[dict[str, torch.Tensor] | None]:
        valid = self.valid.numpy().astype(bool)
        # Each D2H batch owns its host allocation. NumPy slices retain that
        # backing tensor while a request accumulates PCM across steps; no
        # per-request Torch views are needed until an audio chunk is emitted.
        # Keep the tensor path for dtypes NumPy cannot represent (e.g. BF16).
        wav = self.wav.numpy() if self.wav.dtype in (torch.float16, torch.float32, torch.float64) else None
        output: list[dict[str, torch.Tensor] | None] = []
        required_marker = None
        row_indices = self.row_indices
        for i, state in enumerate(self.requests):
            payload = None
            if row_indices is not None:
                r = row_indices[i]
                if state is not None and r is not None:
                    if wav is not None:
                        pcm = wav[r].reshape(-1) if valid[r] else wav[0:0].reshape(-1)
                    else:
                        pcm = self.wav[r].reshape(-1) if valid[r] else self.wav.new_empty(0)
                    ended = bool(self.length_end[i]) or not valid[r]
                    chunk = state.push(pcm, ended)
                    if chunk is not None:
                        payload = {"model_outputs": chunk, "sr": self.sample_rate}
                    if state.first_audio_required and (chunk is not None or ended):
                        if required_marker is None:
                            required_marker = torch.tensor(True)
                        if payload is None:
                            payload = {}
                        payload[FIRST_AUDIO_REQUIRED_KEY] = required_marker
                output.append(payload)
                continue
            start, end = self.query_start_loc[i : i + 2]
            if state is not None and end > start:
                if wav is not None:
                    if end - start == 1:
                        pcm = wav[start:end].reshape(-1) if valid[start] else wav[0:0].reshape(-1)
                    else:
                        pcm = wav[start:end][valid[start:end]].reshape(-1)
                elif end - start == 1:
                    pcm = self.wav[start:end].reshape(-1) if valid[start] else self.wav.new_empty(0)
                else:
                    pcm = self.wav[start:end][torch.from_numpy(valid[start:end])].reshape(-1)
                ended = bool(self.length_end[i]) or not valid[end - 1]
                chunk = state.push(pcm, ended)
                if chunk is not None:
                    payload = {"model_outputs": chunk, "sr": self.sample_rate}
                if state.first_audio_required and (chunk is not None or ended):
                    if required_marker is None:
                        required_marker = torch.tensor(True)
                    if payload is None:
                        payload = {}
                    payload[FIRST_AUDIO_REQUIRED_KEY] = required_marker
            output.append(payload)
        return output

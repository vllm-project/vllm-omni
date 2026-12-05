# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Prepare the next stream fbank from a completed append snapshot on CPU."""

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from typing import Any

import numpy as np
import torch
from vllm.logger import init_logger

from .duplex_batch_fbank_prefetch import _fork
from .duplex_zero_fbank import _ZeroFbankMixin

logger = init_logger(__name__)
MAX_QUEUED = 32


@dataclass(frozen=True, slots=True)
class AudioSnapshot:
    epoch: int
    seq: int
    origin: Any
    fork: Any
    feature_buffer: np.ndarray
    state: dict
    audio_tail: np.ndarray
    unit_samples: int
    chunk_index: int


@dataclass(frozen=True, slots=True)
class AudioPlan:
    snapshot: AudioSnapshot
    work: Future


@torch.inference_mode()
def prepare(runtime, processor, payload, snapshot):
    try:
        waveform = runtime._decode_audio_payload(payload)
    except ValueError:
        return None
    if not len(waveform):
        return None
    if len(snapshot.audio_tail) + len(waveform) < snapshot.unit_samples:
        return None
    wave = np.concatenate((snapshot.audio_tail, waveform))[: snapshot.unit_samples]
    if not (np.any(wave) or np.any(snapshot.feature_buffer)):
        return None
    with torch.device("cpu"):
        features = runtime._process_streaming_audio(wave, snapshot.chunk_index, processor=processor)
    return wave, processor, features


class IngressFbankPrefetch:
    """Issues private jobs at the stage socket; only the runner may commit one."""

    def __init__(self, max_workers=4):
        self.pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="minicpmo45-ingress-fbank")
        self.lock = Lock()
        self.snapshots = OrderedDict()
        self.pending = OrderedDict()
        self.hits = 0
        self.ready_hits = 0

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def release(self, session):
        with self.lock:
            self.snapshots.pop(session, None)
            for key in [key for key in self.pending if key[0] == session]:
                self.pending.pop(key).work.cancel()

    def publish(self, runtime, state, identity):
        if identity is None or identity[0] is None or state.audio_encoder_chunk_idx <= 0:
            return
        processor = state.streaming_processor
        mel = getattr(processor, "_streaming_mel_processor", None)
        if not (type(mel).__name__ == "StreamingMelProcessorExact" or isinstance(mel, _ZeroFbankMixin)):
            return
        if mel.feature_extractor is not processor.audio_processor or mel.feature_extractor.dither != 0.0:
            return
        epoch, seq = identity
        snapshot = AudioSnapshot(
            epoch,
            seq,
            processor,
            _fork(processor),
            mel.buffer,
            mel.get_state(),
            state.audio_buffer,
            runtime._streaming_chunk_size(processor),
            state.audio_encoder_chunk_idx,
        )
        with self.lock:
            session = state.session_id
            self.snapshots[session] = snapshot
            self.snapshots.move_to_end(session)
            if len(self.snapshots) > MAX_QUEUED:
                self.snapshots.popitem(last=False)

    def enqueue(self, runtime, key, payload):
        if key is None or not isinstance(payload, dict):
            return
        audio = payload.get("audio") or payload.get("data")
        if not isinstance(audio, str) or not audio:
            return
        session, epoch, seq = key
        with self.lock:
            snapshot = self.snapshots.get(session)
            if snapshot is None or epoch != snapshot.epoch or seq != snapshot.seq + 1 or key in self.pending:
                return
            if len(self.pending) >= MAX_QUEUED:
                done = next((k for k, job in self.pending.items() if job.work.done()), None)
                if done is None:
                    return
                del self.pending[done]
            processor = _fork(snapshot.fork)
            audio_payload = {"audio": audio, "format": payload.get("format")}
            self.pending[key] = AudioPlan(
                snapshot, self.pool.submit(prepare, runtime, processor, audio_payload, snapshot)
            )

    def take(self, state, identity, processor, samples, index):
        if identity is None:
            return None
        key = state.session_id, *identity
        with self.lock:
            entry = self.pending.pop(key, None)
        if entry is None:
            return None
        snapshot = entry.snapshot
        mel = getattr(processor, "_streaming_mel_processor", None)
        if (
            processor is not snapshot.origin
            or mel is None
            or mel.buffer is not snapshot.feature_buffer
            or mel.get_state() != snapshot.state
            or index != snapshot.chunk_index
        ):
            entry.work.cancel()
            return None
        ready = entry.work.done()
        if not ready and entry.work.cancel():
            return None
        try:
            result = entry.work.result()
        except Exception as error:  # noqa: BLE001 - leave the original processor untouched
            logger.warning_once("MiniCPM-o ingress fbank prefetch failed (%s)", type(error).__name__)
            return None
        if result is None or not np.array_equal(result[0], samples):
            return None
        self.hits += 1
        self.ready_hits += ready
        if self.hits == 1 or self.hits % 32 == 0:
            logger.info("[duplex-ingress-fbank] consumed=%d already_ready=%d", self.hits, self.ready_hits)
        return result[1], result[2]

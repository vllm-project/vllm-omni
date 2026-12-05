# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Prepare streaming log-mel on private state while the batch encodes vision."""

import copy
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from vllm.logger import init_logger

from .duplex_zero_fbank import _ZeroFbankMixin

logger = init_logger(__name__)


@dataclass
class _Prepared:
    original: Any
    original_buffer: np.ndarray
    original_chunk_count: int
    chunk_index: int
    samples: np.ndarray
    future: Future


def _fork(processor):
    result = copy.copy(processor)
    mel = copy.copy(processor._streaming_mel_processor)
    mel.feature_extractor = copy.copy(mel.feature_extractor)
    result.audio_processor = mel.feature_extractor
    result._streaming_mel_processor = mel
    return result


@torch.inference_mode()
def _prepare(runtime, processor, samples, chunk_index):
    return processor, runtime._process_streaming_audio(samples, chunk_index, processor=processor)


class BatchFbankPrefetch:
    """Keep speculative work within one worker batch and commit on consumption."""

    def __init__(self):
        self.pool = None
        self.pending = {}
        self.hits = 0

    def begin(self, runtime, appends):
        plans = {}
        for duplex in appends:
            key = runtime._vision_prefetch_key(duplex)
            if key is None:
                continue
            session, epoch, seq = key
            state = runtime.sessions.get(session)
            if (
                state is None
                or state.audio_encoder_chunk_idx == 0
                or session in plans
                or not runtime.needs_prefill(state, epoch, seq)
            ):
                continue
            processor = state.streaming_processor
            mel = getattr(processor, "_streaming_mel_processor", None)
            if not (type(mel).__name__ == "StreamingMelProcessorExact" or isinstance(mel, _ZeroFbankMixin)):
                continue
            if mel.feature_extractor is not processor.audio_processor or mel.feature_extractor.dither != 0.0:
                continue
            try:
                waveform = runtime._decode_audio_payload(duplex["payload"])
            except ValueError:
                continue
            size = runtime._streaming_chunk_size(processor)
            if waveform is None or not len(waveform) or len(state.audio_buffer) + len(waveform) < size:
                continue
            samples = np.concatenate([state.audio_buffer, np.asarray(waveform, dtype=np.float32)])[:size]
            if not (np.any(samples) or np.any(mel.buffer)):
                continue
            plans[session] = state, (epoch, seq), processor, mel, samples
            if len(plans) >= 3:
                break
        if len(plans) < 2:
            return
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="minicpmo45-fbank")
        for state, identity, processor, mel, samples in plans.values():
            index = state.audio_encoder_chunk_idx
            future = self.pool.submit(_prepare, runtime, _fork(processor), samples, index)
            self.pending[id(state), identity] = _Prepared(
                processor, mel.buffer, mel.chunk_count, index, samples, future
            )

    def take(self, state, identity, processor, samples, index):
        plan = self.pending.pop((id(state), identity), None)
        if plan is None:
            return None
        mel = getattr(processor, "_streaming_mel_processor", None)
        if (
            processor is not plan.original
            or mel is None
            or index != plan.chunk_index
            or mel.buffer is not plan.original_buffer
            or mel.chunk_count != plan.original_chunk_count
            or not np.array_equal(samples, plan.samples)
        ):
            plan.future.cancel()
            return None
        try:
            result = plan.future.result()
        except Exception as exc:
            logger.warning_once(
                "MiniCPM-o prefetched fbank failed (%s); using the original processor", type(exc).__name__
            )
            return None
        self.hits += 1
        if self.hits == 1 or self.hits % 32 == 0:
            logger.info("[duplex-batch-fbank-prefetch] consumed %d units", self.hits)
        return result

    def clear(self):
        for plan in self.pending.values():
            plan.future.cancel()
        self.pending.clear()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Whole-utterance CTC backend for the vLLM transcription router."""

import asyncio
import io
import math
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus

import numpy as np
import torch
from fastapi import Request
from torchaudio.functional import resample
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.exception_handling.error_response import create_error_response
from vllm.entrypoints.speech_to_text.transcription.protocol import (
    TranscriptionRequest,
    TranscriptionResponse,
    TranscriptionUsageAudio,
)
from vllm.logger import init_logger
from vllm.multimodal.media.audio import load_audio

from vllm_omni.model_executor.models.sensevoice import SenseVoiceASR, validate_audio

logger = init_logger(__name__)


def _decode(data: bytes, language: str | None) -> np.ndarray:
    samples, rate = load_audio(
        io.BytesIO(data), sr=None, mono=True, max_duration_s=30, max_decode_bytes=64 * 1024 * 1024
    )
    if rate != 16000:
        if not 8000 <= rate <= 192000 or max(rate, 16000) // math.gcd(int(rate), 16000) > 512:
            raise ValueError("Unsupported sample rate, resample to 16 kHz")
        samples = resample(torch.from_numpy(samples), int(rate), 16000).numpy()
    validate_audio(samples, language)
    return samples


class SenseVoiceServing:
    """Batch requests already queued behind the current encoder pass."""

    def __init__(self, model: SenseVoiceASR, names: list[str], max_batch_size: int):
        if not 1 <= max_batch_size <= 32:
            raise ValueError("SenseVoiceSmall requires --max-num-seqs between 1 and 32")
        self.model = model
        self.names = names
        self.max_batch_size = max_batch_size
        self._pending: OrderedDict[asyncio.Future[str], tuple[np.ndarray, str | None]] = OrderedDict()
        self._runner: asyncio.Task[None] | None = None
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._closed = False
        self._active = 0

    async def create_transcription(
        self, audio_data: bytes, request: TranscriptionRequest, raw_request: Request
    ) -> TranscriptionResponse | ErrorResponse:
        if request.model and request.model not in self.names:
            return create_error_response("Unknown transcription model", "NotFoundError", HTTPStatus.NOT_FOUND)
        if request.stream or request.response_format != "json" or request.timestamp_granularities:
            return create_error_response("SenseVoiceSmall supports non-streaming JSON without timestamps")
        unsupported = request.model_dump(exclude_defaults=True, exclude={"file", "model", "language"})
        if unsupported:
            return create_error_response(f"Unsupported SenseVoiceSmall options: {', '.join(sorted(unsupported))}")
        if self._closed or self._active >= 4 * self.max_batch_size:
            return create_error_response(
                "Transcription unavailable", "ServiceUnavailableError", HTTPStatus.SERVICE_UNAVAILABLE
            )

        decode = asyncio.create_task(asyncio.to_thread(_decode, audio_data, request.language))
        work: asyncio.Task[np.ndarray] | asyncio.Future[str] = decode
        self._active += 1
        try:
            try:
                samples = await asyncio.shield(decode)
            except (ValueError, RuntimeError, OSError):
                return create_error_response("Invalid audio or language for SenseVoiceSmall (25 ms to 30 s)")
            if self._closed:
                return create_error_response(
                    "Transcription stopped", "ServiceUnavailableError", HTTPStatus.SERVICE_UNAVAILABLE
                )
            result: asyncio.Future[str] = asyncio.get_running_loop().create_future()
            self._pending[result] = (samples, request.language)
            work = result
            if self._runner is None or self._runner.done():
                self._runner = asyncio.create_task(self._run_batches())
            try:
                text = await asyncio.shield(result)
            except asyncio.CancelledError:
                if self._pending.pop(result, None) is not None:
                    result.cancel()
                raise
            except RuntimeError:
                return create_error_response(
                    "Transcription failed", "InternalServerError", HTTPStatus.INTERNAL_SERVER_ERROR
                )
            return TranscriptionResponse(
                text=text, usage=TranscriptionUsageAudio(seconds=math.ceil(samples.size / 16000))
            )
        finally:
            if work.done():
                self._release_slot(work)
            else:
                work.add_done_callback(self._release_slot)

    def _release_slot(self, work: asyncio.Task[np.ndarray] | asyncio.Future[str]) -> None:
        self._active -= 1
        if not work.cancelled():
            work.exception()

    async def _run_batches(self) -> None:
        loop = asyncio.get_running_loop()
        while self._pending:
            batch: list[tuple[np.ndarray, str | None, asyncio.Future[str]]] = []
            while self._pending and len(batch) < self.max_batch_size:
                future, (samples, language) = self._pending.popitem(last=False)
                if not future.cancelled():
                    batch.append((samples, language, future))
            if not batch:
                continue
            audio, languages, results = zip(*batch)
            try:
                texts = await loop.run_in_executor(
                    self._executor, self.model.transcribe_batch, list(audio), list(languages)
                )
                if len(texts) != len(results):
                    raise RuntimeError("Unexpected SenseVoiceSmall output count")
            except Exception:
                logger.exception("SenseVoiceSmall inference failed")
                for result in results:
                    if not result.done():
                        result.set_exception(RuntimeError("Transcription failed"))
            else:
                for result, text in zip(results, texts, strict=True):
                    if not result.done():
                        result.set_result(text)

    def shutdown(self) -> None:
        self._closed = True
        while self._pending:
            self._pending.popitem()[0].cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)

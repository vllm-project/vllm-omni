# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional server-side streaming speech recognition for duplex history queries."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from vllm.logger import init_logger


@lru_cache(maxsize=1)
def recognizer():
    import sherpa_onnx

    root = Path(os.environ["VLLM_OMNI_MINICPM_DUPLEX_ASR_DIR"])
    files = {
        name: str(root / f"{name}-epoch-99-avg-1-chunk-16-left-128.int8.onnx")
        for name in ("encoder", "decoder", "joiner")
    }
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(root / "tokens.txt"), num_threads=2, model_type="zipformer2", **files
    )


class OnlineSpeech:
    def __init__(self):
        self.recognizer = recognizer()
        self.stream = self.recognizer.create_stream()
        self.samples = 0

    def advance(self, pcm, rate):
        if rate != 16000:
            raise ValueError(f"Expected 16 kHz question PCM, got {rate}")
        line = np.frombuffer(pcm, dtype="<f4")
        if len(line):
            self.stream.accept_waveform(rate, line)
            self.samples += len(line)
        return self._decode()

    def _decode(self):
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        return self.recognizer.get_result(self.stream).strip()

    def finish(self):
        # Streaming Zipformer needs tail padding to expose its final lookahead.
        # This changes only the recognizer input, never the waveform sent to Thinker.
        self.stream.accept_waveform(16000, np.zeros(8000, dtype=np.float32))
        self.stream.input_finished()
        return self._decode()


_LOG = init_logger("vllm_omni.duplex.ingress_voice")
_WORKERS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="duplex-mic")
_RATE = 16000
_SAMPLE_BYTES = 4
_BATCH_BYTES = _RATE * _SAMPLE_BYTES // 10
_TURN_BYTES = 120 * _RATE * _SAMPLE_BYTES


class IngressVoiceQuery:
    def __init__(self):
        self._speech = None
        self._buffer = bytearray()
        self._pending = None
        self._digest = sha256()
        self._received = 0
        self._valid = True

    def _drain(self, pcm):
        if self._speech is None:
            self._speech = OnlineSpeech()
        self._speech.advance(pcm, _RATE)

    def observe(self, pcm, rate, *, prepare):
        if not self._valid or not pcm:
            return
        if rate != _RATE or len(pcm) % _SAMPLE_BYTES or self._received + len(pcm) > _TURN_BYTES:
            self._valid = False
            self._buffer.clear()
            return
        self._received += len(pcm)
        self._digest.update(pcm)
        self._buffer.extend(pcm)
        if prepare and len(self._buffer) >= _BATCH_BYTES and (self._pending is None or self._pending.done()):
            if self._pending is not None:
                self._pending.result()
            chunk = bytes(self._buffer)
            self._buffer.clear()
            self._pending = _WORKERS.submit(self._drain, chunk)

    def _final(self, pcm):
        self._drain(pcm)
        return self._speech.finish()

    async def finish(self):
        if not self._valid or not self._received:
            return None
        started = perf_counter()
        if self._pending is not None:
            await asyncio.wrap_future(self._pending)
        residual = bytes(self._buffer)
        text = await asyncio.get_running_loop().run_in_executor(_WORKERS, self._final, residual)
        _LOG.debug(
            "Voice ingress final samples=%d residual_samples=%d finalize_ms=%.3f",
            self._received // _SAMPLE_BYTES,
            len(residual) // _SAMPLE_BYTES,
            (perf_counter() - started) * 1000,
        )
        return {
            "text": text,
            "sample_rate": _RATE,
            "pcm_sha256": self._digest.hexdigest(),
        }

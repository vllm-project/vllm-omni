# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stream the first VAD-delimited turn of a WAV to vLLM's Realtime ASR endpoint."""

import asyncio
import json
import math
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pybase64
from websockets.asyncio.client import connect

if TYPE_CHECKING:
    from vllm_omni.engine.duplex.vad import SileroStreamingVAD

RATE = 16_000
FRAME = 512
FRAME_MS = 1000 * FRAME // RATE


async def transcribe(
    wav_path: str | Path,
    ws_url: str,
    model: str,
    detector: "SileroStreamingVAD",
    on_partial: Callable[[str], None],
    on_frame: Callable[[int], None],
    endpoint_ms: int,
    *,
    timeout: float = 30.0,
) -> tuple[str, float, float]:
    """Return final text, the paced audio's last speech time, and the VAD decision time.

    Supply a fresh SileroStreamingVAD per call. Timestamps use time.monotonic().
    Before the independent endpoint, callbacks receive cumulative ASR text and
    the age of each pending pause in audio milliseconds. Leading silence and
    resumed speech both report zero. After the endpoint only the final ASR text
    is returned. timeout bounds each network operation and the wait for done.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    if endpoint_ms <= 0 or endpoint_ms != detector.config.silence_duration_ms:
        raise ValueError("endpoint_ms must match the detector's positive silence_duration_ms")

    endpoint = None
    eof_sent = False

    with wave.open(str(wav_path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (RATE, 1, 2, "NONE"):
            raise ValueError("expected an uncompressed 16 kHz mono PCM16 WAV")
        async with connect(ws_url, open_timeout=timeout, close_timeout=min(3.0, timeout)) as ws:

            async def send(message):
                async with asyncio.timeout(timeout):
                    await ws.send(json.dumps(message))

            async def receive():
                message = json.loads(await ws.recv())
                if message["type"] == "error":
                    raise RuntimeError(f"ASR error: {message.get('error')}")
                return message

            async with asyncio.timeout(timeout):
                if (await receive())["type"] != "session.created":
                    raise RuntimeError("expected session.created")
            await send({"type": "session.update", "model": model})
            await send({"type": "input_audio_buffer.commit", "final": False})

            async def listen():
                text = ""
                while True:
                    message = await receive()
                    if message["type"] == "transcription.delta" and message["delta"]:
                        text += message["delta"]
                        if endpoint is None:
                            on_partial(text)
                    elif message["type"] == "transcription.done":
                        if not eof_sent:
                            raise RuntimeError("ASR finished before the accepted audio EOF")
                        return message["text"]

            async def stream_audio():
                nonlocal endpoint, eof_sent
                start = time.monotonic()
                detector_start_ms = detector.processed_ms
                frames = math.ceil(wav.getnframes() / FRAME) + math.ceil((endpoint_ms + 1000) / FRAME_MS)
                pause_ms = 0
                for index in range(1, frames + 1):
                    chunk = wav.readframes(FRAME)
                    if len(chunk) < 2 * FRAME and wav.tell() < wav.getnframes():
                        raise ValueError("truncated WAV")
                    frame = chunk.ljust(2 * FRAME, b"\0")
                    await asyncio.sleep(max(0, start + index * FRAME_MS / 1000 - time.monotonic()))
                    result = detector.process(np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768)
                    if result.speech_stopped:
                        endpoint = time.monotonic()
                    else:
                        threshold = detector.config.threshold
                        if not result.speech_active or result.speech_probability >= threshold:
                            pause_ms = 0
                        elif pause_ms or result.speech_probability < max(threshold - 0.15, 0.01):
                            pause_ms += FRAME_MS
                        on_frame(pause_ms)
                    await send(
                        {"type": "input_audio_buffer.append", "audio": pybase64.b64encode(frame).decode("ascii")}
                    )
                    if result.speech_stopped:
                        if result.silence_start_ms is None:
                            raise RuntimeError("VAD stopped without a silence boundary")
                        last_speech = start + (result.silence_start_ms - detector_start_ms) / 1000
                        eof_sent = True
                        await send({"type": "input_audio_buffer.commit", "final": True})
                        return last_speech, endpoint
                raise ValueError("no speech endpoint before the WAV and trailing silence ended")

            reader = asyncio.create_task(listen())
            writer = asyncio.create_task(stream_audio())
            try:
                completed, _ = await asyncio.wait((reader, writer), return_when=asyncio.FIRST_COMPLETED)
                if reader in completed:
                    reader.result()
                last_speech, decision = await writer
                text = await asyncio.wait_for(reader, timeout)
                return text, last_speech, decision
            finally:
                for task in (reader, writer):
                    task.cancel()
                await asyncio.gather(reader, writer, return_exceptions=True)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import binascii
import io
import math
import wave
from collections.abc import Callable

import numpy as np
import pybase64 as base64

from vllm_omni.utils.audio_resample import StreamingAudioResampler

alaw2lin: Callable[[bytes, int], bytes] | None
lin2alaw: Callable[[bytes, int], bytes] | None
lin2ulaw: Callable[[bytes, int], bytes] | None
ulaw2lin: Callable[[bytes, int], bytes] | None
try:
    from audioop import alaw2lin as _alaw2lin
    from audioop import lin2alaw as _lin2alaw
    from audioop import lin2ulaw as _lin2ulaw
    from audioop import ulaw2lin as _ulaw2lin

    alaw2lin, lin2alaw, lin2ulaw, ulaw2lin = _alaw2lin, _lin2alaw, _lin2ulaw, _ulaw2lin
except ImportError:  # pragma: no cover - audioop is removed in newer Python.
    alaw2lin = lin2alaw = lin2ulaw = ulaw2lin = None


MIN_INPUT_SAMPLE_RATE_HZ = 8_000
MAX_INPUT_SAMPLE_RATE_HZ = 192_000


def validate_input_sample_rate_hz(sample_rate_hz: object) -> int:
    if (
        isinstance(sample_rate_hz, bool)
        or not isinstance(sample_rate_hz, int | float)
        or (isinstance(sample_rate_hz, float) and not math.isfinite(sample_rate_hz))
    ):
        raise ValueError("sample_rate_hz must be a finite integer")
    rate = int(sample_rate_hz)
    if rate != sample_rate_hz:
        raise ValueError("sample_rate_hz must be an integer")
    if not MIN_INPUT_SAMPLE_RATE_HZ <= rate <= MAX_INPUT_SAMPLE_RATE_HZ:
        raise ValueError(f"sample_rate_hz must be between {MIN_INPUT_SAMPLE_RATE_HZ} and {MAX_INPUT_SAMPLE_RATE_HZ}")
    return rate


def resample_pcm16_mono(raw: bytes, *, source_rate_hz: int, target_rate_hz: int) -> bytes:
    if source_rate_hz <= 0 or target_rate_hz <= 0 or source_rate_hz == target_rate_hz:
        return raw
    samples = np.frombuffer(raw, dtype="<i2")
    rate_gcd = math.gcd(source_rate_hz, target_rate_hz)
    reduced_factor = max(source_rate_hz // rate_gcd, target_rate_hz // rate_gcd)
    if reduced_factor > StreamingAudioResampler.max_polyphase_factor:
        # The FIR size scales with the reduced ratio. Keep unusual client
        # rates bounded while common audio rates use the high-quality path.
        if samples.size <= 1:
            return raw
        target_size = max(1, int(round(samples.size * target_rate_hz / source_rate_hz)))
        source_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=True)
        target_x = np.linspace(0.0, 1.0, num=target_size, endpoint=True)
        resampled = np.interp(target_x, source_x, samples)
        return np.clip(resampled, -32_768, 32_767).astype("<i2").tobytes()
    resampler = StreamingAudioResampler(source_rate_hz, target_rate_hz)
    normalized = samples.astype(np.float32) * np.float32(1.0 / 32768.0)
    resampled = resampler.process(normalized, final=True)
    return np.clip(np.rint(resampled * 32768.0), -32768, 32767).astype("<i2").tobytes()


def decode_g711_ulaw(raw: bytes) -> bytes:
    if ulaw2lin is not None:
        return ulaw2lin(raw, 2)
    data = np.frombuffer(raw, dtype=np.uint8)
    value = np.bitwise_not(data).astype(np.int16)
    sign = value & 0x80
    exponent = (value >> 4) & 0x07
    mantissa = value & 0x0F
    sample = ((mantissa << 3) + 0x84) << exponent
    return np.where(sign != 0, -(sample - 0x84), sample - 0x84).astype("<i2").tobytes()


def decode_g711_alaw(raw: bytes) -> bytes:
    if alaw2lin is not None:
        return alaw2lin(raw, 2)
    data = np.bitwise_xor(np.frombuffer(raw, dtype=np.uint8), 0x55).astype(np.int16)
    sign = data & 0x80
    exponent = (data >> 4) & 0x07
    mantissa = data & 0x0F
    sample = np.where(exponent == 0, (mantissa << 4) + 8, ((mantissa << 4) + 0x108) << (exponent - 1))
    return np.where(sign != 0, sample, -sample).astype("<i2").tobytes()


def encode_g711_ulaw(raw: bytes) -> bytes:
    if lin2ulaw is not None:
        return lin2ulaw(raw, 2)
    pcm = np.clip(np.frombuffer(raw, dtype="<i2").astype(np.int32), -32635, 32635)
    sign = np.where(pcm < 0, 0x80, 0)
    magnitude = np.abs(pcm) + 0x84
    exponent = np.zeros_like(magnitude)
    for exp in range(7):
        exponent = np.where(magnitude > (0xFF << exp), exp + 1, exponent)
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    return (np.bitwise_not(sign | (exponent << 4) | mantissa) & 0xFF).astype(np.uint8).tobytes()


def encode_g711_alaw(raw: bytes) -> bytes:
    if lin2alaw is not None:
        return lin2alaw(raw, 2)
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.int32)
    sign = np.where(pcm >= 0, 0x80, 0x00)
    magnitude = np.abs(pcm)
    exponent = np.zeros_like(magnitude)
    for exp in range(1, 8):
        exponent = np.where(magnitude >= (1 << (exp + 7)), exp, exponent)
    mantissa = np.where(
        exponent == 0,
        (magnitude >> 4) & 0x0F,
        (magnitude >> (exponent + 3)) & 0x0F,
    )
    return ((sign | (exponent << 4) | mantissa) ^ 0x55).astype(np.uint8).tobytes()


def wav_payload_to_pcm16(raw: bytes) -> tuple[bytes | None, int | None]:
    try:
        with wave.open(io.BytesIO(raw), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate_hz = wav_file.getframerate()
            frames = wav_file.readframes(wav_file.getnframes())
        if sample_width != 2:
            return None, sample_rate_hz
        if channels <= 1:
            return frames, sample_rate_hz
        pcm = np.frombuffer(frames, dtype="<i2").reshape(-1, channels)
        mono = np.mean(pcm.astype(np.float32), axis=1)
        return np.clip(mono, -32768, 32767).astype("<i2").tobytes(), sample_rate_hz
    except (EOFError, ValueError, wave.Error):
        return None, None


def encode_float32_mono_wav_base64(
    samples: np.ndarray,
    *,
    sample_rate_hz: int,
) -> str:
    """Package normalized mono float32 samples as a PCM16 WAV data payload."""
    rate = validate_input_sample_rate_hz(sample_rate_hz)
    normalized = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
    pcm16 = np.clip(np.rint(normalized * 32768.0), -32768, 32767).astype("<i2")
    with io.BytesIO() as buffer:
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(rate)
            wav_file.writeframes(pcm16.tobytes())
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def pcm_f32le_payload_to_wav(audio: str, sample_rate_hz: int | float) -> tuple[str, str, int]:
    """Validate raw mono float PCM and wrap it with the shared WAV encoder."""
    rate = validate_input_sample_rate_hz(sample_rate_hz)
    try:
        raw = base64.b64decode(audio.strip(), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("audio payload is not valid base64") from exc
    if not raw or len(raw) % 4:
        raise ValueError("pcm_f32le audio payload must contain complete samples")
    samples = np.frombuffer(raw, dtype="<f4")
    if not np.isfinite(samples).all():
        raise ValueError("pcm_f32le audio payload contains non-finite samples")
    return encode_float32_mono_wav_base64(samples, sample_rate_hz=rate), "wav", rate


#: Formats the session runner must convert even when the sample rate matches.
CONVERTIBLE_INPUT_FORMATS = frozenset({"pcm16", "pcm_s16le", "s16le", "g711_ulaw", "g711_alaw"})


class InputAudioStream:
    """Keep float PCM filter history for one session until commit or clear."""

    def __init__(self) -> None:
        self._resampler: StreamingAudioResampler | None = None

    def needs_flush(self, fmt: str, source_rate: int | float, target_rate: int) -> bool:
        return self._resampler is not None and (
            fmt.lower() != "pcm_f32le"
            or source_rate != self._resampler.source_rate
            or target_rate != self._resampler.target_rate
        )

    def process(self, samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
        if self._resampler is None:
            self._resampler = StreamingAudioResampler(source_rate, target_rate)
        elif (source_rate, target_rate) != (self._resampler.source_rate, self._resampler.target_rate):
            raise ValueError("Cannot change audio sample rate before commit or clear")
        return self._resampler.process(samples, final=False)

    def flush(self) -> str:
        """Return the pending tail as base64 pcm_f32le and begin a fresh stream."""
        if self._resampler is None:
            return ""
        tail = self._resampler.process(np.empty(0, dtype=np.float32), final=True)
        self.reset()
        return base64.b64encode(tail.astype("<f4", copy=False).tobytes()).decode("ascii")

    def reset(self) -> None:
        self._resampler = None


def convert_input_audio_with_rate(
    audio: object,
    fmt: object,
    *,
    sample_rate_hz: int | float | None = None,
    target_sample_rate_hz: int = 16_000,
    stream: InputAudioStream | None = None,
) -> tuple[object, object, int | float | None]:
    pcm, out_fmt, out_rate = convert_input_audio_to_pcm_f32(
        audio, fmt, sample_rate_hz=sample_rate_hz, target_sample_rate_hz=target_sample_rate_hz, stream=stream
    )
    if pcm is None:
        return audio, out_fmt, out_rate
    return base64.b64encode(pcm).decode("ascii"), out_fmt, out_rate


def convert_input_audio_to_pcm_f32(
    audio: object,
    fmt: object,
    *,
    sample_rate_hz: int | float | None = None,
    target_sample_rate_hz: int = 16_000,
    stream: InputAudioStream | None = None,
) -> tuple[bytes | None, object, int | float | None]:
    """:func:`convert_input_audio_with_rate` returning the converted PCM as raw bytes.

    The bytes are little-endian float32 at ``target_sample_rate_hz``. None means
    the audio is left as it came (a format this does not convert, or input it
    cannot decode), with ``fmt`` and the rate as :func:`convert_input_audio_with_rate`
    reports them. A caller that needs the samples skips a base64 round trip.
    """
    if not isinstance(audio, str) or not isinstance(fmt, str):
        return None, fmt, sample_rate_hz
    normalized = fmt.lower()
    if normalized != "pcm_f32le" and normalized not in CONVERTIBLE_INPUT_FORMATS:
        return None, fmt, sample_rate_hz
    if isinstance(sample_rate_hz, int | float):
        sample_rate_hz = validate_input_sample_rate_hz(sample_rate_hz)
    try:
        raw = base64.b64decode(audio.strip(), validate=False)
    except (binascii.Error, ValueError):
        return None, fmt, sample_rate_hz
    if normalized == "pcm_f32le":
        if not raw or len(raw) % 4:
            return None, fmt, sample_rate_hz
        samples = np.frombuffer(raw, dtype="<f4")
        if not np.isfinite(samples).all():
            raise ValueError("pcm_f32le audio payload contains non-finite samples")
        source_rate = int(sample_rate_hz) if sample_rate_hz is not None else target_sample_rate_hz
        if source_rate == target_sample_rate_hz:
            return raw, "pcm_f32le", target_sample_rate_hz
        rate_gcd = math.gcd(source_rate, target_sample_rate_hz)
        if max(source_rate // rate_gcd, target_sample_rate_hz // rate_gcd) > (
            StreamingAudioResampler.max_polyphase_factor
        ):
            target_size = max(1, round(samples.size * target_sample_rate_hz / source_rate))
            samples = np.interp(
                np.linspace(0.0, 1.0, num=target_size),
                np.linspace(0.0, 1.0, num=samples.size),
                samples,
            )
        elif stream is not None:
            samples = stream.process(samples, source_rate, target_sample_rate_hz)
        else:
            samples = StreamingAudioResampler(source_rate, target_sample_rate_hz).process(samples, final=True)
        return np.ascontiguousarray(samples, dtype="<f4").tobytes(), "pcm_f32le", target_sample_rate_hz
    if normalized == "g711_ulaw":
        raw = decode_g711_ulaw(raw)
        sample_rate_hz = sample_rate_hz if isinstance(sample_rate_hz, int | float) else 8_000
    elif normalized == "g711_alaw":
        raw = decode_g711_alaw(raw)
        sample_rate_hz = sample_rate_hz if isinstance(sample_rate_hz, int | float) else 8_000
    elif len(raw) % 2:
        return None, fmt, sample_rate_hz
    if isinstance(sample_rate_hz, int | float) and int(sample_rate_hz) != target_sample_rate_hz:
        raw = resample_pcm16_mono(
            raw,
            source_rate_hz=int(sample_rate_hz),
            target_rate_hz=target_sample_rate_hz,
        )
        sample_rate_hz = target_sample_rate_hz
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return np.ascontiguousarray(pcm, dtype="<f4").tobytes(), "pcm_f32le", sample_rate_hz


def base64_decoded_size(encoded: str) -> int | None:
    """Byte length ``encoded`` decodes to, from its length and padding alone; None if not padded base64.

    For audio this process encoded itself, where decoding only to measure it is waste.
    """
    if len(encoded) % 4:
        return None
    return len(encoded) // 4 * 3 - (2 if encoded.endswith("==") else 1 if encoded.endswith("=") else 0)


def convert_output_audio(
    audio: str,
    *,
    source_fmt: str,
    target_fmt: str,
    source_sample_rate_hz: int | None = None,
    target_sample_rate_hz: int | None = None,
) -> tuple[str, str, int | None]:
    target = target_fmt.lower()
    if target not in {"g711_ulaw", "g711_alaw"}:
        return audio, source_fmt, source_sample_rate_hz
    try:
        raw = base64.b64decode(audio, validate=False)
    except (binascii.Error, ValueError):
        return audio, source_fmt, source_sample_rate_hz
    source = source_fmt.lower()
    if source == "wav":
        pcm_raw, wav_rate = wav_payload_to_pcm16(raw)
        if pcm_raw is None:
            return audio, source_fmt, source_sample_rate_hz
        raw = pcm_raw
        source_sample_rate_hz = source_sample_rate_hz or wav_rate
    elif source not in {"pcm", "pcm16", "pcm_s16le", "s16le"} or len(raw) % 2:
        return audio, source_fmt, source_sample_rate_hz
    target_rate = target_sample_rate_hz or 8_000
    if source_sample_rate_hz is not None:
        raw = resample_pcm16_mono(raw, source_rate_hz=source_sample_rate_hz, target_rate_hz=target_rate)
    encoded = encode_g711_ulaw(raw) if target == "g711_ulaw" else encode_g711_alaw(raw)
    return base64.b64encode(encoded).decode("ascii"), target, target_rate

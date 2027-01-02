# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import base64
import binascii
import copy
import io
import math
import wave
from collections.abc import Callable
from functools import lru_cache

import numpy as np

from vllm_omni.utils.audio_resample import StreamingAudioResampler

_G711Codec = Callable[[bytes, int], bytes]

try:
    import audioop

    alaw2lin: _G711Codec | None = audioop.alaw2lin
    lin2alaw: _G711Codec | None = audioop.lin2alaw
    lin2ulaw: _G711Codec | None = audioop.lin2ulaw
    ulaw2lin: _G711Codec | None = audioop.ulaw2lin
except (ImportError, AttributeError):  # pragma: no cover - audioop was removed in Python 3.13.
    alaw2lin = lin2alaw = lin2ulaw = ulaw2lin = None


MIN_INPUT_SAMPLE_RATE_HZ = 8_000
MAX_INPUT_SAMPLE_RATE_HZ = 192_000
G711_RATE_HZ = 8_000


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


def _use_polyphase(source_rate: int, target_rate: int) -> bool:
    reduced_factor = max(source_rate, target_rate) // math.gcd(source_rate, target_rate)
    return reduced_factor <= StreamingAudioResampler.max_polyphase_factor


class _LinearResampler:
    """Bounded interpolation for PCM16 ratios too large for the FIR."""

    lookahead_samples = 1

    def __init__(self, source_rate: int, target_rate: int) -> None:
        self.source_rate = source_rate
        self.target_rate = target_rate
        self._phase = 0
        self._last = 0.0

    def process(self, samples: np.ndarray, *, final: bool) -> np.ndarray:
        # Measure positions in 1/target_rate of an input sample. Keep the last
        # sample until its right neighbor arrives, or hold it at end of stream.
        length = samples.size * self.target_rate
        stop = length if final else length - self.target_rate
        positions = np.arange(self._phase, stop, self.source_rate, dtype=np.int64)
        self._phase += positions.size * self.source_rate - length
        values = np.concatenate(([self._last], samples))
        self._last = values[-1]
        return np.interp(positions, np.arange(-1, samples.size) * self.target_rate, values)


def _streaming_resampler(source_rate: int, target_rate: int) -> StreamingAudioResampler | _LinearResampler:
    if _use_polyphase(source_rate, target_rate):
        return StreamingAudioResampler(source_rate, target_rate)
    return _LinearResampler(source_rate, target_rate)


@lru_cache(maxsize=16)
def _silent_start(source_rate: int, target_rate: int) -> StreamingAudioResampler | _LinearResampler:
    """A resampler that has taken its look-ahead as silence, to be copied by each stream that starts."""
    resampler = _streaming_resampler(source_rate, target_rate)
    resampler.process(np.zeros(resampler.lookahead_samples, dtype=np.float32), final=False)
    return resampler


def _process_pcm16(raw: bytes, resampler: StreamingAudioResampler | _LinearResampler, *, final: bool) -> bytes:
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) * np.float32(1.0 / 32768.0)
    output = resampler.process(samples, final=final)
    return np.clip(np.rint(output * 32768.0), -32768, 32767).astype("<i2").tobytes()


class PCM16OutputStream:
    """Resample one response's PCM16 samples before encoding them for the wire."""

    def __init__(self) -> None:
        self.resampler: StreamingAudioResampler | _LinearResampler | None = None
        self.target_fmt = "pcm16"

    def needs_flush(self, source_fmt: str, source_rate: int | None, target_fmt: str, target_rate: int | None) -> bool:
        if self.resampler is None:
            return False
        if target_fmt in {"g711_ulaw", "g711_alaw"}:
            target_rate = target_rate or G711_RATE_HZ
        if target_fmt != self.target_fmt or target_rate != self.resampler.target_rate:
            return True
        if source_fmt == "wav" and target_fmt in {"g711_ulaw", "g711_alaw"}:
            # The source rate is resolved from the WAV header during conversion.
            return False
        return source_fmt != "pcm16" or source_rate != self.resampler.source_rate

    def process(self, raw: bytes, source_rate: int, target_rate: int, *, final: bool) -> bytes:
        resampler = self.resampler
        # A new WAV header can change the input rate without changing the output codec.
        prefix = b""
        if resampler is not None and resampler.source_rate != source_rate:
            prefix = _process_pcm16(b"", resampler, final=True)
            resampler = self.resampler = None
        if source_rate == target_rate:
            return prefix + raw
        if resampler is None:
            resampler = _streaming_resampler(source_rate, target_rate)
        self.resampler = None if final else resampler
        return prefix + _process_pcm16(raw, resampler, final=final)

    def flush(self) -> str:
        resampler, self.resampler = self.resampler, None
        if resampler is None:
            return ""
        tail = _process_pcm16(b"", resampler, final=True)
        return _encode_output_audio(tail, self.target_fmt)


class PCM16InputStream:
    """Resample a session's PCM16 input as one continuous stream.

    Filter state carries over from one append to the next, so the output does
    not depend on where the client splits its audio. The stream starts with as
    much silence as the filter looks ahead. Each append then yields its full
    duration at once, at most 1.25 ms late, instead of holding its end back
    until the next append.

    Audio that the session accepts moves the stream on, and so does audio that
    it hears but does not buffer, such as silence. An append that it refuses
    leaves no trace: the next one continues the last accepted one.

    ``carried_samples`` is how many samples at the start of the last result can
    still hold the append before it. A check of one append's own audio skips them.
    """

    def __init__(self) -> None:
        self._accepted: StreamingAudioResampler | _LinearResampler | None = None
        self._latest: StreamingAudioResampler | _LinearResampler | None = None
        self.carried_samples = 0

    def process(self, raw: bytes, *, source_rate_hz: int, target_rate_hz: int) -> bytes:
        """Return one append at ``target_rate_hz``.

        An append shorter than one output sample still yields one, because a
        session refuses an append without audio.
        """
        if source_rate_hz == target_rate_hz:
            self.skip()
            return raw
        previous = self._accepted
        if previous is not None and (previous.source_rate, previous.target_rate) == (source_rate_hz, target_rate_hz):
            self.carried_samples = math.ceil(2 * previous.lookahead_samples * target_rate_hz / source_rate_hz)
        else:
            previous = _silent_start(source_rate_hz, target_rate_hz)
            self.carried_samples = 0
        self._latest = resampler = copy.copy(previous)
        return _process_pcm16(raw, resampler, final=False) or raw[:2]

    def skip(self) -> None:
        """Take an append that needs no resampling. Once accepted, it ends the stream."""
        self._latest = None
        self.carried_samples = 0

    def fork(self) -> PCM16InputStream:
        """Return a copy that another thread can process the next append with."""
        return copy.copy(self)

    def take(self, fork: PCM16InputStream) -> None:
        """Take over the append that ``fork`` processed."""
        self._latest = fork._latest
        self.carried_samples = fork.carried_samples

    def accept(self, *, complete: bool = True) -> None:
        """Let the next append continue the last one, or start over if its end was not accepted."""
        self._accepted = self._latest if complete else None

    def reset(self) -> None:
        """Start over: the next append continues no audio accepted so far.

        An append that is still being handled is not part of that audio. Once
        it is accepted, the next one continues it.
        """
        self._accepted = None


def resample_pcm16_mono(raw: bytes, *, source_rate_hz: int, target_rate_hz: int) -> bytes:
    """Resample one complete clip. Appends of a stream go through :class:`PCM16InputStream`."""
    if source_rate_hz <= 0 or target_rate_hz <= 0 or source_rate_hz == target_rate_hz:
        return raw
    if not _use_polyphase(source_rate_hz, target_rate_hz):
        # The FIR size scales with the reduced ratio. Keep unusual client
        # rates bounded while common audio rates use the high-quality path.
        samples = np.frombuffer(raw, dtype="<i2")
        if samples.size <= 1:
            return raw
        target_size = max(1, int(round(samples.size * target_rate_hz / source_rate_hz)))
        source_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=True)
        target_x = np.linspace(0.0, 1.0, num=target_size, endpoint=True)
        resampled = np.interp(target_x, source_x, samples)
        return np.clip(resampled, -32_768, 32_767).astype("<i2").tobytes()
    return _process_pcm16(raw, StreamingAudioResampler(source_rate_hz, target_rate_hz), final=True)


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
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.int32) >> 2
    sign = np.where(pcm < 0, 0x80, 0)
    magnitude = np.abs(pcm) + 0x21
    exponent = np.zeros_like(magnitude)
    for exp in range(7):
        exponent = np.where(magnitude > (1 << (6 + exp)) - 1, exp + 1, exponent)
    mantissa = (magnitude >> (exponent + 1)) & 0x0F
    encoded = np.bitwise_not(sign | (exponent << 4) | mantissa) & 0xFF
    return np.where(magnitude > 8191, np.where(pcm < 0, 0x00, 0x80), encoded).astype(np.uint8).tobytes()


def encode_g711_alaw(raw: bytes) -> bytes:
    if lin2alaw is not None:
        return lin2alaw(raw, 2)
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.int32)
    sign = np.where(pcm >= 0, 0x80, 0x00)
    magnitude = np.where(pcm < 0, -pcm - 1, pcm)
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


#: Input formats :func:`convert_input_audio_to_pcm_f32` decodes; anything else passes through unchanged.
CONVERTIBLE_INPUT_FORMATS = frozenset({"pcm16", "pcm_s16le", "s16le", "g711_ulaw", "g711_alaw"})


def convert_input_audio_with_rate(
    audio: object,
    fmt: object,
    *,
    sample_rate_hz: int | float | None = None,
    target_sample_rate_hz: int = 16_000,
    stream: PCM16InputStream | None = None,
) -> tuple[object, object, int | float | None]:
    """Convert ``audio``, base64 or already unpacked bytes, and return it in the same form."""
    pcm, out_fmt, out_rate = convert_input_audio_to_pcm_f32(
        audio, fmt, sample_rate_hz=sample_rate_hz, target_sample_rate_hz=target_sample_rate_hz, stream=stream
    )
    if pcm is None:
        return audio, out_fmt, out_rate
    if isinstance(audio, bytes):
        return pcm, out_fmt, out_rate
    return base64.b64encode(pcm).decode("ascii"), out_fmt, out_rate


def convert_input_audio_to_pcm_f32(
    audio: object,
    fmt: object,
    *,
    sample_rate_hz: int | float | None = None,
    target_sample_rate_hz: int = 16_000,
    resample: bool = True,
    stream: PCM16InputStream | None = None,
) -> tuple[bytes | None, object, int | float | None]:
    """:func:`convert_input_audio_with_rate` returning the converted PCM as raw bytes.

    The bytes are little-endian float32 at ``target_sample_rate_hz``. None means
    the audio is left as it came (a format this does not convert, or input it
    cannot decode), with ``fmt`` and the rate as :func:`convert_input_audio_with_rate`
    reports them. A caller that needs the samples skips a base64 round trip.

    ``stream`` resamples the audio as the continuation of its last accepted
    append; without it the audio is one complete clip. With ``resample=False``
    audio at another rate comes back as ``pcm16`` at that rate.
    """
    if not isinstance(audio, str | bytes) or not isinstance(fmt, str):
        return None, fmt, sample_rate_hz
    normalized = fmt.lower()
    if normalized not in CONVERTIBLE_INPUT_FORMATS:
        return None, fmt, sample_rate_hz
    if isinstance(sample_rate_hz, int | float):
        sample_rate_hz = validate_input_sample_rate_hz(sample_rate_hz)
    try:
        raw = audio if isinstance(audio, bytes) else base64.b64decode(audio.strip(), validate=False)
    except (binascii.Error, ValueError):
        return None, fmt, sample_rate_hz
    if normalized == "g711_ulaw":
        raw = decode_g711_ulaw(raw)
        sample_rate_hz = sample_rate_hz if isinstance(sample_rate_hz, int | float) else G711_RATE_HZ
    elif normalized == "g711_alaw":
        raw = decode_g711_alaw(raw)
        sample_rate_hz = sample_rate_hz if isinstance(sample_rate_hz, int | float) else G711_RATE_HZ
    elif len(raw) % 2:
        return None, fmt, sample_rate_hz
    if isinstance(sample_rate_hz, int | float):
        if not resample and int(sample_rate_hz) != target_sample_rate_hz:
            return raw, "pcm16", int(sample_rate_hz)
        convert = resample_pcm16_mono if stream is None else stream.process
        raw = convert(raw, source_rate_hz=int(sample_rate_hz), target_rate_hz=target_sample_rate_hz)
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


def _encode_output_audio(raw: bytes, target: str) -> str:
    if target == "g711_ulaw":
        raw = encode_g711_ulaw(raw)
    elif target == "g711_alaw":
        raw = encode_g711_alaw(raw)
    return base64.b64encode(raw).decode("ascii")


def convert_output_audio(
    audio: str,
    *,
    source_fmt: str,
    target_fmt: str,
    source_sample_rate_hz: int | None = None,
    target_sample_rate_hz: int | None = None,
    pcm16_stream: PCM16OutputStream | None = None,
    final: bool = False,
) -> tuple[str, str, int | None]:
    target = target_fmt.lower()
    source = source_fmt.lower()
    source_is_pcm16 = source in {"pcm", "pcm16", "pcm_s16le", "s16le"}
    resample_pcm16 = (
        target == "pcm16"
        and source_is_pcm16
        and (source_sample_rate_hz or 0) > 0
        and (target_sample_rate_hz or 0) > 0
        and source_sample_rate_hz != target_sample_rate_hz
    )
    if not resample_pcm16 and target not in {"g711_ulaw", "g711_alaw"}:
        return audio, source_fmt, source_sample_rate_hz
    try:
        raw = base64.b64decode(audio, validate=False)
    except (binascii.Error, ValueError):
        return audio, source_fmt, source_sample_rate_hz
    if source == "wav":
        pcm_raw, wav_rate = wav_payload_to_pcm16(raw)
        if pcm_raw is None:
            return audio, source_fmt, source_sample_rate_hz
        raw = pcm_raw
        source_sample_rate_hz = source_sample_rate_hz or wav_rate
    elif not source_is_pcm16 or len(raw) % 2:
        return audio, source_fmt, source_sample_rate_hz
    target_rate = target_sample_rate_hz or G711_RATE_HZ
    if source_sample_rate_hz is not None and source_sample_rate_hz > 0 and target_rate > 0:
        stream = pcm16_stream or PCM16OutputStream()
        stream.target_fmt = target
        raw = stream.process(raw, source_sample_rate_hz, target_rate, final=pcm16_stream is None or final)
    return _encode_output_audio(raw, target), target, target_rate

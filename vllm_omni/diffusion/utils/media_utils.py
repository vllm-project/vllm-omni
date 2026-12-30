# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Video/audio muxing utilities using PyAV (no ffmpeg binary dependency)."""

from __future__ import annotations

import io
import queue
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, wait
from fractions import Fraction
from typing import Any, NamedTuple, cast

import av
import numpy as np
from vllm.logger import init_logger

logger = init_logger(__name__)

_CHUNKED_MP4_DONE = object()
_FFMPEG_VIDEO_CODEC_OPTIONS = frozenset({"threads"})
_FFMPEG_ENCODE_TIMEOUT_SECONDS = 300
_FFMPEG_TERMINATE_GRACE_SECONDS = 5


class _QueuedChunk(NamedTuple):
    """One queued chunk plus the callback that returns its buffer to its owner."""

    frames: np.ndarray
    on_consumed: Callable[[], None] | None


def _release_chunk(on_consumed: Callable[[], None] | None) -> None:
    """Hand a chunk's buffer back, never letting the callback wedge the worker."""
    if on_consumed is None:
        return
    try:
        on_consumed()
    except BaseException:  # noqa: BLE001
        logger.exception("Chunked MP4 encoder failed to release a consumed chunk")


def normalize_preencode_batch_frames(value: Any) -> int:
    """Validate the request's MP4 transfer/encoding batch threshold."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("preencode_batch_frames must be a positive integer")
    return value


def normalize_video_codec_options(value: Any) -> dict[str, str] | None:
    """Coerce a request's ``video_codec_options`` into PyAV's str->str contract.

    The value reaches a worker straight from ``extra_params``, so reject a
    non-mapping here rather than letting it fail inside the encoder after the
    decode has already run.
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("video_codec_options must be a JSON object of encoder option names to values")
    return {str(key): str(item) for key, item in value.items()}


def _validate_video_chunk(chunk: np.ndarray, *, width: int, height: int) -> None:
    """Validate a ``(T, H, W, 3)`` uint8 RGB chunk against a session's frame size."""
    if chunk.ndim != 4 or chunk.shape[-1] != 3:
        raise ValueError("video chunk must have shape (T, H, W, 3)")
    if chunk.dtype != np.uint8:
        raise ValueError("video chunk must have dtype uint8")
    if chunk.shape[1] != height or chunk.shape[2] != width:
        raise ValueError("video chunks in a session must use a consistent frame size")


class ChunkedMP4Encoder:
    """Encode temporal video chunks while the producer is still decoding.

    A bounded queue and one muxing worker provide ordered backpressure. What
    that bounds is pending raw-frame memory: at most ``max_pending`` chunks wait
    to be encoded, so the bound is in chunks rather than bytes and a taller
    frame or a longer chunk raises it. The muxed container is not bounded -- it
    accumulates in memory and grows with output duration. Chunks use the same
    ``(T, H, W, 3)`` uint8 contract as :func:`mux_video_audio_bytes`.
    """

    def __init__(
        self,
        *,
        width: int,
        height: int,
        fps: float,
        audio_waveform: np.ndarray | None = None,
        audio_sample_rate: int | None = None,
        max_pending: int = 2,
        video_codec: str = "h264",
        audio_codec: str = "aac",
        crf: str = "18",
        video_codec_options: dict[str, str] | None = None,
    ) -> None:
        if max_pending <= 0:
            raise ValueError("max_pending must be positive")
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        self.width = int(width)
        self.height = int(height)
        self._queue: queue.Queue[object] = queue.Queue(maxsize=max_pending)
        self._result: bytes | None = None
        self.frame_count = 0
        self._error: BaseException | None = None
        self._closed = False
        self._aborted = False
        self._input_done = False
        self._state_lock = threading.Lock()

        def run() -> None:
            frames = self._frames()
            try:
                self._result = mux_av_video_audio_bytes(
                    frames,
                    width=self.width,
                    height=self.height,
                    audio_waveform=audio_waveform,
                    fps=fps,
                    audio_sample_rate=audio_sample_rate,
                    video_codec=video_codec,
                    audio_codec=audio_codec,
                    crf=crf,
                    video_codec_options=video_codec_options,
                    encode_audio_first=True,
                )
            except BaseException as exc:
                self._error = exc
                # Closing is what runs the generator's cleanup and releases the
                # chunk it was mid-way through. Waiting for collection would
                # never get there: the traceback just stored on this encoder
                # keeps the abandoned generator alive for the process's life.
                frames.close()
                self._drain_until_done()

        self._thread = threading.Thread(target=run, name="chunked-mp4", daemon=True)
        self._thread.start()

    def _drain_until_done(self) -> None:
        # A flush/mux failure can occur after _frames consumed the sentinel.
        if self._input_done:
            return
        while True:
            entry = self._queue.get()
            if entry is _CHUNKED_MP4_DONE:
                return
            _release_chunk(cast(_QueuedChunk, entry).on_consumed)

    def _frames(self):
        while True:
            entry = self._queue.get()
            if entry is _CHUNKED_MP4_DONE:
                self._input_done = True
                return
            assert isinstance(entry, _QueuedChunk)
            try:
                for frame_data in entry.frames:
                    yield av.VideoFrame.from_ndarray(frame_data, format="rgb24")
                    self.frame_count += 1
            finally:
                # Also runs when the muxer raises part-way through this chunk
                # and abandons the generator, so a lent buffer is never
                # stranded in the encoder.
                _release_chunk(entry.on_consumed)

    def _validate_chunk(self, chunk: np.ndarray) -> None:
        _validate_video_chunk(chunk, width=self.width, height=self.height)

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            raise self._error
        if self._closed:
            raise RuntimeError("ChunkedMP4Encoder is already closed")

    def push(self, chunk: np.ndarray, *, on_consumed: Callable[[], None] | None = None) -> None:
        """Queue a chunk; asynchronous failures surface here or at finish().

        ``on_consumed`` fires exactly once after this encoder has read
        ``chunk``, including when the chunk is discarded by an abort or by a
        failed encode. Ownership transfers on call: whether this returns or
        raises, the callback is this encoder's responsibility, so a caller
        lending a pooled host buffer never compensates on the error path.
        """
        try:
            self._validate_chunk(chunk)
            self._raise_if_failed()
        except BaseException:
            _release_chunk(on_consumed)
            raise
        self._queue.put(_QueuedChunk(chunk, on_consumed))
        self._raise_if_failed()

    def _send_done(self) -> None:
        self._queue.put(_CHUNKED_MP4_DONE)

    def finish(self) -> bytes:
        """Flush the muxer and return complete progressive MP4 bytes."""
        with self._state_lock:
            if not self._closed:
                self._closed = True
                self._send_done()
        self._thread.join()
        if self._error is not None:
            raise self._error
        if self._aborted:
            raise RuntimeError("ChunkedMP4Encoder was aborted")
        assert self._result is not None
        return self._result

    def abort(self) -> None:
        """Discard pending chunks and join the worker after cancellation.

        Any chunk already being encoded must finish before the worker exits.
        """
        with self._state_lock:
            if not self._closed:
                self._closed = True
                self._aborted = True
                while True:
                    try:
                        entry = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if entry is not _CHUNKED_MP4_DONE:
                        _release_chunk(cast(_QueuedChunk, entry).on_consumed)
                self._send_done()
        self._thread.join()

    close = finish

    def __enter__(self) -> ChunkedMP4Encoder:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.finish()
        else:
            self.abort()


_MUX_CLOCK_HZ = 90_000
_AAC_FRAME_SAMPLES = 1024


class FragmentedMP4Muxer:
    """Incrementally mux video frames (and optionally audio) into one fragmented MP4 byte stream.

    The audio track is declared at construction (``audio_sample_rate`` and
    ``audio_channels``) because the ``moov`` header is written with the first
    fragment; audio samples are then appended chunk by chunk with
    :meth:`mux_audio_samples`, each chunk continuing the previous one on the
    audio timeline. AAC frames are 1024 samples, so the encoder buffers the
    remainder of a chunk internally and emits it with the next chunk or on
    ``close``. A/V fragmentation uses a 100 ms duration threshold. The muxer also
    retains the last incomplete fragment, so each method returns newly emitted
    bytes rather than a complete encoding of that method's input chunk.
    """

    def __init__(
        self,
        *,
        width: int,
        height: int,
        fps: float = 25.0,
        video_codec: str = "h264",
        crf: str = "18",
        video_codec_options: dict[str, str] | None = None,
        audio_sample_rate: int | None = None,
        audio_channels: int = 2,
        audio_codec: str = "aac",
    ) -> None:
        self._buf = io.BytesIO()
        self._closed = False
        muxer_options = {"movflags": "+frag_every_frame+empty_moov+default_base_moof"}
        if audio_sample_rate is not None:
            # Short A/V fragments avoid duplicate AAC timestamps from per-frame cuts.
            muxer_options = {"movflags": "+empty_moov+delay_moov+default_base_moof", "frag_duration": "100000"}
        self._container = av.open(
            self._buf,
            mode="w",
            format="mp4",
            options=muxer_options,
        )

        self._stream: av.VideoStream = cast(
            av.VideoStream,
            self._container.add_stream(video_codec, rate=Fraction(fps).limit_denominator(10000)),
        )
        self._stream.width = width
        self._stream.height = height
        self._stream.pix_fmt = "yuv420p"
        # Explicit frame timestamps on a 90 kHz clock. With an audio track the
        # encoder cannot infer them: the AAC priming delay would otherwise make
        # the muxer shift timestamps mid-stream (the first fragment is already
        # written), which produced duplicated video timestamps.
        self._video_time_base = Fraction(1, _MUX_CLOCK_HZ)
        self._stream.time_base = self._video_time_base
        try:
            self._stream.codec_context.time_base = self._video_time_base
        except AttributeError:
            pass
        self._ticks_per_frame = Fraction(_MUX_CLOCK_HZ) / Fraction(fps)
        self._video_frames_written = 0

        options: dict[str, object] = {"crf": str(crf)}
        if video_codec_options:
            options.update(video_codec_options)
        self._stream.options = options

        try:
            self._stream.codec_context.max_b_frames = 0
        except AttributeError:
            pass

        self._audio_stream: av.AudioStream | None = None
        self._audio_sample_rate = 0
        self._audio_layout = "stereo"
        self._audio_samples_written = 0
        if audio_sample_rate is not None:
            if audio_sample_rate <= 0:
                raise ValueError("audio_sample_rate must be positive")
            if audio_channels not in (1, 2):
                raise ValueError("audio_channels must be 1 or 2")
            self._audio_sample_rate = int(audio_sample_rate)
            self._audio_layout = "stereo" if audio_channels == 2 else "mono"
            self._audio_stream = cast(
                av.AudioStream,
                self._container.add_stream(audio_codec, rate=self._audio_sample_rate),
            )
            self._audio_stream.layout = self._audio_layout
            self._audio_stream.time_base = Fraction(1, self._audio_sample_rate)
            # delay_moov lets FFmpeg record AAC priming in an edit list after
            # seeing the first packets. Keep every generated input sample.

    @property
    def has_audio(self) -> bool:
        return self._audio_stream is not None

    @property
    def audio_sample_rate(self) -> int | None:
        return self._audio_sample_rate if self.has_audio else None

    def mux_video_frames(self, video_frames: np.ndarray) -> bytes:
        """Mux a batch of ``uint8`` RGB frames and return newly written MP4 bytes."""
        if self._closed:
            raise RuntimeError("Cannot mux frames after FragmentedMP4Muxer.close().")
        _validate_video_chunk(video_frames, width=self._stream.width, height=self._stream.height)

        for frame_data in video_frames:
            frame = av.VideoFrame.from_ndarray(frame_data, format="rgb24")
            frame.pts = int(round(self._video_frames_written * self._ticks_per_frame))
            frame.time_base = self._video_time_base
            self._video_frames_written += 1
            for packet in self._stream.encode(frame):
                self._container.mux(packet)
        return self._read_new_bytes()

    def mux_audio_samples(self, samples: np.ndarray) -> bytes:
        """Append float32 audio samples ``(N, C)`` or ``(C, N)`` and return newly written bytes."""
        if self._closed:
            raise RuntimeError("Cannot mux audio after FragmentedMP4Muxer.close().")
        if self._audio_stream is None:
            raise RuntimeError("This muxer was created without an audio track.")
        planar = np.asarray(samples, dtype=np.float32)
        if planar.ndim == 1:
            planar = planar.reshape(1, -1)
        elif planar.ndim == 2 and planar.shape[0] > planar.shape[1]:
            planar = planar.T
        planar = np.ascontiguousarray(planar)
        channels = 2 if self._audio_layout == "stereo" else 1
        if planar.shape[0] == 1 and channels == 2:
            planar = np.ascontiguousarray(np.repeat(planar, 2, axis=0))
        if planar.shape[0] != channels:
            raise ValueError(f"audio chunk has {planar.shape[0]} channels; the session uses {channels}")
        if planar.shape[1] == 0:
            return b""
        frame = av.AudioFrame.from_ndarray(planar, format="fltp", layout=self._audio_layout)
        frame.sample_rate = self._audio_sample_rate
        frame.pts = self._audio_samples_written
        frame.time_base = Fraction(1, self._audio_sample_rate)
        self._audio_samples_written += int(planar.shape[1])
        for packet in self._audio_stream.encode(frame):
            self._container.mux(packet)
        return self._read_new_bytes()

    def close(self) -> bytes:
        """Flush delayed encoder packets, close the container, and return final bytes."""
        if self._closed:
            return b""
        tail = b""
        if self._audio_stream is not None and self._audio_samples_written:
            # The mov muxer mistimes the final video fragment unless the audio
            # track outlasts the video track, so pad the audio with silence to
            # one AAC frame past the last video frame.
            video_end = Fraction(self._video_frames_written) * self._ticks_per_frame / _MUX_CLOCK_HZ
            audio_end = Fraction(self._audio_samples_written, self._audio_sample_rate)
            missing = int(round((video_end - audio_end) * self._audio_sample_rate)) + _AAC_FRAME_SAMPLES
            if missing > 0:
                channels = 2 if self._audio_layout == "stereo" else 1
                tail = self.mux_audio_samples(np.zeros((channels, missing), dtype=np.float32))
        for packet in self._stream.encode():
            self._container.mux(packet)
        if self._audio_stream is not None:
            for packet in self._audio_stream.encode():
                self._container.mux(packet)
        self._container.close()
        self._closed = True
        return tail + self._read_new_bytes()

    def _read_new_bytes(self) -> bytes:
        """Return newly muxed bytes in the current video container,
        then clear the buffer to prepare for the next chunk."""
        chunk = self._buf.getvalue()
        self._buf.seek(0)
        self._buf.truncate()
        return chunk


def count_mp4_frames(video_bytes: bytes) -> int | None:
    """Read an MP4's frame count from its sample table, without decoding it."""
    if not video_bytes:
        return None
    try:
        with cast(Any, av.open(io.BytesIO(video_bytes), format="mp4")) as container:
            frames = int(container.streams.video[0].frames)
    except Exception:
        return None
    return frames or None


def finalize_streaming_video_bytes(
    video_bytes: bytes,
    *,
    input_format: str,
    fps: float = 25.0,
    video_codec_options: dict[str, str] | None = None,
) -> bytes:
    """Convert streamed video bytes into a progressive MP4 for local playback."""
    if not video_bytes:
        return video_bytes

    normalized_format = input_format.lower()
    if normalized_format == "m4s":
        demux_format = "mp4"
    else:
        raise ValueError(f"Unsupported streaming video format: {input_format}")

    try:
        with cast(Any, av.open(io.BytesIO(video_bytes), format=demux_format)) as container:
            if container.streams.audio:
                # Preserve both compressed tracks and their timestamps when saving.
                playback_buffer = io.BytesIO()
                media_streams = [stream for stream in container.streams if stream.type in ("video", "audio")]
                with cast(Any, av.open(playback_buffer, mode="w", format="mp4")) as output:
                    output_streams = {stream.index: output.add_stream_from_template(stream) for stream in media_streams}
                    for packet in container.demux(*media_streams):
                        if packet.dts is None:
                            continue
                        packet.stream = output_streams[packet.stream.index]
                        output.mux(packet)
                return playback_buffer.getvalue()
            stream = container.streams.video[0]
            frame_arrays = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
    except Exception:
        # Saving is best-effort; retain the received stream on media errors.
        return video_bytes

    if not frame_arrays:
        return video_bytes

    frames_u8 = np.ascontiguousarray(np.stack(frame_arrays, axis=0), dtype=np.uint8)
    return mux_video_audio_bytes(
        frames_u8,
        None,
        fps=float(fps),
        video_codec_options=video_codec_options,
    )


def mux_video_audio_bytes(
    video_frames: np.ndarray,
    audio_waveform: np.ndarray | None = None,
    *,
    fps: float = 25.0,
    audio_sample_rate: int = 44100,
    video_codec: str | None = None,
    audio_codec: str = "aac",
    crf: str = "18",
    video_codec_options: dict[str, str] | None = None,
    backend: str = "pyav",
) -> bytes:
    """Mux video frames and optional audio waveform into MP4 bytes.

    Args:
        video_frames: uint8 array of shape ``(T, H, W, 3)`` (RGB).
        audio_waveform: float32 array – mono ``(N,)`` or ``(N, C)`` / ``(C, N)``.
        fps: Video frame rate.
        audio_sample_rate: Audio sample rate in Hz.
        video_codec: Video codec name.
        audio_codec: Audio codec name.
        crf: Constant rate factor for the video encoder.

    Returns:
        Raw MP4 bytes ready to be written to disk or streamed.
    """
    if backend == "ffmpeg":
        return mux_video_audio_ffmpeg_bytes(
            video_frames,
            audio_waveform,
            fps=fps,
            audio_sample_rate=audio_sample_rate,
            video_codec=video_codec or "mpeg4",
            audio_codec=audio_codec,
            crf=crf,
            video_codec_options=video_codec_options,
        )
    if backend != "pyav":
        raise ValueError(f"Unsupported video encoder backend: {backend}")
    video_codec = video_codec or "h264"

    buf = io.BytesIO()
    container = av.open(buf, mode="w", format="mp4")

    v_stream = cast(av.VideoStream, container.add_stream(video_codec, rate=Fraction(fps).limit_denominator(10000)))
    v_stream.width = video_frames.shape[2]
    v_stream.height = video_frames.shape[1]
    v_stream.pix_fmt = "yuv420p"

    options: dict[str, object] = {"crf": str(crf)}
    if video_codec_options:
        options.update(video_codec_options)
    v_stream.options = options

    a_stream: av.AudioStream | None = None
    samples: np.ndarray | None = None
    layout: str | None = None
    if audio_waveform is not None:
        samples = audio_waveform.astype(np.float32)
        if samples.ndim == 1:
            samples = samples.reshape(1, -1)
        elif samples.ndim == 2 and samples.shape[0] > samples.shape[1]:
            samples = np.ascontiguousarray(samples.T)
        num_channels = samples.shape[0]
        layout = "stereo" if num_channels >= 2 else "mono"
        a_stream = cast(av.AudioStream, container.add_stream(audio_codec, rate=audio_sample_rate))
        a_stream.layout = layout

    for frame_data in video_frames:
        frame = av.VideoFrame.from_ndarray(frame_data, format="rgb24")
        for packet in v_stream.encode(frame):
            container.mux(packet)
    for packet in v_stream.encode():
        container.mux(packet)

    if a_stream is not None and audio_waveform is not None:
        if samples is None or layout is None:
            raise ValueError("Audio samples were not prepared for muxing.")
        audio_frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout=layout)
        audio_frame.sample_rate = audio_sample_rate
        # AAC has a one-frame encoder delay. Mark the input waveform as
        # starting at t=0 so the MP4 muxer writes the corresponding negative
        # priming timestamp instead of exposing the delay as leading silence.
        audio_frame.pts = 0
        audio_frame.time_base = Fraction(1, audio_sample_rate)
        for packet in a_stream.encode(audio_frame):
            container.mux(packet)
        for packet in a_stream.encode():
            container.mux(packet)

    container.close()
    return buf.getvalue()


def mux_video_audio_ffmpeg_bytes(
    video_frames: np.ndarray,
    audio_waveform: np.ndarray | None = None,
    *,
    fps: float = 25.0,
    audio_sample_rate: int = 44100,
    video_codec: str = "mpeg4",
    audio_codec: str = "aac",
    crf: str = "18",
    video_codec_options: dict[str, str] | None = None,
) -> bytes:
    """Encode RGB frames and optional audio with the ``ffmpeg`` executable."""
    if video_frames.ndim != 4 or video_frames.shape[-1] != 3 or video_frames.dtype != np.uint8:
        raise ValueError("video frames must have shape (T, H, W, 3) and dtype uint8")
    if not len(video_frames):
        raise ValueError("No frames found to encode.")

    height, width = video_frames.shape[1:3]
    with tempfile.TemporaryDirectory(prefix="vllm-omni-ffmpeg-") as temp_dir:
        output_path = f"{temp_dir}/output.mp4"
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
        ]
        if audio_waveform is not None:
            samples = audio_waveform.astype(np.float32, copy=False)
            if samples.ndim == 1:
                samples = samples.reshape(1, -1)
            elif samples.ndim == 2 and samples.shape[0] > samples.shape[1]:
                samples = samples.T
            elif samples.ndim != 2:
                raise ValueError("Audio waveform must be one- or two-dimensional.")
            audio_path = f"{temp_dir}/audio.f32le"
            np.ascontiguousarray(samples.T).tofile(audio_path)
            command += ["-f", "f32le", "-ar", str(audio_sample_rate), "-ac", str(samples.shape[0]), "-i", audio_path]

        command += ["-c:v", video_codec, "-pix_fmt", "yuv420p"]
        if video_codec in {"libx264", "libx265"}:
            command += ["-crf", str(crf)]
        elif video_codec == "mpeg4":
            command += ["-q:v", "2"]
        if video_codec_options:
            for option in _FFMPEG_VIDEO_CODEC_OPTIONS:
                if option in video_codec_options:
                    command += [f"-{option}", str(video_codec_options[option])]
        if audio_waveform is not None:
            command += ["-c:a", audio_codec]
        command += ["-movflags", "+faststart", output_path]

        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        except FileNotFoundError as exc:
            raise RuntimeError("ffmpeg executable was not found on PATH.") from exc
        stdin = process.stdin
        assert stdin is not None
        stderr_chunks: list[bytes] = []

        def write_frames() -> None:
            try:
                for frame in video_frames:
                    stdin.write(np.ascontiguousarray(frame).tobytes())
            except OSError:
                pass
            finally:
                if not stdin.closed:
                    try:
                        stdin.close()
                    except OSError:
                        pass

        def drain_stderr() -> None:
            if process.stderr is not None:
                stderr_chunks.append(process.stderr.read())

        deadline = time.monotonic() + _FFMPEG_ENCODE_TIMEOUT_SECONDS

        def stop_process() -> None:
            if process.poll() is not None:
                return
            process.terminate()
            try:
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

        stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
        writer_thread = threading.Thread(target=write_frames, daemon=True)
        stderr_thread.start()
        writer_thread.start()
        returncode: int | None = None
        timed_out = False
        try:
            returncode = process.wait(timeout=max(0.0, deadline - time.monotonic() - _FFMPEG_TERMINATE_GRACE_SECONDS))
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            stop_process()
            writer_thread.join()
            stderr_thread.join()
            if process.stderr:
                process.stderr.close()
        stderr = b"".join(stderr_chunks)
        if timed_out:
            raise RuntimeError(f"ffmpeg video encoding timed out: {stderr.decode(errors='replace').strip()}")
        if returncode != 0:
            raise RuntimeError(f"ffmpeg video encoding failed: {stderr.decode(errors='replace').strip()}")
        with open(output_path, "rb") as output:
            return output.read()


def _wait_for_audio(audio: Future[None], *, cancel_pending: bool) -> None:
    interrupted: BaseException | None = None
    while True:
        try:
            # An interrupted start may still launch the worker. Cancel before it claims the codec.
            if cancel_pending and audio.cancel():
                break
            if audio.done():
                break
            wait([audio], timeout=0.1)
        except BaseException as exc:
            interrupted = interrupted or exc
    if interrupted is not None:
        raise interrupted


def mux_av_video_audio_bytes(
    video_frames: Iterable[av.VideoFrame],
    width: int,
    height: int,
    audio_waveform: np.ndarray | None = None,
    *,
    fps: float = 25.0,
    audio_sample_rate: int | None = None,
    video_codec: str = "h264",
    audio_codec: str = "aac",
    crf: str = "18",
    video_codec_options: dict[str, str] | None = None,
    encode_audio_first: bool = False,
    parallel_audio: bool = False,
) -> bytes:
    """Mux MP4 bytes, optionally encoding audio before or alongside video.

    ``encode_audio_first`` encodes ready audio before waiting for the first
    video frame. ``parallel_audio`` encodes the audio track on a worker thread
    while this thread encodes video, and takes precedence over
    ``encode_audio_first`` when both are set.

    Only the codec runs off-thread: the container header is written and every
    ``mux`` call is made on the calling thread, because the muxer itself is not
    thread-safe. Audio packets are still muxed after the video packets, and the
    muxer interleaves by timestamp, so the output is byte-identical to the
    serial path.
    """
    buf = io.BytesIO()
    with cast(Any, av.open(buf, mode="w", format="mp4")) as container:
        v_stream = cast(
            av.VideoStream,
            container.add_stream(video_codec, rate=Fraction(fps).limit_denominator(10000)),
        )
        v_stream.width = width
        v_stream.height = height
        v_stream.pix_fmt = "yuv420p"

        options: dict[str, object] = {"crf": str(crf)}
        if video_codec_options:
            options.update(video_codec_options)
        v_stream.options = options

        a_stream: av.AudioStream | None = None
        samples: np.ndarray | None = None
        layout: str | None = None
        if audio_waveform is not None:
            effective_audio_sample_rate = 44100 if audio_sample_rate is None else audio_sample_rate
            samples = audio_waveform.astype(np.float32)
            if samples.ndim == 1:
                samples = samples.reshape(1, -1)
            elif samples.ndim == 2 and samples.shape[0] > samples.shape[1]:
                samples = np.ascontiguousarray(samples.T)
            num_channels = samples.shape[0]
            layout = "stereo" if num_channels >= 2 else "mono"
            a_stream = cast(av.AudioStream, container.add_stream(audio_codec, rate=effective_audio_sample_rate))
            a_stream.layout = layout

        audio_packets: list[av.Packet] = []

        def encode_audio(*, collect_only: bool = False) -> None:
            if a_stream is not None and audio_waveform is not None:
                if samples is None or layout is None:
                    raise ValueError("Audio samples were not prepared for muxing.")
                audio_frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout=layout)
                audio_frame.sample_rate = effective_audio_sample_rate
                # AAC has a one-frame encoder delay. Mark the input waveform as
                # starting at t=0 so the MP4 muxer writes the corresponding negative
                # priming timestamp instead of exposing the delay as leading silence.
                audio_frame.pts = 0
                audio_frame.time_base = Fraction(1, effective_audio_sample_rate)
                for packet in a_stream.encode(audio_frame):
                    if collect_only:
                        audio_packets.append(packet)
                    else:
                        container.mux(packet)
                for packet in a_stream.encode():
                    if collect_only:
                        audio_packets.append(packet)
                    else:
                        container.mux(packet)

        def encode_audio_worker(audio: Future[None]) -> None:
            if not audio.set_running_or_notify_cancel():
                return
            try:
                encode_audio(collect_only=True)
            except BaseException as exc:
                audio.set_exception(exc)
            else:
                audio.set_result(None)

        audio: Future[None] | None = None
        started = False
        try:
            if parallel_audio and a_stream is not None and audio_waveform is not None:
                container.start_encoding()
                audio = Future()
                threading.Thread(target=encode_audio_worker, args=(audio,), name="vllm-omni-aac", daemon=True).start()
                started = True
            elif encode_audio_first:
                encode_audio()

            for frame in video_frames:
                for packet in v_stream.encode(frame):
                    container.mux(packet)
            for packet in v_stream.encode():
                container.mux(packet)
        finally:
            if audio is not None:
                _wait_for_audio(audio, cancel_pending=not started)

        if audio is not None:
            audio.result()
            for packet in audio_packets:
                container.mux(packet)
        elif not encode_audio_first:
            encode_audio()

    return buf.getvalue()

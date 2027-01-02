# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax H3 Ref2VA reference-video preparation."""

from __future__ import annotations

import contextlib
import fcntl
import functools
import io
import json
import math
import os
import subprocess
import tempfile
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import regex as re
import torch
from PIL import Image
from vllm.logger import init_logger

from vllm_omni.errors import OmniClientError

logger = init_logger(__name__)

MINIMAX_H3_PREPARED_REFERENCE_VIDEOS_KEY = "minimax_h3_prepared_reference_videos"
MINIMAX_H3_REFERENCE_DECODE_WORKERS_ENV = "VLLM_OMNI_H3_REFERENCE_DECODE_WORKERS"
_DIRECT_DECODE_FFMPEG_RELEASES = frozenset({(4, 2), (4, 3), (4, 4), (5, 1), (6, 0), (6, 1), (7, 0)})
_FFMPEG_LOG_LEVEL_TAG = re.compile(rb"\[(trace|debug|verbose|info|warning|error|fatal|panic)\] ")
_FFMPEG_GRAPH_INPUT = re.compile(rb"w:\d+ h:\d+ pixfmt:")


def serialize_prepared_reference_videos(items: list[dict[str, Any]], artifact_dir: str) -> str:
    if any(item.get("prepared_path") is None for item in items):
        raise ValueError("directly decoded MiniMax H3 reference videos have no prepared video to describe")
    fields = (
        "original_path",
        "prepared_path",
        "input_has_audio",
        "width",
        "height",
        "start_time_seconds",
        "duration_seconds",
        "audio_duration_seconds",
    )
    return json.dumps(
        {
            "artifact_dir": artifact_dir,
            "videos": [{field: item[field] for field in fields} for item in items],
        },
        separators=(",", ":"),
    )


def deserialize_prepared_reference_videos(value: str) -> tuple[str, list[dict[str, Any]]]:
    try:
        payload = json.loads(value)
        artifact_dir = payload["artifact_dir"]
        videos = payload["videos"]
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("invalid MiniMax H3 prepared-reference-video descriptor") from exc
    if not isinstance(artifact_dir, str) or not isinstance(videos, list):
        raise ValueError("invalid MiniMax H3 prepared-reference-video descriptor")
    required = {
        "original_path",
        "prepared_path",
        "input_has_audio",
        "width",
        "height",
        "start_time_seconds",
        "duration_seconds",
        "audio_duration_seconds",
    }
    if any(not isinstance(item, dict) or set(item) != required for item in videos):
        raise ValueError("invalid MiniMax H3 prepared-reference-video descriptor")
    return artifact_dir, videos


MINIMAX_H3_FPS = 24.0
MINIMAX_H3_QWEN_VIDEO_SAMPLE_FPS = 2.0
MINIMAX_H3_QWEN_TEMPORAL_PATCH = 2
MINIMAX_H3_CANVAS_MULTIPLE = 32
MINIMAX_H3_BASE_SHORT_EDGE = 768
MINIMAX_H3_MAX_PIXELS = 768 * 1344
MINIMAX_H3_MIN_REFERENCE_DIMENSION = 256
MINIMAX_H3_MAX_REFERENCE_DIMENSION = 5760
MINIMAX_H3_MIN_REFERENCE_FPS = 23.976
MINIMAX_H3_MAX_REFERENCE_FPS = 60.0
MINIMAX_H3_MIN_REFERENCE_DURATION = 2.0
MINIMAX_H3_MAX_REFERENCE_DURATION = 15.0
MINIMAX_H3_MAX_REFERENCE_TOTAL_DURATION = 15.0
# ffprobe reports container durations at a finer precision than the official
# example's rounded values. Trim only this small probe-rounding excess.
MINIMAX_H3_REFERENCE_DURATION_EPSILON = 1e-2
MINIMAX_H3_MAX_VIDEO_BYTES = 50 * 1024 * 1024
MINIMAX_H3_MAX_AUDIO_BYTES = 15 * 1024 * 1024
MINIMAX_H3_VIDEO_FORMATS = frozenset({"mp4", "mov"})
MINIMAX_H3_VIDEO_CODECS = frozenset({"h264", "h265", "hevc"})
MINIMAX_H3_AUDIO_FORMATS = frozenset({"wav", "mp3"})
MINIMAX_H3_AUDIO_CODECS = frozenset({"aac", "mp3"})


def _nearest_multiple(value: float, multiple: int) -> int:
    return max(multiple, int(round(float(value) / multiple)) * multiple)


def _probe_video(path: str) -> dict[str, Any]:
    show_entries = (
        "stream=codec_type,codec_name,width,height,r_frame_rate,nb_read_frames,nb_frames,duration,"
        "sample_aspect_ratio:format=format_name,size,duration"
    )
    command = ["ffprobe", "-v", "error", "-show_entries", show_entries, "-of", "json", path]
    result = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    probe = json.loads(result.stdout)
    streams = probe.get("streams") or []
    video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
    if not video_streams:
        raise OmniClientError(f"media has no video stream: {path}")
    stream = video_streams[0]
    raw_count = stream.get("nb_read_frames") or stream.get("nb_frames")
    if raw_count in (None, "", "N/A"):
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames", *command[3:]],
            check=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
        )
        probe = json.loads(result.stdout)
        streams = probe.get("streams") or []
        video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
        if not video_streams:
            raise OmniClientError(f"media has no video stream: {path}")
        stream = video_streams[0]
        raw_count = stream.get("nb_read_frames") or stream.get("nb_frames")
    try:
        numerator, denominator = str(stream["r_frame_rate"]).split("/", 1)
        fps = float(numerator) / float(denominator)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise OmniClientError(f"cannot determine video FPS: {path}") from exc
    if not math.isfinite(fps) or fps <= 0:
        raise OmniClientError(f"cannot determine video FPS: {path}")
    if raw_count in (None, "", "N/A"):
        raise OmniClientError(f"cannot determine video frame count: {path}")
    raw_duration = stream.get("duration")
    if raw_duration in (None, "", "N/A"):
        raw_duration = probe.get("format", {}).get("duration")
    duration = float(raw_duration) if raw_duration not in (None, "", "N/A") else int(raw_count) / fps
    format_info = probe.get("format") or {}
    format_names = tuple(
        name.strip().lower() for name in str(format_info.get("format_name", "")).split(",") if name.strip()
    )
    raw_size = format_info.get("size")
    file_size = int(raw_size) if raw_size not in (None, "", "N/A") else os.path.getsize(path)
    audio_codecs = tuple(
        str(stream.get("codec_name", "")).lower()
        for stream in streams
        if stream.get("codec_type") == "audio" and stream.get("codec_name")
    )
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps,
        "frame_count": int(raw_count),
        "duration": duration,
        "format_names": format_names,
        "video_codec": str(stream.get("codec_name", "")).lower(),
        "audio_codecs": audio_codecs,
        "file_size": file_size,
        "stream_count": len(streams),
    }


def _validate_reference_video_metadata(meta: dict[str, Any], *, index: int, source: str) -> None:
    width = int(meta["width"])
    height = int(meta["height"])
    if (
        min(width, height) < MINIMAX_H3_MIN_REFERENCE_DIMENSION
        or max(width, height) > MINIMAX_H3_MAX_REFERENCE_DIMENSION
    ):
        raise OmniClientError(f"reference video {index} dimensions must be in [256, 5760] pixels, got {width}x{height}")
    ratio = width / height
    if not 0.4 <= ratio <= 2.5:
        raise OmniClientError(f"reference video {index} aspect ratio must be in [0.4, 2.5], got {width}x{height}")

    fps = float(meta["fps"])
    if not MINIMAX_H3_MIN_REFERENCE_FPS <= fps <= MINIMAX_H3_MAX_REFERENCE_FPS:
        raise OmniClientError(f"reference video {index} FPS must be in [23.976, 60], got {fps:.3f}")
    duration = float(meta["duration"])
    if (
        not math.isfinite(duration)
        or not MINIMAX_H3_MIN_REFERENCE_DURATION <= duration <= MINIMAX_H3_MAX_REFERENCE_DURATION
    ):
        raise OmniClientError(f"reference video {index} duration must be in [2, 15] seconds, got {duration:.3f}")

    raw_file_size = meta.get("file_size")
    file_size = int(raw_file_size) if raw_file_size is not None else os.path.getsize(source)
    if file_size > MINIMAX_H3_MAX_VIDEO_BYTES:
        raise OmniClientError(f"reference video {index} exceeds the 50 MiB size limit")
    format_names = set(meta.get("format_names", ()))
    if not format_names.intersection(MINIMAX_H3_VIDEO_FORMATS):
        formats = ", ".join(sorted(format_names)) or "unknown"
        raise OmniClientError(f"reference video {index} must use an MP4 or MOV container, got {formats}")
    video_codec = str(meta.get("video_codec", "")).lower()
    if video_codec not in MINIMAX_H3_VIDEO_CODECS:
        raise OmniClientError(f"reference video {index} must use H.264 or H.265 video, got {video_codec or 'unknown'}")
    audio_codecs = tuple(str(codec).lower() for codec in meta.get("audio_codecs", ()))
    invalid_audio = [codec for codec in audio_codecs if codec not in MINIMAX_H3_AUDIO_CODECS]
    if invalid_audio:
        raise OmniClientError(
            f"reference video {index} must use AAC or MP3 audio when audio is present, got {invalid_audio[0]}"
        )


def _audio_items(values: Any) -> list[Any]:
    if isinstance(values, (str, os.PathLike)):
        return [values]
    if isinstance(values, tuple) and len(values) == 2 and isinstance(values[1], (int, np.integer)):
        return [values]
    if isinstance(values, (list, tuple)):
        return list(values)
    return [values]


def _probe_audio(path: str) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,duration:format=format_name,size,duration",
            "-of",
            "json",
            path,
        ],
        check=True,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    probe = json.loads(result.stdout)
    streams = [stream for stream in probe.get("streams", []) if stream.get("codec_type") == "audio"]
    if not streams:
        raise OmniClientError(f"media has no audio stream: {path}")
    stream = streams[0]
    raw_duration = stream.get("duration")
    if raw_duration in (None, "", "N/A"):
        raw_duration = (probe.get("format") or {}).get("duration")
    if raw_duration in (None, "", "N/A"):
        raise OmniClientError(f"cannot determine audio duration: {path}")
    format_info = probe.get("format") or {}
    format_names = tuple(
        name.strip().lower() for name in str(format_info.get("format_name", "")).split(",") if name.strip()
    )
    raw_size = format_info.get("size")
    file_size = int(raw_size) if raw_size not in (None, "", "N/A") else os.path.getsize(path)
    return {
        "duration": float(raw_duration),
        "format_names": format_names,
        "codec": str(stream.get("codec_name", "")).lower(),
        "file_size": file_size,
    }


def validate_reference_audio_files(values: Any) -> None:
    """Validate path-backed standalone audio references against the H3 spec."""
    total_duration = 0.0
    for index, value in enumerate(_audio_items(values)):
        if not isinstance(value, (str, os.PathLike)):
            continue
        source = str(value)
        meta = _probe_audio(source)
        file_size = int(meta["file_size"])
        if file_size > MINIMAX_H3_MAX_AUDIO_BYTES:
            raise OmniClientError(f"reference audio {index} exceeds the 15 MiB size limit")
        if not set(meta["format_names"]).intersection(MINIMAX_H3_AUDIO_FORMATS):
            formats = ", ".join(meta["format_names"]) or "unknown"
            raise OmniClientError(f"reference audio {index} must be WAV or MP3, got {formats}")
        codec = str(meta["codec"]).lower()
        if codec not in MINIMAX_H3_AUDIO_CODECS and not codec.startswith("pcm_"):
            raise OmniClientError(f"reference audio {index} must use MP3 or PCM audio, got {codec or 'unknown'}")
        duration = float(meta["duration"])
        if (
            not math.isfinite(duration)
            or not MINIMAX_H3_MIN_REFERENCE_DURATION <= duration <= MINIMAX_H3_MAX_REFERENCE_DURATION
        ):
            raise OmniClientError(f"reference audio {index} duration must be in [2, 15] seconds, got {duration:.3f}")
        total_duration += duration
    if total_duration > MINIMAX_H3_MAX_REFERENCE_TOTAL_DURATION:
        raise OmniClientError("reference audio must be at most 15 seconds in total")


def validate_reference_audio_waveforms(values: list[tuple[torch.Tensor, int]]) -> None:
    """Validate in-memory standalone audio references using sample counts."""
    total_duration = 0.0
    for index, (waveform, sample_rate) in enumerate(values):
        if int(sample_rate) <= 0:
            raise OmniClientError(f"reference audio {index} has an invalid sample rate")
        samples = int(waveform.shape[-1])
        duration = samples / int(sample_rate)
        if not MINIMAX_H3_MIN_REFERENCE_DURATION <= duration <= MINIMAX_H3_MAX_REFERENCE_DURATION:
            raise OmniClientError(f"reference audio {index} duration must be in [2, 15] seconds, got {duration:.3f}")
        total_duration += duration
    if total_duration > MINIMAX_H3_MAX_REFERENCE_TOTAL_DURATION:
        raise OmniClientError("reference audio must be at most 15 seconds in total")


def _reference_video_shape(width: int, height: int, tier: tuple[int, int] | None = None) -> tuple[int, int]:
    """Return the reference canvas ``(width, height)``, rounded to the canvas multiple.

    Without ``tier``, large references fit the base short edge and pixel budget and smaller inputs keep their own
    size. A ``(short_edge, max_pixels)`` ``tier`` replaces both bounds and always sizes to its canvas, enlarging
    small inputs. Raises ``OmniClientError`` for a side outside [256, 5760] pixels or an aspect ratio outside
    [0.4, 2.5].
    """
    if (
        min(width, height) < MINIMAX_H3_MIN_REFERENCE_DIMENSION
        or max(width, height) > MINIMAX_H3_MAX_REFERENCE_DIMENSION
    ):
        raise OmniClientError(f"reference video dimensions must be in [256, 5760] pixels, got {width}x{height}")
    ratio = float(width) / float(height)
    if not 0.4 <= ratio <= 2.5:
        raise OmniClientError(f"reference video aspect ratio must be in [0.4, 2.5], got {width}x{height}")
    short_edge, max_pixels = tier or (MINIMAX_H3_BASE_SHORT_EDGE, MINIMAX_H3_MAX_PIXELS)
    if ratio >= 1.0:
        target_width = short_edge * ratio
        target_height = float(short_edge)
    else:
        target_width = float(short_edge)
        target_height = short_edge / ratio
    area = target_width * target_height
    if area > max_pixels:
        scale = math.sqrt(max_pixels / area)
        target_width *= scale
        target_height *= scale
    canvas_width = _nearest_multiple(target_width, MINIMAX_H3_CANVAS_MULTIPLE)
    canvas_height = _nearest_multiple(target_height, MINIMAX_H3_CANVAS_MULTIPLE)
    if tier is None and width * height < canvas_width * canvas_height:
        return (
            _nearest_multiple(width, MINIMAX_H3_CANVAS_MULTIPLE),
            _nearest_multiple(height, MINIMAX_H3_CANVAS_MULTIPLE),
        )
    return canvas_width, canvas_height


def _transcode_reference_video(
    source: str,
    *,
    target_width: int,
    target_height: int,
    target_frame_count: int,
    workdir: str,
    start_time_seconds: float = 0.0,
    duration_seconds: float | None = None,
    pad_last_frame: bool = False,
    cover: bool = False,
    encoder_threads: int | None = None,
) -> str:
    """Transcode ``source`` into a lossless RGB ``prepared.mp4`` in ``workdir`` and return its path.

    The clip is resampled to the H3 frame rate and ``target_width`` x ``target_height`` from ``start_time_seconds``,
    for at most ``duration_seconds`` and, when positive, ``target_frame_count`` frames. ``cover`` fills and
    centre-crops instead of stretching, and ``pad_last_frame`` clones the last frame up to ``target_frame_count``.
    ``encoder_threads`` caps the encoder threads and encodes with ``-tune zerolatency`` (sliced threads), which
    bounds x264's memory at large sizes without changing the lossless frames; ``None`` keeps ffmpeg's defaults.
    Raises ``subprocess.CalledProcessError`` when ffmpeg fails.
    """
    output = str(Path(workdir) / "prepared.mp4")
    duration_args = ["-t", f"{float(duration_seconds):.6f}"] if duration_seconds is not None else []
    frame_count_args = ["-frames:v", str(int(target_frame_count))] if target_frame_count > 0 else []
    if cover:
        # Fill the canvas and centre-crop the overflow instead of stretching,
        # as Open-H3-Regenerate prepares its drafts.
        resize = [
            f"scale={target_width}:{target_height}:force_original_aspect_ratio=increase:flags=bilinear",
            f"crop={target_width}:{target_height}",
        ]
    else:
        resize = [f"scale={target_width}:{target_height}:flags=lanczos"]
    filters = [f"fps={MINIMAX_H3_FPS:g}", *resize, "setsar=1"]
    if pad_last_frame:
        # Keep cloning the final converted frame until -frames:v reaches the
        # requested target; longer inputs are deterministically trimmed by the
        # same -frames:v limit without enabling this padding filter.
        filters.append("tpad=stop_mode=clone:stop=-1")
    command = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{float(start_time_seconds):.6f}",
        "-i",
        source,
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        ",".join(filters),
        *duration_args,
        *frame_count_args,
        "-metadata:s:v:0",
        "rotate=0",
        # Keep the transformed RGB pixels lossless. The same prepared
        # stream is decoded by Qwen3VL and the video VAE; a yuv420p
        # intermediate would make the two consumers see different
        # pixels from the model-card reference recipe.
        "-c:v",
        "libx264rgb",
        "-crf",
        "0",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "rgb24",
        *(["-threads", str(encoder_threads), "-tune", "zerolatency"] if encoder_threads else []),
        output,
    ]
    subprocess.run(command, check=True, stdin=subprocess.DEVNULL)
    return output


def reference_frame_workers() -> int:
    raw = os.environ.get(MINIMAX_H3_REFERENCE_DECODE_WORKERS_ENV, "").strip()
    if not raw:
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        return min(4, max(1, cpus // 8))
    with contextlib.suppress(ValueError):
        if (workers := int(raw)) >= 0:
            return workers
    raise ValueError(f"{MINIMAX_H3_REFERENCE_DECODE_WORKERS_ENV} must be a non-negative integer, got {raw!r}")


@functools.cache
def direct_reference_decode_supported() -> bool:
    try:
        banner = subprocess.run(
            ["ffmpeg", "-version"], check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=30
        ).stdout
    except (OSError, subprocess.SubprocessError):
        banner = ""
    match = re.match(r"ffmpeg version n?(\d+)\.(\d+)", banner)
    if match and (int(match[1]), int(match[2])) in _DIRECT_DECODE_FFMPEG_RELEASES:
        return True
    logger.warning("MiniMax H3 keeps prepared.mp4 reference videos for %s", match[0] if match else "this ffmpeg")
    return False


class _FrameProtocolError(RuntimeError): ...


class ReferenceVideoFrames:
    """Decode a reference video into a uint8 ``(frames, H, W, 3)`` tensor in the background.

    The tensor holds ``frame_count`` frames, or fewer when ``duration_seconds`` spans fewer 24 fps frames, so a
    short reference of a long request takes only its own frames.

    ``workers`` ffmpeg processes each scale every ``workers``-th frame to ``width`` x ``height`` and write it into
    the shared tensor; with ``resize=(w, h)`` each frame is then Lanczos-resized as it arrives, so the tensor has
    the resized shape. :meth:`result` joins the readers and returns the frames, decoding again in one process
    (``resize`` included) when the split decode misbehaves; :meth:`cancel` stops them.

    ``start_time_seconds`` and ``duration_seconds`` select the decoded span of the source. ``stream_count`` is the
    source's number of streams; when it is not 1, split readers start the 24 fps grid at time 0, repeating the first
    frame over a late video start.
    :meth:`result` raises ``subprocess.CalledProcessError`` when an ffmpeg reader fails and ``OmniClientError``
    when the video decodes to no frames.
    """

    def __init__(
        self,
        source: str,
        *,
        width: int,
        height: int,
        frame_count: int,
        start_time_seconds: float,
        duration_seconds: float,
        workers: int,
        stream_count: int,
        resize: tuple[int, int] | None = None,
    ) -> None:
        self.source = source
        self.frame_count = frame_count
        self._options: dict[str, Any] = {
            "width": width,
            "height": height,
            "frame_count": frame_count,
            "start_time_seconds": start_time_seconds,
            "duration_seconds": duration_seconds,
            "stream_count": stream_count,
            "resize": resize,
        }
        self._repeat_late_start = stream_count != 1
        micros = round(float(f"{duration_seconds:.6f}") * 1_000_000)
        self._frame_limit = min(frame_count, -(-micros * int(MINIMAX_H3_FPS) // 1_000_000))
        self.workers = max(1, min(workers, self._frame_limit))
        out_width, out_height = resize or (width, height)
        self._frames: torch.Tensor | None = torch.empty(
            (self._frame_limit, out_height, out_width, 3), dtype=torch.uint8
        )
        self._counts = [0] * self.workers
        self._errors: list[BaseException | None] = [None] * self.workers
        self._error_logs: list[deque[bytes]] = [deque(maxlen=32) for _ in range(self.workers)]
        self._property_changed = False
        self._processes: list[subprocess.Popen[bytes]] = []
        self._threads: list[threading.Thread] = []
        split = self.workers > 1
        frames = self._frames.numpy()
        try:
            for worker in range(self.workers):
                process = subprocess.Popen(
                    self._command(worker),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE if split else None,
                    bufsize=0,
                )
                self._processes.append(process)
                self._start_thread(self._read, worker, process.stdout, frames)
                if split:
                    self._start_thread(self._watch_log, worker, process.stderr, process)
        except BaseException:
            self.cancel()
            raise

    def _start_thread(self, target: Callable[..., None], *args: object) -> None:
        thread = threading.Thread(target=target, args=args, daemon=True)
        thread.start()
        self._threads.append(thread)

    def _command(self, worker: int) -> list[str]:
        options = self._options
        duration = f"{options['duration_seconds']:.6f}"
        split = self.workers > 1
        filters = [f"fps={MINIMAX_H3_FPS:g}"]
        if split:
            filters.append(f"trim=duration={duration}")
            if self._repeat_late_start:
                filters.append(f"fps={MINIMAX_H3_FPS:g}:start_time=0")
            filters.append(f"select=eq(mod(n\\,{self.workers})\\,{worker})")
        filters += [f"scale={options['width']}:{options['height']}:flags=lanczos", "setsar=1"]
        command = ["ffmpeg", "-nostdin", "-loglevel", "level+verbose" if split else "error"]
        if split:
            command += ["-filter_threads", "1"]
        command += ["-ss", f"{options['start_time_seconds']:.6f}", "-i", self.source]
        command += ["-map", "0:v:0", "-an", "-vf", ",".join(filters)]
        if not (split and self._repeat_late_start):
            command += ["-t", duration]
        command += ["-frames:v", str(len(range(worker, self._frame_limit, self.workers)))]
        if split:
            command += ["-vsync", "0"]
        return [*command, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]

    def _read(self, worker: int, pipe: io.RawIOBase, frames: np.ndarray) -> None:
        """Reader thread: copy ``worker``'s frames from ``pipe`` into ``frames``, resized when ``resize`` is set.

        Records the frame count and any error for :meth:`result` instead of raising.
        """
        count = 0
        resize = self._options["resize"]
        try:
            with pipe:
                with contextlib.suppress(AttributeError, OSError):
                    fcntl.fcntl(pipe, fcntl.F_SETPIPE_SZ, 1 << 20)
                source = None
                if resize is not None:
                    source = np.empty((self._options["height"], self._options["width"], 3), dtype=np.uint8)
                for index in range(worker, len(frames), self.workers):
                    view = memoryview(frames[index] if source is None else source).cast("B")
                    filled = 0
                    while filled < len(view) and (size := pipe.readinto(view[filled:])):
                        filled += size
                    if not filled:
                        break
                    if filled != len(view):
                        raise _FrameProtocolError(f"ffmpeg sent a partial frame for {self.source}")
                    if source is not None:
                        frames[index] = _resize_reference_frame(source, resize)
                    count += 1
                if pipe.read(1):
                    raise _FrameProtocolError(f"ffmpeg sent extra frames for {self.source}")
        except BaseException as exc:
            self._errors[worker] = exc
        finally:
            self._counts[worker] = count

    def _watch_log(self, worker: int, pipe: io.RawIOBase, process: subprocess.Popen[bytes]) -> None:
        forward, graphs = False, 0
        with io.BufferedReader(pipe) as lines:
            for line in lines:
                if tag := _FFMPEG_LOG_LEVEL_TAG.search(line):
                    forward = tag[1] in (b"error", b"fatal", b"panic")
                    line = line[: tag.start()] + line[tag.end() :]
                graphs += bool(_FFMPEG_GRAPH_INPUT.search(line))
                if graphs > 1 or b"Changing video frame properties on the fly" in line:
                    self._property_changed = True
                    process.kill()
                elif forward:
                    self._error_logs[worker].append(line)
                    if worker == 0:
                        with contextlib.suppress(OSError):
                            os.write(2, line)

    def cancel(self) -> None:
        for process in self._processes:
            process.kill()
            process.wait()
        for thread in self._threads:
            thread.join()
        for process in self._processes:
            for pipe in filter(None, (process.stdout, process.stderr)):
                pipe.close()
        self._frames = None

    def result(self) -> torch.Tensor:
        try:
            for thread in self._threads:
                thread.join()
            returncodes = [process.wait() for process in self._processes]
        except BaseException:
            self.cancel()
            raise
        frames, self._frames = self._frames, None
        if frames is None:
            raise RuntimeError("reference video frames were already consumed")
        errors = [error for error in self._errors if error is not None]
        total = sum(self._counts)
        if self.workers > 1 and (
            self._property_changed
            or any(isinstance(error, _FrameProtocolError) for error in errors)
            or (
                not (errors or any(returncodes))
                and self._counts != [len(range(worker, total, self.workers)) for worker in range(self.workers)]
            )
        ):
            del frames
            (logger.info if self._property_changed else logger.warning)(
                "MiniMax H3 decodes reference video %s again in one ffmpeg process", self.source
            )
            return ReferenceVideoFrames(self.source, workers=1, **self._options).result()
        for worker, (returncode, process) in enumerate(zip(returncodes, self._processes)):
            if returncode:
                stderr = b"".join(self._error_logs[worker]) or None
                raise subprocess.CalledProcessError(returncode, process.args, stderr=stderr) from (
                    self._errors[worker] or next(iter(errors), None)
                )
        if errors:
            raise errors[0]
        if not total:
            raise OmniClientError(f"video has no frames: {self.source}")
        return frames if total == len(frames) else frames[:total].clone()


def prepare_edit_video(
    value: Any,
    target_width: int,
    target_height: int,
    target_frame_count: int,
    workdir: str,
    cover: bool = False,
) -> dict[str, Any]:
    """Resize an edit source and clone its last frame to the target length.

    ``cover`` scales to fill the canvas and centre-crops instead of stretching.
    """
    if not isinstance(value, str | os.PathLike):
        raise OmniClientError("MiniMax H3 edit video input must be a single file path")
    source = str(value)
    source_meta = _probe_video(source)
    if int(source_meta.get("frame_count", 0)) <= 0:
        raise OmniClientError(f"video has no frames: {source}")

    Path(workdir).mkdir(parents=True, exist_ok=True)
    prepared_path = _transcode_reference_video(
        source,
        target_width=target_width,
        target_height=target_height,
        target_frame_count=target_frame_count,
        workdir=workdir,
        pad_last_frame=True,
        cover=cover,
    )

    return {
        "original_path": source,
        "prepared_path": prepared_path,
        "input_has_audio": bool(source_meta.get("audio_codecs")),
        "width": target_width,
        "height": target_height,
        "frame_count": target_frame_count,
    }


def prepare_reference_videos(
    values: Any,
    *,
    target_frame_count: int,
    workdir: str,
    start_time_seconds: Any = None,
    frame_workers: int = 0,
    tier: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Validate Ref2VA reference videos and start preparing them for ``target_frame_count`` output frames.

    ``values`` is a path or a non-empty list of paths or of dicts with ``path``/``video_path``/``video_url`` and an
    optional ``start_time_seconds``; ``start_time_seconds`` is one value or one per video. Each item records its
    canvas from :func:`_reference_video_shape` (the canvas of ``tier`` = ``(short_edge, max_pixels)`` when given),
    its start and durations, and either background ``frames`` (:class:`ReferenceVideoFrames`, when ``frame_workers``
    and ``target_frame_count`` are positive and direct decoding is supported) or a lossless ``prepared_path`` under
    ``workdir``. A tiered canvas other than the source size is decoded at source size and Lanczos-resized per frame:
    in ``frames``, or later by :func:`load_video_frames` through the item's ``resize``. Raises ``OmniClientError``
    for invalid inputs or start times or more than 15 seconds in total; started decoders are cancelled on any
    failure.
    """
    if isinstance(values, (str, os.PathLike)):
        values = [values]
    if not isinstance(values, (list, tuple)) or not values:
        raise OmniClientError("MiniMax H3 Ref2VA video input must be a path or a non-empty list of paths")
    if isinstance(start_time_seconds, (list, tuple)):
        start_times = list(start_time_seconds)
    else:
        start_times = [start_time_seconds] * len(values)
    if len(start_times) != len(values):
        raise OmniClientError("start_time_seconds must contain one value per reference video")

    prepared: list[dict[str, Any]] = []
    metas: list[dict[str, Any]] = []
    total_duration = 0.0
    for index, value in enumerate(values):
        item_start = start_times[index]
        if isinstance(value, dict):
            item_start = value.get("start_time_seconds", item_start)
            value = value.get("path", value.get("video_path", value.get("video_url")))
        if not isinstance(value, (str, os.PathLike)):
            raise OmniClientError(
                f"MiniMax H3 Ref2VA video references require file paths, got item {index}: {type(value)!r}"
            )
        source = str(value)
        meta = _probe_video(source)
        _validate_reference_video_metadata(meta, index=index, source=source)
        start = 0.0 if item_start is None else float(item_start)
        if not math.isfinite(start) or start < 0 or start >= float(meta["duration"]):
            raise OmniClientError(f"reference video {index} start_time_seconds is outside the source duration")
        duration = float(meta["duration"]) - start
        if duration < MINIMAX_H3_MIN_REFERENCE_DURATION:
            raise OmniClientError(
                f"reference video {index} must provide at least 2 seconds after start_time_seconds, got {duration:.3f}"
            )
        remaining_duration = MINIMAX_H3_MAX_REFERENCE_TOTAL_DURATION - total_duration
        if duration > remaining_duration:
            if duration - remaining_duration > MINIMAX_H3_REFERENCE_DURATION_EPSILON:
                raise OmniClientError("reference videos must be at most 15 seconds in total")
            duration = remaining_duration
            if duration < MINIMAX_H3_MIN_REFERENCE_DURATION:
                raise OmniClientError("reference videos must be at most 15 seconds in total")
        total_duration += duration
        width, height = _reference_video_shape(meta["width"], meta["height"], tier)
        metas.append(meta)
        prepared.append(
            {
                "original_path": source,
                "prepared_path": None,
                "input_has_audio": bool(meta.get("audio_codecs")),
                "width": width,
                "height": height,
                "start_time_seconds": start,
                "duration_seconds": duration,
                # Reference video frames and their soundtrack are conditioned
                # only for the generated temporal extent. Keep the source
                # segment duration for metadata/validation, and expose the
                # bounded duration separately for audio extraction.
                "audio_duration_seconds": min(
                    duration,
                    float(target_frame_count) / MINIMAX_H3_FPS if target_frame_count > 0 else duration,
                ),
            }
        )
    decode_frames = frame_workers > 0 and target_frame_count > 0 and direct_reference_decode_supported()
    try:
        for index, (item, meta) in enumerate(zip(prepared, metas)):
            source, width, height = item["original_path"], item["width"], item["height"]
            resize = None
            if tier is not None and (width, height) != (meta["width"], meta["height"]):
                resize = (width, height)
                width, height = meta["width"], meta["height"]
            start, duration = item["start_time_seconds"], item["duration_seconds"]
            if decode_frames:
                item["frames"] = ReferenceVideoFrames(
                    source,
                    width=width,
                    height=height,
                    frame_count=target_frame_count,
                    start_time_seconds=start,
                    duration_seconds=duration,
                    workers=max(1, frame_workers // len(prepared)),
                    stream_count=meta["stream_count"],
                    resize=resize,
                )
            else:
                if resize is not None:
                    item["resize"] = resize
                item_workdir = Path(workdir) / f"video_{index}"
                item_workdir.mkdir(parents=True)
                item["prepared_path"] = _transcode_reference_video(
                    source,
                    target_width=width,
                    target_height=height,
                    target_frame_count=target_frame_count,
                    workdir=str(item_workdir),
                    start_time_seconds=start,
                    duration_seconds=duration,
                    encoder_threads=None if resize is None else _SOURCE_SIZE_ENCODER_THREADS,
                )
    except BaseException:
        for item in prepared:
            if "frames" in item:
                item["frames"].cancel()
        raise
    return prepared


_RESIZE_DECODE_CHUNK = 4
_SOURCE_SIZE_ENCODER_THREADS = 8


def _resize_reference_frame(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Lanczos-resize one RGB uint8 frame to ``size`` = ``(width, height)`` with PIL."""
    return np.asarray(Image.fromarray(frame).resize(size, Image.Resampling.LANCZOS))


def load_video_frames(path: str, *, resize: tuple[int, int] | None = None) -> np.ndarray:
    """Decode every frame of ``path`` as a uint8 ``(T, H, W, 3)`` RGB array, with decord when installed, else ffmpeg.

    With ``resize=(width, height)`` each frame is Lanczos-resized as it is decoded (decord in chunks of
    ``_RESIZE_DECODE_CHUNK`` frames, ffmpeg one frame at a time), so the full-size clip is never held at once.
    Raises ``OmniClientError`` for a clip without frames or an incomplete ffmpeg stream, and
    ``subprocess.CalledProcessError`` when ffmpeg fails.
    """
    try:
        import decord
    except ImportError:
        meta = _probe_video(path)
        frame_count, width, height = int(meta["frame_count"]), int(meta["width"]), int(meta["height"])
        if resize is None:
            return _decode_video_frames_ffmpeg(path, frame_count=frame_count, width=width, height=height)
        return _decode_resized_video_frames_ffmpeg(
            path, frame_count=frame_count, width=width, height=height, size=resize
        )

    reader = decord.VideoReader(path)
    frame_count = len(reader)
    if frame_count <= 0:
        raise OmniClientError(f"video has no frames: {path}")
    if resize is None:
        return _decord_array(reader.get_batch(list(range(frame_count))))
    resized = np.empty((frame_count, resize[1], resize[0], 3), dtype=np.uint8)
    for start in range(0, frame_count, _RESIZE_DECODE_CHUNK):
        chunk = _decord_array(reader.get_batch(list(range(start, min(start + _RESIZE_DECODE_CHUNK, frame_count)))))
        for offset, frame in enumerate(chunk):
            resized[start + offset] = _resize_reference_frame(frame, resize)
    return resized


def _decord_array(frames: object) -> np.ndarray:
    """Return a decord frame batch as a NumPy array."""
    asnumpy = getattr(frames, "asnumpy", None)
    return asnumpy() if asnumpy is not None else np.asarray(frames)


def _rgb_frames_command(path: str, frame_count: int, indices: list[int] | None = None) -> list[str]:
    """Build the ffmpeg command writing ``frame_count`` RGB24 frames of ``path`` (or only ``indices``) to stdout."""
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "0", "-i", path, "-map", "0:v:0", "-an"]
    if indices is not None:
        select = "+".join(f"eq(n\\,{index})" for index in indices)
        command.extend(["-vf", f"select={select}"])
    return [*command, "-vsync", "0", "-frames:v", str(frame_count), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]


def _decode_rgb_frames(command: list[str], decode: Callable[[list[str]], np.ndarray]) -> np.ndarray:
    try:
        return decode(command)
    except subprocess.CalledProcessError as exc:
        # FFmpeg 9 removed -vsync. Older releases do not understand -fps_mode.
        if b"Unrecognized option 'vsync'" not in (exc.stderr or b""):
            raise
    sync = command.index("-vsync", command.index("-map"))
    return decode([*command[:sync], "-fps_mode", "passthrough", *command[sync + 2 :]])


def _decode_resized_video_frames_ffmpeg(
    path: str, *, frame_count: int, width: int, height: int, size: tuple[int, int]
) -> np.ndarray:
    """Stream ``frame_count`` ``width`` x ``height`` RGB frames from ffmpeg, Lanczos-resizing each to ``size``.

    Holds one source frame at a time and kills ffmpeg if decoding is interrupted. Raises ``OmniClientError`` for
    an invalid request or a stream that is not exactly ``frame_count`` frames, and ``subprocess.CalledProcessError``
    when ffmpeg exits non-zero.
    """
    _check_decode_request(path, frame_count, width, height)
    resized = np.empty((frame_count, size[1], size[0], 3), dtype=np.uint8)
    source = np.empty((height, width, 3), dtype=np.uint8)
    view = memoryview(source).cast("B")

    def decode(command: list[str]) -> np.ndarray:
        decoded = 0
        # Drain errors independently of stdout so a full stderr pipe cannot stall the stream.
        with tempfile.TemporaryFile() as errors:
            with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors) as process:
                try:
                    for index in range(frame_count):
                        filled = 0
                        while filled < len(view) and (read := process.stdout.readinto(view[filled:])):
                            filled += read
                        decoded += filled
                        if filled != len(view):
                            break
                        resized[index] = _resize_reference_frame(source, size)
                    decoded += len(process.stdout.read())
                except BaseException:
                    process.kill()
                    raise
            if process.returncode:
                errors.seek(0)
                raise subprocess.CalledProcessError(process.returncode, command, stderr=errors.read())
        if decoded != frame_count * len(view):
            raise OmniClientError(f"decoded {decoded} bytes from {path}, expected {frame_count * len(view)}")
        return resized

    return _decode_rgb_frames(_rgb_frames_command(path, frame_count), decode)


def _check_decode_request(path: str, frame_count: int, width: int, height: int) -> None:
    """Raise ``OmniClientError`` for a non-positive frame count or frame size."""
    if frame_count <= 0:
        raise OmniClientError(f"video has no frames: {path}")
    if width <= 0 or height <= 0:
        raise OmniClientError(f"video has invalid dimensions {width}x{height}: {path}")


def _decode_video_frames_ffmpeg(
    path: str,
    *,
    frame_count: int,
    width: int,
    height: int,
    indices: list[int] | None = None,
) -> np.ndarray:
    frame_count = int(frame_count)
    width = int(width)
    height = int(height)
    _check_decode_request(path, frame_count, width, height)
    if indices is not None and (not indices or any(index < 0 or index >= frame_count for index in indices)):
        raise OmniClientError(f"invalid frame indices for {path}: {indices}")

    output_frame_count = frame_count if indices is None else len(indices)

    def decode(command: list[str]) -> np.ndarray:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
        )
        frame_size = width * height * 3
        expected_size = output_frame_count * frame_size
        if len(result.stdout) != expected_size:
            raise OmniClientError(f"decoded {len(result.stdout)} bytes from {path}, expected {expected_size}")
        return np.frombuffer(result.stdout, dtype=np.uint8).reshape(
            output_frame_count,
            height,
            width,
            3,
        )

    return _decode_rgb_frames(_rgb_frames_command(path, output_frame_count, indices), decode)


def sample_reference_video_frames(
    prepared_path: str,
    *,
    decoded_frames: np.ndarray | None = None,
) -> dict[str, Any]:
    if decoded_frames is None:
        meta = _probe_video(prepared_path)
        frame_count = int(meta["frame_count"])
    else:
        decoded_frames = np.asarray(decoded_frames)
        if decoded_frames.ndim != 4 or decoded_frames.shape[-1] != 3 or len(decoded_frames) <= 0:
            raise OmniClientError(
                f"decoded reference video frames must have shape [T, H, W, 3], got {decoded_frames.shape}"
            )
        frame_count = len(decoded_frames)
    ratio = MINIMAX_H3_FPS / MINIMAX_H3_QWEN_VIDEO_SAMPLE_FPS
    indices: list[int] = []
    cursor = 0.0
    while True:
        frame_index = int(round(cursor))
        if frame_index >= frame_count:
            break
        if not indices or frame_index > indices[-1]:
            indices.append(frame_index)
        cursor += ratio
    if not indices:
        raise OmniClientError(f"no frames sampled from {prepared_path}")

    if decoded_frames is None:
        decoded_frames = _decode_video_frames_ffmpeg(
            prepared_path,
            frame_count=frame_count,
            indices=indices,
            width=meta["width"],
            height=meta["height"],
        )
    else:
        decoded_frames = decoded_frames[indices]
    frames = [np.asarray(frame) for frame in decoded_frames]

    timestamps = [index / MINIMAX_H3_QWEN_VIDEO_SAMPLE_FPS for index in range(len(indices))]
    timestamps += [timestamps[-1]] * ((-len(timestamps)) % MINIMAX_H3_QWEN_TEMPORAL_PATCH)
    block_timestamps = [
        (timestamps[index] + timestamps[index + MINIMAX_H3_QWEN_TEMPORAL_PATCH - 1]) / 2
        for index in range(
            0,
            len(timestamps),
            MINIMAX_H3_QWEN_TEMPORAL_PATCH,
        )
    ]
    return {
        "frames": frames,
        "block_timestamps": block_timestamps,
    }


def _soundfile_to_waveform(path: str) -> tuple[torch.Tensor, int]:
    import soundfile as sf

    data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    # soundfile is (samples, channels); torchaudio.load is (channels, samples).
    waveform = torch.from_numpy(data).t().contiguous()
    return waveform, int(sample_rate)


def load_audio_file(path: str) -> tuple[torch.Tensor, int]:
    """Load an audio file as ``(waveform[C, T] float32, sample_rate)``.

    torchaudio 2.6+ routes ``load`` through TorchCodec, whose wheels do not load
    on aarch64 with a CPU-only torch (they link CUDA libraries that are absent).
    Fall back to soundfile; if the container is not libsndfile-readable (e.g.
    mp3/m4a/mp4), demux to wav with ffmpeg first so any ffmpeg-supported input
    works at its native sample rate.
    """
    try:
        import torchaudio

        return torchaudio.load(path)
    except (ImportError, RuntimeError, OSError):
        pass
    try:
        return _soundfile_to_waveform(path)
    except Exception:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="minimax_h3_audio_") as tmpdir:
            wav = str(Path(tmpdir) / "audio.wav")
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    path,
                    "-vn",
                    "-f",
                    "wav",
                    wav,
                ],
                check=True,
                stdin=subprocess.DEVNULL,
            )
            return _soundfile_to_waveform(wav)


_AUDIO_EXTRACTION_TIMEOUT_SECONDS = 120


def load_video_audio(
    path: str,
    *,
    start_time_seconds: float = 0.0,
    duration_seconds: float | None = None,
) -> tuple[torch.Tensor, int]:
    import tempfile

    with tempfile.TemporaryDirectory(prefix="minimax_h3_video_audio_") as tmpdir:
        output = str(Path(tmpdir) / "audio.wav")
        command = [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{float(start_time_seconds):.6f}",
            "-i",
            path,
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-f",
            "wav",
        ]
        if duration_seconds is not None:
            command.extend(["-t", f"{float(duration_seconds):.6f}"])
        command.append(output)
        subprocess.run(
            command,
            check=True,
            stdin=subprocess.DEVNULL,
            timeout=_AUDIO_EXTRACTION_TIMEOUT_SECONDS,
        )
        return load_audio_file(output)


__all__ = [
    "load_audio_file",
    "load_video_audio",
    "load_video_frames",
    "prepare_edit_video",
    "prepare_reference_videos",
    "reference_frame_workers",
    "sample_reference_video_frames",
    "validate_reference_audio_files",
    "validate_reference_audio_waveforms",
]

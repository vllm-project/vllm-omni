# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Reference media of a MAGI-2 request: grouping, limits and the pixel / waveform preprocessing before the VAEs.

Adapted from SandAI's MAGI-2 inference implementation. A request's references
are an ordered list of groups, each one of

    {"image": ...}                                 a still image
    {"video": ...} / {"video": v, "audio": a}      a video, optionally with an audio track
    {"audio": ...}                                 a standalone audio

The prompt names them ``ref_1``, ``ref_2``, ... in this order. The text encoder
sees every group in this order; the DiT sees the audios, images and videos per
kind. Images are PIL images or paths; videos and audios are file paths, because
they are resampled by ffmpeg exactly as the released pipeline does.
"""

from __future__ import annotations

import functools
import math
import os
import subprocess
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import regex as re
from PIL import Image, ImageOps

from vllm_omni.errors import OmniClientError

# Videos and every audio track keep their first 30 s.
MAX_REFERENCE_SECONDS = 30.0
MAX_REFERENCE_IMAGES, MAX_REFERENCE_VIDEOS, MAX_REFERENCE_AUDIOS = 50, 10, 10
# Each video and standalone audio runs 2-30 s, at most 60 s of either in all (with a little container slack).
CLIP_SECONDS, TOTAL_SECONDS, SECONDS_SLACK = (2.0, 30.0), 60.0, 0.1
# Reference videos are encoded at this frame rate, resized to the grid size nearest their aspect within this area.
REFERENCE_VIDEO_FPS = 12.5
REFERENCE_VIDEO_PIXELS = 896 * 512
# Reference images: fit into the nearest aspect bucket (width, height), black pad in whole 16 px cells.
IMAGE_BUCKETS = (
    (1024, 1024), (1200, 896), (896, 1200), (1248, 832), (832, 1248), (1360, 768), (768, 1360), (1440, 720),
    (720, 1440), (1568, 672), (1776, 592), (592, 1776), (2048, 512), (512, 2048),
)  # fmt: skip
PAD_CELL = 16
# A video group's ``audio`` value selecting the video file's own soundtrack.
OWN_TRACK = "track"


@functools.cache
def ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------


def _media_items(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _media_path(value: Any, kind: str) -> str:
    """A reference video / audio must be a file: ffmpeg resamples it and reads a video's own soundtrack."""

    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if isinstance(value, Mapping):
        value = value.get("original_path") or value.get("path")
    if not isinstance(value, str) or not value:
        raise OmniClientError(
            f"MAGI-2 reference {kind}s must be media files. Over /v1/videos, send them through "
            f"`input_references` or `{kind}_reference`, which keep the original file."
        )
    if not os.path.isfile(value):
        raise OmniClientError(f"MAGI-2 reference {kind} file does not exist: {value}")
    return value


def _index(value: Any, count: int, kind: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < count:
        raise OmniClientError(
            f"MAGI-2 reference group names {kind} {value!r}, but the request carries {count} {kind} input(s)"
        )
    return value


def build_reference_groups(
    images: Sequence[Any],
    videos: Sequence[Any],
    audios: Sequence[Any],
    spec: Any = None,
    *,
    first_frame: int | None = None,
) -> list[dict[str, Any]]:
    """The ordered reference groups of a request.

    ``spec`` is the request's ``reference_groups``: a list of ``{"image": i}``,
    ``{"video": j}``, ``{"video": j, "audio": "track"}``, ``{"video": j,
    "audio": k}`` or ``{"audio": k}``, the integers indexing the request's
    images, videos and audios. Without it every image comes first, then every
    video with its own soundtrack, then every audio. Every input must be used
    exactly once; image ``first_frame``, the clip's first frame, is not a
    reference and is left out.
    """

    video_paths = [_media_path(video, "video") for video in videos]
    audio_paths = [_media_path(audio, "audio") for audio in audios]
    if spec is None:
        spec = (
            [{"image": index} for index in range(len(images)) if index != first_frame]
            + [{"video": index, "audio": OWN_TRACK} for index in range(len(video_paths))]
            + [{"audio": index} for index in range(len(audio_paths))]
        )
    if isinstance(spec, str):
        import json

        try:
            spec = json.loads(spec) if spec.strip() else []
        except json.JSONDecodeError as exc:
            raise OmniClientError("MAGI-2 reference_groups must be a JSON list") from exc
    if not isinstance(spec, list):
        raise OmniClientError("MAGI-2 reference_groups must be a list")

    used: dict[str, set[int]] = {"image": set(), "video": set(), "audio": set()}
    if first_frame is not None:
        used["image"].add(first_frame)

    def take(kind: str, value: Any, count: int) -> int:
        index = _index(value, count, kind)
        if kind == "image" and index == first_frame:
            raise OmniClientError(f"MAGI-2 image {index} is the first frame and cannot also be a reference")
        if index in used[kind]:
            raise OmniClientError(f"MAGI-2 reference_groups uses {kind} {index} more than once")
        used[kind].add(index)
        return index

    groups: list[dict[str, Any]] = []
    for entry in spec:
        if not isinstance(entry, Mapping):
            raise OmniClientError("each MAGI-2 reference group must be an object")
        keys = {key for key in ("image", "video", "audio") if entry.get(key) is not None}
        unknown = set(entry) - {"image", "video", "audio"}
        if unknown or not keys or ("image" in keys and len(keys) != 1):
            raise OmniClientError(
                "a MAGI-2 reference group is an image, a video with an optional audio, or a standalone audio"
            )
        if "image" in keys:
            groups.append({"image": images[take("image", entry["image"], len(images))]})
        elif "video" in keys:
            video = video_paths[take("video", entry["video"], len(video_paths))]
            group: dict[str, Any] = {"video": video}
            audio = entry.get("audio")
            if audio == OWN_TRACK:
                # A video's own soundtrack is dropped when the file has no audio stream.
                if video_has_audio(video):
                    group.update(audio=video, own_track=True)
            elif audio is not None:
                group.update(audio=audio_paths[take("audio", audio, len(audio_paths))], own_track=False)
            groups.append(group)
        else:
            groups.append({"audio": audio_paths[take("audio", entry["audio"], len(audio_paths))]})

    unused = [
        f"{kind} {index}"
        for kind, count in (("image", len(images)), ("video", len(video_paths)), ("audio", len(audio_paths)))
        for index in range(count)
        if index not in used[kind]
    ]
    if unused:
        raise OmniClientError("MAGI-2 reference_groups leaves inputs unused: " + ", ".join(unused))
    _check_limits(groups)
    return groups


def split_groups(groups: list[dict[str, Any]]) -> tuple[list[Any], list[str], list[str], list[int], list[bool]]:
    """(images, videos, audios, parents, own_track): per audio, the index of its video (or -1) and whether it is
    that video file's own soundtrack."""

    images, videos, audios, parents, own_track = [], [], [], [], []
    for group in groups:
        if "image" in group:
            images.append(group["image"])
        elif "video" in group:
            videos.append(group["video"])
        if "audio" in group:
            audios.append(group["audio"])
            parents.append(len(videos) - 1 if "video" in group else -1)
            own_track.append(bool(group.get("own_track", False)))
    return images, videos, audios, parents, own_track


def _check_limits(groups: list[dict[str, Any]]) -> None:
    images, videos, audios, parents, _ = split_groups(groups)
    standalone = [audio for audio, parent in zip(audios, parents) if parent == -1]
    errors = [
        f"at most {limit} reference {name}, got {len(items)}"
        for name, items, limit in (
            ("images", images, MAX_REFERENCE_IMAGES),
            ("videos", videos, MAX_REFERENCE_VIDEOS),
            ("standalone audios", standalone, MAX_REFERENCE_AUDIOS),
        )
        if len(items) > limit
    ]
    low, high = CLIP_SECONDS
    for name, paths in (("videos", videos), ("standalone audios", standalone)):
        seconds = [value for value in map(media_seconds, paths) if value is not None]
        errors += [
            f"reference {name} run {low:g}-{high:g} s each, got {value:.2f} s"
            for value in seconds
            if not low - SECONDS_SLACK <= value <= high + SECONDS_SLACK
        ]
        if sum(seconds) > TOTAL_SECONDS + SECONDS_SLACK * len(seconds):
            errors.append(f"reference {name} run at most {TOTAL_SECONDS:g} s in all, got {sum(seconds):.2f} s")
    if errors:
        raise OmniClientError("MAGI-2 references exceed the limits: " + "; ".join(errors))


# ---------------------------------------------------------------------------
# Media probing
# ---------------------------------------------------------------------------

_STREAM = re.compile(r"^\s*Stream #")
_SAR = re.compile(r"\[SAR (\d+):(\d+) DAR")
_ROTATION = re.compile(r"display ?matrix: rotation of (-?\d+(?:\.\d+)?)|^\s*rotate\s*: (-?\d+(?:\.\d+)?)", re.I | re.M)
_DURATION = re.compile(r"^  Duration: (\d+):(\d+):(\d+(?:\.\d+)?),", re.M)


@functools.lru_cache(maxsize=256)
def _media_report(path: str, size: int, mtime_ns: int) -> str:
    del size, mtime_ns  # cache key only: a rewritten file is probed again
    return subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-i", path], capture_output=True, text=True, errors="replace"
    ).stderr


def media_report(path: str) -> str:
    """``ffmpeg -i``'s report on ``path``."""

    stat = os.stat(path)
    return _media_report(str(path), stat.st_size, stat.st_mtime_ns)


def media_seconds(path: str) -> float | None:
    match = _DURATION.search(media_report(path))
    if match is None:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def video_has_audio(path: str) -> bool:
    return any(_STREAM.match(line) and ": Audio:" in line for line in media_report(path).splitlines())


def video_size(path: str) -> tuple[int, int]:
    """Displayed (width, height) of the first video stream other than cover art.

    The coded size with the width scaled by the sample aspect ratio, swapped
    under a 90 / 270 degree rotation (ffmpeg decodes such a stream upright).
    """

    lines = media_report(path).splitlines()
    for index, line in enumerate(lines):
        if not _STREAM.match(line) or ": Video:" not in line or "(attached pic)" in line:
            continue
        size = re.search(r"\b(\d{2,5})x(\d{2,5})\b", line.split(": Video:", 1)[1])
        if size is None:
            break
        width, height = int(size[1]), int(size[2])
        if (sar := _SAR.search(line)) and int(sar[1]) > 0 and int(sar[2]) > 0:
            width = round(width * int(sar[1]) / int(sar[2]))
        block = []
        for follow in lines[index + 1 :]:
            if _STREAM.match(follow) or not follow.startswith(" "):
                break
            block.append(follow)
        rotation = 0.0
        for match in _ROTATION.finditer("\n".join(block)):
            rotation = float(match[1] or match[2])
        return (height, width) if round(rotation) % 180 else (width, height)
    raise OmniClientError(f"cannot find the video size of MAGI-2 reference {path}")


def load_image(image: Any) -> Image.Image:
    """An RGB image, EXIF orientation applied; ``image`` is a PIL image or a path."""

    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    if isinstance(image, os.PathLike):
        image = os.fspath(image)
    if not isinstance(image, str):
        raise OmniClientError(f"MAGI-2 image inputs must be PIL images or paths, got {type(image).__name__}")
    with Image.open(image) as source:
        source.load()
        return ImageOps.exif_transpose(source).convert("RGB")


# ---------------------------------------------------------------------------
# Pixels and waveforms
# ---------------------------------------------------------------------------


def resizecrop(image: Image.Image, target_height: int, target_width: int) -> Image.Image:
    """Center-crop ``image`` to the ``target_height:target_width`` aspect ratio."""

    width, height = image.size
    if width == target_width and height == target_height:
        return image
    if height / width > target_height / target_width:
        new_width, new_height = int(width), int(int(width) * target_height / target_width)
    else:
        new_width, new_height = int(int(height) * target_width / target_height), int(height)
    left, top = (width - new_width) / 2, (height - new_height) / 2
    return image.crop((left, top, (width + new_width) / 2, (height + new_height) / 2))


def prepare_first_frame(image: Any, width: int, height: int) -> np.ndarray:
    """[H, W, 3] uint8 first frame: center-cropped to the aspect ratio, then lanczos-resized."""

    frame = resizecrop(load_image(image), height, width).resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(frame).copy()


def _select_bucket(width: int, height: int) -> tuple[int, int]:
    return min(IMAGE_BUCKETS, key=lambda size: abs(math.log(width / height) - math.log(size[0] / size[1])))


def _contain_size(width: int, height: int, bucket_w: int, bucket_h: int) -> tuple[int, int]:
    if width / height > bucket_w / bucket_h:
        return bucket_w, round(height / width * bucket_w)
    if width / height < bucket_w / bucket_h:
        return round(width / height * bucket_h), bucket_h
    return bucket_w, bucket_h


def _cell_pad(pad: int) -> int:
    return (pad + PAD_CELL // 2) // PAD_CELL * PAD_CELL


def prepare_reference_image(image: Any) -> np.ndarray:
    """[1, H, W, 3] uint8 reference image: lanczos fit into its aspect bucket on black.

    Each side's pad is rounded to whole 16 px VAE cells (the image stretched
    over the rest), since a pad ending inside a cell is encoded into it as a
    dark line the model then draws.
    """

    image = load_image(image)
    width, height = _select_bucket(*image.size)
    fit_w, fit_h = _contain_size(*image.size, width, height)
    pad_w, pad_h = width - fit_w, height - fit_h
    left, right = _cell_pad(pad_w // 2), _cell_pad(pad_w - pad_w // 2)
    top, bottom = _cell_pad(pad_h // 2), _cell_pad(pad_h - pad_h // 2)
    size = (width - left - right, height - top - bottom)
    if min(size) < 1:
        left, top, size = pad_w // 2, pad_h // 2, (fit_w, fit_h)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(image.resize(size, Image.Resampling.LANCZOS), (left, top))
    return np.asarray(canvas).copy()[None]


def area_resize(width: int, height: int, max_pixels: int, multiple: int = 16) -> tuple[int, int]:
    """The (width, height) on a ``multiple`` grid nearest the source's aspect ratio with at most ``max_pixels`` and
    at most the source's area."""

    limit = min(width * height, max_pixels)
    cells = limit // (multiple * multiple)
    if cells < 1:
        raise OmniClientError(f"MAGI-2 reference video area {width * height} cannot fit one {multiple}x{multiple} cell")
    if width % multiple == height % multiple == 0 and width * height <= limit:
        return width, height
    scale = math.sqrt(limit / (width * height))
    ideal_w, ideal_h = width * scale / multiple, height * scale / multiple
    if min(ideal_w, ideal_h) < 1:
        return (multiple, cells * multiple) if ideal_w < ideal_h else (cells * multiple, multiple)
    candidates = set()
    for w in {max(1, math.floor(ideal_w)), max(1, math.ceil(ideal_w))}:
        for h in {max(1, math.floor(ideal_h)), max(1, math.ceil(ideal_h))}:
            if w * h <= cells:
                candidates.add((w, h))
        if w <= cells:
            candidates.add((w, max(1, min(math.ceil(ideal_h), cells // w))))
    for h in {max(1, math.floor(ideal_h)), max(1, math.ceil(ideal_h))}:
        if h <= cells:
            candidates.add((max(1, min(math.ceil(ideal_w), cells // h)), h))
    w, h = min(candidates, key=lambda s: (abs(math.log((s[0] / s[1]) / (width / height))), -s[0] * s[1]))
    return w * multiple, h * multiple


def _run_ffmpeg(command: list[str], path: str, what: str) -> bytes:
    try:
        return subprocess.run(command, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode(errors="replace").strip().splitlines()[-1:] or [""]
        raise OmniClientError(f"could not decode the {what} of MAGI-2 reference {path}: {detail[0]}") from exc


def prepare_reference_video(path: str) -> np.ndarray:
    """[T, H, W, 3] uint8 frames of a reference video.

    Its first 30 s at ``REFERENCE_VIDEO_FPS`` from the start of the file,
    resized by :func:`area_resize`, the last frame repeated up to 4k + 1 frames.
    """

    width, height = area_resize(*video_size(path), REFERENCE_VIDEO_PIXELS)
    command = [
        ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-threads", "1", "-filter_threads", "1",
        "-t", f"{MAX_REFERENCE_SECONDS:g}", "-i", str(path), "-map", "0:V:0", "-an", "-sn",
        "-vf", f"fps={REFERENCE_VIDEO_FPS}:start_time=0,scale={width}:{height}:flags=lanczos",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]  # fmt: skip
    stdout = _run_ffmpeg(command, path, "frames")
    frame_bytes = width * height * 3
    if not stdout or len(stdout) % frame_bytes:
        raise OmniClientError(f"could not decode complete frames of MAGI-2 reference {path}")
    frames = np.frombuffer(stdout, dtype=np.uint8).reshape(-1, height, width, 3).copy()
    padding = (1 - len(frames)) % 4
    if padding:
        frames = np.concatenate((frames, np.repeat(frames[-1:], padding, axis=0)))
    return frames


def load_reference_audio(path: str, *, own_track: bool = False) -> np.ndarray:
    """[2, S] float32 stereo waveform at 44.1 kHz of the first 30 s of ``path``'s first audio stream.

    Scaled down to at most -31 dB RMS. ``own_track``: ``path`` is a video and
    this its own track, padded with silence where it starts later than the
    frames do.
    """

    align = ["-af", "aresample=async=1:first_pts=0"] if own_track else []
    command = [
        ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-threads", "1", "-t", f"{MAX_REFERENCE_SECONDS:g}",
        "-i", str(path), "-map", "0:a:0", "-vn", *align, "-ac", "2", "-ar", "44100",
        "-acodec", "pcm_f32le", "-f", "f32le", "pipe:1",
    ]  # fmt: skip
    stdout = _run_ffmpeg(command, path, "audio")
    if not stdout or len(stdout) % 8:
        raise OmniClientError(f"MAGI-2 reference {path} has no decodable audio samples")
    waveform = np.frombuffer(stdout, dtype="<f4").reshape(-1, 2).T.copy()
    if not np.isfinite(waveform).all():
        raise OmniClientError(f"MAGI-2 reference {path} has nonfinite audio samples")
    rms = float(np.sqrt(np.mean(waveform**2)))
    if rms:
        waveform *= min(1.0, 10 ** (-31 / 20) / rms)
    return waveform


__all__ = [
    "MAX_REFERENCE_SECONDS",
    "OWN_TRACK",
    "REFERENCE_VIDEO_FPS",
    "build_reference_groups",
    "ffmpeg_exe",
    "load_image",
    "load_reference_audio",
    "media_seconds",
    "prepare_first_frame",
    "prepare_reference_image",
    "prepare_reference_video",
    "split_groups",
    "video_size",
]

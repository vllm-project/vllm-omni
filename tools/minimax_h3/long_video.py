# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Plan, generate, regenerate and splice MiniMax-H3 films longer than one request.

A film is a chain of ``POST /v1/videos`` jobs. Each later hop of a shot continues the previous hop with
``continue_from``, ``continuation_pin`` and ``continue_return_overlap``; ``regen`` replaces one hop in place
with ``continue_into``; the splice cuts every clip inside its returned overlap and encodes the film once.

The planning half is pure arithmetic over MiniMax-H3's built-in request rules: ``Geometry``, ``plan_film``
(the plan document), ``hop_request`` (one hop's request), ``reference_span`` and ``splice_pieces``. The
command half owns HTTP, the resumable ``manifest.json`` of ``--out-dir``, reference slicing and the ffmpeg
splice; ``main`` dispatches to ``cmd_plan``, ``cmd_run``, ``cmd_regen`` and ``cmd_splice``. The module
imports nothing from vLLM-Omni and needs ``requests``, ``numpy``, ``regex`` and ``ffmpeg``/``ffprobe``.

    python tools/minimax_h3/long_video.py plan --duration 40 --task t2va --prompt "A lighthouse at dusk."
    python tools/minimax_h3/long_video.py run --out-dir film --duration 40 --size 1344x768 --prompt "Dusk."
    python tools/minimax_h3/long_video.py regen --out-dir film --hop 1 --prompt "The lamp is lit."

The user guide is docs/features/minimax_h3_long_video.md.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import mimetypes
import subprocess
import sys
import tempfile
import time
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import regex as re
import requests

PLAN_VERSION = 1
SPLIT = ("auto", "always", "never")
CUT_MODES = ("hard", "chained")
PINS = ("none", "video", "all")
REROLL_STRIDE = 1000003
DESCRIPTION_KEYS = ("detailed_description:", "integrated_multimodal_description:")
RESERVED_EXTRA = (
    "continue_from",
    "continue_into",
    "continue_overlap_frames",
    "continue_return_overlap",
    "continuation_pin",
    "duration",
    "duration_seconds",
    "target",
    "long_video",
    "long_video_mode",
    "task",
)
RESERVED_FIELDS = ("prompt", "num_frames", "seconds", "fps", "seed", "extra_params")
CROSSFADE_SECONDS = 0.015
HARD_CUT_CROSSFADE_SECONDS = 0.03
LOSSLESS_CLIPS = {"crf": "0", "preset": "ultrafast", "threads": "0"}
ASPECT_RATIOS = {"21:9": 21 / 9, "16:9": 16 / 9, "4:3": 4 / 3, "1:1": 1.0, "3:4": 3 / 4, "9:16": 9 / 16}
MAX_REFERENCE_VIDEO_BYTES = 50 * 1024 * 1024
DEFAULT_BASE_URL = "http://localhost:8091"


@dataclass(frozen=True)
class Geometry:
    """MiniMax-H3 request rules that bound every hop window, in frames at ``fps``.

    A request is on the ``frame_step * n + frame_offset`` grid with at least ``min_seconds`` and at most
    ``max_frames`` frames. The new frames of a ``continue_from`` request are on the
    ``continue_from_step * n + continue_from_offset`` grid and the overlap on the
    ``overlap_step * n + overlap_offset`` grid. A continued hop's new frames are whole multiples of
    ``audio_grid_frames``, the frames of 5 audio latents at 40 Hz, so every overlap starts on an audio
    latent. One chain spans at most ``max_chain_seconds`` of the server's timeline, and one reference-video
    slice at most ``max_reference_seconds``. Only ``overlap_frames`` is meant to be changed; the other defaults are
    the server's.

    Raises:
        ValueError: ``overlap_frames`` is off its grid or leaves no legal window.
    """

    fps: int = 24
    frame_step: int = 17
    frame_offset: int = 5
    min_seconds: float = 4.0
    max_frames: int = 362
    continue_from_step: int = 17
    continue_from_offset: int = 0
    overlap_step: int = 17
    overlap_offset: int = 5
    overlap_frames: int = 22
    audio_grid_frames: int = 3
    max_chain_seconds: float = 300.0
    max_reference_seconds: float = 15.0

    def __post_init__(self) -> None:
        """Raise ValueError when ``overlap_frames`` is off its grid or leaves no legal window."""
        overlap = self.overlap_frames
        if overlap < self.overlap_offset or (overlap - self.overlap_offset) % self.overlap_step:
            raise ValueError(
                f"overlap_frames must be on the {self.overlap_step}n+{self.overlap_offset} grid, got {overlap}"
            )
        if not self.legal_windows():
            raise ValueError(f"overlap_frames={overlap} leaves no legal window")

    @property
    def min_new_frames(self) -> int:
        """Return the fewest frames a request, or the new frames of a continued hop, may carry."""
        return math.ceil(self.min_seconds * self.fps)

    @property
    def max_chain_frames(self) -> int:
        """Return the latest timeline frame at which one chain may end."""
        return int(self.max_chain_seconds * self.fps)

    @property
    def max_reference_frames(self) -> int:
        """Return the longest reference-video slice one request may carry, in frames."""
        return int(self.max_reference_seconds * self.fps)

    def request_windows(self) -> list[int]:
        """Return every request length on the frame grid from ``min_seconds`` to ``max_frames``, ascending."""
        grid = range(self.frame_offset, self.max_frames + 1, self.frame_step)
        return [window for window in grid if window >= self.min_new_frames]

    def legal_windows(self) -> list[int]:
        """Return the windows a hop may use, ascending.

        A legal window is a request length that is valid as a first hop and as a ``continue_from`` hop: its
        new frames (window minus overlap) are on the ``continue_from`` and audio grids, last at least
        ``min_seconds`` and outnumber the overlap, so a regenerated hop has new frames between its overlaps.
        """
        overlap = self.overlap_frames
        return [
            window
            for window in self.request_windows()
            if (window - overlap - self.continue_from_offset) % self.continue_from_step == 0
            and (window - overlap) % self.audio_grid_frames == 0
            and window - overlap >= max(self.min_new_frames, overlap + 1)
        ]


def default_hop_frames(task: str | None, tracking: bool) -> int:
    """Return the default hop window: 124 frames with a reference video, 175 for FL2VA, 277 otherwise.

    Args:
        task: ``t2va``, ``fl2va``, ``ref2va`` or None.
        tracking: whether a reference video drives the motion.
    """
    if tracking:
        return 124
    return 175 if task == "fl2va" else 277


def snap(window: int, geometry: Geometry) -> int:
    """Return the legal window of ``geometry`` nearest to ``window``; a tie goes to the longer window."""
    return min(geometry.legal_windows(), key=lambda legal: (abs(legal - window), -legal))


def segment_bounds(segments: list[dict], fps: int) -> list[tuple[int, int]]:
    """Return the half-open film frame range of each storyboard segment.

    Args:
        segments: storyboard segments, each an object with a positive ``duration`` in seconds and a
            non-empty ``prompt``.
        fps: frame rate; each boundary is the cumulative duration in frames, rounded.

    Raises:
        ValueError: a segment is not an object or has an invalid duration or prompt.
    """
    edges, seconds = [0], 0.0
    for n, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise ValueError(f"segment {n}: must be an object with a duration and a prompt")
        duration = segment.get("duration")
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not 0 < duration < math.inf:
            raise ValueError(f"segment {n}: duration must be a positive number of seconds")
        if not isinstance(segment.get("prompt"), str) or not segment["prompt"].strip():
            raise ValueError(f"segment {n}: prompt must be a non-empty string")
        seconds += duration
        if not math.isfinite(seconds * fps):
            raise ValueError(f"segment {n}: the storyboard is {seconds:g} s long, too long to plan")
        edges.append(round(seconds * fps))
    return list(zip(edges[:-1], edges[1:]))


def with_opening(prompt: str, opening: str) -> str:
    """Return ``prompt`` with ``opening`` added, for the film's first hop.

    The opening goes right after ``detailed_description:`` or ``integrated_multimodal_description:`` when
    the prompt has one, and in front of the prompt otherwise. A blank opening returns ``prompt`` unchanged.
    """
    opening = opening.strip()
    if not opening:
        return prompt
    for key in DESCRIPTION_KEYS:
        at = prompt.find(key)
        if at >= 0:
            at += len(key)
            rest = prompt[at:]
            return prompt[:at] + ("\n" if rest.startswith("\n") else " ") + opening + rest
    return f"{opening}\n\n{prompt}"


def _choice(name: str, value: str, choices: tuple[str, ...]) -> None:
    """Raise ValueError naming ``name`` unless ``value`` is one of ``choices``."""
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}, got {value!r}")


def _clean_cuts(cuts: Sequence[int], frames: int, min_gap: int, warnings: list[str]) -> list[int]:
    """Return the sorted distinct cuts at least ``min_gap`` frames from the previous kept cut and the end.

    The film starts at frame 0 and ends at ``frames``; each dropped cut appends a warning to ``warnings``.
    """
    kept: list[int] = []
    for cut in sorted({int(c) for c in cuts}):
        if cut - (kept[-1] if kept else 0) < min_gap or frames - cut < min_gap:
            warnings.append(f"cut at frame {cut} dropped: closer than {min_gap} frames to the previous cut or the end")
        else:
            kept.append(cut)
    return kept


def _native(geometry: Geometry, frames: int) -> list[int]:
    """Return the one-request window list of a ``frames``-frame shot: the shortest request that covers it."""
    return [min(window for window in geometry.request_windows() if window >= frames)]


def _chain_windows(frames: int, window: int, last: int, geometry: Geometry) -> list[int]:
    """Return the windows of one chain over ``frames`` frames.

    Every hop uses ``window`` until the frames left from the next hop's start fit in ``last``; the chain
    then ends with the shortest legal window that reaches its end.
    """
    windows: list[int] = []
    end = 0
    while True:
        start = end - geometry.overlap_frames if windows else 0
        if frames - start <= last:
            return [*windows, min(legal for legal in geometry.legal_windows() if legal >= frames - start)]
        windows.append(window)
        end = start + window


def _custom_windows(frames: int, hops: list[int], geometry: Geometry, warnings: list[str]) -> list[int]:
    """Return the requested windows of one chain, each snapped to a legal window.

    Args:
        frames: chain length in frames.
        hops: requested window of each hop, in chain order.
        geometry: request rules.
        warnings: receives a warning for each snapped window.

    Raises:
        ValueError: a hop starts after the chain ends, or the hops do not cover ``frames``.
    """
    windows: list[int] = []
    end = 0
    for k, value in enumerate(hops):
        if k and end >= frames:
            raise ValueError(f"custom hops: hop {k} starts after the film ends at frame {frames}")
        window = snap(int(value), geometry)
        if window != value:
            warnings.append(f"hop {k}: window {value} snapped to {window}")
        windows.append(window)
        end += window - (geometry.overlap_frames if k else 0)
    if end < frames:
        raise ValueError(f"custom hops cover {end} frames, the film needs {frames}")
    return windows


def _segment(bounds: list[tuple[int, int]], start: int, end: int) -> int:
    """Return the segment that holds most of the frames ``[start, end)``; a tie goes to the earlier one."""
    return max(range(len(bounds)), key=lambda n: (min(end, bounds[n][1]) - max(start, bounds[n][0]), -n))


def _reference(start: int, window: int, source: int, geometry: Geometry, warnings: list[str]) -> dict:
    """Return a hop's reference slice ``{"start", "frames"}``.

    The slice starts at film frame ``start`` and lasts ``window`` frames, at most the per-request reference
    limit. A start past the end of the ``source``-frame reference holds its last frame, with a warning.
    """
    if start >= source:
        warnings.append(f"the reference video ends before frame {start}; its last frame is held")
        start = source - 1
    return {"start": start, "frames": min(window, geometry.max_reference_frames)}


def plan_film(
    frames: int | None = None,
    *,
    prompt: str = "",
    segments: list[dict] | None = None,
    cuts: Sequence[int] = (),
    reference_frames: int | None = None,
    task: str | None = None,
    split: str = "auto",
    hop_frames: int | None = None,
    hops: list[int] | None = None,
    cut_mode: str = "hard",
    overlap_frames: int | None = None,
    pin_head: str = "video",
    connect_point: int | None = None,
    seed: int = 0,
    seed_stride: int = 10007,
    opening: str = "",
) -> dict:
    """Plan a film as chains of requests and return the plan document.

    Args:
        frames: film length; required without ``segments``, and equal to their length with them.
        prompt: prompt of every hop; required without ``segments`` and ignored with them.
        segments: storyboard segments (see ``segment_bounds``); their boundaries become cuts.
        cuts: film frames where a new shot starts.
        reference_frames: frame count of the 24 FPS reference video that drives the motion, or None.
        task: ``t2va``, ``fl2va`` or ``ref2va``; selects the default window.
        split: ``auto`` plans one request for a shot that fits one (one tracking window with a reference
            video), ``always`` plans hops, ``never`` plans one request for the whole film.
        hop_frames: window of every hop of a chain but the last, snapped to a legal window; with a reference
            video also the longest shot that one request covers.
        hops: windows of the film's one chain, each snapped to a legal window; replaces ``hop_frames``.
        cut_mode: ``hard`` plans each shot as its own chain, ``chained`` one chain whose cuts time prompts.
        overlap_frames: overlap of every continued hop; None keeps the server's 22 frames.
        pin_head: ``continuation_pin`` of every continued hop.
        connect_point: overlap frame where consecutive clips are spliced; None takes the overlap's middle.
        seed: seed of the plan's first hop.
        seed_stride: seed step from one hop of the plan to the next.
        opening: text added to the first hop's prompt only (see ``with_opening``).

    Returns:
        The plan document of the user guide: ``version``, ``geometry``, ``job``, ``film_frames``, ``shots``,
        ``hops`` and ``warnings``. Every clip starts at its window start; the ``keep`` ranges of the hops
        cover each frame of the film exactly once.

    Raises:
        ValueError: an argument is invalid or inconsistent, the film does not fit one request with
            ``split="never"``, or a shot needs a chain past ``Geometry.max_chain_seconds``.
    """
    geometry = Geometry() if overlap_frames is None else Geometry(overlap_frames=overlap_frames)
    overlap = geometry.overlap_frames
    _choice("split", split, SPLIT)
    _choice("cut_mode", cut_mode, CUT_MODES)
    _choice("pin_head", pin_head, PINS)
    if reference_frames is not None and reference_frames < 1:
        raise ValueError("the reference video has no frames")
    connect_point = overlap // 2 if connect_point is None else connect_point
    if overlap < 11:
        raise ValueError(f"a {overlap}-frame overlap is too short to splice inside")
    if not 5 <= connect_point <= overlap - 6:
        raise ValueError(f"connect_point must be in [5, {overlap - 6}] for a {overlap}-frame overlap")
    warnings: list[str] = []
    bounds = segment_bounds(segments, geometry.fps) if segments else None
    texts = [segment["prompt"] for segment in segments or []]
    if bounds:
        if frames is not None and frames != bounds[-1][1]:
            raise ValueError(f"the segments last {bounds[-1][1]} frames, not {frames}")
        frames = bounds[-1][1]
        cuts = [*cuts, *(start for start, _ in bounds[1:])]
    if frames is None or frames < 1:
        raise ValueError("the film needs at least one frame")
    if not bounds and not prompt.strip():
        raise ValueError("a prompt or segments are required")
    tracking = reference_frames is not None
    requested = hop_frames or default_hop_frames(task, tracking)
    window = snap(requested, geometry)
    if window != requested:
        warnings.append(f"hop_frames {requested} snapped to {window}")
    cuts = _clean_cuts(cuts, frames, geometry.fps, warnings)
    edges = [0, *cuts, frames] if cuts and cut_mode == "hard" else [0, frames]
    if split != "never":
        for s, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
            if end - start > geometry.max_chain_frames:
                raise ValueError(
                    f"shot {s}: {end - start} frames exceed the {geometry.max_chain_frames}-frame "
                    f"({geometry.max_chain_seconds:g} s) limit of one chain; add a cut"
                )
    native_limit = window if tracking else geometry.max_frames
    last_limit = window if tracking or task == "fl2va" else geometry.legal_windows()[-1]
    chained = "tracking" if tracking else "continuous"
    if split == "never":
        if frames > geometry.max_frames:
            raise ValueError(f"split=never: {frames} frames exceed one request of {geometry.max_frames}")
        if cuts:
            warnings.append("split=never: the cuts are ignored")
        if hops:
            warnings.append("split=never: the hops are ignored")
        chains = [(0, frames, "native", _native(geometry, frames))]
    elif cuts and cut_mode == "hard":
        if hops:
            raise ValueError("hops list the windows of one chain; with cuts, set cut_mode=chained")
        chains = []
        for start, end in zip(edges[:-1], edges[1:]):
            if split == "auto" and end - start <= native_limit:
                chains.append((start, end, "native", _native(geometry, end - start)))
            else:
                chains.append((start, end, chained, _chain_windows(end - start, window, last_limit, geometry)))
    elif split == "auto" and frames <= native_limit:
        if hops:
            warnings.append("hops are ignored: the film fits one request (set split=always)")
        chains = [(0, frames, "native", _native(geometry, frames))]
    else:
        windows = _custom_windows(frames, hops, geometry, warnings) if hops else None
        chains = [(0, frames, chained, windows or _chain_windows(frames, window, last_limit, geometry))]
    shots: list[dict] = []
    out: list[dict] = []
    used: set[int] = set()
    for s, (shot_start, shot_end, policy, windows) in enumerate(chains):
        length = shot_end - shot_start
        first, start, end = len(out), 0, 0
        for k, window_frames in enumerate(windows):
            start = end - overlap if k else 0
            end = start + window_frames
            index = len(out)
            head = overlap if k else 0
            tail = length - start if k + 1 == len(windows) else window_frames - overlap + connect_point
            segment = _segment(bounds, shot_start + start + head, shot_start + min(end, length)) if bounds else 0
            used.add(segment)
            out.append(
                {
                    "index": index,
                    "shot": s,
                    "k": k,
                    "window": window_frames,
                    "num_frames": window_frames - head,
                    "global_start": shot_start + start,
                    "parent": index - 1 if k else None,
                    "seed": seed + index * seed_stride,
                    "prompt": texts[segment] if bounds else prompt,
                    "reference": None
                    if reference_frames is None
                    else _reference(shot_start + start, window_frames, reference_frames, geometry, warnings),
                    "keep": [connect_point if k else 0, tail],
                }
            )
        if end > geometry.max_chain_frames:
            raise ValueError(
                f"shot {s}: {length} frames need a chain that ends at frame {end}, past the "
                f"{geometry.max_chain_frames}-frame ({geometry.max_chain_seconds:g} s) limit of one chain; add a cut"
            )
        for cut in cuts:
            for hop in out[first + 1 :]:
                if hop["global_start"] <= cut < hop["global_start"] + overlap:
                    warnings.append(
                        f"cut at frame {cut} falls in hop {hop['index']}'s held head "
                        f"[{hop['global_start']}, {hop['global_start'] + overlap})"
                    )
        shots.append({"index": s, "start": shot_start, "frames": length, "policy": policy})
    out[0]["prompt"] = with_opening(out[0]["prompt"], opening)
    warnings += [
        f"segment {n} is not used: no hop has most of its new frames in it" for n in range(len(texts)) if n not in used
    ]
    return {
        "version": PLAN_VERSION,
        "geometry": {"fps": geometry.fps, "overlap_frames": overlap, "legal_windows": geometry.legal_windows()},
        "job": {
            "split": split,
            "cut_mode": cut_mode,
            "pin_head": pin_head,
            "connect_point": connect_point,
            "seed": seed,
            "seed_stride": seed_stride,
        },
        "film_frames": frames,
        "shots": shots,
        "hops": out,
        "warnings": warnings,
    }


def reference_span(plan: dict, index: int, source_frames: int) -> tuple[int, int]:
    """Return the half-open frames of the normalized reference to cut for hop ``index`` of ``plan``.

    The span ends at the end of the hop's shot and of the ``source_frames``-frame reference at the latest;
    ``cut_reference`` pads it to the slice length.
    """
    hop = plan["hops"][index]
    shot = plan["shots"][hop["shot"]]
    start = hop["reference"]["start"]
    return start, min(start + hop["reference"]["frames"], shot["start"] + shot["frames"], source_frames)


def hop_request(
    plan: dict,
    index: int,
    video_ids: Sequence[str | None] = (),
    *,
    reroll: int = 0,
    prompt: str | None = None,
    regenerate: bool = False,
) -> dict:
    """Return hop ``index``'s request as ``{"prompt", "num_frames", "seed", "extra_params"}``.

    A continued hop asks for its new frames with ``continue_from`` (its parent's video id),
    ``continue_overlap_frames``, ``continuation_pin`` and ``continue_return_overlap``. With ``regenerate``, a
    hop that a later hop continues also sends ``continue_into`` (that hop's video id), so the new clip ends
    with the latents the next clip continued from.

    Args:
        plan: plan document from ``plan_film``.
        index: hop index in the plan.
        video_ids: current video id of each hop, indexed like the plan's hops.
        reroll: re-roll number; re-roll r adds ``REROLL_STRIDE * r`` to the planned seed.
        prompt: replaces the planned prompt.
        regenerate: whether the request replaces the hop's clip in place.

    Raises:
        ValueError: the video id of a hop that the request continues from or into is missing.
    """
    hops = plan["hops"]
    hop = hops[index]
    links = {"continue_from": hop["parent"]}
    if regenerate and index + 1 < len(hops) and hops[index + 1]["parent"] == index:
        links["continue_into"] = index + 1
    extra: dict = {}
    for key, other in links.items():
        if other is None:
            continue
        video_id = video_ids[other] if other < len(video_ids) else None
        if not video_id:
            raise ValueError(f"hop {index} needs the video id of hop {other}")
        extra[key] = video_id
    if extra:
        extra["continue_overlap_frames"] = plan["geometry"]["overlap_frames"]
        extra["continuation_pin"] = plan["job"]["pin_head"]
    if "continue_from" in extra:
        extra["continue_return_overlap"] = True
    return {
        "prompt": hop["prompt"] if prompt is None else prompt,
        "num_frames": hop["num_frames"],
        "seed": hop["seed"] + REROLL_STRIDE * reroll,
        "extra_params": extra,
    }


def splice_pieces(plan: dict) -> list[dict]:
    """Return, per hop of ``plan``, the clip frames and the audio it contributes to the film.

    Each piece is ``{"hop", "frames", "audio", "audio_offset", "crossfade"}``: the kept clip frames, the
    half-open audio span in film seconds, where that audio starts in the clip, and whether it crossfades
    from the previous piece (every piece but the first). Consecutive hops of a shot meet at the connect
    point; the last piece of a shot runs to the end of the shot.
    """
    fps = plan["geometry"]["fps"]
    hops, shots = plan["hops"], plan["shots"]
    starts = [(hop["global_start"] + hop["keep"][0]) / fps for hop in hops]
    pieces = []
    for hop in hops:
        index = hop["index"]
        shot = shots[hop["shot"]]
        joined = index + 1 < len(hops) and hops[index + 1]["parent"] == index
        pieces.append(
            {
                "hop": index,
                "frames": hop["keep"],
                "audio": [starts[index], starts[index + 1] if joined else (shot["start"] + shot["frames"]) / fps],
                "audio_offset": hop["keep"][0] / fps,
                "crossfade": index > 0,
            }
        )
    return pieces


class RequestRefusedError(RuntimeError):
    """The server refused a request with a 4xx status, at ``POST /v1/videos`` or as the job's error code."""


def ffmpeg(*args: str) -> bytes:
    """Run ffmpeg quietly with ``args`` and return its stdout.

    Raises:
        subprocess.CalledProcessError: ffmpeg failed; the error carries its stderr.
    """
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y", *args], check=True, capture_output=True
    ).stdout


def probe(path: Path) -> dict:
    """Return the streams of ``path`` keyed by codec type (``video``, ``audio``), with packet counts.

    Raises:
        subprocess.CalledProcessError: ffprobe failed.
    """
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-show_streams", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {stream["codec_type"]: stream for stream in json.loads(out)["streams"]}


def video_frames(path: Path) -> int:
    """Return the frame count of ``path``, counted as video packets.

    Raises:
        subprocess.CalledProcessError: ffprobe failed.
        KeyError: ``path`` has no video stream.
    """
    return int(probe(path)["video"]["nb_read_packets"])


def normalize_reference(src: Path, dst: Path, fps: int) -> int:
    """Re-encode reference video ``src`` to ``dst`` and return its frame count.

    ``dst`` is yuv420p H.264 at ``fps``, with 48 kHz stereo AAC when ``src`` has audio.

    Raises:
        subprocess.CalledProcessError: ffmpeg or ffprobe failed.
        KeyError: ``src`` has no video stream.
    """
    audio = ["-c:a", "aac", "-ar", "48000", "-ac", "2"] if "audio" in probe(src) else ["-an"]
    ffmpeg("-i", str(src), "-vf", f"fps={fps},format=yuv420p", "-c:v", "libx264", "-crf", "15", *audio, str(dst))
    return video_frames(dst)


def cut_reference(src: Path, dst: Path, start: int, end: int, frames: int, fps: int) -> None:
    """Write frames ``[start, end)`` of ``src`` to ``dst`` as exactly ``frames`` frames at ``fps``.

    Past ``end`` the video holds its last frame and the audio, when ``src`` has audio, is silent.

    Raises:
        subprocess.CalledProcessError: ffmpeg or ffprobe failed.
    """
    graph = f"[0:v]trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS,tpad=stop=-1:stop_mode=clone,"
    graph += f"trim=end_frame={frames}[v]"
    maps = ["-map", "[v]"]
    if "audio" in probe(src):
        graph += f";[0:a]atrim=start={start / fps:.6f}:end={end / fps:.6f},asetpts=PTS-STARTPTS,"
        graph += f"apad=whole_dur={frames / fps:.6f}[a]"
        maps += ["-map", "[a]", "-c:a", "aac", "-ar", "48000", "-ac", "2"]
    ffmpeg("-i", str(src), "-filter_complex", graph, *maps, "-c:v", "libx264", "-crf", "15", "-r", str(fps), str(dst))


def parse_scene_times(log: str, fps: int) -> list[int]:
    """Return the sorted distinct frames, at ``fps``, of the ``pts_time`` values in an ffmpeg showinfo log."""
    return sorted({round(float(t) * fps) for t in re.findall(r"pts_time:([0-9.]+)", log)})


def detect_cuts(path: Path, fps: int, threshold: float) -> list[int]:
    """Return the frames of ``path`` whose ffmpeg scene score exceeds ``threshold``.

    Raises:
        subprocess.CalledProcessError: ffmpeg failed.
    """
    select = f"select='gt(scene,{threshold})',showinfo"
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-an", "-vf", select, "-f", "null", "-"]
    return parse_scene_times(subprocess.run(command, check=True, capture_output=True, text=True).stderr, fps)


def decode_audio(path: Path, sample_rate: int) -> np.ndarray:
    """Return the audio of ``path`` as float32 of shape ``(2, samples)`` at ``sample_rate``, empty without audio.

    Raises:
        subprocess.CalledProcessError: ffmpeg or ffprobe failed.
    """
    if "audio" not in probe(path):
        return np.zeros((2, 0), np.float32)
    pcm = ffmpeg("-i", str(path), "-vn", "-ac", "2", "-ar", str(sample_rate), "-f", "f32le", "-")
    return np.frombuffer(pcm, np.float32).reshape(-1, 2).T


def crossfade_samples(plan: dict, piece: dict, sample_rate: int) -> int:
    """Return the crossfade into ``piece`` in samples: 30 ms at a hard cut, 15 ms within a shot, else 0."""
    if not piece["crossfade"]:
        return 0
    hard_cut = plan["hops"][piece["hop"]]["parent"] is None
    return round((HARD_CUT_CROSSFADE_SECONDS if hard_cut else CROSSFADE_SECONDS) * sample_rate)


def film_audio(plan: dict, pieces: list[dict], clips: list[Path], sample_rate: int) -> np.ndarray:
    """Return the film's audio track as float32 of shape ``(2, samples)``.

    Each piece's audio, read from ``audio_offset`` into its clip and padded with silence when the clip is
    short, fills the piece's film-time span and fades in linearly over the previous piece for
    ``crossfade_samples``. The track lasts exactly ``film_frames / fps`` seconds.

    Args:
        plan: plan document.
        pieces: ``splice_pieces(plan)``.
        clips: the clip file of each piece.
        sample_rate: sample rate of the track.

    Raises:
        subprocess.CalledProcessError: ffmpeg or ffprobe failed on a clip.
    """
    fades = [crossfade_samples(plan, piece, sample_rate) for piece in pieces]
    total = round(plan["film_frames"] / plan["geometry"]["fps"] * sample_rate)
    film = np.zeros((2, total + max(fades, default=0)), np.float32)
    for j, (piece, clip) in enumerate(zip(pieces, clips)):
        start, end = (round(t * sample_rate) for t in piece["audio"])
        offset = round(piece["audio_offset"] * sample_rate)
        length = end - start + (fades[j + 1] if j + 1 < len(pieces) else 0)
        pcm = decode_audio(clip, sample_rate)[:, offset : offset + length]
        pcm = np.pad(pcm, ((0, 0), (0, length - pcm.shape[1])))
        fade = fades[j]
        if fade:
            ramp = np.linspace(0.0, 1.0, fade, endpoint=False, dtype=np.float32)
            pcm[:, :fade] = film[:, start : start + fade] * (1 - ramp) + pcm[:, :fade] * ramp
        film[:, start : start + length] = pcm
    return film[:, :total]


def write_wav(path: Path, pcm: np.ndarray, sample_rate: int) -> None:
    """Write ``pcm``, ``(channels, samples)`` floats clipped to [-1, 1], to ``path`` as 16-bit WAV.

    Raises:
        OSError: ``path`` cannot be written.
    """
    with wave.open(str(path), "wb") as out:
        out.setnchannels(pcm.shape[0])
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").T.tobytes())


def splice(out_dir: Path) -> Path:
    """Splice the film of ``out_dir``'s manifest and return its path.

    Every clip's video is trimmed to its kept frames and the film is encoded once, with the audio of
    ``film_audio``. The film goes to a partial file that replaces the previous film only once its frame
    count matches the plan.

    Raises:
        ValueError: a hop has no up-to-date clip, or ``manifest.json`` is not JSON.
        RuntimeError: the spliced film does not have the plan's frame count.
        OSError: ``manifest.json`` cannot be read, or the audio track or the film cannot be written.
        subprocess.CalledProcessError: ffmpeg or ffprobe failed.
    """
    manifest = load_manifest(out_dir)
    unmade = unmade_hops(manifest)
    if unmade:
        raise ValueError(f"no up-to-date clip for hop {', '.join(map(str, unmade))}: finish the film with run --resume")
    plan = manifest["plan"]
    pieces = splice_pieces(plan)
    clips = [out_dir / manifest["hops"][piece["hop"]]["file"] for piece in pieces]
    sample_rate = int(probe(clips[0]).get("audio", {}).get("sample_rate", 48000))
    wav = out_dir / "film.wav"
    inputs = [arg for clip in clips for arg in ("-i", str(clip))]
    graph = ";".join(
        f"[{j}:v]trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS[v{j}]"
        for j, (a, b) in enumerate(piece["frames"] for piece in pieces)
    )
    graph += ";" + "".join(f"[v{j}]" for j in range(len(pieces))) + f"concat=n={len(pieces)}:v=1:a=0[v]"
    film = out_dir / manifest["film"]
    partial = film.with_name(f"{film.stem}.partial{film.suffix}")
    fps = plan["geometry"]["fps"]
    video = ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(fps)]
    audio = ["-c:a", "aac", "-b:a", "192k"]
    maps = ["-filter_complex", graph, "-map", "[v]", "-map", f"{len(pieces)}:a"]
    try:
        write_wav(wav, film_audio(plan, pieces, clips, sample_rate), sample_rate)
        ffmpeg(*inputs, "-i", str(wav), *maps, *video, *audio, str(partial))
        frames = video_frames(partial)
        if frames != plan["film_frames"]:
            raise RuntimeError(f"{film} has {frames} frames, the plan has {plan['film_frames']}")
        partial.replace(film)
    finally:
        wav.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
    return film


def unmade_hops(manifest: dict) -> list[int]:
    """Return the hops of ``manifest`` that have no up-to-date clip, ascending.

    A hop is unmade when it has no clip, its parent is unmade, or its clip neither continues the parent's
    current clip nor is the clip that the parent's current clip was regenerated into with ``continue_into``.
    """
    entries, unmade = manifest["hops"], []
    for index, entry in enumerate(entries):
        parent = manifest["plan"]["hops"][index]["parent"]
        current = (
            parent is None
            or entry.get("continue_from") == entries[parent].get("video_id")
            or entries[parent].get("continue_into") == entry.get("video_id")
        )
        if not entry.get("file") or parent in unmade or not current:
            unmade.append(index)
    return unmade


def load_manifest(out_dir: Path) -> dict:
    """Return the manifest of ``out_dir``.

    Raises:
        OSError: ``manifest.json`` cannot be read.
        ValueError: it is not JSON.
    """
    return json.loads((out_dir / "manifest.json").read_text())


def save_manifest(out_dir: Path, manifest: dict) -> None:
    """Write ``manifest`` to ``out_dir/manifest.json`` through a temporary file that replaces it.

    Raises:
        OSError: the temporary file cannot be written or cannot replace ``manifest.json``.
    """
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1))
    tmp.replace(out_dir / "manifest.json")


def submit(base_url: str, fields: dict, files: list[Path]) -> str:
    """Post one ``/v1/videos`` job and return its id.

    Args:
        base_url: server URL without a trailing slash.
        fields: form fields, as strings.
        files: files uploaded as ``input_references``, in order.

    Raises:
        RequestRefusedError: the server answered with a 4xx status.
        RuntimeError: it answered with a 5xx status or without a job id.
        requests.RequestException: the request failed, or the reply is not JSON.
    """
    with contextlib.ExitStack() as stack:
        parts: list[tuple[str, tuple]] = [(key, (None, value)) for key, value in fields.items()]
        parts += [
            (
                "input_references",
                (path.name, stack.enter_context(path.open("rb")), mimetypes.guess_type(path.name)[0] or "video/mp4"),
            )
            for path in files
        ]
        response = requests.post(f"{base_url}/v1/videos", files=parts, timeout=600)
    if response.status_code >= 400:
        error = RequestRefusedError if response.status_code < 500 else RuntimeError
        raise error(f"POST /v1/videos returned {response.status_code}: {response.text}")
    body = response.json()
    video_id = body.get("id") if isinstance(body, dict) else None
    if not isinstance(video_id, str) or not video_id:
        raise RuntimeError(f"POST /v1/videos returned no job id: {response.text}")
    return video_id


def wait(base_url: str, video_id: str, poll_seconds: float, timeout: float) -> None:
    """Poll job ``video_id`` every ``poll_seconds`` until it completes.

    A reply whose job status is ``failed`` raises the job's error whatever its HTTP status; the message is
    the error's ``message``, or the error itself when it is a string. Any other reply with an HTTP error
    status raises ``requests.HTTPError``.

    Args:
        base_url: server URL without a trailing slash.
        video_id: job id that ``POST /v1/videos`` returned.
        poll_seconds: seconds between two status requests.
        timeout: seconds after which a job still queued or in progress raises TimeoutError.

    Raises:
        RequestRefusedError: the job failed with a 4xx error code.
        RuntimeError: the job failed with another code or none, or a 2xx reply is JSON but not an object
            or has an unknown status.
        TimeoutError: the job is still queued or in progress after ``timeout`` seconds.
        requests.HTTPError: a reply that is not a failed job has an HTTP error status, 404 for a job the
            server no longer knows.
        requests.RequestException: the server could not be reached, or a 2xx reply is not JSON
            (``requests.JSONDecodeError``).
    """
    deadline = time.monotonic() + timeout
    while True:
        response = requests.get(f"{base_url}/v1/videos/{video_id}", timeout=60)
        try:
            job = response.json()
        except ValueError:
            response.raise_for_status()
            raise
        if not isinstance(job, dict):
            response.raise_for_status()
            raise RuntimeError(f"{video_id} returned no job: {response.text}")
        if job.get("status") == "failed":
            error = job.get("error")
            error = error if isinstance(error, dict) else {"message": error if isinstance(error, str) else None}
            code = error.get("code")
            refused = isinstance(code, int) and 400 <= code < 500
            raise (RequestRefusedError if refused else RuntimeError)(
                f"{video_id} failed ({code}): {error.get('message')}"
            )
        response.raise_for_status()
        status = job.get("status")
        if status == "completed":
            return
        if status not in ("queued", "in_progress"):
            raise RuntimeError(f"{video_id} has an unknown status: {status!r}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"{video_id} is still {status} after {timeout:g} s")
        time.sleep(poll_seconds)


def download(base_url: str, video_id: str, path: Path) -> None:
    """Stream the video of job ``video_id`` to ``path``.

    Raises:
        requests.RequestException: the download failed; ``path`` may hold part of the video.
        OSError: ``path`` cannot be written.
    """
    with requests.get(f"{base_url}/v1/videos/{video_id}/content", stream=True, timeout=600) as response:
        response.raise_for_status()
        with path.open("wb") as out:
            for chunk in response.iter_content(1 << 20):
                out.write(chunk)


def reference_slice(out_dir: Path, manifest: dict, index: int) -> Path:
    """Return hop ``index``'s reference slice under ``out_dir/refs``, cutting it on first use.

    The slice is cut to a partial file that is renamed once complete, so an interrupted cut is redone.

    Raises:
        ValueError: the slice exceeds the server's reference-video upload limit.
        subprocess.CalledProcessError: ffmpeg or ffprobe failed.
    """
    plan, request = manifest["plan"], manifest["request"]
    path = out_dir / "refs" / f"hop_{index:03d}.mp4"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        partial = path.with_name(f"{path.stem}.partial.mp4")
        start, end = reference_span(plan, index, request["reference_frames"])
        frames = plan["hops"][index]["reference"]["frames"]
        cut_reference(out_dir / request["reference"], partial, start, end, frames, plan["geometry"]["fps"])
        partial.replace(path)
    size = path.stat().st_size
    if size > MAX_REFERENCE_VIDEO_BYTES:
        raise ValueError(
            f"{path} is {size / 2**20:.1f} MiB, over the server's {MAX_REFERENCE_VIDEO_BYTES >> 20} MiB reference "
            "video limit: scale the reference video down and run again in a new --out-dir"
        )
    return path


def missing_source(message: str, extra: dict) -> tuple[str, str] | None:
    """Return ``(key, video id)`` when ``message`` refuses a source clip that the server does not hold.

    Two refusals qualify, for ``continue_from`` and ``continue_into`` alike: the API server's
    ``<key> video '<id>' is unknown, expired or has not completed.`` and the DiT worker's
    ``no cached latents for <key>='<id>'``. The id must be the one the hop's ``extra`` sent for that key;
    any other message returns None.
    """
    for key in ("continue_from", "continue_into"):
        source = extra.get(key)
        if isinstance(source, str) and (
            f"{key} video {source!r} is unknown" in message or f"no cached latents for {key}={source!r}" in message
        ):
            return key, source
    return None


def generate(
    out_dir: Path,
    manifest: dict,
    index: int,
    args: argparse.Namespace,
    *,
    reroll: int,
    prompt: str | None,
    regenerate: bool,
    resume: str = "run --resume",
) -> dict:
    """Generate a clip for hop ``index`` and return its new manifest entry.

    The job is recorded as the hop's ``pending`` job, and the manifest saved, as soon as the server accepts
    it; a recorded job with the same server and fields is waited for instead of being submitted again.
    While polling (see ``wait``), the record stays and ``resume`` is named as the command that waits for
    the job after a timeout, an interrupt, a status request that fails, a status reply with an HTTP error
    status other than 404 that is not a failed job, or a 2xx status reply that is not JSON
    (``requests.JSONDecodeError`` is a ``requests.RequestException``). The record is dropped for a 404, for
    a failed job whatever the HTTP status, and for a 2xx status reply that is JSON but not an object or has
    an unknown status. A job that completed keeps its record when the download fails or the clip has
    another frame count than the window, so ``resume`` downloads it again.

    Args:
        out_dir: film directory.
        manifest: manifest of ``out_dir``; the hop's entry is updated in place while a job is recorded.
        index: hop index.
        args: parsed options; ``poll_seconds`` and ``timeout`` are read.
        reroll: re-roll number of the new clip.
        prompt: prompt of the new clip, or None for the planned prompt.
        regenerate: send ``continue_into`` when a later hop continues this one.
        resume: command that waits for a job left running or downloads a completed one again.

    Returns:
        ``{"video_id", "file", "reroll", "prompt"}`` and the ``continue_from`` and ``continue_into`` ids sent.

    Raises:
        RuntimeError: the server refused or failed the job, answered without a job id or with a 2xx status
            reply that is JSON but not a job with a known status (see ``submit`` and ``wait``), or the clip
            has another frame count than the window. A refusal of a source the server no longer holds names
            the hop to regenerate from; another 4xx refusal of a ``continue_into`` request suggests
            ``regen --onward``. A wrong frame count names ``resume``, and for a hop that has a clip
            ``regen --reroll`` with the first re-roll after ``reroll`` that the hop has not used, otherwise
            a new ``--out-dir``.
        ValueError: a hop that the request continues from or into has no video id, or the hop's reference
            slice exceeds the server's reference-video upload limit.
        TimeoutError: the job did not finish within ``args.timeout``.
        KeyboardInterrupt: waiting was interrupted.
        requests.RequestException: the server could not be reached, a status reply has an HTTP error
            status or is not JSON, or the download failed.
        OSError: an uploaded file cannot be read, or the manifest, the reference slice or the clip cannot be
            written.
        subprocess.CalledProcessError: ffmpeg or ffprobe failed on the reference slice or the clip.
    """
    plan, request = manifest["plan"], manifest["request"]
    hop = plan["hops"][index]
    fps = plan["geometry"]["fps"]
    video_ids = [entry.get("video_id") for entry in manifest["hops"]]
    body = hop_request(plan, index, video_ids, reroll=reroll, prompt=prompt, regenerate=regenerate)
    files = [] if hop["reference"] is None else [reference_slice(out_dir, manifest, index)]
    extra = request["extra_params"]
    if extra.get("task") == "fl2va" and index:
        extra = {**extra, "task": "t2va"}
    else:
        files += [Path(image) for image in request["images"]]
    fields = {
        **request["fields"],
        "prompt": body["prompt"],
        "num_frames": str(body["num_frames"]),
        "fps": str(fps),
        "seed": str(body["seed"]),
        "extra_params": json.dumps({**extra, **body["extra_params"]}),
    }
    pending = manifest["hops"][index].get("pending")
    entry = {key: value for key, value in manifest["hops"][index].items() if key != "pending"}
    job = {"base_url": manifest["base_url"], "fields": fields}
    try:
        if pending is not None and {key: pending[key] for key in job} == job:
            video_id = pending["video_id"]
        else:
            video_id = submit(manifest["base_url"], fields, files)
            manifest["hops"][index] = {**entry, "pending": {"video_id": video_id, **job}}
            save_manifest(out_dir, manifest)
        print(f"hop {index}: {video_id} ({body['num_frames']} frames, seed {body['seed']})", flush=True)
        try:
            wait(manifest["base_url"], video_id, args.poll_seconds, args.timeout)
        except (TimeoutError, KeyboardInterrupt, requests.RequestException) as exc:
            if not isinstance(exc, requests.HTTPError) or getattr(exc.response, "status_code", None) != 404:
                message = f"{video_id} keeps running: {resume} waits for it instead of submitting it again"
                print(message, file=sys.stderr)
                raise
            manifest["hops"][index] = entry
            save_manifest(out_dir, manifest)
            raise
        except RuntimeError:
            manifest["hops"][index] = entry
            save_manifest(out_dir, manifest)
            raise
    except RequestRefusedError as exc:
        missing = missing_source(str(exc), body["extra_params"])
        if missing is not None:
            key, source = missing
            owner = video_ids.index(source) if source in video_ids else None
            start = index if key == "continue_into" else owner
            where = "" if owner is None else f", the clip of hop {owner},"
            how = "" if start is None else f"; regenerate from hop {start} with regen --hop {start} --onward"
            first = start
            while first is not None and plan["hops"][first]["parent"] is not None:
                first = plan["hops"][first]["parent"]
            if first != start:
                how += f" (from hop {first}, the shot's first hop, if hop {start}'s own source is gone too)"
            raise RuntimeError(
                f"{exc}\nthe server holds no completed {source}{where} because its latents expired, were evicted "
                f"or deleted, or are not finished{how}"
            ) from None
        if "continue_into" in body["extra_params"]:
            raise RuntimeError(f"{exc}\nthe server refused continue_into: regenerate with --onward instead") from None
        raise
    name = f"hop_{index:03d}_r{reroll}.mp4"
    download(manifest["base_url"], video_id, out_dir / name)
    frames = video_frames(out_dir / name)
    if frames != hop["window"]:
        if entry.get("file"):
            used = {entry["reroll"], *(old["reroll"] for old in entry.get("history", []))}
            unused = reroll + 1
            while unused in used:
                unused += 1
            way_out = f"regen --hop {index} --reroll {unused} makes a new clip"
        else:
            way_out = "a new --out-dir plans the film again"
        raise RuntimeError(
            f"hop {index}: {video_id} returned {frames} frames, the plan expects {hop['window']}; "
            f"{resume} downloads it again, and {way_out}"
        )
    manifest["hops"][index] = entry
    sources = {
        key: body["extra_params"][key] for key in ("continue_from", "continue_into") if key in body["extra_params"]
    }
    return {"video_id": video_id, "file": name, "reroll": reroll, "prompt": body["prompt"], **sources}


def replaced(old: dict, new: dict) -> dict:
    """Return entry ``new``, changed in place, with ``old``'s clip, if any, appended to ``old``'s history."""
    if old.get("file"):
        new["history"] = [*old.get("history", []), {key: old[key] for key in ("video_id", "file", "reroll", "prompt")}]
    return new


def job_task(args: argparse.Namespace) -> str:
    """Return ``--task``, else ``ref2va`` with a reference video, ``fl2va`` with ``--image``, else ``t2va``."""
    if args.task:
        return args.task
    if args.reference_video:
        return "ref2va"
    return "fl2va" if args.image else "t2va"


def check_first_frame(plan: dict, request: dict) -> None:
    """Refuse an FL2VA plan of several hops that its later T2VA hops cannot follow.

    Only the plan's first hop sends the FL2VA image; every later hop is a T2VA request. Such a plan takes
    one image without ``frame_index`` or ``frame_indices``, and needs a size when it has a later shot or
    an ``aspect_ratio``.

    Raises:
        ValueError: the request template does not meet these conditions.
    """
    extra = request["extra_params"]
    if extra.get("task") != "fl2va" or len(plan["hops"]) == 1:
        return
    if len(request["images"]) != 1 or {"frame_index", "frame_indices"} & set(extra):
        raise ValueError("an FL2VA plan of several hops takes one first-frame image; later hops continue as T2VA")
    later_shot = any(hop["parent"] is None for hop in plan["hops"][1:])
    sized = {"width", "height"} <= set(request["fields"])
    if not sized and (later_shot or "aspect_ratio" in {**request["fields"], **extra}):
        raise ValueError(
            "an FL2VA plan of several hops needs --size when it has a later shot or an aspect_ratio: "
            "those T2VA hops may not get the canvas of the first frame"
        )


def make_plan(args: argparse.Namespace, work: Path) -> tuple[dict, Path | None, int | None]:
    """Plan the film of the parsed options and return ``(plan, reference, reference_frames)``.

    A reference video is first normalized to 24 FPS as ``work/reference.mp4``. The film length is
    ``--frames``, else ``--duration``, else the storyboard's, else the reference video's.

    Raises:
        ValueError: the storyboard or an option is invalid (see ``plan_film``).
        OSError: an input file cannot be read.
        subprocess.CalledProcessError: ffmpeg or ffprobe failed.
    """
    fps = Geometry().fps
    reference = None
    reference_frames = None
    if args.reference_video:
        reference = work / "reference.mp4"
        reference_frames = normalize_reference(Path(args.reference_video), reference, fps)
    segments = None
    if args.storyboard:
        storyboard = json.loads(Path(args.storyboard).read_text())
        if (
            not isinstance(storyboard, dict)
            or storyboard.get("type") != "segments"
            or not isinstance(storyboard.get("segments"), list)
        ):
            raise ValueError('the storyboard must be {"type": "segments", "segments": [{"duration", "prompt"}, ...]}')
        segments = storyboard["segments"]
    frames = args.frames
    if frames is None and args.duration is not None:
        if not math.isfinite(args.duration * fps):
            raise ValueError(f"--duration {args.duration:g} s is too long to plan")
        frames = round(args.duration * fps)
    if frames is None and segments is None:
        frames = reference_frames
    cuts = [int(c) for c in args.cuts.split(",")] if args.cuts else []
    if args.detect_cuts:
        if reference is None:
            raise ValueError("--detect-cuts needs --reference-video")
        cuts += detect_cuts(reference, fps, args.cut_threshold)
    prompt = Path(args.prompt_file).read_text() if args.prompt_file else args.prompt or ""
    plan = plan_film(
        frames,
        prompt=prompt,
        segments=segments,
        cuts=cuts,
        reference_frames=reference_frames,
        task=job_task(args),
        split=args.split,
        hop_frames=args.hop_frames,
        hops=[int(h) for h in args.hops.split(",")] if args.hops else None,
        cut_mode=args.cut_mode,
        overlap_frames=args.overlap_frames,
        pin_head=args.pin_head,
        connect_point=args.connect_point,
        seed=args.seed,
        seed_stride=args.seed_stride,
        opening=args.opening or "",
    )
    return plan, reference, reference_frames


def frame_size(value: str) -> str:
    """Return the ``--size`` argument ``value`` as ``"<width>x<height>"``.

    Raises:
        argparse.ArgumentTypeError: ``value`` is not ``WIDTHxHEIGHT`` with two positive integers.
    """
    match = re.fullmatch(r"([0-9]+)[xX]([0-9]+)", value)
    sides = [int(side) for side in match.groups()] if match else []
    if not sides or min(sides) < 1:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT with two positive integers, got {value!r}")
    return f"{sides[0]}x{sides[1]}"


def nonnegative_seconds(value: str) -> float:
    """Return the ``--duration``, ``--poll-seconds`` or ``--timeout`` argument ``value`` as a float.

    Raises:
        argparse.ArgumentTypeError: ``value`` is not a finite number of at least 0.
    """
    try:
        number = float(value)
    except ValueError:
        number = math.nan
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError(f"expected a finite number of seconds of at least 0, got {value!r}")
    return number + 0.0


def aspect_ratio(width: int, height: int) -> str:
    """Return the supported aspect ratio nearest to ``width``:``height`` on a log scale."""
    return min(ASPECT_RATIOS, key=lambda name: abs(math.log(width / height / ASPECT_RATIOS[name])))


def request_template(args: argparse.Namespace) -> dict:
    """Return the request template of every hop, ``{"fields", "extra_params", "images"}``, from the options.

    It adds the task and lossless clip encoding, unless ``--extra-params`` sets ``video_codec_options``.
    With ``--size`` it adds the width and height, and for T2VA and FL2VA the nearest supported aspect
    ratio unless one is set.

    Raises:
        ValueError: ``--extra-params`` is not a JSON object, a ``--field`` is not ``KEY=VALUE``, or either
            sets a key the planner owns.
    """
    extra = json.loads(args.extra_params) if args.extra_params else {}
    if not isinstance(extra, dict):
        raise ValueError("--extra-params must be a JSON object")
    clash = sorted(set(extra) & set(RESERVED_EXTRA))
    if clash:
        raise ValueError(f"--extra-params may not set {', '.join(clash)}: the planner owns them")
    extra["task"] = job_task(args)
    extra.setdefault("video_codec_options", LOSSLESS_CLIPS)
    fields = {}
    for field in args.field:
        key, sep, value = field.partition("=")
        if not key or not sep:
            raise ValueError(f"--field takes KEY=VALUE, got {field!r}")
        fields[key] = value
    clash = sorted(set(fields) & set(RESERVED_FIELDS))
    if clash:
        raise ValueError(f"--field may not set {', '.join(clash)}: the planner owns them")
    if args.size:
        fields["width"], fields["height"] = args.size.lower().split("x")
        if extra["task"] != "ref2va" and "aspect_ratio" not in {**fields, **extra}:
            fields["aspect_ratio"] = aspect_ratio(int(fields["width"]), int(fields["height"]))
    return {"fields": fields, "extra_params": extra, "images": [str(Path(image).resolve()) for image in args.image]}


def cmd_plan(args: argparse.Namespace) -> None:
    """Print the plan document of the options as JSON; nothing is generated.

    Raises:
        ValueError: the storyboard or an option is invalid (see ``make_plan``).
        OSError: the storyboard, the prompt file or the reference video cannot be read.
        subprocess.CalledProcessError: ffmpeg or ffprobe failed on the reference video.
    """
    with tempfile.TemporaryDirectory() as work:
        plan = make_plan(args, Path(work))[0]
    print(json.dumps(plan, indent=1))


def cmd_run(args: argparse.Namespace) -> None:
    """Plan a film into ``--out-dir``, generate every hop without an up-to-date clip and splice the film.

    With ``--resume`` the manifest's plan and request template are kept and the planning and request
    options given anyway are named on stderr as ignored; ``--base-url`` replaces the manifest's server.
    Every reference slice is cut before the first request.

    Raises:
        SystemExit: ``manifest.json`` exists and ``--resume`` is not given.
        ValueError: an option or the storyboard is invalid (see ``request_template``, ``make_plan`` and
            ``check_first_frame``), ``manifest.json`` is not JSON, or a reference slice exceeds the server's
            upload limit.
        OSError: an input file or ``manifest.json`` cannot be read, or a file in ``--out-dir`` cannot be
            written.
        RuntimeError: a hop failed or its clip has another frame count (see ``generate``), or the film
            does not have the plan's frame count (see ``splice``).
        TimeoutError: a hop did not finish within ``--timeout``; its job stays recorded.
        KeyboardInterrupt: waiting was interrupted; the job stays recorded.
        requests.RequestException: the server could not be reached, or a status reply or a download failed
            (see ``generate``).
        subprocess.CalledProcessError: ffmpeg or ffprobe failed.
    """
    out_dir = Path(args.out_dir)
    if args.resume:
        ignored = [action.option_strings[0] for action in args.planned if getattr(args, action.dest) != action.default]
        if ignored:
            print(f"warning: run --resume keeps the manifest's plan; ignoring {', '.join(ignored)}", file=sys.stderr)
        manifest = load_manifest(out_dir)
        if args.base_url:
            manifest["base_url"] = args.base_url.rstrip("/")
            save_manifest(out_dir, manifest)
    elif (out_dir / "manifest.json").exists():
        raise SystemExit(f"{out_dir / 'manifest.json'} exists: pass --resume or use another --out-dir")
    else:
        request = request_template(args)
        base_url = (args.base_url or DEFAULT_BASE_URL).rstrip("/")
        out_dir.mkdir(parents=True, exist_ok=True)
        plan, reference, reference_frames = make_plan(args, out_dir)
        check_first_frame(plan, request)
        for warning in plan["warnings"]:
            print(f"warning: {warning}", file=sys.stderr)
        request["reference"] = reference.name if reference else None
        request["reference_frames"] = reference_frames
        manifest = {
            "base_url": base_url,
            "plan": plan,
            "request": request,
            "hops": [{} for _ in plan["hops"]],
            "film": "film.mp4",
        }
        save_manifest(out_dir, manifest)
    for index, hop in enumerate(manifest["plan"]["hops"]):
        if hop["reference"] is not None:
            reference_slice(out_dir, manifest, index)
    for index in range(len(manifest["hops"])):
        if index in unmade_hops(manifest):
            old = manifest["hops"][index]
            new = generate(
                out_dir, manifest, index, args, reroll=next_reroll(old), prompt=old.get("prompt"), regenerate=False
            )
            manifest["hops"][index] = replaced(old, new)
            save_manifest(out_dir, manifest)
    print(splice(out_dir))


def next_reroll(entry: dict) -> int:
    """Return one past the highest re-roll that ``entry``'s clip and its history used; 0 without a clip."""
    return max((entry.get("reroll", -1), *(old["reroll"] for old in entry.get("history", []))), default=-1) + 1


def cmd_regen(args: argparse.Namespace) -> None:
    """Regenerate ``--hop`` in place, or with ``--onward`` the rest of its shot, and splice the film again.

    In place, a hop that a later hop continues sends ``continue_into``, so the next clip stays valid. With
    ``--onward``, the hop and every later hop of its shot are generated as plain continuations, hops without
    a clip yet included. While a hop has no up-to-date clip the film is not spliced, and those hops are
    named for ``run --resume``.

    Raises:
        ValueError: the hop is outside the plan, has no clip, or continues a hop without an up-to-date
            clip, ``--reroll`` names a re-roll the hop has already used, ``manifest.json`` is not JSON, or a
            reference slice exceeds the server's upload limit.
        OSError: ``manifest.json`` or an uploaded file cannot be read, or a file in ``--out-dir`` cannot be
            written.
        RuntimeError: a hop failed or its clip has another frame count (see ``generate``), or the film
            does not have the plan's frame count (see ``splice``).
        TimeoutError: a hop did not finish within ``--timeout``; its job stays recorded.
        KeyboardInterrupt: waiting was interrupted; the job stays recorded.
        requests.RequestException: the server could not be reached, or a status reply or a download failed
            (see ``generate``).
        subprocess.CalledProcessError: ffmpeg or ffprobe failed.
    """
    out_dir = Path(args.out_dir)
    manifest = load_manifest(out_dir)
    hops = manifest["plan"]["hops"]
    if not 0 <= args.hop < len(hops):
        raise ValueError(f"--hop {args.hop} is outside the plan's hops 0 to {len(hops) - 1}")
    if hops[args.hop]["parent"] in unmade_hops(manifest):
        raise ValueError(
            f"hop {args.hop} continues hop {hops[args.hop]['parent']}, which has no up-to-date clip: "
            "finish the film with run --resume first"
        )
    end = args.hop + 1
    while args.onward and end < len(hops) and hops[end]["parent"] == end - 1:
        end += 1
    missing = [index for index in range(args.hop, end) if not manifest["hops"][index].get("file")]
    if missing and (missing[0] == args.hop or not args.onward):
        raise ValueError(f"hop {missing[0]} has no clip yet: finish the film with run --resume first")
    made = manifest["hops"][args.hop]
    if args.reroll is not None and args.reroll in {made["reroll"], *(old["reroll"] for old in made.get("history", []))}:
        raise ValueError(f"hop {args.hop} already has a clip of re-roll {args.reroll}: pick another --reroll")
    if args.base_url:
        manifest["base_url"] = args.base_url.rstrip("/")
    for index in range(args.hop, end):
        old = manifest["hops"][index]
        first = index == args.hop
        new = generate(
            out_dir,
            manifest,
            index,
            args,
            reroll=args.reroll if first and args.reroll is not None else next_reroll(old),
            prompt=args.prompt if first and args.prompt is not None else old.get("prompt"),
            regenerate=not args.onward,
            resume="the same regen" if first else "run --resume",
        )
        manifest["hops"][index] = replaced(old, new)
        save_manifest(out_dir, manifest)
    unmade = unmade_hops(manifest)
    if unmade and not args.no_splice:
        hops_left = ", ".join(map(str, unmade))
        print(
            f"not spliced: no up-to-date clip for hop {hops_left}; finish the film with run --resume", file=sys.stderr
        )
    elif not args.no_splice:
        print(splice(out_dir))


def cmd_splice(args: argparse.Namespace) -> None:
    """Splice the film of ``--out-dir`` again from its manifest and print its path.

    Raises:
        ValueError: a hop has no up-to-date clip, or ``manifest.json`` is not JSON.
        RuntimeError: the spliced film does not have the plan's frame count.
        OSError: ``manifest.json`` cannot be read, or the audio track or the film cannot be written.
        subprocess.CalledProcessError: ffmpeg or ffprobe failed.
    """
    print(splice(Path(args.out_dir)))


def add_planner_args(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    """Add the options that shape the plan to ``parser`` and return their actions."""
    length = parser.add_mutually_exclusive_group()
    text = parser.add_mutually_exclusive_group()
    return [
        length.add_argument("--frames", type=int, help="Film length in frames"),
        length.add_argument("--duration", type=nonnegative_seconds, help="Film length in seconds"),
        text.add_argument("--prompt", help="One prompt for every hop"),
        text.add_argument("--prompt-file", help="Read the prompt for every hop from a file"),
        parser.add_argument(
            "--storyboard", help='JSON {"type": "segments", "segments": [{"duration", "prompt"}, ...]}'
        ),
        parser.add_argument("--cuts", help="Comma-separated cut frames"),
        parser.add_argument("--reference-video", help="Reference video that drives the motion (sliced per hop)"),
        parser.add_argument("--detect-cuts", action="store_true", help="Add the reference video's scene cuts"),
        parser.add_argument("--cut-threshold", type=float, default=0.3, help="ffmpeg scene score for --detect-cuts"),
        parser.add_argument(
            "--image",
            action="append",
            default=[],
            help="Ref2VA reference image for every hop, or the FL2VA first frame",
        ),
        parser.add_argument(
            "--task",
            choices=("t2va", "fl2va", "ref2va"),
            help="Default: ref2va with --reference-video, fl2va with --image, else t2va",
        ),
        parser.add_argument("--split", choices=SPLIT, default="auto"),
        parser.add_argument(
            "--hop-frames", type=int, help="Window of every hop (default 124 tracking, 175 FL2VA, else 277)"
        ),
        parser.add_argument("--hops", help="Comma-separated windows of one chain, each snapped to a legal window"),
        parser.add_argument("--cut-mode", choices=CUT_MODES, default="hard"),
        parser.add_argument("--overlap-frames", type=int, help="Overlap of every hop (default 22)"),
        parser.add_argument("--pin-head", choices=PINS, default="video"),
        parser.add_argument(
            "--connect-point", type=int, help="Overlap frame where hops are spliced (default overlap // 2)"
        ),
        parser.add_argument("--seed", type=int, default=0),
        parser.add_argument("--seed-stride", type=int, default=10007),
        parser.add_argument("--opening", help="Text added to the first hop's prompt only"),
    ]


def add_server_args(parser: argparse.ArgumentParser) -> None:
    """Add the job polling options to ``parser``."""
    parser.add_argument(
        "--poll-seconds", type=nonnegative_seconds, default=2.0, help="Seconds between two status requests"
    )
    parser.add_argument("--timeout", type=nonnegative_seconds, default=3600.0, help="Seconds to wait for one hop")


def main(argv: list[str] | None = None) -> None:
    """Run the command line on ``argv``, or on ``sys.argv[1:]`` when it is None.

    Server, HTTP, file and ffmpeg errors end the command with ``SystemExit`` and their message, ffmpeg's
    stderr included, instead of a traceback.
    """
    parser = argparse.ArgumentParser(description="Plan, generate, regenerate and splice MiniMax H3 long videos")
    sub = parser.add_subparsers(dest="command", required=True)
    plan_cmd = sub.add_parser("plan", help="Print the hop plan as JSON; generates nothing")
    add_planner_args(plan_cmd)
    plan_cmd.set_defaults(func=cmd_plan)
    run = sub.add_parser("run", help="Generate every hop and splice the film")
    planned = add_planner_args(run)
    add_server_args(run)
    run.add_argument(
        "--base-url", help=f"Server URL (default {DEFAULT_BASE_URL}); with --resume, replaces the manifest's"
    )
    run.add_argument("--out-dir", required=True)
    run.add_argument(
        "--resume",
        action="store_true",
        help="Make the hops an existing manifest lacks or that continue a replaced clip, waiting for recorded jobs",
    )
    planned += [
        run.add_argument("--size", type=frame_size, help="WIDTHxHEIGHT for every hop"),
        run.add_argument("--field", action="append", default=[], help="Extra form field KEY=VALUE for every hop"),
        run.add_argument("--extra-params", help="JSON object merged into every hop's extra_params"),
    ]
    run.set_defaults(func=cmd_run, planned=planned)
    regen = sub.add_parser("regen", help="Regenerate one hop in place and splice again")
    add_server_args(regen)
    regen.add_argument("--out-dir", required=True)
    regen.add_argument("--base-url", help="Replaces the manifest's server URL")
    regen.add_argument("--hop", type=int, required=True)
    regen.add_argument("--prompt")
    regen.add_argument(
        "--reroll", type=int, help="Re-roll number (default: one past the highest re-roll the hop has used)"
    )
    regen.add_argument(
        "--onward", action="store_true", help="Also regenerate every later hop of the shot, without continue_into"
    )
    regen.add_argument("--no-splice", action="store_true")
    regen.set_defaults(func=cmd_regen)
    splice_parser = sub.add_parser("splice", help="Splice the film again from the manifest")
    splice_parser.add_argument("--out-dir", required=True)
    splice_parser.set_defaults(func=cmd_splice)
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr or ""
        raise SystemExit(f"error: {exc}\n{stderr.strip()[-2000:]}".strip()) from None
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from None


if __name__ == "__main__":
    main()

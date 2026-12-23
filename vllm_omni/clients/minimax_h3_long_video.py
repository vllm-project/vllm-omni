# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

PLAN_VERSION = 1
SPLIT = ("auto", "always", "never")
HOP_LOGIC = ("auto", "fixed", "custom")
CUT_MODES = ("hard", "chained")
PINS = ("none", "video", "all")
SUPPORT = ("supported", "unknown", "unsupported")
REROLL_STRIDE = 1000003
DESCRIPTION_KEYS = ("detailed_description:", "integrated_multimodal_description:")
CONCAT_WARNING = (
    "clips are concatenated at the overlap end without continue_return_overlap; "
    "the previous hop's last audio latent stays in the film"
)
CAPABILITY_KEYS = {
    "fps": "fps",
    "min_seconds": "min_seconds",
    "max_frames": "max_frames",
    "default_overlap_frames": "overlap_frames",
    "audio_grid_frames": "audio_grid_frames",
    "max_timeline_seconds": "max_chain_seconds",
}
CAPABILITY_GRIDS = {"frame_grid": "frame", "continue_from_grid": "continue_from", "overlap_grid": "overlap"}


@dataclass(frozen=True)
class Geometry:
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
    audio_grid_latents: int = 5
    max_chain_seconds: float = 300.0
    continue_from: bool = True
    pin_modes: tuple[str, ...] = PINS
    return_overlap: bool = True
    continue_into: str = "supported"
    max_reference_seconds: float = 15.0

    def __post_init__(self) -> None:
        overlap = self.overlap_frames
        if overlap < self.overlap_offset or (overlap - self.overlap_offset) % self.overlap_step:
            raise ValueError(
                f"overlap_frames must be on the {self.overlap_step}n+{self.overlap_offset} grid, got {overlap}"
            )
        if not self.legal_windows():
            raise ValueError(f"overlap_frames={overlap} leaves no legal window")

    @classmethod
    def from_capabilities(cls, block: Mapping[str, object]) -> Geometry:
        declared = {name: block.get(key) for key, name in CAPABILITY_KEYS.items()}
        for key, prefix in CAPABILITY_GRIDS.items():
            grid = block.get(key)
            if isinstance(grid, dict):
                declared |= {f"{prefix}_{part}": grid.get(part) for part in ("step", "offset")}
        pin_modes = block.get("pin_modes")
        return cls(
            **{name: type(getattr(cls, name))(value) for name, value in declared.items() if value is not None},
            continue_from=block.get("support") != "unsupported",
            pin_modes=tuple(pin_modes) if isinstance(pin_modes, (list, tuple)) else PINS,
            return_overlap=block.get("return_overlap") != "unsupported",
            continue_into=str(block["continue_into"]) if block.get("continue_into") in SUPPORT else "unknown",
        )

    @property
    def min_new_frames(self) -> int:
        return math.ceil(self.min_seconds * self.fps)

    @property
    def max_chain_frames(self) -> int:
        return int(self.max_chain_seconds * self.fps)

    @property
    def max_reference_frames(self) -> int:
        return int(self.max_reference_seconds * self.fps)

    def request_windows(self) -> list[int]:
        grid = range(self.frame_offset, self.max_frames + 1, self.frame_step)
        return [window for window in grid if window >= self.min_new_frames]

    def legal_windows(self) -> list[int]:
        overlap = self.overlap_frames
        return [
            window
            for window in self.request_windows()
            if (window - overlap - self.continue_from_offset) % self.continue_from_step == 0
            and (window - overlap) % self.audio_grid_frames == 0
            and window - overlap >= max(self.min_new_frames, overlap + 1)
        ]

    def audio_seconds(self, frame: int) -> float:
        latents = round(frame * self.audio_grid_latents / self.audio_grid_frames)
        return latents * self.audio_grid_frames / (self.fps * self.audio_grid_latents)


def default_hop_frames(task: str | None, tracking: bool) -> int:
    if tracking:
        return 124
    return 175 if task == "fl2va" else 277


def snap(window: int, geometry: Geometry) -> int:
    return min(geometry.legal_windows(), key=lambda legal: (abs(legal - window), -legal))


def segment_bounds(segments: list[dict], fps: int) -> list[tuple[int, int]]:
    edges, seconds = [0], 0.0
    for n, segment in enumerate(segments):
        duration = segment.get("duration")
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration <= 0:
            raise ValueError(f"segment {n}: duration must be a positive number of seconds")
        if not isinstance(segment.get("prompt"), str) or not segment["prompt"].strip():
            raise ValueError(f"segment {n}: prompt must be a non-empty string")
        seconds += duration
        edges.append(round(seconds * fps))
    return list(zip(edges[:-1], edges[1:]))


def with_opening(prompt: str, opening: str) -> str:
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
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}, got {value!r}")


def _clean_cuts(cuts: Sequence[int], frames: int, min_gap: int, warnings: list[str]) -> list[int]:
    kept: list[int] = []
    for cut in sorted({int(c) for c in cuts}):
        if cut - (kept[-1] if kept else 0) < min_gap or frames - cut < min_gap:
            warnings.append(f"cut at frame {cut} dropped: closer than {min_gap} frames to the previous cut or the end")
        else:
            kept.append(cut)
    return kept


def _native(geometry: Geometry, frames: int) -> list[int]:
    return [min(window for window in geometry.request_windows() if window >= frames)]


def _chain_windows(frames: int, window: int, last: int, geometry: Geometry) -> list[int]:
    windows: list[int] = []
    end = 0
    while True:
        start = end - geometry.overlap_frames if windows else 0
        if frames - start <= last:
            return [*windows, min(legal for legal in geometry.legal_windows() if legal >= frames - start)]
        windows.append(window)
        end = start + window


def _custom_windows(frames: int, hops: list[int], geometry: Geometry, warnings: list[str]) -> list[int]:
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
    return max(range(len(bounds)), key=lambda n: (min(end, bounds[n][1]) - max(start, bounds[n][0]), -n))


def _reference(start: int, window: int, source: int, geometry: Geometry, warnings: list[str]) -> dict:
    if start >= source:
        warnings.append(f"the reference video ends before frame {start}; its last frame is held")
        start = source - 1
    return {"start": start, "frames": min(window, geometry.max_reference_frames)}


def plan(
    frames: int | None = None,
    *,
    prompt: str = "",
    segments: list[dict] | None = None,
    cuts: Sequence[int] = (),
    reference_frames: int | None = None,
    task: str | None = None,
    split: str = "auto",
    hop_logic: str = "auto",
    hop_frames: int | None = None,
    hops: list[int] | None = None,
    cut_mode: str = "hard",
    overlap_frames: int | None = None,
    pin_head: str = "video",
    connect_point: int | None = None,
    return_overlap: bool = True,
    seed: int = 0,
    seed_stride: int = 10007,
    opening: str = "",
    geometry: Geometry | None = None,
) -> dict:
    geometry = geometry or Geometry()
    if overlap_frames is not None:
        geometry = dataclasses.replace(geometry, overlap_frames=overlap_frames)
    overlap = geometry.overlap_frames
    _choice("split", split, SPLIT)
    _choice("hop_logic", hop_logic, HOP_LOGIC)
    _choice("cut_mode", cut_mode, CUT_MODES)
    _choice("pin_head", pin_head, PINS)
    if (hop_logic == "custom") != bool(hops):
        raise ValueError("hops (a list of window lengths) is required by, and only allowed with, hop_logic=custom")
    if reference_frames is not None and reference_frames < 1:
        raise ValueError("the reference video has no frames")
    if not (return_overlap and geometry.return_overlap):
        connect_point = None
    else:
        connect_point = overlap // 2 if connect_point is None else connect_point
        if overlap < 11:
            raise ValueError(f"a {overlap}-frame overlap is too short to splice inside; set return_overlap=False")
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
            raise ValueError("hop_logic=custom lists the windows of one chain; with cuts, set cut_mode=chained")
        edges = [0, *cuts, frames]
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
        if len(windows) > 1 and not geometry.continue_from:
            raise ValueError(f"shot {s} needs {len(windows)} hops, but the server does not support continue_from")
        if len(windows) > 1 and pin_head not in geometry.pin_modes:
            raise ValueError(
                f"pin_head {pin_head!r} is not among the server's pin modes: {', '.join(geometry.pin_modes)}"
            )
        first, start, end = len(out), 0, 0
        for k, window_frames in enumerate(windows):
            start = end - overlap if k else 0
            end = start + window_frames
            index = len(out)
            head = overlap if k else 0
            last = k + 1 == len(windows)
            if connect_point is None:
                keep = [0, min(end, length) - start - head]
            else:
                tail = length - start if last else window_frames - overlap + connect_point
                keep = [connect_point if k else 0, tail]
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
                    "keep": keep,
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
    if connect_point is None and len(out) > len(shots):
        warnings.append(CONCAT_WARNING)
    return {
        "version": PLAN_VERSION,
        "geometry": {"fps": geometry.fps, "overlap_frames": overlap, "legal_windows": geometry.legal_windows()},
        "job": {
            "split": split,
            "hop_logic": hop_logic,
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


def clip_frames(plan: dict, index: int) -> int:
    hop = plan["hops"][index]
    if hop["parent"] is None or plan["job"]["connect_point"] is not None:
        return hop["window"]
    return hop["num_frames"]


def reference_span(plan: dict, index: int, source_frames: int) -> tuple[int, int]:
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
    window: int | None = None,
    continue_into: str = "supported",
) -> dict:
    hops = plan["hops"]
    hop = hops[index]
    if window is not None and window != hop["window"]:
        raise ValueError(
            f"hop {index} has a {hop['window']}-frame window; a {window}-frame window moves every "
            "later hop of its shot, so plan the film again instead"
        )
    links = {"continue_from": hop["parent"]}
    if regenerate and index + 1 < len(hops) and hops[index + 1]["parent"] == index:
        if continue_into == "unsupported":
            raise ValueError(
                f"hop {index + 1} continues hop {index} and the server declares continue_into unsupported, "
                f"so regenerate hops {index} onward instead"
            )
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
    if "continue_from" in extra and plan["job"]["connect_point"] is not None:
        extra["continue_return_overlap"] = True
    return {
        "prompt": hop["prompt"] if prompt is None else prompt,
        "num_frames": hop["num_frames"],
        "seed": hop["seed"] + REROLL_STRIDE * reroll,
        "extra_params": extra,
    }


def splice_pieces(plan: dict, geometry: Geometry) -> list[dict]:
    fps, overlap = plan["geometry"]["fps"], plan["geometry"]["overlap_frames"]
    concat = plan["job"]["connect_point"] is None
    hops, shots = plan["hops"], plan["shots"]
    starts, offsets = [], []
    for hop in hops:
        origin = shots[hop["shot"]]["start"]
        if concat and hop["parent"] is not None:
            starts.append(origin / fps + geometry.audio_seconds(hop["global_start"] + overlap - origin))
            offsets.append(0.0)
        else:
            starts.append((hop["global_start"] + hop["keep"][0]) / fps)
            offsets.append(hop["keep"][0] / fps)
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
                "audio_offset": offsets[index],
                "crossfade": index > 0 and not (concat and hop["parent"] is not None),
            }
        )
    return pieces

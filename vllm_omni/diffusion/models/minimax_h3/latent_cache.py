# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-addressed H3 clip latents for continuation across requests.

The video server tags each H3 request with ``extra_args["latent_cache_key"]``
(its job id). A finished request stores its denoised video/audio latents here,
on CPU. A later request naming that key in ``extra_args["continue_from"]``
samples a window whose hidden first frames repeat the cached tail, carried as a
frame-0 timeline guide, so no clip is decoded and re-encoded.
Everything else in that request -- references, timeline guides, latent edits,
driving audio, long-video windows -- addresses the returned frames only; the
encoder maps it past the hidden overlap and the decoder trims the overlap.

A request naming a key in ``extra_args["continue_into"]``, with or without
``continue_from``, ends on that clip's hidden head: its last
``continue_overlap_frames`` frames are guided, held and finally replaced by the
clip's first latents, so that clip still continues it.

:class:`LatentClipCache` holds the :class:`CachedClip` entries;
:func:`plan_latent_continuation` returns the :class:`LatentContinuation` around
the :class:`LatentPrefix`, and :func:`plan_latent_suffix` the
:class:`LatentSuffix`, that a request samples against.

Every DiT rank runs the same forward on identical inputs, so each rank stores
an identical copy and nothing is broadcast.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from vllm.logger import init_logger

from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.minimax_h3.continuation_request import (
    LATENT_SOURCE_DONE,
    LATENT_SOURCE_PENDING,
    ContinuationRequest,
    persisted_clip_path,
)
from vllm_omni.model_executor.models.minimax_h3.long_video import MINIMAX_H3_MAX_CONTINUATION_SECONDS

from .continuation import LatentPrefix, LatentSuffix, _audio_t, _video_t

logger = init_logger(__name__)

LATENT_CACHE_KEY = "latent_cache_key"
# ``--additional-config`` key for the cache size in clips; 0 disables it.
LATENT_CACHE_CLIPS_CONFIG = "latent_cache_clips"
DEFAULT_LATENT_CACHE_CLIPS = 16
_FORMAT = 1
_VIDEO_CHANNELS = 24
_AUDIO_CHANNELS = 32
_FPS = 24
_MAX_TIMELINE_FRAMES = int(MINIMAX_H3_MAX_CONTINUATION_SECONDS * _FPS)


@dataclass(frozen=True)
class CachedClip:
    """Denoised latents of one clip, placed on the chain's global frame timeline."""

    video: torch.Tensor  # [1, C, latent_t, latent_h, latent_w]
    audio: torch.Tensor  # [2, C, audio_t]
    start_frame: int
    num_frames: int
    overlap_frames: int = 0

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.num_frames


def latent_cache_clips(additional_config: Mapping[str, object] | None) -> int:
    """The cache size from ``--additional-config``, or the default."""
    value = (additional_config or {}).get(LATENT_CACHE_CLIPS_CONFIG, DEFAULT_LATENT_CACHE_CLIPS)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{LATENT_CACHE_CLIPS_CONFIG} must be a non-negative integer, got {value!r}")
    return value


def _consistent(clip: CachedClip) -> bool:
    start, frames, overlap = clip.start_frame, clip.num_frames, clip.overlap_frames
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (start, frames, overlap)):
        return False
    if start < 0 or not 0 <= overlap < frames:
        return False
    video, audio = clip.video, clip.audio
    return (
        isinstance(video, torch.Tensor)
        and isinstance(audio, torch.Tensor)
        and video.dtype == audio.dtype == torch.float32
        and video.dim() == 5
        and tuple(video.shape[:3]) == (1, _VIDEO_CHANNELS, _video_t(frames))
        and tuple(audio.shape) == (2, _AUDIO_CHANNELS, _audio_t(start + frames) - _audio_t(start))
    )


class LatentClipCache:
    """Thread-safe LRU of :class:`CachedClip` keyed by video job id."""

    def __init__(self, capacity: int = DEFAULT_LATENT_CACHE_CLIPS, directory: Path | None = None) -> None:
        if capacity < 0:
            raise ValueError(f"{LATENT_CACHE_CLIPS_CONFIG} must be non-negative")
        self.capacity = capacity
        self.directory = directory
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
        self._clips: OrderedDict[str, CachedClip] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._clips)

    def put(self, key: str, clip: CachedClip) -> None:
        if self.capacity == 0:
            return
        self._remember(key, clip)
        path = persisted_clip_path(self.directory, key)
        if path is not None and (not dist.is_initialized() or dist.get_rank() == 0):
            self._write(path, key, clip)

    def get(self, key: str) -> CachedClip | None:
        with self._lock:
            clip = self._clips.get(key)
            if clip is not None:
                self._clips.move_to_end(key)
                return clip
        path = persisted_clip_path(self.directory, key)
        if self.capacity == 0 or path is None:
            return None
        clip = self._read(path)
        if clip is not None:
            self._remember(key, clip)
        return clip

    def _remember(self, key: str, clip: CachedClip) -> None:
        with self._lock:
            self._clips[key] = clip
            self._clips.move_to_end(key)
            while len(self._clips) > self.capacity:
                self._clips.popitem(last=False)

    def _write(self, path: Path, key: str, clip: CachedClip) -> None:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        markers = [
            persisted_clip_path(self.directory, key, suffix) for suffix in (LATENT_SOURCE_PENDING, LATENT_SOURCE_DONE)
        ]
        state = {
            "format": _FORMAT,
            "video": clip.video,
            "audio": clip.audio,
            "start_frame": clip.start_frame,
            "num_frames": clip.num_frames,
            "overlap_frames": clip.overlap_frames,
        }
        try:
            torch.save(state, tmp)
            os.replace(tmp, path)
            if not any(marker is not None and marker.is_file() for marker in markers):
                path.unlink(missing_ok=True)
        except (OSError, RuntimeError) as exc:
            with suppress(OSError):
                tmp.unlink(missing_ok=True)
            logger.warning("MiniMax H3 could not persist the latents of %r to %s: %s", key, path, exc)

    @staticmethod
    def _read(path: Path) -> CachedClip | None:
        try:
            if not path.is_file():
                return None
            state = torch.load(path, map_location="cpu", weights_only=True)
            clip = CachedClip(
                state["video"], state["audio"], state["start_frame"], state["num_frames"], state["overlap_frames"]
            )
            if state["format"] != _FORMAT or not _consistent(clip):
                raise ValueError("not a consistent fp32 clip of its frame span")
            return clip
        except Exception as exc:
            logger.warning("MiniMax H3 ignores the persisted latents %s: %s", path, exc)
            return None

    def clear(self) -> None:
        with self._lock:
            self._clips.clear()


@dataclass(frozen=True)
class LatentContinuation:
    """The hidden prefix of one request and the global AV span it samples."""

    prefix: LatentPrefix
    num_frames: int  # window frames, overlap included

    @property
    def audio_t(self) -> int:
        start = self.prefix.start_frame
        return _audio_t(start + self.num_frames) - _audio_t(start)

    @property
    def overlap_audio_t(self) -> int:
        return int(self.prefix.audio.shape[-1])


def plan_latent_continuation(
    clip: CachedClip,
    request: ContinuationRequest,
    *,
    num_frames: int,
    latent_h: int,
    latent_w: int,
) -> LatentContinuation:
    """Place a ``num_frames`` window so its first ``overlap`` frames repeat the clip tail."""
    overlap = request.overlap_frames
    if tuple(clip.video.shape[-2:]) != (latent_h, latent_w):
        raise OmniClientError(
            "MiniMax H3 continue_from requires the same canvas as the source video: "
            f"source latent {tuple(clip.video.shape[-2:])}, request latent {(latent_h, latent_w)}"
        )
    if overlap > clip.num_frames:
        raise OmniClientError(
            f"MiniMax H3 continue_overlap_frames ({overlap}) exceeds the source video ({clip.num_frames} frames)"
        )
    if overlap >= num_frames:
        raise OmniClientError(
            f"MiniMax H3 continuation window ({num_frames} frames) must exceed continue_overlap_frames ({overlap})"
        )
    start = clip.end_frame - overlap
    if start + num_frames > _MAX_TIMELINE_FRAMES:
        raise OmniClientError(
            f"MiniMax H3 continuation chains are limited to {MINIMAX_H3_MAX_CONTINUATION_SECONDS:g} seconds"
        )
    overlap_audio_t = _audio_t(clip.end_frame) - _audio_t(start)
    if overlap_audio_t > clip.audio.shape[-1]:
        raise OmniClientError("MiniMax H3 cached source audio is shorter than the requested overlap")
    prefix = LatentPrefix(
        video=clip.video[:, :, -_video_t(overlap) :],
        audio=clip.audio[..., -overlap_audio_t:],
        start_frame=start,
        overlap_frames=overlap,
    )
    return LatentContinuation(prefix=prefix, num_frames=num_frames)


def plan_latent_suffix(
    clip: CachedClip,
    request: ContinuationRequest,
    *,
    start_frame: int,
    num_frames: int,
    head_frames: int,
    latent_h: int,
    latent_w: int,
) -> LatentSuffix:
    """Take the next clip's hidden overlap as the tail a ``continue_into`` window must end with.

    The window spans global frames ``[start_frame, start_frame + num_frames)``
    and starts with ``head_frames`` hidden frames (0 for a chain's first clip).
    Returns the first ``request.overlap_frames`` frames of ``clip``'s latents.

    Raises:
        OmniClientError: no new frames between the two overlaps, the window minus
            the overlap is not a multiple of 3 frames, or ``clip`` has another
            canvas or overlap or does not start where the window's last overlap
            starts.
    """
    overlap = request.overlap_frames
    tail_start = start_frame + num_frames - overlap
    if num_frames - overlap <= head_frames:
        raise OmniClientError(
            f"MiniMax H3 continue_into needs new frames between the overlaps: a {num_frames}-frame window "
            f"with {head_frames} hidden and {overlap} trailing overlap frames"
        )
    if (num_frames - overlap) % 3:
        raise OmniClientError(
            "MiniMax H3 continue_into needs window frames minus continue_overlap_frames divisible by 3 "
            f"to stay on the 40 Hz audio grid, got {num_frames} - {overlap}"
        )
    if tuple(clip.video.shape[-2:]) != (latent_h, latent_w):
        raise OmniClientError(
            "MiniMax H3 continue_into requires the same canvas as the next video: "
            f"next latent {tuple(clip.video.shape[-2:])}, request latent {(latent_h, latent_w)}"
        )
    if clip.start_frame != tail_start:
        raise OmniClientError(
            f"MiniMax H3 continue_into video {request.source!r} starts at global frame {clip.start_frame}, but "
            f"the last {overlap} frames of this window start at {tail_start}; request the length and "
            "continue_overlap_frames of the clip it replaces"
        )
    if clip.overlap_frames != overlap:
        raise OmniClientError(
            f"MiniMax H3 continue_into video {request.source!r} was generated with continue_overlap_frames "
            f"{clip.overlap_frames}, not {overlap}; request the length and continue_overlap_frames of the clip it "
            "replaces"
        )
    return LatentSuffix(
        video=clip.video[:, :, : _video_t(overlap)],
        audio=clip.audio[..., : _audio_t(tail_start + overlap) - _audio_t(tail_start)],
        overlap_frames=overlap,
    )


def trim_decoded_overlap(
    video: torch.Tensor,
    audio: torch.Tensor | None,
    *,
    frames: int,
    audio_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Drop the hidden overlap from decoded ``[B, C, F, H, W]`` frames and ``[..., S]`` audio."""
    if audio is not None:
        audio = audio[..., round(audio.shape[-1] * audio_fraction) :]
    return video[:, :, frames:], audio

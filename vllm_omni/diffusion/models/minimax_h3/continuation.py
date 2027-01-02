# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded H3 windows with synchronized latent-tail guides and AV RoPE positions.

:func:`diffuse_continuation` samples a request as the :class:`ContinuationWindow`
list of :func:`plan_continuation_windows`, with :func:`window_args` building each
window's denoise arguments. A :class:`LatentPrefix` puts an earlier clip's tail
ahead of the first window; a :class:`LatentSuffix` holds the last window's final
frames to a later clip's head. :func:`pin_args` builds the x0 pins that hold
either edge.

The guide/discard/append algorithm follows ComfyUI-Minimax-H3-Continuation:
https://github.com/ttulttul/ComfyUI-Minimax-H3-Continuation
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from vllm.logger import init_logger

from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.minimax_h3.continuation_request import (
    CONTINUE_INTO,
    resolve_continuation_request,
)
from vllm_omni.model_executor.models.minimax_h3.long_video import ContinuationClock, resolve_long_video_mode

from .packed_tokens import minimax_h3_pack_audio_latent, minimax_h3_patchify_video_latent

logger = init_logger(__name__)


def _video_t(frames: int) -> int:
    return (frames - 5) // 17 * 5 + 2


def _audio_t(frame_boundary: int) -> int:
    return round(frame_boundary * 5 / 3)


@dataclass(frozen=True)
class ContinuationWindow:
    start: int
    end: int
    overlap: int

    @property
    def audio_start(self) -> int:
        return _audio_t(self.start)

    @property
    def audio_end(self) -> int:
        return _audio_t(self.end)

    @property
    def overlap_audio_t(self) -> int:
        return _audio_t(self.start + self.overlap) - self.audio_start

    @property
    def pinned_audio_t(self) -> int:
        end = self.start + self.overlap
        return self.overlap_audio_t - (_audio_t(end) * 3 > end * 5)


@dataclass(frozen=True)
class LatentPrefix:
    """Clean latents of an earlier clip that the request's first frames repeat.

    ``start_frame`` places the request on that clip's global frame timeline;
    ``video``/``audio`` are its last ``overlap_frames`` frames of latents. They
    ride as a frame-0 AV timeline guide for every task: it anchors the window to
    the clip far more tightly than a Ref2VA ``latent_guide`` reference.
    """

    video: torch.Tensor  # [1, C, _video_t(overlap_frames), H, W]
    audio: torch.Tensor  # [2, C, overlap audio latents]
    start_frame: int
    overlap_frames: int


@dataclass(frozen=True)
class LatentSuffix:
    """The next clip's hidden overlap that a ``continue_into`` window must end with.

    ``video`` is ``[1, C, _video_t(overlap_frames), H, W]`` and ``audio`` is
    ``[2, C, overlap audio latents]``: the first ``overlap_frames`` frames of the
    clip that continued the replaced one. They ride as an AV timeline guide at
    window frame ``num_frames - overlap_frames`` and replace the window's last
    latents after sampling.
    """

    video: torch.Tensor
    audio: torch.Tensor
    overlap_frames: int


# Later FL2VA windows no longer carry the first frame. With the Turbo 4-step adapter
# its look survives the join for windows up to 209 frames and is lost at 277.
_DEFAULT_WINDOW_FRAMES = {"fl2va": 141}


def resolve_continuation(extra: Mapping[str, Any], *, task: str, step_execution: bool) -> tuple[int, int] | None:
    mode = resolve_long_video_mode(extra, task)
    if mode == "full":
        return None
    if step_execution:
        raise OmniClientError("MiniMax H3 continuation requires request execution (not step execution)")
    window = extra.get("continuation_window_frames", _DEFAULT_WINDOW_FRAMES.get(task, 277))
    overlap = extra.get("continuation_overlap_frames", 22)
    for name, value in (("window", window), ("overlap", overlap)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 5 or value % 17 != 5:
            raise OmniClientError(f"MiniMax H3 continuation {name} must be an integer on the 17n+5 frame grid")
    if not 107 <= window <= 345 or overlap >= window:
        raise OmniClientError("MiniMax H3 continuation window must be 107..345 frames and exceed its overlap")
    return window, overlap


CONTINUATION_PINS = ("none", "video", "all")


def resolve_continuation_pin(extra: Mapping[str, Any], *, continuation: tuple[int, int] | None) -> str:
    """Return ``extra["continuation_pin"]`` (``"none"`` when omitted) once it is valid for the request.

    Raises:
        OmniClientError: an unknown value; a pin without
            ``long_video_mode=continuation``, ``continue_from`` or
            ``continue_into``; or ``all`` with ``audio_mode=lock_source``.
    """
    pin = extra.get("continuation_pin", "none")
    if pin not in CONTINUATION_PINS:
        raise OmniClientError(f"MiniMax H3 continuation_pin must be one of {', '.join(CONTINUATION_PINS)}")
    if (
        pin != "none"
        and continuation is None
        and resolve_continuation_request(extra) is None
        and resolve_continuation_request(extra, CONTINUE_INTO) is None
    ):
        raise OmniClientError(
            "MiniMax H3 continuation_pin requires long_video_mode=continuation, continue_from or continue_into"
        )
    if pin == "all" and extra.get("audio_mode") == "lock_source":
        raise OmniClientError("MiniMax H3 continuation_pin=all cannot be combined with audio_mode=lock_source")
    return pin


def resolve_continue_return_overlap(extra: Mapping[str, Any]) -> bool:
    value = extra.get("continue_return_overlap", False)
    if not isinstance(value, bool):
        raise OmniClientError("MiniMax H3 continue_return_overlap must be a boolean")
    if value and resolve_continuation_request(extra) is None:
        raise OmniClientError("MiniMax H3 continue_return_overlap requires continue_from")
    return value


def continuation_uses_timeline_guides(task: str) -> bool:
    """Whether a task's windows carry the preceding tail as a frame-0 timeline guide.

    Ref2VA appends the tail as a ``latent_guide`` reference block instead. Keeping
    the choice here, rather than inline at the call site, keeps it under test.
    """
    return task != "ref2va"


def later_windows_drop_text_images(task: str) -> bool:
    """Whether a task's later windows need text encoded without the request's images.

    An FL2VA prompt is encoded together with its first-frame image. Later windows
    drop that keyframe, so they take the text-only presentation a ``continue_from``
    request without an image gets; text that still describes a picture the window
    does not carry breaks the join.
    """
    return task == "fl2va"


def plan_continuation_windows(
    total_frames: int,
    window_frames: int,
    overlap_frames: int,
    *,
    first_overlap: int = 0,
    origin: int = 0,
) -> list[ContinuationWindow]:
    """Windows over ``total_frames``, offset onto a global timeline by ``origin``.

    ``first_overlap`` hides the first frames of the first window behind a
    :class:`LatentPrefix`; later windows overlap their predecessor.
    """
    if total_frames < 5 or total_frames % 17 != 5:
        raise ValueError("total_frames must satisfy 17n+5")
    if not 5 <= overlap_frames < window_frames or window_frames % 17 != 5 or overlap_frames % 17 != 5:
        raise ValueError("window and overlap must satisfy 17n+5, with 5 <= overlap < window")
    end = min(total_frames, window_frames)
    if first_overlap and (first_overlap % 17 != 5 or first_overlap >= end):
        raise ValueError("first_overlap must satisfy 17n+5 and leave new frames in the first window")
    windows = [ContinuationWindow(origin, origin + end, first_overlap)]
    while end < total_frames:
        start = end - overlap_frames
        end = min(total_frames, start + window_frames)
        windows.append(ContinuationWindow(origin + start, origin + end, overlap_frames))
    return windows


def latent_guide_args(
    kwargs: Mapping[str, Any],
    video_tail: torch.Tensor,
    audio_tail: torch.Tensor,
    *,
    timeline_guide: bool = False,
) -> dict[str, Any]:
    """Add clean video/audio tail latents covering the window's first overlap frames.

    ``video_tail`` is ``[1, C, overlap_v, H, W]`` on the target canvas and
    ``audio_tail`` is ``[2, C, overlap_audio_t]``. Ref2VA appends them as the
    final ``latent_guide`` reference block; other tasks prepend a frame-0 AV
    timeline guide, which shares that origin and packs ahead of references.
    """
    overlap_v, overlap_audio_t = int(video_tail.shape[2]), int(audio_tail.shape[-1])
    if tuple(video_tail.shape[-2:]) != (kwargs["latent_h"], kwargs["latent_w"]):
        raise OmniClientError("MiniMax H3 latent guide must match the target canvas")
    guide_video = minimax_h3_patchify_video_latent(video_tail, patch_size=(1, 2, 2))
    guide_audio = minimax_h3_pack_audio_latent(audio_tail)
    shape = (overlap_v, kwargs["latent_h"], kwargs["latent_w"])
    if timeline_guide:
        block = {"kind": "video_audio", "frame_index": 0, "ref_audio_t": overlap_audio_t}
        return {
            "guide_blocks": [
                {**block, "latent_t": overlap_v, "latent_h": shape[1], "latent_w": shape[2]},
                *(kwargs.get("guide_blocks") or []),
            ],
            "visual_condition": _join(guide_video, kwargs.get("visual_condition"), first=True),
            "audio_condition": _join(guide_audio, kwargs.get("audio_condition"), first=True),
            "visual_condition_shapes": [shape, *(kwargs.get("visual_condition_shapes") or [])],
            "audio_condition_lengths": [overlap_audio_t, *(kwargs.get("audio_condition_lengths") or [])],
        }
    block = {"kind": "latent_guide", "ref_audio_t": overlap_audio_t}
    return {
        "ref_blocks": [
            *(kwargs.get("ref_blocks") or []),
            {**block, "latent_t": overlap_v, "latent_h": shape[1], "latent_w": shape[2]},
        ],
        "visual_condition": _join(guide_video, kwargs.get("visual_condition"), first=False),
        "audio_condition": _join(guide_audio, kwargs.get("audio_condition"), first=False),
        "visual_condition_shapes": [*(kwargs.get("visual_condition_shapes") or []), shape],
        "audio_condition_lengths": [*(kwargs.get("audio_condition_lengths") or []), overlap_audio_t],
    }


def _join(guide: torch.Tensor, existing: torch.Tensor | None, *, first: bool) -> torch.Tensor:
    if existing is None:
        return guide
    return torch.cat((guide, existing) if first else (existing, guide), dim=0)


def _x0_pin(stream: str, clean_rows: torch.Tensor, pinned: torch.Tensor) -> dict[str, torch.Tensor]:
    restore = (~pinned).float()
    return {
        f"{stream}_edit_clean_rows": clean_rows,
        f"{stream}_edit_mask_rows": torch.ones_like(restore),
        f"{stream}_edit_restore_mask_rows": restore,
    }


def _pinned(
    length: int, dim: int, head: torch.Tensor | None, tail: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Place ``head`` and ``tail`` at the two ends of ``length`` steps along ``dim``, with zeros between.

    At least one of them is given, the other dimensions are taken from it, and
    their lengths along ``dim`` sum to at most ``length``. Returns the clean
    tensor and the boolean ``[length]`` mask of the steps they cover.
    """
    edge = head if head is not None else tail
    lead = 0 if head is None else head.shape[dim]
    trail = 0 if tail is None else tail.shape[dim]
    gap = list(edge.shape)
    gap[dim] = length - lead - trail
    clean = torch.cat([part for part in (head, edge.new_zeros(gap), tail) if part is not None], dim=dim)
    steps = torch.arange(length, device=edge.device)
    return clean, (steps < lead) | (steps >= length - trail)


def pin_args(
    args: Mapping[str, Any],
    video_tail: torch.Tensor | None = None,
    audio_tail: torch.Tensor | None = None,
    video_next: torch.Tensor | None = None,
    audio_next: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """x0-pin arguments that hold a window's first and last latents to clean rows at every step.

    ``video_tail``/``audio_tail`` (the preceding clip's tail) are held at the
    window's start and ``video_next``/``audio_next`` (the next clip's head, for
    ``continue_into``) at its end. Video is ``[1, C, T, H, W]`` and audio
    ``[2, C, T]``; ``args`` gives the window's ``latent_t`` and ``audio_t``.
    Returns ``<stream>_edit_clean_rows``, ``<stream>_edit_mask_rows`` and
    ``<stream>_edit_restore_mask_rows`` for each stream with a held part, ``{}``
    when none is.
    """
    pins: dict[str, torch.Tensor] = {}
    if video_tail is not None or video_next is not None:
        video, pinned = _pinned(args["latent_t"], 2, video_tail, video_next)
        pins.update(
            _x0_pin(
                "video",
                minimax_h3_patchify_video_latent(video, patch_size=(1, 2, 2)),
                pinned.repeat_interleave(video.shape[3] * video.shape[4] // 4),
            )
        )
    if audio_tail is not None or audio_next is not None:
        audio, pinned = _pinned(args["audio_t"], -1, audio_tail, audio_next)
        pins.update(_x0_pin("audio", minimax_h3_pack_audio_latent(audio), pinned.repeat(audio.shape[0])))
    return pins


def check_suffix_guides(
    guide_blocks: Sequence[Mapping[str, Any]], num_frames: int, suffix: LatentSuffix, *, frame_offset: int
) -> None:
    """Refuse FL2VA keyframes and timeline guides that reach the frames ``suffix`` replaces.

    ``guide_blocks`` are the request's merged guide blocks in window frames: its
    timeline guides and, for FL2VA, its keyframes, the ``image`` blocks without
    ``latent_t``. ``frame_offset`` is the window's hidden head overlap; the error
    counts frames from the first new frame, as the request does.

    Raises:
        OmniClientError: a block's frames or audio end after window frame
            ``num_frames - suffix.overlap_frames``.
    """
    held = num_frames - suffix.overlap_frames
    for block in guide_blocks:
        start = int(block["frame_index"])
        latent_t = 0 if block["kind"] == "audio" else int(block.get("latent_t", 1))
        frames = latent_t if latent_t < 2 else (latent_t - 2) // 5 * 17 + 5
        if start + frames > held or 5 * start + 3 * int(block.get("ref_audio_t", 0)) > 5 * held:
            keyframe = block["kind"] == "image" and "latent_t" not in block
            found = "an FL2VA keyframe" if keyframe else f"a timeline guide of kind {block['kind']!r}"
            raise OmniClientError(
                f"MiniMax H3 continue_into takes the last {suffix.overlap_frames} frames of this clip from the next "
                f"video, so FL2VA keyframes and timeline guides must end before frame {held - frame_offset} "
                f"(frame 0 is the first new frame); got {found} at frame {start - frame_offset}"
            )


# Clean conditions a T2VA/FL2VA request pins to frames of its first window: the
# FL2VA first frame, and that keyframe re-expressed as a guide behind a prefix.
_FIRST_WINDOW_CONDITION_KEYS = (
    "visual_condition",
    "visual_condition_shape",
    "visual_condition_shapes",
    "audio_condition",
    "ref_audio_t",
    "audio_condition_lengths",
    "keyframe_frame_indices",
    "guide_blocks",
    # FL2VA lists its keyframe image here as well; the block layout would pack it.
    "ref_blocks",
)


def _without_first_window_conditions(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    return {key: (None if key in _FIRST_WINDOW_CONDITION_KEYS else value) for key, value in kwargs.items()}


def window_args(
    kwargs: Mapping[str, Any],
    window: ContinuationWindow,
    *,
    video_tail: torch.Tensor | None = None,
    audio_tail: torch.Tensor | None = None,
    timeline_guide: bool = False,
    audio_origin: int = 0,
    pin: str = "none",
    suffix: LatentSuffix | None = None,
    clock: ContinuationClock = "global",
) -> dict[str, Any]:
    """Denoise arguments for one window: AV clock, window lengths and any tail guide.

    ``video_tail``/``audio_tail`` guide the window's first frames; with
    ``pin`` set, the window's video rows there are held to them, and its audio
    rows too with ``pin="all"``. A ``suffix`` adds an AV timeline guide on the
    window's last ``suffix.overlap_frames`` frames and always holds the video
    rows there to it, and the audio rows too with ``pin="all"``. ``clock``
    sets ``temporal_offset``: ``window.start * 5 / 3`` for ``"global"`` and 0
    for ``"window"``.
    """
    frames = window.end - window.start
    if suffix is not None:
        guide = latent_guide_args(kwargs, suffix.video, suffix.audio, timeline_guide=True)
        guide["guide_blocks"][0]["frame_index"] = frames - suffix.overlap_frames
        kwargs = {**kwargs, **guide}
    args = {
        **kwargs,
        "num_frames": frames,
        "latent_t": _video_t(frames),
        "audio_t": window.audio_end - window.audio_start,
        # Keep fractional RoPE units; audio slice indices alone are rounded.
        "temporal_offset": 0.0 if clock == "window" else window.start * (40.0 / 24.0),
    }
    source = kwargs.get("locked_audio_rows")
    if source is not None:
        source = source.reshape(2, kwargs["audio_t"], 32)
        args["locked_audio_rows"] = source[
            :, window.audio_start - audio_origin : window.audio_end - audio_origin
        ].reshape(-1, 32)
    leading = (None, None)
    if video_tail is not None and audio_tail is not None:
        audio_tail = audio_tail[..., : window.pinned_audio_t]
        args.update(latent_guide_args(kwargs, video_tail, audio_tail, timeline_guide=timeline_guide))
        if pin != "none":
            leading = (video_tail, audio_tail if pin == "all" else None)
    trailing = (None, None) if suffix is None else (suffix.video, suffix.audio if pin == "all" else None)
    args.update(pin_args(args, *leading, *trailing))
    return args


def diffuse_continuation(
    diffuse: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    kwargs: dict[str, Any],
    *,
    window_frames: int,
    overlap_frames: int,
    text_conditioning: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
    prefix: LatentPrefix | None = None,
    timeline_guides: bool = False,
    pin: str = "none",
    suffix: LatentSuffix | None = None,
    clock: ContinuationClock = "global",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Denoise fresh windows; retain old latents and append only new suffixes.

    Guides are extra condition rows sharing the new target's temporal origin,
    not a masked target prefix. Audio boundaries refer to the cumulative frame
    timeline, preventing per-window rounding from accumulating A/V drift.
    With ``clock="global"`` each window shifts its temporal media positions
    onto that same timeline before RoPE is evaluated; with ``clock="window"``
    they start at zero. Text and static image references remain fixed.

    A ``prefix`` seeds the cumulative latents with an earlier clip's tail: the
    first window repeats it behind a hidden overlap, and the result starts with
    that tail, so callers trim ``prefix.overlap_frames`` after decoding.

    With ``timeline_guides`` (T2VA and FL2VA) every later window carries its
    predecessor's tail as a frame-0 AV timeline guide, as a ``prefix`` does,
    instead of a Ref2VA ``latent_guide`` reference. The request's own keyframe
    conditions belong to its first window and are dropped from the later ones,
    and per-window text keeps each window's own text origin.

    A ``suffix`` (``continue_into``) makes the last window end with the next
    clip's head: ``window_args`` guides and holds it there, and it replaces the
    last latents of the result.
    """
    origin = prefix.start_frame if prefix is not None else 0
    windows = plan_continuation_windows(
        kwargs["num_frames"],
        window_frames,
        overlap_frames,
        first_overlap=prefix.overlap_frames if prefix is not None else 0,
        origin=origin,
    )
    if text_conditioning is not None and len(text_conditioning) != len(windows):
        raise OmniClientError("MiniMax H3 requires one text conditioning per continuation window")
    # Different prompts have different prefix lengths. Keep the media clock
    # anchored after the longest prefix so text length cannot shift AV time.
    # Timeline-guide tasks sample their first window in the task's native
    # layout, where media follows that window's own text, so every window does
    # the same, as the requests of a ``continue_from`` chain do.
    shared_origin = bool(text_conditioning) and not timeline_guides
    media_time_origin = max(item[0].shape[0] for item in text_conditioning) if shared_origin else None
    video, audio = (prefix.video, prefix.audio) if prefix is not None else (None, None)
    for index, window in enumerate(windows):
        overlap_v = _video_t(window.overlap) if window.overlap else 0
        guided = video is not None and audio is not None
        args = window_args(
            _without_first_window_conditions(kwargs) if timeline_guides and index > 0 else kwargs,
            window,
            video_tail=video[:, :, -overlap_v:] if guided else None,
            audio_tail=audio[..., -window.overlap_audio_t :] if guided else None,
            timeline_guide=timeline_guides or (prefix is not None and index == 0),
            audio_origin=_audio_t(origin),
            pin=pin,
            suffix=suffix if index == len(windows) - 1 else None,
            clock=clock,
        )
        if text_conditioning is not None:
            args["text_embeddings"], args["text_tags"] = text_conditioning[index]
            if media_time_origin is not None:
                args["media_time_origin"] = media_time_origin
        logger.info(
            "MiniMax H3 continuation window %d/%d: frames [%d, %d), hidden overlap %d, temporal offset %.6f",
            index + 1,
            len(windows),
            window.start,
            window.end,
            window.overlap,
            args["temporal_offset"],
        )
        sampled_video, sampled_audio = diffuse(**args)
        if video is None or audio is None:
            video, audio = sampled_video, sampled_audio
        else:
            kept = window.pinned_audio_t
            video = torch.cat((video, sampled_video[:, :, overlap_v:].to(video.device)), dim=2)
            audio = audio[..., : audio.shape[-1] - window.overlap_audio_t + kept]
            audio = torch.cat((audio, sampled_audio[..., kept:].to(audio.device)), dim=-1)
    assert video is not None and audio is not None
    if suffix is not None:
        video = torch.cat((video[:, :, : -suffix.video.shape[2]], suffix.video.to(video)), dim=2)
        audio = torch.cat((audio[..., : -suffix.audio.shape[-1]], suffix.audio.to(audio)), dim=-1)
    if video.shape[2] != kwargs["latent_t"] or audio.shape[-1] != kwargs["audio_t"]:
        raise RuntimeError("MiniMax H3 continuation produced inconsistent cumulative AV lengths")
    return video, audio

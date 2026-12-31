# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""The token sequence of one MAGI-2 denoising forward: rows, RoPE coordinates and modalities.

Adapted from SandAI's MAGI-2 inference implementation.

Row order: `[video] [audio] [text] [ref audios] [ref images] [ref videos] [pad]`

Every latent is patchified with patch size 1, i.e. a ``[C, T, H, W]`` latent
becomes ``T * H * W`` rows of ``C`` channels in (t, h, w) order. The sequence
is padded with text-modality rows to a multiple of the sequence-parallel
degree, so every rank holds an equal share.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .configuration import Magi2GenerationConfig
from .modeling import AUDIO, TEXT, VIDEO
from .references import REFERENCE_VIDEO_FPS

# Width of the latent rows handed to the transformer (the wider of the video and audio latents).
LATENT_ROW_CHANNELS = 64


@dataclass
class Magi2References:
    """Reference latents of a request, in slot order per kind.

    ``audio_parents[k]`` is the index of the video whose track audio k is, or
    -1 for a standalone audio.
    """

    audios: list[torch.Tensor] = field(default_factory=list)  # [T, 64]
    images: list[torch.Tensor] = field(default_factory=list)  # [C, 1, h, w]
    videos: list[torch.Tensor] = field(default_factory=list)  # [C, t, h, w]
    audio_parents: list[int] = field(default_factory=list)


def tokens(latent: torch.Tensor) -> torch.Tensor:
    """``[C, T, H, W]`` -> ``[T * H * W, C]``."""

    return latent.flatten(1).transpose(0, 1)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    position = position.float() * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=position.device) / half)
    args = position[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def get_coords(
    shape: tuple[int, int, int],
    ref_shape: tuple[int, int, int],
    time_positions: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """``[T * H * W, 9]`` coords (t, h, w, T, H, W, ref_T, ref_H, ref_W) of a (T, H, W) grid.

    ``time_positions`` ``[T]`` replace ``arange(T)`` on the time axis.
    """

    t_size, h_size, w_size = shape
    t = torch.arange(t_size, device=device, dtype=torch.float32) if time_positions is None else time_positions.float()
    grid = torch.meshgrid(
        t,
        torch.arange(h_size, device=device, dtype=torch.float32),
        torch.arange(w_size, device=device, dtype=torch.float32),
        indexing="ij",
    )
    flat = torch.stack(grid, dim=-1).reshape(-1, 3)
    meta = torch.tensor([t_size, h_size, w_size, *ref_shape], device=device, dtype=torch.float32)
    return torch.cat([flat, meta.expand(flat.shape[0], -1)], dim=-1)


def to_4axis(coords: torch.Tensor, text_pos: torch.Tensor, zero_thw: bool = False) -> torch.Tensor:
    """Prepend the text-order axis to 9-dim coords; text rows sit on that axis alone (``zero_thw``)."""

    thw = torch.zeros_like(coords[:, :3]) if zero_thw else coords[:, :3]
    return torch.cat([text_pos[:, None].float(), thw, coords[:, 3:]], dim=-1)


class _Clock:
    """Positions on the shared time axis (``time_pos_fps`` units per second) of video latents and audio rows."""

    def __init__(self, cfg: Magi2GenerationConfig, stride: int, device: torch.device | str) -> None:
        self.cfg, self.stride, self.device = cfg, stride, device

    def video_seconds(self, latent_t: int, fps: float) -> float:
        """Span of ``latent_t`` latents: the first frame alone, then ``stride`` frames each."""

        if latent_t <= 0:
            return 0.0
        return (1.0 + (latent_t - 1) * self.stride) / fps

    def audio_seconds(self, count: int) -> float:
        return count / self.cfg.audio_latent_fps if count > 0 else 0.0

    def video_positions(self, latent_t: int, fps: float, seconds: float | None = None) -> torch.Tensor:
        """The first latent is the first frame alone, at 0; the others at the centres of equal shares of the rest."""

        seconds = self.video_seconds(latent_t, fps) if seconds is None else seconds
        zero = torch.zeros(1, device=self.device)
        if latent_t == 1:
            return zero
        chunk = (seconds - 1.0 / fps) / (latent_t - 1)
        index = torch.arange(latent_t - 1, device=self.device, dtype=torch.float32)
        return torch.cat([zero, 1.0 / fps + chunk * (index + 0.5)]) * self.cfg.time_pos_fps

    def audio_positions(self, count: int, start: float, seconds: float | None = None) -> torch.Tensor:
        index = torch.arange(count, device=self.device, dtype=torch.float32)
        step = 1.0 / self.cfg.audio_latent_fps if seconds is None else seconds / count
        return start + (index + 0.5) * step * self.cfg.time_pos_fps


def _coords(
    cfg: Magi2GenerationConfig,
    grid: tuple[int, int, int],
    fps: float,
    stride: int,
    audio_len: int,
    text_len: int,
    refs: Magi2References,
    device: torch.device | str,
) -> list[torch.Tensor]:
    """Grouped multimodal coords.

    On the text axis the video, the audio and every reference slot are one
    position each and the text one per token; on the time axis the generated
    clip (its video at ``fps``) comes first and the references (videos at
    ``REFERENCE_VIDEO_FPS``) follow one after another, each a second apart, a
    video and its own track sharing a slot.
    """

    clock, tpf, ref_fps = _Clock(cfg, stride, device), cfg.time_pos_fps, REFERENCE_VIDEO_FPS
    t_size, h_size, w_size = grid
    seconds = max(clock.video_seconds(t_size, fps), clock.audio_seconds(audio_len))
    coords: list[torch.Tensor] = []
    cursor = 0

    def add(value: torch.Tensor, group: int, text: bool = False) -> None:
        count = value.shape[0]
        if text:
            axis = torch.arange(group, group + count, device=device)
        else:
            axis = torch.full((count,), group, device=device)
        coords.append(to_4axis(value, axis, zero_thw=text))

    add(
        get_coords(
            (t_size, h_size, w_size), (t_size, h_size, w_size), clock.video_positions(t_size, fps, seconds), device
        ),
        cursor,
    )
    cursor += 1
    if audio_len:
        audio_t = clock.audio_positions(audio_len, 0.0, seconds)
        add(get_coords((audio_len, 1, 1), (audio_len, 1, 1), audio_t, device), cursor)
        cursor += 1
    if text_len:
        add(get_coords((text_len, 1, 1), (1, 1, 1), device=device), cursor, text=True)
        cursor += text_len + 1

    paired = {parent: k for k, parent in enumerate(refs.audio_parents) if parent != -1}
    slots: list[tuple[tuple[str, int], float]] = [
        (("audio", k), clock.audio_seconds(audio.shape[0]))
        for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents))
        if parent == -1
    ]
    slots += [(("image", k), 0.0) for k in range(len(refs.images))]
    for k, video in enumerate(refs.videos):
        span = clock.video_seconds(video.shape[1], ref_fps)
        if k in paired:
            span = max(span, clock.audio_seconds(refs.audios[paired[k]].shape[0]))
        slots.append((("video", k), span))
    where: dict[tuple[str, int], tuple[int, float]] = {}
    start = (seconds + 1.0) * tpf
    for key, span in slots:
        where[key] = (cursor, start)
        cursor += 1
        start += (span + 1.0) * tpf

    for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents)):
        group, t0 = where[("audio", k) if parent == -1 else ("video", parent)]
        count = audio.shape[0]
        add(get_coords((count, 1, 1), (count, 1, 1), clock.audio_positions(count, t0), device), group)
    for k, image in enumerate(refs.images):
        group, t0 = where[("image", k)]
        h, w = image.shape[-2:]
        add(get_coords((1, h, w), (1, h, w), torch.tensor([t0], device=device), device), group)
    for k, video in enumerate(refs.videos):
        group, t0 = where[("video", k)]
        t, h, w = video.shape[1:]
        add(get_coords((t, h, w), (t, h, w), t0 + clock.video_positions(t, ref_fps), device), group)
    return coords


class Magi2Sequence:
    """The rows of one request, the same at every denoising step but for the noisy video and audio (and their times).

    ``text`` ``[L, 5120]`` are the joint prompt features, the video sits at
    ``fps`` on a ``grid`` latent grid, with ``audio_len`` audio rows and the
    references grouped by slot. ``world_size`` is the sequence-parallel degree
    the rows are padded for.
    """

    def __init__(
        self,
        cfg: Magi2GenerationConfig,
        *,
        grid: tuple[int, int, int],
        audio_len: int,
        text: torch.Tensor,
        refs: Magi2References,
        device: torch.device | str,
        world_size: int = 1,
        dense_steps: frozenset[int] = frozenset(),
    ) -> None:
        self.cfg, self.grid, self.device = cfg, grid, device
        self._packed_metadata = None
        self._dense_steps = dense_steps
        self._step_index: int | None = None
        self.video_rows, self.audio_rows, text_len = math.prod(grid), audio_len, text.shape[0]
        chunks = [(AUDIO, audio) for audio in refs.audios]
        chunks += [(VIDEO, tokens(image)) for image in refs.images] + [(VIDEO, tokens(video)) for video in refs.videos]
        sizes = [self.video_rows, self.audio_rows, text_len] + [rows.shape[0] for _, rows in chunks]
        cursor = sum(sizes[: 3 + len(refs.audios)])
        self.image_spans: list[dict[str, object]] = []
        self.ref_video_spans: list[dict[str, object]] = []
        for image in refs.images:
            h, w = image.shape[-2:]
            self.image_spans.append({"start": cursor, "latent_shape": (h, w)})
            cursor += h * w
        for video in refs.videos:
            shape = tuple(video.shape[1:])
            self.ref_video_spans.append({"start": cursor, "latent_shape": shape})
            cursor += math.prod(shape)
        self.valid = sum(sizes)
        self.total = math.ceil(self.valid / world_size) * world_size
        pad = self.total - self.valid

        modality = [VIDEO, AUDIO, TEXT] + [kind for kind, _ in chunks] + [TEXT]
        self.modality = torch.repeat_interleave(
            torch.tensor(modality, device=device), torch.tensor(sizes + [pad], device=device)
        )
        pad_coords = get_coords((pad, 1, 1), (pad, 1, 1), device=device)
        pad_coords = to_4axis(pad_coords, torch.zeros(pad, device=device), zero_thw=True)
        stride = cfg.video_vae_stride[0]
        self.coords = torch.cat(_coords(cfg, grid, cfg.fps, stride, audio_len, text_len, refs, device) + [pad_coords])

        # Latent rows of everything but the noisy video and audio; text rows: the text, then the padding.
        self.static_x = torch.zeros(self.total, LATENT_ROW_CHANNELS, device=device)
        start = self.video_rows + self.audio_rows + text_len
        for _, rows in chunks:
            self.static_x[start : start + rows.shape[0], : rows.shape[1]] = rows.float()
            start += rows.shape[0]
        self.text = torch.cat([text, text.new_zeros(pad, text.shape[1])])

    def set_step_index(self, index: int) -> None:
        self._step_index = index

    def forward(
        self,
        model: torch.nn.Module,
        video: torch.Tensor,
        video_t: torch.Tensor,
        audio: torch.Tensor,
        audio_t: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Velocity of the video ``[C, T, H, W]`` and audio ``[A, 64]``, both fp32.

        Video time is per frame or per cell in flattened T,H,W order.
        Audio time is shared or per stereo hop.
        """

        x = self.static_x
        x[: self.video_rows, : video.shape[0]] = tokens(video).float()
        raw_t = torch.zeros(self.total, device=self.device)
        raw_t[: self.video_rows] = video_t.float().to(self.device).repeat_interleave(self.video_rows // video_t.numel())
        if self.audio_rows:
            x[self.video_rows : self.video_rows + self.audio_rows, : audio.shape[1]] = audio.float()
            raw_t[self.video_rows : self.video_rows + self.audio_rows] = audio_t
        time_features = sinusoidal_embedding_1d(self.cfg.time_channel_dim, raw_t)
        time_features[self.valid :] = 0

        args = (x, self.text, self.coords, self.modality, time_features, self.valid)
        if hasattr(model, "prepare_metadata"):
            if self._packed_metadata is None:
                self._packed_metadata = model.prepare_metadata(self.coords, self.modality, self.valid, self.video_rows)
                self._packed_metadata[0].video_grid = self.grid
                self._packed_metadata[0].image_spans = self.image_spans
                self._packed_metadata[0].ref_video_spans = self.ref_video_spans
            if self._dense_steps and self._step_index is None:
                raise ValueError("MAGI-2 scheduled attention requires the request step index")
            self._packed_metadata[0].dense_step = self._step_index in self._dense_steps
            out = model(*args, packed_metadata=self._packed_metadata, video_rows=self.video_rows)
        else:
            out = model(*args)
        t_size, h_size, w_size = self.grid
        video_v = out[: self.video_rows, : video.shape[0]].reshape(t_size, h_size, w_size, -1).permute(3, 0, 1, 2)
        audio_v = out[self.video_rows : self.video_rows + self.audio_rows]
        return video_v, audio_v


__all__ = [
    "Magi2References",
    "Magi2Sequence",
    "get_coords",
    "sinusoidal_embedding_1d",
    "tokens",
]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-local source controls for MAGI-2. Zero keeps a cell, one regenerates it."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.cancellation import check_request_cancellation
from vllm_omni.errors import OmniClientError

from .configuration import MAGI2_GENERATION_CONFIG as CFG
from .configuration import Magi2GenerationConfig
from .references import _media_path, _run_ffmpeg, ffmpeg_exe, video_has_audio
from .region_editing import EditRegion, composite

if TYPE_CHECKING:
    from .sampler import _Velocity


_Encoded = tuple[torch.Tensor, torch.Tensor]  # clean latent, strength

EDIT_KEYS = frozenset({"video_noise_mask", "audio_noise_mask", "source_video", "source_audio"})
_STRIDE, _Y, _X = CFG.video_vae_stride


def _has_bool(value: object) -> bool:
    if isinstance(value, (list, tuple)):
        return any(_has_bool(item) for item in value)
    return isinstance(value, (bool, np.bool_)) or getattr(value, "dtype", None) in (torch.bool, np.dtype(bool))


def _mask(value: object, name: str) -> torch.Tensor:
    if _has_bool(value):
        raise OmniClientError(f"MAGI-2 {name} must not contain booleans")
    try:
        x = torch.as_tensor(value, device="cpu", dtype=torch.float32).detach()
    except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
        raise OmniClientError(f"MAGI-2 {name} requires a scalar or a rectangular numeric array") from exc
    if not x.numel() or not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise OmniClientError(f"MAGI-2 {name} requires nonempty finite values in [0, 1]")
    return x


def video_masks(
    value: object, grid: tuple[int, int, int], cfg: Magi2GenerationConfig = CFG
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [T,H,W] latent strengths and per-output-frame source masks, before any pooling."""
    t, h, w = grid
    frames = cfg.output_frames(t)
    mask = _mask(value, "video_noise_mask")
    if mask.ndim == 0:
        return mask.expand(grid), mask.expand(frames, 1, 1)
    if mask.ndim == 1 and mask.numel() == math.prod(grid):
        mask = mask.reshape(grid)
    if tuple(mask.shape) == grid:
        indices = torch.arange(frames, device="cpu").sub(1).div(_STRIDE, rounding_mode="floor").add(1).clamp_max(t - 1)
        return mask, mask[indices]
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3:
        raise OmniClientError(f"MAGI-2 video_noise_mask expects a scalar, {grid}, flat tokens, [H,W] or [frames,H,W]")
    # Keep the original resolution for exact restoration. Pad short sources
    # and masks by repeating the final frame, and trim excess input together.
    mask = mask[:frames]
    small = F.interpolate(mask.unsqueeze(1), size=(h, w), mode="area").squeeze(1)
    idx = torch.arange(frames, device="cpu").clamp_max(len(mask) - 1)
    small = small[idx]
    groups = small[1 : cfg.decoded_frames(t)].reshape(t - 1, _STRIDE, h, w)
    latent = torch.cat([small[:1], groups.amax(1)])
    if cfg.tail_frames:
        latent[-1] = torch.maximum(latent[-1], small[-1])
    return latent, mask


def audio_mask(value: object, rows: int) -> torch.Tensor:
    """The stereo EAR VAE has one joint 64-channel row per hop."""
    x = _mask(value, "audio_noise_mask")
    if x.ndim == 0:
        return x.expand(rows)
    if x.shape != (rows,):
        raise OmniClientError(f"MAGI-2 audio_noise_mask expects a scalar or [{rows}] joint stereo rows")
    return x


@dataclass(frozen=True)
class EditInputs:
    source_video: object | None
    source_audio: object | None
    video_mask: object | None
    audio_mask: object | None
    feather_px: int = 0
    region: EditRegion | None = None
    alpha: object | None = None

    @classmethod
    def parse(
        cls, data: Mapping[str, object], feather_px: object = 0, *, region: EditRegion | None = None
    ) -> EditInputs | None:
        video, audio = data.get("source_video"), data.get("source_audio")
        vm, am = data.get("video_noise_mask"), data.get("audio_noise_mask")
        alpha = None
        if isinstance(vm, Mapping):
            if set(vm) != {"noise", "alpha"} or vm["noise"] is None or vm["alpha"] is None:
                raise OmniClientError("MAGI-2 video_noise_mask objects require noise and alpha")
            vm, alpha = vm["noise"], vm["alpha"]
        if region is not None and (video is None or vm is None):
            raise OmniClientError("MAGI-2 edit_region requires source_video and video_noise_mask")
        if alpha is not None and video is None:
            raise OmniClientError("MAGI-2 video_noise_mask with alpha requires source_video")
        if type(feather_px) is not int or feather_px < 0:
            raise OmniClientError("MAGI-2 edit_feather_px must be a non-negative integer")
        if feather_px and vm is None:
            raise OmniClientError("MAGI-2 edit_feather_px requires video_noise_mask")
        if vm is None and am is None:
            if video is not None or audio is not None:
                raise OmniClientError("MAGI-2 edit sources require video_noise_mask or audio_noise_mask")
            return None
        if audio is not None and am is None:
            raise OmniClientError("MAGI-2 source_audio requires audio_noise_mask")
        return cls(video, audio, vm, am, feather_px, region, alpha)

    def encode(
        self,
        grid: tuple[int, int, int],
        audio_len: int,
        *,
        first_frame: bool,
        encode_video: Callable[[np.ndarray], torch.Tensor],
        encode_audio: Callable[[torch.Tensor], torch.Tensor],
        cfg: Magi2GenerationConfig = CFG,
    ) -> tuple[_Encoded | None, _Encoded | None, RestoreSource | None]:
        """Keep the aligned source on the output rank. Only latents and strengths cross ranks."""
        source = RestoreSource(feather_px=self.feather_px, region=self.region)
        video = audio = None
        visual = source.video_condition(self, grid, first_frame, cfg)
        if visual is not None:
            video = encode_video(visual[0]).float().cpu(), visual[1]
            del visual
        sound = source.audio_condition(self, audio_len)
        if sound is not None:
            audio = encode_audio(sound[0]).float().cpu(), sound[1]
        return video, audio, source if video is not None or audio is not None else None


def read_video(value: object, grid: tuple[int, int, int], cfg: Magi2GenerationConfig = CFG) -> np.ndarray:
    """Decode the target canvas at generation FPS, not the low-rate reference grid."""
    if value is None:
        raise OmniClientError("MAGI-2 video_noise_mask with preserved cells requires source_video")
    path = _media_path(value, "video")
    t, h, w = grid
    frames = cfg.output_frames(t)
    height, width = h * _Y, w * _X
    command = [
        ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1", "-filter_threads", "1",
        "-i", path, "-map", "0:V:0", "-an", "-sn", "-frames:v", str(frames),
        "-vf", f"fps={cfg.fps:g}:start_time=0,scale={width}:{height}:force_original_aspect_ratio=increase:"
        f"flags=lanczos,crop={width}:{height}", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]  # fmt: skip
    raw = _run_ffmpeg(command, path, "edit source video")
    if not raw or len(raw) % (height * width * 3):
        raise OmniClientError("MAGI-2 source_video contains no complete frames")
    x = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
    out = np.empty((frames, height, width, 3), dtype=np.uint8)
    out[: len(x)] = x
    out[len(x) :] = x[-1]
    return out


def read_audio(inputs: EditInputs, rows: int) -> np.ndarray:
    """Decode aligned stereo without the reference encoder's RMS normalization."""
    own = inputs.source_audio is None
    value = inputs.source_video if own else inputs.source_audio
    if value is None:
        raise OmniClientError("MAGI-2 audio_noise_mask requires source_audio or a video with audio")
    path = _media_path(value, "video" if own else "audio")
    if own and not video_has_audio(path):
        raise OmniClientError("MAGI-2 source_video has no audio stream. Provide source_audio or omit audio_noise_mask")
    samples = rows * CFG.audio_hop_length
    rate = CFG.audio_sample_rate
    command = [
        ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1", "-i", path,
        "-t", str(samples / rate), "-map", "0:a:0", "-vn", "-af", "aresample=async=1:first_pts=0",
        "-ac", "2", "-ar", str(rate), "-acodec", "pcm_f32le", "-f", "f32le", "pipe:1",
    ]  # fmt: skip
    raw = _run_ffmpeg(command, path, "edit source audio")
    pcm = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)[:samples]
    if not len(pcm) or not np.isfinite(pcm).all():
        raise OmniClientError("MAGI-2 edit source audio is empty or nonfinite")
    return pcm


@dataclass
class RestoreSource:
    """Kept only by the output rank, never sent through the device group."""

    frames: np.ndarray | None = None
    frame_mask: torch.Tensor | None = None
    pcm: np.ndarray | None = None
    hop_mask: torch.Tensor | None = None
    feather_px: int = 0

    region: EditRegion | None = None
    matte: torch.Tensor | None = None

    def video_condition(
        self, inputs: EditInputs, grid: tuple[int, int, int], first_frame: bool, cfg: Magi2GenerationConfig = CFG
    ) -> tuple[np.ndarray, torch.Tensor] | None:
        if inputs.video_mask is None:
            return None
        mask, frames = video_masks(inputs.video_mask, grid, cfg)
        if self.region is None and inputs.alpha is None and bool((frames == 1).all()):
            return None
        if first_frame:
            raise OmniClientError("MAGI-2 video edits cannot also lock a first frame")
        if inputs.alpha is not None:
            matte = _mask(inputs.alpha, "video_noise_mask.alpha")
            if matte.ndim not in (2, 3):
                raise OmniClientError("MAGI-2 alpha expects [H,W] or [frames,H,W]")
            self.matte = matte[None] if matte.ndim == 2 else matte
        source_grid = grid
        if self.region is not None:
            w, h = self.region.canvas
            source_grid = (grid[0], h // _Y, w // _X)
            mask = self.region.model_mask(mask)
        self.frames = read_video(inputs.source_video, source_grid, cfg)
        self.frame_mask = frames
        pixels = self.frames[: cfg.decoded_frames(grid[0])]
        if self.region is not None:
            pixels = self.region.encode_pixels(pixels)
        return pixels, mask[None]

    def audio_condition(self, inputs: EditInputs, audio_len: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if inputs.audio_mask is None:
            return None
        mask = audio_mask(inputs.audio_mask, audio_len)
        if bool((mask == 1).all()):
            return None
        pcm = read_audio(inputs, audio_len)
        hop = CFG.audio_hop_length
        samples = torch.zeros((2, audio_len * hop), dtype=torch.float32, device="cpu")
        samples[:, : len(pcm)] = torch.from_numpy(pcm.T.copy())
        mask = mask.clone()
        mask[(len(pcm) + hop - 1) // hop :] = 1
        self.pcm, self.hop_mask = pcm, mask
        return samples, mask[:, None]

    def restore(self, video: np.ndarray, audio: np.ndarray) -> np.ndarray:
        if self.frames is not None and self.frame_mask is not None:
            video = composite(
                video, self.frames, self.frame_mask, region=self.region, matte=self.matte, feather_px=self.feather_px
            )
        if self.pcm is not None and self.hop_mask is not None:
            n = len(self.pcm)
            keep = (self.hop_mask.numpy() == 0).repeat(CFG.audio_hop_length)[:n]
            np.copyto(audio[:n], self.pcm, where=keep[:, None])
        return video


@dataclass(frozen=True)
class StreamEdit:
    """One source latent, the raw restore strengths and the model's 1/256 mask."""

    clean: torch.Tensor
    raw: torch.Tensor
    weight: torch.Tensor

    @classmethod
    def create(cls, clean: torch.Tensor, raw: torch.Tensor, device: torch.device | str) -> StreamEdit:
        raw = raw.to(device=device, dtype=torch.float32)
        return cls(clean.to(device=device, dtype=torch.float32), raw, torch.ceil(raw * 256) / 256)

    def prepare(self, state: torch.Tensor, sigma: float) -> tuple[torch.Tensor, torch.Tensor]:
        # MAGI-2 uses noise time (clean = 0), the reverse of H3's flow clock.
        return torch.lerp(self.clean, state, self.weight), self.weight.flatten() * sigma

    def advance(
        self, state: torch.Tensor, model_input: torch.Tensor, velocity: torch.Tensor, sigma: float, delta: torch.Tensor
    ) -> torch.Tensor:
        # Restore x0 with unquantized strengths. Euler advances the persistent
        # state, not the blended model input. Keep both endpoints exact.
        predicted = model_input - velocity * (self.weight * sigma)
        x0 = torch.lerp(self.clean, predicted, self.raw)
        step = torch.lerp(state, x0, delta / sigma)
        step = torch.where(self.raw == 1, state - velocity * delta, step)
        return torch.where(self.raw == 0, self.clean, step)


@dataclass(frozen=True)
class LatentEdit:
    video: StreamEdit | None = None
    audio: StreamEdit | None = None

    @classmethod
    def stage(cls, video: _Encoded | None, audio: _Encoded | None, device: torch.device | str) -> LatentEdit | None:
        if video is None and audio is None:
            return None
        return cls(
            StreamEdit.create(*video, device) if video is not None else None,
            StreamEdit.create(*audio, device) if audio is not None else None,
        )

    def advance(
        self,
        velocity: _Velocity,
        video: torch.Tensor,
        video_t: torch.Tensor,
        audio: torch.Tensor,
        audio_t: float,
        video_delta: torch.Tensor,
        audio_delta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Denoise jointly while preserving the native update for an unmasked stream."""
        model_video, model_audio = video, audio
        sigma = float(video_t[0])
        audio_time: float | torch.Tensor = audio_t
        if self.video is not None:
            model_video, video_t = self.video.prepare(video, sigma)
        if self.audio is not None:
            model_audio, audio_time = self.audio.prepare(audio, audio_t)
        vv, va = velocity(model_video, video_t, model_audio, audio_time)
        check_request_cancellation(synchronize=True)
        if self.video is None:
            video = video - vv * video_delta
        else:
            video = self.video.advance(video, model_video, vv, sigma, video_delta)
        if self.audio is None:
            audio = audio - va * audio_delta
        else:
            audio = self.audio.advance(audio, model_audio, va, audio_t, audio_delta)
        return video, audio

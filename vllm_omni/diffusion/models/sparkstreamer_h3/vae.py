# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
# Conditioning and temporal decode arithmetic adapted from SolarWM, Copyright 2026 SolarWM Contributors (Apache-2.0).

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.packed_tokens import minimax_h3_patchify_video_latent

if TYPE_CHECKING:
    from diffusers import AutoencoderKLMiniMaxH3

    from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE


class SparkARVideoVAE(nn.Module):
    def __init__(self, model: AutoencoderKLMiniMaxH3) -> None:
        super().__init__()
        self.model = model
        self.config_dict = dict(model.config)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _model_dtype(self) -> torch.dtype:
        first = next(self.model.parameters(), None)
        return first.dtype if first is not None else torch.float32

    def _encoder_dtype(self) -> torch.dtype:
        encoder = getattr(self.model, "encoder", None)
        first = next(encoder.parameters(), None) if encoder is not None else None
        return first.dtype if first is not None else self._model_dtype()

    def _decode_tiling_context(self, _latent: torch.Tensor) -> AbstractContextManager:
        amp_dtype = torch.bfloat16 if self._model_dtype() == torch.bfloat16 else torch.float16
        return torch.autocast(self.device.type, dtype=amp_dtype, enabled=self.device.type == "cuda")

    def _denormalize_latent(self, latent: torch.Tensor) -> torch.Tensor:
        shape = (1, int(self.config_dict["latent_channels"]), 1, 1, 1)
        mean = torch.tensor(self.config_dict["latents_mean"], device=latent.device, dtype=torch.float32).view(shape)
        std = torch.tensor(self.config_dict["latents_std"], device=latent.device, dtype=torch.float32).view(shape)
        denorm = latent.float() * std + mean
        if self.device.type != "cuda":
            return denorm.to(self._model_dtype())
        return denorm

    @staticmethod
    def _normalize_decoded_frames(decoded: torch.Tensor) -> torch.Tensor:
        if decoded.ndim != 5 or decoded.shape[1] != 3:
            raise ValueError("SparkStreamer H3 VAE expects decoded [B,3,T,H,W] pixels")
        shape = (1, 3, 1, 1, 1)
        mean = decoded.new_tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(shape)
        std = decoded.new_tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(shape)
        return (decoded.float() * std + mean).clamp(0, 1)

    @torch.inference_mode()
    def encode_image(self, image: Image.Image, *, height: int, width: int) -> torch.Tensor:
        if not isinstance(image, Image.Image):
            raise TypeError("SparkStreamer H3 anchor must be a PIL image")
        if image.size != (width, height):
            raise ValueError("SparkStreamer H3 anchor must already match the requested output size")
        pixels = torch.from_numpy(np.asarray(image.convert("RGB")).copy()).permute(2, 0, 1)
        pixels = pixels.to(device=self.device, dtype=torch.float32).view(1, 3, 1, height, width)
        mean = pixels.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
        std = pixels.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
        normalized = ((pixels.div(255.0) - mean) / std).to(dtype=self._encoder_dtype())
        posterior = self.model.encode(normalized, return_dict=False)[0]
        latent = posterior.sample(generator=torch.Generator().manual_seed(42))
        latent = latent.to(torch.float16).float().cpu()
        channels = int(self.config_dict["latent_channels"])
        latent_mean = torch.tensor(self.config_dict["latents_mean"], device="cpu", dtype=torch.float32).view(
            1, channels, 1, 1, 1
        )
        latent_std = torch.tensor(self.config_dict["latents_std"], device="cpu", dtype=torch.float32).view(
            1, channels, 1, 1, 1
        )
        latent = ((latent - latent_mean) / latent_std).to(torch.bfloat16)
        if latent.shape[2] != 1 or latent.shape[-2] % 2 or latent.shape[-1] % 2:
            raise ValueError("SparkStreamer H3 anchor VAE returned incompatible latent geometry")
        return minimax_h3_patchify_video_latent(latent, patch_size=(1, 2, 2))

    @torch.inference_mode()
    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        with self._decode_tiling_context(latent):
            decoded = self.model.decode(self._denormalize_latent(latent), return_dict=False)[0]
        return self._normalize_decoded_frames(decoded)


@dataclass
class SparkARDecodeState:
    session_id: str
    max_frames: int | None = None
    pending: torch.Tensor | None = None
    overlap: torch.Tensor | None = None
    latent_frames: int = 0
    decoded_clips: int = 0
    emitted_frames: int = 0
    closed: bool = False
    failed: bool = False

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError("SparkStreamer H3 decoder requires a nonempty session_id")
        if self.max_frames is not None and (
            isinstance(self.max_frames, bool) or not isinstance(self.max_frames, int) or self.max_frames < 1
        ):
            raise ValueError("SparkStreamer H3 decoder max_frames must be a positive integer")

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.pending, self.overlap) if t is not None)

    def close(self) -> None:
        self.pending = None
        self.overlap = None
        self.closed = True

    def reset(self) -> None:
        self.close()
        self.latent_frames = self.decoded_clips = self.emitted_frames = 0
        self.closed = self.failed = False


class SparkARStreamingDecoder:
    def __init__(self, vae: MiniMaxH3VideoVAE | SparkARVideoVAE, *, device: torch.device | str) -> None:
        self.vae = vae
        self.device = torch.device(device)
        model = vae.model
        expected = {
            "tokens_chunk_size": 5,
            "token_drop": 3,
            "token_overlap": 2,
            "vae_ratio_t": 4,
            "frame_pre_padding": 3,
            "frame_overlap": 5,
            "clip_length": 17,
        }
        self._diffusers = callable(getattr(model, "_decode_clip", None))
        for name, value in expected.items():
            if self._diffusers and name == "vae_ratio_t":
                actual = model.temporal_compression_ratio
            elif self._diffusers and name in {"token_drop", "clip_length"}:
                actual = getattr(model.config, name)
            else:
                actual = getattr(model, name, None)
            if actual != value:
                raise ValueError(f"SparkStreamer H3 decoder requires {name}={value}")
        if bool(getattr(model, "isolated_last_frame", False)):
            raise ValueError("SparkStreamer H3 decoder does not support an isolated final frame")
        decode_name, blend_name = ("_decode_clip", "_blend") if self._diffusers else ("_adaptive_decode", "blend")
        native_decode = getattr(model, decode_name, None)
        blend = getattr(model, blend_name, None)
        if not callable(native_decode) or not callable(blend):
            raise ValueError("SparkStreamer H3 decoder requires native temporal clip primitives")
        self._native_decode = native_decode
        self._blend = blend
        if bool(getattr(vae, "encode_only", False)):
            raise ValueError("SparkStreamer H3 decoder requires a decode-capable video VAE")

    def state_bytes(self, height: int, width: int, *, batch_size: int = 1) -> int:
        if min(height, width, batch_size) < 1:
            raise ValueError("SparkStreamer H3 decoder dimensions must be positive")
        ratio = int(self.vae.model.spatial_compression_ratio if self._diffusers else self.vae.model.vae_ratio)
        if height % ratio or width % ratio:
            raise ValueError(f"SparkStreamer H3 decoder dimensions must be divisible by {ratio}")
        channels = int(self.vae.config_dict["latent_channels"])
        return batch_size * 4 * (6 * channels * (height // ratio) * (width // ratio) + 5 * 3 * height * width)

    @staticmethod
    def _check_active(state: SparkARDecodeState) -> None:
        if state.closed or state.failed:
            raise RuntimeError("SparkStreamer H3 decoder state is closed or failed; reset it before reuse")

    def _decode_clip(self, state: SparkARDecodeState, clip: torch.Tensor) -> torch.Tensor | None:
        clip = clip.to(device=self.device, dtype=torch.float32)
        with self.vae._decode_tiling_context(clip):
            decoded = self._native_decode(self.vae._denormalize_latent(clip))
        if decoded is None:
            state.decoded_clips += 1
            return None
        if decoded.ndim != 5 or decoded.shape[2] != clip.shape[2] * 4:
            raise RuntimeError("SparkStreamer H3 native VAE returned an incompatible temporal clip")
        part = decoded[:, :, 3:20]
        if state.overlap is not None:
            part = self._blend(state.overlap, part, 5, dim=-3)
        state.overlap = decoded[:, :, 23:40].clone()
        state.decoded_clips += 1
        return part

    def _publish(self, state: SparkARDecodeState, parts: list[torch.Tensor]) -> torch.Tensor | None:
        parts = [part for part in parts if part is not None]
        if not parts:
            return None
        raw = torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]
        count = int(raw.shape[2])
        if state.max_frames is not None:
            count = min(count, max(0, state.max_frames - state.emitted_frames))
        if count == 0:
            return None
        raw = raw[:, :, :count]
        if self._diffusers:
            frames = self.vae._normalize_decoded_frames(raw).contiguous()
        else:
            processor = getattr(self.vae.model, "processor", None)
            decoded = processor.revert_tensor(raw) if processor is not None else raw
            frames = self.vae._normalize_decoded_frames(decoded).contiguous()
        state.emitted_frames += count
        return frames

    @torch.inference_mode()
    def push(self, state: SparkARDecodeState, normalized_latents: torch.Tensor) -> torch.Tensor | None:
        self._check_active(state)
        try:
            channels = int(self.vae.config_dict["latent_channels"])
            if normalized_latents.ndim != 5 or normalized_latents.shape[1] != channels:
                raise ValueError(f"SparkStreamer H3 decoder expects [B,{channels},T,H,W] latents")
            if min(normalized_latents.shape) < 1:
                raise ValueError("SparkStreamer H3 decoder cannot append an empty latent tensor")
            latents = normalized_latents.to(device=self.device, dtype=torch.float32)
            if state.pending is not None:
                if state.pending.shape[:2] + state.pending.shape[3:] != latents.shape[:2] + latents.shape[3:]:
                    raise ValueError("SparkStreamer H3 decoder latent geometry changed within a session")
                latents = torch.cat((state.pending, latents), dim=2)
            state.latent_frames += int(normalized_latents.shape[2])
            parts = []
            while latents.shape[2] >= 7:
                parts.append(self._decode_clip(state, latents[:, :, :7]))
                latents = latents[:, :, 5:]
            state.pending = latents.clone()
            return self._publish(state, parts)
        except Exception:
            state.failed = True
            state.close()
            raise

    @torch.inference_mode()
    def flush(self, state: SparkARDecodeState) -> torch.Tensor | None:
        self._check_active(state)
        try:
            if state.pending is None:
                raise ValueError("SparkStreamer H3 decoder cannot flush an empty session")
            padding = (-(state.latent_frames + 3)) % 5
            count = (state.latent_frames + 3 + padding) // 5 - 1
            if count < 1:
                raise ValueError("SparkStreamer H3 decoder needs at least one complete temporal clip")
            latents = state.pending
            if padding:
                latents = torch.cat((latents, latents[:, :, -1:].repeat(1, 1, padding, 1, 1)), dim=2)
            parts = []
            while state.decoded_clips < count:
                parts.append(self._decode_clip(state, latents[:, :, :7]))
                latents = latents[:, :, 5:]
            if state.overlap is not None:
                parts.append(state.overlap)
            raw = torch.cat([p for p in parts if p is not None], dim=2) if any(p is not None for p in parts) else None
            trim = sum(1 if (state.latent_frames + index) % 5 == 0 else 4 for index in range(padding))
            if raw is not None and trim:
                raw = raw[:, :, :-trim]
            result = self._publish(state, [raw] if raw is not None else [])
            state.close()
            return result
        except Exception:
            state.failed = True
            state.close()
            raise

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from vllm_omni.diffusion.layers.activation import SiluAndMul
from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE

from .assets import PACKET_FRAMES, VIDEO_SIZE


def prepare_rgb(pixels: np.ndarray, device: torch.device, proxy_resize: str | None) -> torch.Tensor:
    if proxy_resize == "lanczos" and pixels.shape[1:3] != VIDEO_SIZE[::-1]:
        pixels = np.stack(
            [np.asarray(Image.fromarray(frame).resize(VIDEO_SIZE, Image.Resampling.LANCZOS)) for frame in pixels]
        )
    values = torch.as_tensor(pixels, device=device).permute(0, 3, 1, 2).float().div_(255)
    if proxy_resize == "nearest" and values.shape[-2:] != VIDEO_SIZE[::-1]:
        values = F.interpolate(values, size=VIDEO_SIZE[::-1], mode="nearest")
    return values


def encode_rgb(vae: MiniMaxH3VideoVAE, pixels: np.ndarray, *, proxy_resize: str | None, eos: bool) -> torch.Tensor:
    model = vae.model
    device = next(model.parameters()).device
    values = prepare_rgb(pixels, device, proxy_resize)
    values = model.processor.transform_tensor(values).transpose(0, 1)[None].to(torch.bfloat16)
    if eos:
        values = torch.cat((values, values[:, :, -1:].expand(-1, -1, PACKET_FRAMES - values.shape[2], -1, -1)), dim=2)
    with torch.autocast(device_type=device.type, enabled=False):
        mean = model._adaptive_encode(values).chunk(2, dim=1)[0][0].float()
    if mean.shape != (24, 1 if proxy_resize is None else 5, VIDEO_SIZE[1] // 16, VIDEO_SIZE[0] // 16):
        raise RuntimeError(f"Unexpected Invoker-Render encoder output: {tuple(mean.shape)}")
    center = mean.new_tensor(vae.config_dict["latents_mean"]).view(-1, 1, 1, 1)
    scale = mean.new_tensor(vae.config_dict["latents_std"]).view(-1, 1, 1, 1)
    return ((mean - center) / scale)[:, : 2 if eos else mean.shape[1]].to(torch.bfloat16).contiguous()


@dataclass
class DecodeState:
    keys: list[torch.Tensor | None]
    values: list[torch.Tensor | None]
    position: int = 0
    pending: torch.Tensor | None = None
    finished: bool = False


def _apply_rotary_inplace(tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rot_dim = cos.shape[-1]
    half = rot_dim // 2
    x1 = tensor[..., :half]
    x2 = tensor[..., half:rot_dim]
    c1, c2 = cos[..., :half], cos[..., half:]
    s1, s2 = sin[..., :half], sin[..., half:]
    out1 = x1 * c1 - x2 * s1
    out2 = x2 * c2 + x1 * s2
    tensor[..., :half] = out1
    tensor[..., half:rot_dim] = out2
    return tensor


def _apply_qk_norm(tensor: torch.Tensor, norm: nn.Module, dtype: torch.dtype) -> torch.Tensor:
    if tensor.device.type == "cuda" and isinstance(norm, nn.RMSNorm):
        weight = norm.weight.to(dtype) if norm.weight is not None else None
        with torch.autocast(device_type=tensor.device.type, enabled=False):
            return F.rms_norm(tensor.to(dtype), norm.normalized_shape, weight, norm.eps)
    return norm(tensor.float()).to(dtype)


class CausalVideoDecoder(nn.Module):
    def __init__(
        self,
        config_file: Path,
        weights_file: Path,
        vae: MiniMaxH3VideoVAE,
        device: torch.device,
    ):
        super().__init__()
        with config_file.open() as source:
            cfg = json.load(source)
        options = cfg["decoder_kwargs"]
        if (
            options.get("patch_size", 16),
            options.get("patch_size_t", 4),
            options["in_channels"],
            options["out_channels"],
            cfg["embed_dim"],
        ) != (16, 4, 24, 3, 24):
            raise ValueError("Invoker-Render decoder requires 24 latent channels and 16x16x4 RGB patches")
        package = type(vae.model).__module__.rpartition(".")[0]
        vit = import_module(f"{package}.vae_vit")
        with torch.device("meta"):
            decoder = vit.ViT3DDecoder(**options)
            self.post_quant_conv = nn.Conv3d(24, 24, 1)
        self.x_embedder = decoder.x_embedder
        self.register_tokens = decoder.register_tokens
        self.blocks = decoder.transformer_blocks
        self.norm_out = decoder.norm_out
        self.proj_out = decoder.proj_out
        self.heads, self.head_dim = options["heads"], options["dim_head"]
        self.rope = vit.RotaryEmbeddingND(
            int(self.head_dim * options["rope_dim_ratio"]), options["rope_theta"], n_dim=3, use_angle=True
        )
        processor = import_module(f"{package}.vae_processor")
        self.processor = processor.VAEProcessor(
            vae_ratio=16,
            vae_ratio_t=4,
            clip_length=17,
            frame_overlap=5,
            token_overlap=2,
            tokens_chunk_size=5,
            isolated_last_frame=False,
            latent_patch_size=1,
            crop_mode="top_left",
            pixel_norm_type=cfg["pixel_norm_type"],
            use_3d_conv=True,
        )
        for name in ("latents_mean", "latents_std"):
            values = torch.tensor(cfg[name], dtype=torch.float32, device=device)
            if (
                values.shape != (24,)
                or not bool(torch.isfinite(values).all())
                or (name == "latents_std" and bool((values <= 0).any()))
            ):
                raise ValueError(f"Invalid Invoker-Render decoder {name}")
            self.register_buffer(name, values, persistent=False)
        self.load_state_dict(load_file(str(weights_file), device="cpu"), strict=True, assign=True)
        self.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
        self._silu_and_mul = SiluAndMul() if device.type == "cuda" else None
        if device.type == "cuda":
            for module in self.blocks.modules():
                if isinstance(module, nn.Linear):
                    module.to(dtype=torch.bfloat16)

    def start(self) -> DecodeState:
        return DecodeState([None] * len(self.blocks), [None] * len(self.blocks))

    def decode(self, state: DecodeState, latents: torch.Tensor, *, eos: bool) -> torch.Tensor:
        if state.finished:
            raise RuntimeError("Invoker-Render decoder already received EOS")
        values = latents.transpose(0, 1)[None].float()
        if state.pending is not None:
            values = torch.cat((state.pending, values), dim=1)
        stop = values.shape[1] // 2 * 2
        with torch.autocast(device_type=values.device.type, dtype=torch.bfloat16, enabled=values.device.type != "cpu"):
            pixels = [self._decode_pair(values[:, index : index + 2], state) for index in range(0, stop, 2)]
            tail = values[:, stop:]
            state.pending = tail.clone() if tail.shape[1] else None
            if eos and state.pending is not None:
                count = 1 if state.position % 5 == 0 else 4
                tail_out = self._decode_pair(tail.repeat(1, 2, 1, 1, 1), state)
                pixels.append(tail_out[:, :, :count])
                state.pending = None
        state.finished = eos
        if not pixels:
            return torch.empty((0, values.shape[-2] * 16, values.shape[-1] * 16, 3), dtype=torch.uint8, device="cpu")
        rgb = self.processor.revert_tensor(torch.cat(pixels, dim=2).float())
        return rgb[0].mul(255).to(torch.uint8).permute(1, 2, 3, 0).contiguous().cpu()

    @staticmethod
    def _trim_pair(output: torch.Tensor, position: int) -> torch.Tensor:
        trim_start = 4 * (-position % 5)
        if trim_start >= output.shape[2]:
            return output
        if trim_start == 0:
            return output[:, :, 3:]
        return torch.cat((output[:, :, :trim_start], output[:, :, trim_start + 3 :]), dim=2)

    @staticmethod
    def _windows(values: torch.Tensor, shift: int) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
        batch, time, height, width = values.shape[:4]
        padded_height = (height + shift + 15) // 16 * 16
        padded_width = (width + shift + 15) // 16 * 16
        rows, cols = padded_height // 16, padded_width // 16
        rest = values.shape[4:]
        padded = values.new_zeros(batch, time, padded_height, padded_width, *rest)
        padded[:, :, shift : shift + height, shift : shift + width] = values
        mask = torch.zeros(padded_height, padded_width, dtype=torch.bool, device=values.device)
        mask[shift : shift + height, shift : shift + width] = True
        mask = mask.view(rows, 16, cols, 16).permute(0, 2, 1, 3).reshape(rows * cols, 1, 256)
        windowed = padded.view(batch, time, rows, 16, cols, 16, *rest).permute(
            0, 2, 4, 1, 3, 5, *range(6, 6 + len(rest))
        )
        return (
            windowed.reshape(batch * rows * cols, time * 256, *rest),
            mask.expand(-1, time, -1).reshape(rows * cols, time * 256),
            (batch, time, height, width, rows, cols),
        )

    @staticmethod
    def _unwindow(values: torch.Tensor, shape: tuple[int, ...], shift: int) -> torch.Tensor:
        batch, time, height, width, rows, cols = shape
        values = values.reshape(batch, rows, cols, time, 16, 16, -1).permute(0, 3, 1, 4, 2, 5, 6)
        return values.reshape(batch, time, rows * 16, cols * 16, -1)[
            :, :, shift : shift + height, shift : shift + width
        ]

    def _spatial_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        suffix_key: torch.Tensor,
        suffix_value: torch.Tensor,
        shift: int,
    ) -> torch.Tensor:
        windowed_q, _, shape = self._windows(query, shift)
        windowed_k, mask, _ = self._windows(key, shift)
        windowed_v, _, _ = self._windows(value, shift)
        batch = query.shape[0]
        windows = windowed_q.shape[0] // batch
        mask = torch.cat((mask, mask.new_ones(windows, suffix_key.shape[1])), dim=1).repeat(batch, 1)[:, None, None, :]
        keys = torch.cat((windowed_k, suffix_key.repeat_interleave(windows, dim=0)), dim=1)
        values = torch.cat((windowed_v, suffix_value.repeat_interleave(windows, dim=0)), dim=1)
        output = F.scaled_dot_product_attention(
            windowed_q.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2), attn_mask=mask
        ).transpose(1, 2)
        return self._unwindow(output, shape, shift)

    def _run_ff(self, ff: nn.Module, values: torch.Tensor) -> torch.Tensor:
        if self._silu_and_mul is not None and ff.use_gated and isinstance(ff.act_fn, nn.SiLU):
            return ff.w2(self._silu_and_mul(ff.w1(values)))
        return ff(values)

    def _decode_pair(self, latents: torch.Tensor, state: DecodeState) -> torch.Tensor:
        batch, time, _, height, width = latents.shape
        device = latents.device
        current = state.position
        hw = height * width
        spatial_tokens = time * hw
        dtype = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else latents.dtype
        raw = latents * self.latents_std.view(1, 1, -1, 1, 1) + self.latents_mean.view(1, 1, -1, 1, 1)
        raw = self.post_quant_conv(raw.transpose(1, 2))
        with torch.autocast(device_type=device.type, enabled=False):
            hidden = self.x_embedder(raw.permute(0, 2, 3, 4, 1).float()).to(dtype)
        suffix = torch.cat(
            (self.register_tokens.expand(batch, -1, -1), hidden.new_zeros(batch, 1, hidden.shape[-1])), dim=1
        ).to(dtype)
        suffix_count = suffix.shape[1]
        tokens = torch.cat((hidden.flatten(1, 3), suffix), dim=1)
        times = (torch.arange(current, current + time, device=device, dtype=torch.float32) + 0.5) / 7 * 2 - 1
        suffix_pos = torch.zeros(1, suffix_count, 3, dtype=torch.float32, device=device)
        suffix_pos[..., 0] = times[0]
        cos_s, sin_s = self.rope(suffix_pos)
        rotary_by_shift = {}
        for shift in (0, 8):
            grid = [((torch.arange(n, device=device) + shift) % 16 + 0.5) / 8 - 1 for n in (height, width)]
            positions = torch.stack(torch.meshgrid(times, *grid, indexing="ij"), dim=-1).reshape(1, -1, 3)
            cos_h, sin_h = self.rope(positions)
            rotary_by_shift[shift] = (
                torch.cat((cos_h, cos_s), dim=1).to(dtype),
                torch.cat((sin_h, sin_s), dim=1).to(dtype),
            )

        for i, block in enumerate(self.blocks):
            shift = 8 if i % 2 else 0
            cos, sin = rotary_by_shift[shift]
            qkv_vals = block.attn.to_qkv(block.norm1(tokens.float()).to(dtype))
            q, k, v = qkv_vals.reshape(batch, -1, self.heads, 3 * self.head_dim).chunk(3, dim=-1)
            if block.attn.norm_q is not None:
                q = _apply_qk_norm(q, block.attn.norm_q, dtype)
                k = _apply_qk_norm(k, block.attn.norm_k, dtype)
            _apply_rotary_inplace(q, cos, sin)
            _apply_rotary_inplace(k, cos, sin)
            if state.keys[i] is not None:
                hist_k, hist_v = state.keys[i], state.values[i]
                assert hist_k is not None and hist_v is not None
                k_all = torch.cat((hist_k, k), dim=1)
                v_all = torch.cat((hist_v, v), dim=1)
            else:
                k_all, v_all = k, v
            total_spatial = k_all.shape[1] - suffix_count
            total_frames = total_spatial // hw
            q_spatial, qs = q[:, :spatial_tokens], q[:, spatial_tokens:]
            spatial_out = self._spatial_attention(
                q_spatial.view(batch, time, height, width, self.heads, self.head_dim),
                k_all[:, :total_spatial].view(batch, total_frames, height, width, self.heads, self.head_dim),
                v_all[:, :total_spatial].view(batch, total_frames, height, width, self.heads, self.head_dim),
                k_all[:, total_spatial:],
                v_all[:, total_spatial:],
                shift,
            ).flatten(1, 3)
            suffix_out = (
                F.scaled_dot_product_attention(
                    qs.transpose(1, 2),
                    k_all.transpose(1, 2),
                    v_all.transpose(1, 2),
                )
                .transpose(1, 2)
                .flatten(-2)
            )
            attn_out = block.attn.to_out(torch.cat((spatial_out, suffix_out), dim=1))
            tokens = tokens + attn_out * block.scale1
            tokens = tokens + self._run_ff(block.ff, block.norm2(tokens.float()).to(dtype)) * block.scale2
            keep = min(total_frames, 4) * hw
            state.keys[i] = k_all[:, total_spatial - keep : total_spatial].clone()
            state.values[i] = v_all[:, total_spatial - keep : total_spatial].clone()
        state.position += time
        hidden = self.norm_out(tokens[:, :spatial_tokens].view(batch, time, height, width, -1))
        with torch.autocast(device_type=device.type, enabled=False):
            output = self.proj_out(hidden.float())
        output = output.view(batch, time, height, width, 3, 4, 16, 16).permute(0, 4, 1, 5, 2, 6, 3, 7)
        output = output.reshape(batch, 3, time * 4, height * 16, width * 16)
        return self._trim_pair(output, current)

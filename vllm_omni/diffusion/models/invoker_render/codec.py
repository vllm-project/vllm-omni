# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from vllm_omni.diffusion.attention.backends.utils.fa import flash_attn_varlen_func, vllm_varlen_version_kwargs
from vllm_omni.diffusion.layers.activation import SiluAndMul
from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE
from vllm_omni.platforms import current_omni_platform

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


@dataclass(frozen=True)
class _WindowIndices:
    rows: torch.Tensor
    offsets: torch.Tensor
    max_tokens: int


def _column_shard(source: nn.Linear, rank: int, ranks: int, *, parts: int = 1) -> nn.Linear:
    if source.out_features % (parts * ranks):
        raise ValueError("Invoker-Render decoder output projection width must divide across TP ranks")

    def shard(values: torch.Tensor) -> nn.Parameter:
        local = torch.cat([part.chunk(ranks, dim=0)[rank] for part in values.chunk(parts, dim=0)])
        return nn.Parameter(local, requires_grad=False)

    local = nn.Linear(source.in_features, source.out_features // ranks, bias=source.bias is not None, device="meta")
    local.weight = shard(source.weight)
    if source.bias is not None:
        local.bias = shard(source.bias)
    return local


class _RowParallelDecoderLinear(nn.Module):
    def __init__(self, source: nn.Linear, group: Any, rank: int, ranks: int):
        super().__init__()
        if source.in_features % ranks:
            raise ValueError("Invoker-Render decoder input projection width must divide across TP ranks")
        self.group = group
        self._has_coordinator = hasattr(group, "all_reduce")
        self.weight = nn.Parameter(source.weight.chunk(ranks, dim=1)[rank].contiguous(), requires_grad=False)
        self.bias = source.bias

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=values.device.type, enabled=False):
            output = torch.mm(values.reshape(-1, values.shape[-1]), self.weight.T)
            if self._has_coordinator:
                output = self.group.all_reduce(output)
            else:
                dist.all_reduce(output, group=self.group)
            if self.bias is not None:
                output = output + self.bias.to(output.dtype)
        return output.reshape(*values.shape[:-1], self.weight.shape[0])


def _qkv_norm_rope_impl(
    qkv_vals: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    heads: int,
    head_dim: int,
    q_eps: float | None,
    k_eps: float | None,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq_len = qkv_vals.shape[:2]
    q, k, v = qkv_vals.reshape(batch, seq_len, heads, 3 * head_dim).chunk(3, dim=-1)
    if q_eps is not None:
        q = F.rms_norm(q, (head_dim,), q_weight, q_eps)
        k = F.rms_norm(k, (head_dim,), k_weight, k_eps)
    rot_dim = cos.shape[-1]
    half = rot_dim // 2
    c1, c2 = cos[..., :half], cos[..., half:]
    s1, s2 = sin[..., :half], sin[..., half:]
    q1, q2 = q[..., :half], q[..., half:rot_dim]
    k1, k2 = k[..., :half], k[..., half:rot_dim]
    q_rot = torch.cat((q1 * c1 - q2 * s1, q2 * c2 + q1 * s2, q[..., rot_dim:]), dim=-1)
    k_rot = torch.cat((k1 * c1 - k2 * s1, k2 * c2 + k1 * s2, k[..., rot_dim:]), dim=-1)
    return q_rot, k_rot, v.contiguous()


def _residual_scale_norm_impl(
    tokens: torch.Tensor,
    delta: torch.Tensor,
    scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    updated = tokens.float() + delta.float() * scale.float()
    normed = F.rms_norm(updated, (updated.shape[-1],), norm_weight, norm_eps).to(out_dtype)
    return updated, normed


_COMPILED_QKV_NORM_ROPE = None
_COMPILED_RESIDUAL_SCALE_NORM = None


def _get_compiled_decoder_ops():
    global _COMPILED_QKV_NORM_ROPE, _COMPILED_RESIDUAL_SCALE_NORM
    if _COMPILED_QKV_NORM_ROPE is None:
        _COMPILED_QKV_NORM_ROPE = torch.compile(_qkv_norm_rope_impl, dynamic=True)
        _COMPILED_RESIDUAL_SCALE_NORM = torch.compile(_residual_scale_norm_impl, dynamic=True)
    return _COMPILED_QKV_NORM_ROPE, _COMPILED_RESIDUAL_SCALE_NORM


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
        with torch.autocast(device_type="cuda", enabled=False):
            return F.rms_norm(tensor.to(dtype), norm.normalized_shape, weight, norm.eps)
    return norm(tensor.float()).to(dtype)


class CausalVideoDecoder(nn.Module):
    # Reuse the window and checkpoint layout of CodeWorldModel's Apache-2.0 causal ViT decoder.
    def __init__(
        self,
        config_file: Path,
        weights_file: Path,
        vae: MiniMaxH3VideoVAE,
        device: torch.device,
        *,
        packed_windows: bool = False,
        tp_group: Any | None = None,
        pixel_output: bool = True,
    ):
        super().__init__()
        self._pixel_output = bool(pixel_output)
        tp_world_size = 1
        tp_rank = 0
        if tp_group is not None:
            if hasattr(tp_group, "world_size") and hasattr(tp_group, "rank_in_group"):
                tp_world_size = int(tp_group.world_size)
                tp_rank = int(tp_group.rank_in_group)
            else:
                tp_world_size = dist.get_world_size(tp_group)
                tp_rank = dist.get_rank(tp_group)
        if tp_group is not None and (device.type != "cuda" or not current_omni_platform.is_cuda() or tp_world_size < 2):
            raise ValueError("Invoker-Render decoder TP requires CUDA and at least two TP ranks")
        self._packed_fa_options: dict[str, int] | None = None
        self._packed_layouts: dict[
            tuple[tuple[int, ...], int, int, int, torch.device], tuple[_WindowIndices, _WindowIndices, torch.Tensor]
        ] = {}
        if packed_windows:
            if device.type != "cuda" or not current_omni_platform.is_cuda() or flash_attn_varlen_func is None:
                raise ValueError("Invoker-Render packed decoder windows require CUDA varlen FlashAttention")
            self._packed_fa_options = vllm_varlen_version_kwargs(flash_attn_varlen_func)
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
        self.apply_rotary = import_module(f"{package}.func")._apply_rotary_pos_emb_impl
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
        if tp_group is not None:
            self._shard_blocks(tp_group, tp_rank, tp_world_size)
        self.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
        self._silu_and_mul = SiluAndMul() if device.type == "cuda" else None
        self._compiled_ops = (
            _get_compiled_decoder_ops() if device.type == "cuda" and self._packed_fa_options is not None else None
        )
        if device.type == "cuda":
            # Decoder block linears always run under BF16 autocast on CUDA.
            for module in self.blocks.modules():
                if isinstance(module, (nn.Linear, _RowParallelDecoderLinear)):
                    module.to(dtype=torch.bfloat16)

    def _shard_blocks(self, group: Any, rank: int, ranks: int) -> None:
        if self.heads % ranks:
            raise ValueError(f"Invoker-Render decoder cannot divide {self.heads} heads across {ranks} TP ranks")
        self.heads //= ranks
        for block in self.blocks:
            # The QKV checkpoint is ordered by head. Gated FF stores two contiguous projections.
            block.attn.to_qkv = _column_shard(block.attn.to_qkv, rank, ranks)
            block.attn.to_out = _RowParallelDecoderLinear(block.attn.to_out, group, rank, ranks)
            block.ff.w1 = _column_shard(block.ff.w1, rank, ranks, parts=2 if block.ff.use_gated else 1)
            block.ff.w2 = _RowParallelDecoderLinear(block.ff.w2, group, rank, ranks)

    def start(self) -> DecodeState:
        return DecodeState([None] * len(self.blocks), [None] * len(self.blocks))

    def decode(self, state: DecodeState, latents: torch.Tensor, *, eos: bool) -> torch.Tensor:
        frames = self.decode_to_device(state, latents, eos=eos)
        if frames.device.type == "cuda" and frames.numel() > 0:
            pinned = torch.empty_like(frames, device="cpu", pin_memory=True)
            pinned.copy_(frames, non_blocking=False)
            return pinned
        return frames.cpu()

    def decode_to_device(self, state: DecodeState, latents: torch.Tensor, *, eos: bool) -> torch.Tensor:
        if state.finished:
            raise RuntimeError("Invoker-Render decoder already received EOS")
        values = latents.transpose(0, 1)[None].float()
        if state.pending is not None:
            values = torch.cat((state.pending, values), dim=1)
        stop = values.shape[1] // 2 * 2
        with torch.autocast(device_type=values.device.type, dtype=torch.bfloat16, enabled=values.device.type != "cpu"):
            pixels = [self._decode_pair(values[:, index : index + 2], state) for index in range(0, stop, 2)]
            tail = values[:, stop:]
            # Clone the unpaired carry latent so the full chunk tensor can be freed between calls.
            state.pending = tail.clone() if tail.shape[1] else None
            if eos and state.pending is not None:
                count = 1 if state.position % 5 == 0 else 4
                tail_out = self._decode_pair(tail.repeat(1, 2, 1, 1, 1), state)
                pixels.append(tail_out[:, :, :count] if self._pixel_output else tail_out[:count])
                state.pending = None
        state.finished = eos
        if not self._pixel_output:
            total_frames = sum(len(chunk) for chunk in pixels)
            return torch.empty((total_frames, 0, 0, 3), dtype=torch.uint8)
        if not pixels:
            return torch.empty(
                (0, values.shape[-2] * 16, values.shape[-1] * 16, 3), dtype=torch.uint8, device=values.device
            )
        rgb = self.processor.revert_tensor(torch.cat(pixels, dim=2).float())
        return rgb[0].mul(255).to(torch.uint8).permute(1, 2, 3, 0).contiguous()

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
        if self._packed_fa_options is not None:
            return self._packed_spatial_attention(query, key, value, suffix_key, suffix_value, shift)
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

    @staticmethod
    def _packed_window_indices(tile: tuple[int, ...], shift: int, suffix: int, device: torch.device) -> _WindowIndices:
        frames, height, width = tile
        with torch.device("cpu"):
            count = frames * height * width
            rows = torch.arange(count).reshape(1, *tile)
            indices, mask, _ = CausalVideoDecoder._windows(rows, shift)
            if suffix:
                tails = torch.arange(count, count + suffix).expand(len(indices), -1)
                indices = torch.cat((indices, tails), dim=1)
                mask = torch.cat((mask, mask.new_ones(tails.shape)), dim=1)
            lengths = mask.sum(dim=1, dtype=torch.int32)
            offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(dim=0, dtype=torch.int32)))
            return _WindowIndices(indices[mask].to(device), offsets.to(device), int(lengths.max()))

    def _packed_spatial_attention(self, query, key, value, suffix_key, suffix_value, shift) -> torch.Tensor:
        if query.shape[0] != 1:
            raise ValueError("Invoker-Render packed decoder windows require batch size one")
        assert self._packed_fa_options is not None and flash_attn_varlen_func is not None
        device = query.device
        shape = (tuple(query.shape[1:4]), key.shape[1], suffix_key.shape[1], shift, device)
        layout = self._packed_layouts.get(shape)
        if layout is None:
            query_indices = self._packed_window_indices(tuple(query.shape[1:4]), shift, 0, device)
            kv_indices = self._packed_window_indices(tuple(key.shape[1:4]), shift, suffix_key.shape[1], device)
            layout = query_indices, kv_indices, query_indices.rows.argsort()
            self._packed_layouts[shape] = layout
        query_indices, kv_indices, restore = layout
        q = query.flatten(1, 3)[0].index_select(0, query_indices.rows)
        k = torch.cat((key.flatten(1, 3), suffix_key), dim=1)[0].index_select(0, kv_indices.rows)
        v = torch.cat((value.flatten(1, 3), suffix_value), dim=1)[0].index_select(0, kv_indices.rows)
        output = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=query_indices.offsets,
            cu_seqlens_k=kv_indices.offsets,
            max_seqlen_q=query_indices.max_tokens,
            max_seqlen_k=kv_indices.max_tokens,
            causal=False,
            **self._packed_fa_options,
        )
        return output.index_select(0, restore).reshape(*query.shape[:4], -1)

    def _packed_spatial_attention_flat(
        self,
        query: torch.Tensor,
        key_all: torch.Tensor,
        value_all: torch.Tensor,
        *,
        q_tile: tuple[int, int, int],
        kv_frames: int,
        suffix_count: int,
        shift: int,
    ) -> torch.Tensor:
        if query.shape[0] != 1:
            raise ValueError("Invoker-Render packed decoder windows require batch size one")
        assert self._packed_fa_options is not None and flash_attn_varlen_func is not None
        device = query.device
        shape = (q_tile, kv_frames, suffix_count, shift, device)
        layout = self._packed_layouts.get(shape)
        if layout is None:
            query_indices = self._packed_window_indices(q_tile, shift, 0, device)
            kv_indices = self._packed_window_indices((kv_frames, q_tile[1], q_tile[2]), shift, suffix_count, device)
            layout = query_indices, kv_indices, query_indices.rows.argsort()
            self._packed_layouts[shape] = layout
        query_indices, kv_indices, restore = layout
        q = query[0].index_select(0, query_indices.rows)
        k = key_all[0].index_select(0, kv_indices.rows)
        v = value_all[0].index_select(0, kv_indices.rows)
        output = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=query_indices.offsets,
            cu_seqlens_k=kv_indices.offsets,
            max_seqlen_q=query_indices.max_tokens,
            max_seqlen_k=kv_indices.max_tokens,
            causal=False,
            **self._packed_fa_options,
        )
        return output.index_select(0, restore).reshape(1, query.shape[1], -1)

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

        use_fused = self._compiled_ops is not None and all(
            isinstance(block.norm1, nn.RMSNorm)
            and isinstance(block.norm2, nn.RMSNorm)
            and (block.attn.norm_q is None or isinstance(block.attn.norm_q, nn.RMSNorm))
            for block in self.blocks
        )
        if use_fused:
            qkv_norm_rope_fn, res_scale_norm_fn = self._compiled_ops
        norm1_out = self.blocks[0].norm1(tokens.float()).to(dtype) if self.blocks else tokens

        for i, block in enumerate(self.blocks):
            shift = 8 if i % 2 else 0
            cos, sin = rotary_by_shift[shift]
            qkv_vals = block.attn.to_qkv(norm1_out)
            if use_fused:
                q_norm, k_norm = block.attn.norm_q, block.attn.norm_k
                with torch.autocast(device_type="cuda", enabled=False):
                    q, k, v = qkv_norm_rope_fn(
                        qkv_vals.to(dtype),
                        cos,
                        sin,
                        self.heads,
                        self.head_dim,
                        None if q_norm is None else q_norm.eps,
                        None if k_norm is None else k_norm.eps,
                        None if q_norm is None or q_norm.weight is None else q_norm.weight.to(dtype),
                        None if k_norm is None or k_norm.weight is None else k_norm.weight.to(dtype),
                    )
            else:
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
            if self._packed_fa_options is not None:
                spatial_out = self._packed_spatial_attention_flat(
                    q_spatial,
                    k_all,
                    v_all,
                    q_tile=(time, height, width),
                    kv_frames=total_frames,
                    suffix_count=suffix_count,
                    shift=shift,
                )
            else:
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
            if use_fused:
                with torch.autocast(device_type="cuda", enabled=False):
                    tokens, norm2_out = res_scale_norm_fn(
                        tokens, attn_out, block.scale1, block.norm2.weight, block.norm2.eps, dtype
                    )
            else:
                tokens = tokens + attn_out * block.scale1
                norm2_out = block.norm2(tokens.float()).to(dtype)
            ff_out = self._run_ff(block.ff, norm2_out)
            if use_fused and i + 1 < len(self.blocks):
                next_norm = self.blocks[i + 1].norm1
                with torch.autocast(device_type="cuda", enabled=False):
                    tokens, norm1_out = res_scale_norm_fn(
                        tokens, ff_out, block.scale2, next_norm.weight, next_norm.eps, dtype
                    )
            else:
                tokens = tokens + ff_out * block.scale2
                if i + 1 < len(self.blocks):
                    norm1_out = self.blocks[i + 1].norm1(tokens.float()).to(dtype)
            keep = min(total_frames, 4) * hw
            # Clone only the 4-frame tail window so concatenated KV buffers are released between chunks.
            state.keys[i] = k_all[:, total_spatial - keep : total_spatial].clone()
            state.values[i] = v_all[:, total_spatial - keep : total_spatial].clone()
        state.position += time
        if not self._pixel_output:
            frame_count = time * 4
            if 4 * (-current % 5) < frame_count:
                frame_count -= 3
            return torch.empty((frame_count,), dtype=torch.uint8)
        hidden = self.norm_out(tokens[:, :spatial_tokens].view(batch, time, height, width, -1))
        with torch.autocast(device_type=device.type, enabled=False):
            output = self.proj_out(hidden.float())
        output = output.view(batch, time, height, width, 3, 4, 16, 16).permute(0, 4, 1, 5, 2, 6, 3, 7)
        output = output.reshape(batch, 3, time * 4, height * 16, width * 16)
        return self._trim_pair(output, current)

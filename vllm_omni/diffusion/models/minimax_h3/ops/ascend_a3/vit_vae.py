# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""20-AIC / 40-AIV 24-layer 4K ViT-VAE pure Ascend C/CCE decoder for MiniMax-H3-Image.

Implements the complete 24-layer MiniMax-H3-Image ViT-VAE decoder with:
  - Pure FP16 dense Cube GEMMs + FP32 accumulation and fused FP32 Vector epilogues
  - End-to-end FRACTAL_NZ Dual-Bank (128 + 128) weight panels (zero runtime ``nd2nz``)
  - 2D partial split-half RoPE, 4 register tokens + 1 zero suffix token (261 tokens/tile)
  - Exact overlap-64 2D tile blending + ImageNet denormalization -> uint8 RGB HWC
"""

from __future__ import annotations

import ctypes
import math
import threading
from dataclasses import dataclass

import numpy as np
import torch

from ._runtime import (
    LIB_VAE,
    current_npu_stream_ptr,
    is_ascend_a3_supported,
    load_library,
)

_STATE_LOCK = threading.Lock()
_CONFIGURED_LIBS: set[int] = set()


class _VaeLayerPtrs(ctypes.Structure):
    _fields_ = [
        ("w_qkv", ctypes.c_void_p),
        ("b_qkv", ctypes.c_void_p),
        ("w_out", ctypes.c_void_p),
        ("b_out", ctypes.c_void_p),
        ("scale1", ctypes.c_void_p),
        ("norm2_w", ctypes.c_void_p),
        ("w_fc1", ctypes.c_void_p),
        ("b_fc1", ctypes.c_void_p),
        ("w_fc2", ctypes.c_void_p),
        ("b_fc2", ctypes.c_void_p),
        ("scale2", ctypes.c_void_p),
        ("next_norm_w", ctypes.c_void_p),
        ("next_norm_b", ctypes.c_void_p),
    ]


def _get_vae_lib() -> ctypes.CDLL:
    lib = load_library(LIB_VAE)
    lib_id = id(lib)
    if lib_id not in _CONFIGURED_LIBS:
        with _STATE_LOCK:
            if lib_id not in _CONFIGURED_LIBS:
                vp, i32 = ctypes.c_void_p, ctypes.c_int32
                lib.minimax_h3_a3_vae_decode_24layers.argtypes = (
                    [vp] * 8 + [ctypes.POINTER(_VaeLayerPtrs), i32] + [vp] * 12 + [i32, i32, i32, vp]
                )
                lib.minimax_h3_a3_vae_decode_24layers.restype = None
                lib.minimax_h3_a3_vae_stitch4k_uint8.argtypes = [vp] * 6 + [i32, i32, i32, vp]
                lib.minimax_h3_a3_vae_stitch4k_uint8.restype = None
                lib.minimax_h3_a3_vae_stitch4k_d2h.argtypes = [vp] * 7 + [i32] * 4 + [vp]
                lib.minimax_h3_a3_vae_stitch4k_d2h.restype = i32
                lib.minimax_h3_a3_vae_sync_stream.argtypes = [vp]
                lib.minimax_h3_a3_vae_sync_stream.restype = i32
                _CONFIGURED_LIBS.add(lib_id)
    return lib


def vit_vae_a3_supported(device: torch.device | str | None = None) -> bool:
    """Return True if the Ascend A3 20-AIC ViT-VAE CCE library is available on ``device``."""
    return is_ascend_a3_supported(device, lib_name=LIB_VAE)


def split_vae_tiles(
    input_len: int,
    *,
    tile_size: int = 256,
    tile_overlap_min: int = 64,
    vae_ratio: int = 16,
) -> tuple[list[int], list[int], list[int]]:
    """Compute exact MiniMax-H3-Image spatial tile start offsets, lengths, and overlaps."""
    if tile_size >= input_len:
        return [0], [input_len], []
    num_tiles = math.ceil(input_len / tile_size)
    while True:
        overlaps = [tile_overlap_min] * (num_tiles - 1)
        remaining = tile_size * num_tiles - sum(overlaps) - input_len
        if remaining < 0:
            num_tiles += 1
        else:
            break
    remaining_units = remaining // vae_ratio
    for i in range(remaining_units):
        overlaps[i % (num_tiles - 1)] += vae_ratio
    starts = [0]
    for i in range(num_tiles - 1):
        starts.append(starts[-1] + tile_size - overlaps[i])
    return starts, [tile_size] * num_tiles, overlaps


def build_vae_stitch_tables(
    h_out: int,
    w_out: int,
    *,
    tile_size: int = 256,
    overlap_min: int = 64,
    vae_ratio: int = 16,
    device: torch.device = torch.device("cpu"),
) -> tuple[list[int], list[int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute exact 2D overlap-blend coordinate and weight tables for ``vae_stitch4k_uint8``."""
    y_idx, y_len, y_ov = split_vae_tiles(h_out, tile_size=tile_size, tile_overlap_min=overlap_min, vae_ratio=vae_ratio)
    x_idx, x_len, x_ov = split_vae_tiles(w_out, tile_size=tile_size, tile_overlap_min=overlap_min, vae_ratio=vae_ratio)
    ny, nx = len(y_idx), len(x_idx)

    y_map = np.zeros((h_out, 4), dtype=np.int32)
    y_w = np.zeros((h_out, 2), dtype=np.float32)
    y_map[:, 2] = -1

    out_y = 0
    for i in range(ny):
        top_ov = y_ov[i - 1] if i > 0 else 0
        bot_ov = y_ov[i] if i < ny - 1 else 0
        emit_h = y_len[i] - bot_ov
        for dy in range(emit_h):
            y = out_y + dy
            if i > 0 and dy < top_ov:
                w1 = float(dy) / float(top_ov)
                y_map[y] = [i - 1, y_len[i - 1] - top_ov + dy, i, dy]
                y_w[y] = [1.0 - w1, w1]
            else:
                y_map[y] = [i, dy, -1, 0]
                y_w[y] = [1.0, 0.0]
        out_y += emit_h
    if out_y != h_out:
        raise ValueError(f"Vertical stitch mismatch: emitted {out_y} != {h_out}")

    n_xb = w_out // 16
    xb_map = np.zeros((n_xb, 4), dtype=np.int32)
    xb_map[:, 2] = -1
    x_w = np.zeros((2, w_out), dtype=np.float32)

    out_x = 0
    for j in range(nx):
        left_ov = x_ov[j - 1] if j > 0 else 0
        right_ov = x_ov[j] if j < nx - 1 else 0
        emit_w = x_len[j] - right_ov
        for dx in range(emit_w):
            x = out_x + dx
            if j > 0 and dx < left_ov:
                w1 = float(dx) / float(left_ov)
                x_w[0, x] = 1.0 - w1
                x_w[1, x] = w1
                if (x & 15) == 0:
                    xb_map[x >> 4] = [j - 1, (x_len[j - 1] - left_ov + dx) >> 4, j, dx >> 4]
            else:
                x_w[0, x] = 1.0
                x_w[1, x] = 0.0
                if (x & 15) == 0:
                    xb_map[x >> 4] = [j, dx >> 4, -1, 0]
        out_x += emit_w
    if out_x != w_out:
        raise ValueError(f"Horizontal stitch mismatch: emitted {out_x} != {w_out}")

    return (
        y_idx,
        x_idx,
        torch.from_numpy(y_map).to(device=device),
        torch.from_numpy(y_w).to(device=device),
        torch.from_numpy(xb_map).to(device=device),
        torch.from_numpy(x_w).to(device=device),
    )


def pack_vae_weight_dual128(w_nk: torch.Tensor) -> torch.Tensor:
    """Pack Linear weight ``[N, K]`` into Dual-Bank ``(128 + 128)`` ``FRACTAL_NZ`` FP16 panels."""
    n_dim, k_dim = int(w_nk.shape[0]), int(w_nk.shape[1])
    if (n_dim % 256) != 0 or (k_dim % 128) != 0:
        raise ValueError(f"Weight shape {(n_dim, k_dim)} must be aligned to (256, 128)")
    w_kn = w_nk.t().contiguous().to(torch.float16)
    return w_kn.view(k_dim // 128, 8, 16, n_dim // 256, 2, 8, 16).permute(3, 0, 4, 1, 5, 6, 2).contiguous()


def build_vae_rope_cos_sin(
    h_patch: int = 16,
    w_patch: int = 16,
    *,
    rope_theta: float = 100.0,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Build ``[2, 261, 16]`` FP32 ``(cos, sin)`` table for 2D partial split-half RoPE."""
    cy = 2.0 * (torch.arange(0.5, h_patch, dtype=torch.float32) / float(h_patch)) - 1.0
    cx = 2.0 * (torch.arange(0.5, w_patch, dtype=torch.float32) / float(w_patch)) - 1.0
    gy, gx = torch.meshgrid(cy, cx, indexing="ij")
    ids = torch.stack([gy, gx], dim=-1).reshape(h_patch * w_patch, 2)
    ids = torch.cat([ids, torch.zeros((5, 2), dtype=torch.float32)], dim=0)
    inv_freq = 1.0 / (rope_theta ** torch.arange(0.0, 1.0, 4.0 / 32.0, dtype=torch.float32))
    angles = (2.0 * math.pi * ids[:, :, None] * inv_freq[None, None, :]).reshape(261, 16)
    return torch.stack([torch.cos(angles), torch.sin(angles)], dim=0).contiguous().to(device=device)


@dataclass
class _PackedLayerWeights:
    w_qkv: torch.Tensor
    b_qkv: torch.Tensor
    w_out: torch.Tensor
    b_out: torch.Tensor
    norm2_w: torch.Tensor
    w_fc1: torch.Tensor
    b_fc1: torch.Tensor
    w_fc2: torch.Tensor
    b_fc2: torch.Tensor
    next_norm_w: torch.Tensor
    next_norm_b: torch.Tensor


class AscendA3ViTVAEDecoder:
    """20-AIC / 40-AIV pure CCE 4K ViT-VAE decoder with instance-owned static scratch.

    Raises ``RuntimeError`` when ``vit_vae_a3_supported()`` is False (callers must
    select a PyTorch fallback). Instance scratch assumes serialized calls per instance.
    """

    def __init__(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        latents_mean: list[float] | tuple[float, ...],
        latents_std: list[float] | tuple[float, ...],
        device: torch.device | str = "npu:0",
        num_layers: int = 24,
        rope_theta: float = 100.0,
        tile_size: int = 256,
        overlap_min: int = 64,
        max_tiles: int = 441,
        max_out_h: int = 4096,
        max_out_w: int = 4096,
    ) -> None:
        self.device = torch.device(device)
        if not vit_vae_a3_supported(self.device):
            raise RuntimeError("AscendA3ViTVAEDecoder requires Ascend A3 with compiled libminimax_h3_a3_vae.so")
        self._lib = _get_vae_lib()
        self.num_layers = int(num_layers)
        self.rope_theta = float(rope_theta)
        self.tile_size = int(tile_size)
        self.overlap_min = int(overlap_min)
        self.vae_ratio = 16
        self.max_tiles = int(max_tiles)
        self.max_out_h = int(max_out_h)
        self.max_out_w = int(max_out_w)

        self._pack_weights(state_dict, latents_mean, latents_std)
        self.cos_sin = build_vae_rope_cos_sin(16, 16, rope_theta=self.rope_theta, device=self.device)
        self._init_static_scratch()
        self._stitch_cache: dict[tuple[int, int], tuple] = {}

    def _pack_weights(
        self,
        raw: dict[str, torch.Tensor],
        latents_mean: list[float] | tuple[float, ...],
        latents_std: list[float] | tuple[float, ...],
    ) -> None:
        dev = self.device
        l_mean = torch.tensor(latents_mean, dtype=torch.float32)
        l_std = torch.tensor(latents_std, dtype=torch.float32)
        w_pq = raw["post_quant_conv.weight"].float().view(24, 24)
        b_pq = raw["post_quant_conv.bias"].float().view(24)
        w_emb = raw["decoder.x_embedder.weight"].float()
        b_emb = raw["decoder.x_embedder.bias"].float()

        w_fused = (w_emb @ (w_pq * l_std[None, :])).t().contiguous()
        b_fused = (w_emb @ (w_pq @ l_mean + b_pq) + b_emb).contiguous()

        w_emb32 = torch.zeros((32, 1024), dtype=torch.float16)
        w_emb32[:24] = w_fused.to(torch.float16)
        self.w_emb_32_nz = w_emb32.view(2, 16, 4, 16, 16).permute(2, 0, 3, 4, 1).contiguous().to(dev)
        self.b_emb_fused = b_fused.to(dev)
        self.reg_tokens = raw["decoder.register_tokens"].float().view(4, 1024).contiguous().to(dev)
        self.layer0_norm1_w = raw["decoder.transformer_blocks.0.norm1.weight"].float().contiguous().to(dev)

        dummy_zero = torch.zeros(1024, dtype=torch.float32, device=dev)
        qkv_perm = [0, 8, 4, 1, 9, 5, 2, 10, 6, 3, 11, 7]
        self.layers: list[_PackedLayerWeights] = []
        for i in range(self.num_layers):
            p = f"decoder.transformer_blocks.{i}."
            norm2_w = raw[p + "norm2.weight"].float()
            wqkv_raw = (
                raw[p + "attn.to_qkv.weight"]
                .float()
                .view(16, 3, 64, 1024)
                .permute(1, 0, 2, 3)
                .reshape(12, 256, 1024)[qkv_perm]
                .reshape(3072, 1024)
            )
            bqkv_raw = (
                raw[p + "attn.to_qkv.bias"]
                .float()
                .view(16, 3, 64)
                .permute(1, 0, 2)
                .reshape(12, 256)[qkv_perm]
                .reshape(3072)
                .contiguous()
            )
            w1 = raw[p + "ff.w1.weight"].float()
            b1 = raw[p + "ff.w1.bias"].float()
            w_fc1_inter = torch.stack([w1[:4096].view(32, 128, 1024), w1[4096:].view(32, 128, 1024)], dim=1).reshape(
                8192, 1024
            )
            b_fc1_paired = torch.stack([b1[:4096].view(32, 128), b1[4096:].view(32, 128)], dim=1).contiguous()

            if i + 1 < self.num_layers:
                next_nw = raw[f"decoder.transformer_blocks.{i + 1}.norm1.weight"].float().contiguous().to(dev)
                next_nb = dummy_zero
            else:
                next_nw = raw["decoder.norm_out.weight"].float().contiguous().to(dev)
                next_nb = raw["decoder.norm_out.bias"].float().contiguous().to(dev)

            scale1_f32 = raw[p + "scale1"].float()
            w_out_fused = raw[p + "attn.to_out.weight"].float() * scale1_f32[:, None]
            b_out_fused = (raw[p + "attn.to_out.bias"].float() * scale1_f32).contiguous()

            scale2_f32 = raw[p + "scale2"].float()
            w_fc2_fused = raw[p + "ff.w2.weight"].float() * scale2_f32[:, None]
            b_fc2_fused = (raw[p + "ff.w2.bias"].float() * scale2_f32).contiguous()

            self.layers.append(
                _PackedLayerWeights(
                    w_qkv=pack_vae_weight_dual128(wqkv_raw).to(dev),
                    b_qkv=bqkv_raw.to(dev),
                    w_out=pack_vae_weight_dual128(w_out_fused).to(dev),
                    b_out=b_out_fused.to(dev),
                    norm2_w=norm2_w.contiguous().to(dev),
                    w_fc1=pack_vae_weight_dual128(w_fc1_inter).to(dev),
                    b_fc1=b_fc1_paired.to(dev),
                    w_fc2=pack_vae_weight_dual128(w_fc2_fused).to(dev),
                    b_fc2=b_fc2_fused.to(dev),
                    next_norm_w=next_nw,
                    next_norm_b=next_nb,
                )
            )

        self.w_proj_out = pack_vae_weight_dual128(raw["decoder.proj_out.weight"].float()).to(dev)
        self.b_proj_out = raw["decoder.proj_out.bias"].float().contiguous().to(dev)

        arr_t = _VaeLayerPtrs * self.num_layers
        self._layer_ptrs = arr_t()
        for i, lw in enumerate(self.layers):
            self._layer_ptrs[i] = _VaeLayerPtrs(
                w_qkv=lw.w_qkv.data_ptr(),
                b_qkv=lw.b_qkv.data_ptr(),
                w_out=lw.w_out.data_ptr(),
                b_out=lw.b_out.data_ptr(),
                scale1=None,
                norm2_w=lw.norm2_w.data_ptr(),
                w_fc1=lw.w_fc1.data_ptr(),
                b_fc1=lw.b_fc1.data_ptr(),
                w_fc2=lw.w_fc2.data_ptr(),
                b_fc2=lw.b_fc2.data_ptr(),
                scale2=None,
                next_norm_w=lw.next_norm_w.data_ptr(),
                next_norm_b=lw.next_norm_b.data_ptr(),
            )

    def _init_static_scratch(self) -> None:
        dev = self.device
        max_m = self.max_tiles * 261
        self.x_buf = torch.empty((max_m, 1024), dtype=torch.float16, device=dev)
        self.x_norm_buf = torch.empty((max_m, 1024), dtype=torch.float16, device=dev)
        qkv_one_elems = self.max_tiles * 16 * 272 * 64
        attn_out_elems = max_m * 1024
        self._super_scratch_elems = 20 * 1310720
        self._act_pool = torch.empty(
            (max(3 * qkv_one_elems, self._super_scratch_elems) + attn_out_elems,),
            dtype=torch.float16,
            device=dev,
        )
        self.ws_buf = torch.empty((20 * 2 * 128 * 1024,), dtype=torch.float32, device=dev)
        self.z_hwc32_buf = torch.zeros(
            (self.max_out_h // 16, self.max_out_w // 16, 32), dtype=torch.float16, device=dev
        )
        self.all_tiles_buf = torch.empty((self.max_tiles, 256, 768), dtype=torch.float16, device=dev)
        self.rgb_dev_buf = torch.empty((self.max_out_h, self.max_out_w, 3), dtype=torch.uint8, device=dev)

    def _get_stitch_plan(self, h_out: int, w_out: int) -> tuple:
        key = (h_out, w_out)
        plan = self._stitch_cache.get(key)
        if plan is not None:
            return plan
        y_idx, x_idx, y_map, y_w, xb_map, x_w = build_vae_stitch_tables(
            h_out,
            w_out,
            tile_size=self.tile_size,
            overlap_min=self.overlap_min,
            vae_ratio=self.vae_ratio,
            device=self.device,
        )
        all_yx = [[yi // self.vae_ratio, xi // self.vae_ratio] for yi in y_idx for xi in x_idx]
        yx_t = torch.tensor(all_yx, dtype=torch.int32, device=self.device).contiguous()
        plan = (len(y_idx), len(x_idx), len(all_yx), yx_t, y_map, y_w, xb_map, x_w)
        self._stitch_cache[key] = plan
        return plan

    @torch.inference_mode()
    def decode_to_rgb_uint8(
        self,
        latents: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode ``[1, 24, H_lat, W_lat]`` (or 5D ``[1, 24, 1, H_lat, W_lat]``) to ``[H_out, W_out, 3]`` uint8.

        Returns a caller-owned tensor unless ``out`` is provided, in which case the decoded
        result is written into ``out`` and ``out`` is returned.
        """
        z_4d = latents.squeeze(2) if latents.ndim == 5 else latents
        if z_4d.ndim != 4 or int(z_4d.shape[0]) != 1 or int(z_4d.shape[1]) != 24:
            raise ValueError(f"Expected latent shape [1, 24, H_lat, W_lat], got {tuple(z_4d.shape)}")
        h_lat, w_lat = int(z_4d.shape[2]), int(z_4d.shape[3])
        h_out, w_out = h_lat * self.vae_ratio, w_lat * self.vae_ratio
        expected_shape = (h_out, w_out, 3)
        if out is not None and (
            tuple(out.shape) != expected_shape or out.dtype != torch.uint8 or out.device != self.rgb_dev_buf.device
        ):
            raise ValueError(
                f"out must have shape {expected_shape}, dtype torch.uint8, and device {self.rgb_dev_buf.device}, "
                f"got shape={tuple(out.shape)}, dtype={out.dtype}, device={out.device}"
            )
        _, nx, total_tiles, yx_t, y_map, y_w, xb_map, x_w = self._get_stitch_plan(h_out, w_out)
        if total_tiles > self.max_tiles:
            raise ValueError(f"total_tiles={total_tiles} exceeds max_tiles={self.max_tiles}")

        stream = current_npu_stream_ptr(self.device)
        z_view = self.z_hwc32_buf.view(-1)[: h_lat * w_lat * 32].view(h_lat, w_lat, 32)
        if ((h_lat * w_lat) & 15) == 0:
            z_fp16 = (
                z_4d if (z_4d.dtype == torch.float16 and z_4d.is_contiguous()) else z_4d.to(torch.float16).contiguous()
            )
            z_chw_ptr = z_fp16.data_ptr()
        else:
            z_view[:, :, :24].copy_(z_4d[0].permute(1, 2, 0).to(torch.float16))
            z_chw_ptr = None
        torch.npu.current_stream(self.device).synchronize()

        q_elems = total_tiles * 16 * 272 * 64
        q_ptr = self._act_pool.data_ptr()
        k_ptr = q_ptr + q_elems * 2
        v_ptr = k_ptr + q_elems * 2
        ao_ptr = q_ptr + max(3 * q_elems, self._super_scratch_elems) * 2
        tiles_out = self.all_tiles_buf[:total_tiles]

        self._lib.minimax_h3_a3_vae_decode_24layers(
            z_chw_ptr,
            z_view.data_ptr(),
            yx_t.data_ptr(),
            self.w_emb_32_nz.data_ptr(),
            self.b_emb_fused.data_ptr(),
            self.reg_tokens.data_ptr(),
            self.layer0_norm1_w.data_ptr(),
            self.cos_sin.data_ptr(),
            self._layer_ptrs,
            self.num_layers,
            self.w_proj_out.data_ptr(),
            self.b_proj_out.data_ptr(),
            self.x_buf.data_ptr(),
            self.x_norm_buf.data_ptr(),
            q_ptr,
            k_ptr,
            v_ptr,
            ao_ptr,
            q_ptr,
            self.x_norm_buf.data_ptr(),
            self.ws_buf.data_ptr(),
            tiles_out.data_ptr(),
            total_tiles,
            h_lat,
            w_lat,
            stream,
        )

        rgb_out = self.rgb_dev_buf.view(-1)[: h_out * w_out * 3].view(h_out, w_out, 3)
        self._lib.minimax_h3_a3_vae_stitch4k_uint8(
            tiles_out.data_ptr(),
            y_map.data_ptr(),
            y_w.data_ptr(),
            xb_map.data_ptr(),
            x_w.data_ptr(),
            rgb_out.data_ptr(),
            h_out,
            w_out,
            nx,
            stream,
        )
        if out is not None:
            out.copy_(rgb_out)
            return out
        return rgb_out.clone()


__all__ = [
    "AscendA3ViTVAEDecoder",
    "build_vae_rope_cos_sin",
    "build_vae_stitch_tables",
    "pack_vae_weight_dual128",
    "split_vae_tiles",
    "vit_vae_a3_supported",
]

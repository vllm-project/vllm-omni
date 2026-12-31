# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in WinVAE 2D sliding-window + grid-register decoder for MiniMax-H3 Image VAE.

MiniMax-H3-Image's native 24-layer 2D ViT decoder (``MiniMaxH3ImageVAE``) shares the
exact same local tile structure as the 36-layer Video VAE: 256px (16x16 latent) tiles,
length-normalized ``[-1, 1]`` 2D RoPE, and 5 suffix tokens (4 register + 1 zero cls)
anchored at ``(0, 0)``. Default 2K (``2048x2048``) and 4K (``4096x4096``) generation
therefore splits into 121 to 441 overlapping 256px tiles (64px overlap, ~1.72x-1.89x
redundant token GEMMs plus repeated 24-layer weight reads).

This module reuses WinVAE's fused Triton block kernels (``_WinVAETransformerBlock``),
2D ``t_lat=1`` clamped sliding-window + Exact-RoPE 4-anchor smoothstep grid-register
attention, pure-spatial 16px deblocking, and 2D split-halo multi-GPU parallelism.
Strictly opt-in via ``additional_config.image_vae_winvae=True``.
"""

from __future__ import annotations

from collections.abc import Callable
from types import MethodType
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.utils import sync_stage_errors

from .attention import (
    has_accelerated_win3d_attention_backend,
    resolve_win3d_attention_backend,
)
from .deblock import deblock_patch_edges_2d
from .decoder import (
    _SUPPORTED_HEAD_DIM,
    _SUPPORTED_MAX_REGISTERS,
    WinVAEConfig,
    _linear_with_weight_dtype,
    _WinVAETransformerBlock,
    build_grid_anchors,
    compute_split_halo_grid_2d,
    merge_split_halo_grid_2d,
    resolve_split_halo_error_sync,
)

logger = init_logger(__name__)

_IMAGE_DEFAULT_GRID_STRIDE = 8


def _validate_vit2d_decoder_contract(vae: nn.Module) -> bool:
    """Verify ``vae`` matches the native MiniMaxH3ImageVAE 2D ViT decoder contract."""
    dec = getattr(vae, "decoder", None)
    if dec is None or not isinstance(getattr(vae, "post_quant_conv", None), nn.Module):
        return False
    blocks = getattr(dec, "transformer_blocks", None)
    if not isinstance(blocks, nn.ModuleList) or len(blocks) == 0:
        return False
    if int(getattr(dec, "patch_size", 0)) != 16:
        return False
    for attr in ("pos_embed", "x_embedder", "register_tokens", "norm_out", "proj_out"):
        if not hasattr(dec, attr):
            return False
    reg = dec.register_tokens
    if not isinstance(reg, torch.Tensor) or reg.ndim != 3 or reg.shape[1] + 1 > _SUPPORTED_MAX_REGISTERS:
        return False
    attn0 = getattr(blocks[0], "attn", None)
    if attn0 is None or int(getattr(attn0, "dim_head", 0)) != _SUPPORTED_HEAD_DIM:
        return False
    return all(hasattr(attn0, name) for name in ("to_qkv", "to_out", "norm_q", "norm_k", "heads"))


def _blend_image_overlap(a: torch.Tensor, b: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
    """Linear feather blend matching ``merge_split_halo_strips`` signature."""
    positions = torch.arange(extent, device=b.device, dtype=b.dtype)
    shape = [1] * a.ndim
    shape[dim] = extent
    weight_b = (positions / extent).view(shape)
    return a * (1.0 - weight_b) + b * weight_b


class _WinVAEImageRunner:
    """Stateful opt-in WinVAE 2D runner attached to a ``MiniMaxH3ImageVAE`` instance."""

    def __init__(
        self,
        vae: nn.Module,
        reference_decode_latent: Callable[..., torch.Tensor],
        config: WinVAEConfig,
    ) -> None:
        self.vae = vae
        self.reference_decode_latent = reference_decode_latent
        self.config = config
        self._geom_cache: dict[tuple[int, int, str, int, int], dict[str, Any]] = {}
        self._blocks: list[_WinVAETransformerBlock] = [
            _WinVAETransformerBlock(blk, force_silu_and_mul=True) for blk in vae.decoder.transformer_blocks
        ]

    def _get_geometry(self, h_lat: int, w_lat: int, device: torch.device) -> dict[str, Any]:
        key = (h_lat, w_lat, str(device), self.config.window_size, self.config.grid_stride)
        cached = self._geom_cache.get(key)
        if cached is not None:
            return cached

        dec = self.vae.decoder
        win_w = self.config.window_size
        tile_h = min(win_w, h_lat)
        tile_w = min(win_w, w_lat)
        ys, xs, gy, gx = build_grid_anchors(h_lat, w_lat, self.config.grid_stride, tile_lat=win_w, device=device)
        gh, gw = len(ys), len(xs)

        dy = 2.0 / float(tile_h)
        dx = 2.0 / float(tile_w)
        cy = (torch.arange(h_lat, device=device, dtype=torch.float32) - (h_lat - 1) * 0.5) * dy
        cx = (torch.arange(w_lat, device=device, dtype=torch.float32) - (w_lat - 1) * 0.5) * dx
        gy_m, gx_m = torch.meshgrid(cy, cx, indexing="ij")
        ids_full = torch.stack([gy_m, gx_m], dim=-1).reshape(1, h_lat * w_lat, 2)

        anchor_y = (gy - (h_lat - 1) * 0.5) * dy
        anchor_x = (gx - (w_lat - 1) * 0.5) * dx
        ay_m, ax_m = torch.meshgrid(anchor_y, anchor_x, indexing="ij")
        ids_anchor = torch.stack([ay_m, ax_m], dim=-1).reshape(1, gh * gw, 2)

        ty = (torch.arange(0.5, tile_h, device=device, dtype=torch.float32) / float(tile_h)) * 2.0 - 1.0
        tx = (torch.arange(0.5, tile_w, device=device, dtype=torch.float32) / float(tile_w)) * 2.0 - 1.0
        ty_m, tx_m = torch.meshgrid(ty, tx, indexing="ij")
        ids_tile = torch.stack([ty_m, tx_m], dim=-1).reshape(1, tile_h * tile_w, 2)

        with torch.autocast(device_type=device.type, enabled=False):
            cos_full, sin_full = dec.pos_embed(ids_full)
            cos_anchor, sin_anchor = dec.pos_embed(ids_anchor)
            cos_tile, sin_tile = dec.pos_embed(ids_tile)

        cos_full = cos_full.float().contiguous()
        sin_full = sin_full.float().contiguous()
        cos_anchor = cos_anchor.float().contiguous()
        sin_anchor = sin_anchor.float().contiguous()
        cos_tile = cos_tile.float().contiguous()
        sin_tile = sin_tile.float().contiguous()

        box_y = (
            torch.tensor(ys, device=device, dtype=torch.long)[:, None] + torch.arange(tile_h, device=device)[None, :]
        )
        box_x = (
            torch.tensor(xs, device=device, dtype=torch.long)[:, None] + torch.arange(tile_w, device=device)[None, :]
        )
        flat_box_idx = (box_y[:, None, :, None] * w_lat + box_x[None, :, None, :]).reshape(-1).contiguous()

        n_p = h_lat * w_lat
        n_g = gh * gw
        geom = {
            "gh": gh,
            "gw": gw,
            "gy_centers": gy.contiguous(),
            "gx_centers": gx.contiguous(),
            "cos_full": cos_full,
            "sin_full": sin_full,
            "cos_anchor": cos_anchor,
            "sin_anchor": sin_anchor,
            "cos_full_2d": cos_full.reshape(n_p, -1),
            "sin_full_2d": sin_full.reshape(n_p, -1),
            "cos_anchor_2d": cos_anchor.reshape(n_g, -1),
            "sin_anchor_2d": sin_anchor.reshape(n_g, -1),
            "cos_tile": cos_tile,
            "sin_tile": sin_tile,
            "cos_tile_2d": cos_tile.reshape(tile_h * tile_w, -1),
            "sin_tile_2d": sin_tile.reshape(tile_h * tile_w, -1),
            "flat_box_idx": flat_box_idx,
        }
        if len(self._geom_cache) >= 4:
            self._geom_cache.clear()
        self._geom_cache[key] = geom
        return geom

    def clear_cache(self) -> None:
        self._geom_cache.clear()

    def _decode_single_frame(self, raw_2d: torch.Tensor) -> torch.Tensor:
        """Decode unnormalized ``[1, C, h_lat, w_lat]`` BF16 latent to ``[1, 3, H, W]`` normalized pixels."""
        vae = self.vae
        dec = vae.decoder
        compute_dtype = torch.bfloat16

        x = vae.post_quant_conv(raw_2d.to(compute_dtype))
        batch_size, _, h_lat, w_lat = x.shape
        patch_size = int(dec.patch_size)
        n_p = h_lat * w_lat
        geom = self._get_geometry(h_lat, w_lat, x.device)
        gh, gw = geom["gh"], geom["gw"]
        n_g = gh * gw

        tokens = x.flatten(2).transpose(1, 2).contiguous()
        with torch.autocast(device_type=x.device.type, enabled=False):
            hidden_p = _linear_with_weight_dtype(dec.x_embedder, tokens).to(compute_dtype)

        reg = dec.register_tokens.to(device=x.device, dtype=compute_dtype).expand(batch_size, -1, -1)
        zero_cls = torch.zeros(batch_size, 1, hidden_p.shape[-1], device=x.device, dtype=compute_dtype)
        suffix = torch.cat([reg, zero_cls], dim=1)
        n_s = int(suffix.shape[1])
        hidden_r = suffix.unsqueeze(1).expand(batch_size, n_g, n_s, -1).reshape(batch_size, n_g * n_s, -1)
        hidden = torch.cat([hidden_p, hidden_r], dim=1).contiguous()
        del hidden_p, hidden_r

        n_blocks = len(self._blocks)
        nx_in: torch.Tensor | None = None
        for idx, block_mod in enumerate(self._blocks):
            next_norm = self._blocks[idx + 1].block.norm1 if (idx + 1 < n_blocks) else None
            hidden, nx_in = block_mod(
                hidden,
                geom["cos_full"],
                geom["sin_full"],
                geom["cos_anchor"],
                geom["sin_anchor"],
                geom["cos_full_2d"],
                geom["sin_full_2d"],
                geom["cos_anchor_2d"],
                geom["sin_anchor_2d"],
                geom["cos_tile"],
                geom["sin_tile"],
                geom["cos_tile_2d"],
                geom["sin_tile_2d"],
                geom["gy_centers"],
                geom["gx_centers"],
                geom["flat_box_idx"],
                1,
                h_lat,
                w_lat,
                n_p,
                gh,
                gw,
                n_s,
                self.config.window_size,
                self.config.bilinear,
                nx_in=nx_in,
                next_norm=next_norm,
                compute_dtype=compute_dtype,
            )

        hidden = dec.norm_out(hidden)
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = _linear_with_weight_dtype(dec.proj_out, hidden[:, :n_p]).to(hidden.dtype)

        decoded = (
            out.view(batch_size, h_lat, w_lat, 3, patch_size, patch_size)
            .permute(0, 3, 1, 4, 2, 5)
            .contiguous()
            .reshape(batch_size, 3, h_lat * patch_size, w_lat * patch_size)
        )
        if self.config.deblock_16px:
            scale_255 = tuple(255.0 * float(s) for s in vae.pixel_std.view(-1).tolist())
            decoded = deblock_patch_edges_2d(
                decoded.unsqueeze(2),
                patch_size=patch_size,
                channel_scale_255=scale_255,
            ).squeeze(2)
        return decoded

    @staticmethod
    def _group_world(group: dist.ProcessGroup | None) -> tuple[int, int]:
        if group is None or not dist.is_initialized():
            return 1, 0
        return dist.get_world_size(group), dist.get_rank(group)

    @torch.inference_mode()
    def decode_latent(
        self,
        latent: torch.Tensor,
        *,
        group: dist.ProcessGroup | None = None,
        use_cuda_graph: bool = False,
    ) -> torch.Tensor:
        """Drop-in replacement for ``MiniMaxH3ImageVAE.decode_latent`` with conservative fallback."""
        vae = self.vae
        if (
            vae.training
            or not bool(getattr(vae, "decoder_tiling", True))
            or latent.ndim != 5
            or latent.shape[0] != 1
            or latent.shape[2] != 1
            or not has_accelerated_win3d_attention_backend(
                vae.device,
                single_frame=True,
                allow_experimental_devices=self.config.experimental_devices,
            )
            or (latent.shape[-2] <= self.config.window_size and latent.shape[-1] <= self.config.window_size)
        ):
            return self.reference_decode_latent(latent, group=group, use_cuda_graph=use_cuda_graph)

        world_size, rank = self._group_world(group)
        h_lat, w_lat = int(latent.shape[-2]), int(latent.shape[-1])
        grid = None
        if world_size > 1:
            grid = compute_split_halo_grid_2d(h_lat, w_lat, world_size, self.config.window_size, self.config.halo_lat)
            if grid is None:
                return self.reference_decode_latent(latent, group=group, use_cuda_graph=use_cuda_graph)

        raw = latent.to(device=vae.device, dtype=torch.float32)
        raw = raw * vae.latents_std.to(raw.device) + vae.latents_mean.to(raw.device)
        if group is not None and world_size > 1:
            raw = raw.contiguous()
            dist.broadcast(raw, src=dist.get_global_rank(group, 0), group=group)
        vae.prepare_decoder_weights(torch.bfloat16)

        with torch.autocast(device_type=raw.device.type, dtype=torch.bfloat16):
            raw_2d = raw.squeeze(2)
            if grid is None or group is None:
                decoded = self._decode_single_frame(raw_2d)
            else:
                _, pw, h_slices, w_slices = grid
                row_idx, col_idx = divmod(rank, pw)
                hs, he = h_slices[row_idx]
                ws, we = w_slices[col_idx]
                error_group, error_status = resolve_split_halo_error_sync(
                    group,
                    raw_2d.device,
                    explicit_error_group=getattr(vae, "tile_error_group", None),
                )
                local_dec: torch.Tensor | None = None
                gathered: list[torch.Tensor] | None = None
                with sync_stage_errors("MiniMax-H3 Image WinVAE split-halo", error_group, error_status):
                    local_dec = self._decode_single_frame(raw_2d[..., hs:he, ws:we].contiguous()).contiguous()
                    gathered = [torch.empty_like(local_dec) for _ in range(world_size)]
                assert local_dec is not None and gathered is not None
                dist.all_gather(gathered, local_dec, group=group)
                decoded = merge_split_halo_grid_2d(
                    gathered,
                    h_slices,
                    w_slices,
                    int(vae.decoder.patch_size),
                    _blend_image_overlap,
                )
            pixels = decoded * vae.pixel_std.to(decoded.dtype) + vae.pixel_mean.to(decoded.dtype)
        return pixels.float().clamp_(0, 1)


def install_h3_image_winvae(
    vae: nn.Module,
    *,
    device: torch.device,
    config: WinVAEConfig | None = None,
) -> bool:
    """Install the opt-in WinVAE 2D decoder on ``MiniMaxH3ImageVAE``."""
    if getattr(vae, "_omni_h3_image_winvae_installed", False):
        return True
    cfg = config or WinVAEConfig(grid_stride=_IMAGE_DEFAULT_GRID_STRIDE)
    if not has_accelerated_win3d_attention_backend(
        device,
        single_frame=True,
        allow_experimental_devices=cfg.experimental_devices,
    ):
        if has_accelerated_win3d_attention_backend(
            device,
            single_frame=True,
            allow_experimental_devices=True,
        ):
            logger.warning(
                "Skipping MiniMax-H3 Image WinVAE decoder on unvalidated device %s "
                "(validated: NVIDIA SM80/SM90; set additional_config.image_vae_winvae_experimental_devices=True "
                "to opt into experimental triton_generic dispatch)",
                device,
            )
        return False
    if not _validate_vit2d_decoder_contract(vae):
        logger.warning(
            "Skipping MiniMax-H3 Image WinVAE decoder: %s does not match ViT2dDecoder contract",
            type(vae).__name__,
        )
        return False

    reference_decode = vae.decode_latent
    runner = _WinVAEImageRunner(vae, reference_decode, cfg)

    def _patched_decode_latent(
        _self: nn.Module,
        latent: torch.Tensor,
        *,
        group: dist.ProcessGroup | None = None,
        use_cuda_graph: bool = False,
    ) -> torch.Tensor:
        return runner.decode_latent(latent, group=group, use_cuda_graph=use_cuda_graph)

    vae._omni_reference_decode_latent = reference_decode
    vae._omni_image_winvae_runner = runner
    vae.decode_latent = MethodType(_patched_decode_latent, vae)
    vae._omni_h3_image_winvae_installed = True
    backend = resolve_win3d_attention_backend(
        device,
        single_frame=True,
        allow_experimental_devices=cfg.experimental_devices,
    )
    logger.info(
        "Installed MiniMax-H3 opt-in Image WinVAE decoder: "
        "window_size=%d grid_stride=%d bilinear=%s halo_lat=%d deblock_16px=%s device=%s attn_backend=%s",
        cfg.window_size,
        cfg.grid_stride,
        cfg.bilinear,
        cfg.halo_lat,
        cfg.deblock_16px,
        device,
        backend.name,
    )
    return True


__all__ = [
    "_IMAGE_DEFAULT_GRID_STRIDE",
    "install_h3_image_winvae",
]

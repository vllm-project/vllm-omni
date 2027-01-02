# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure-spatial, per-frame 16px patch-edge coherent deblocking for MiniMax-H3 WinVAE."""

from __future__ import annotations

import torch
import torch.nn as nn


def _deblock_patch_edges_1d(
    img_fp32: torch.Tensor,
    patch_size: int,
    radius: int,
    strength: float,
    scale_t: torch.Tensor,
    inv_tau_rough_sq: float,
    inv_tau_sdiff_sq: float,
    inv_tau_step_sq: float,
) -> torch.Tensor:
    """Vectorized 1D per-frame patch-boundary sawtooth-inverse compensation into a cloned output buffer."""
    batch_size, channels, t_frames, height, width = img_fp32.shape
    if patch_size < 6 or width < 2 * patch_size or width % patch_size != 0:
        return img_fp32

    n_w = width // patch_size
    grid = img_fp32.reshape(batch_size, channels, t_frames, height, n_w, patch_size)

    p0 = grid[..., :-1, patch_size - 1]
    p1 = grid[..., :-1, patch_size - 2]
    p2 = grid[..., :-1, patch_size - 3]
    q0 = grid[..., 1:, 0]
    q1 = grid[..., 1:, 1]
    q2 = grid[..., 1:, 2]

    g_l = p0 - p1
    g_r = q1 - q0
    delta = (q0 - p0) - 0.5 * (g_l + g_r)

    d_mag = (delta * scale_t).abs().amax(dim=1, keepdim=True)
    rough = (((p0 - 2.0 * p1 + p2).abs() + (q2 - 2.0 * q1 + q0).abs()) * scale_t).amax(dim=1, keepdim=True)
    sdiff = ((g_l - g_r) * scale_t).abs().amax(dim=1, keepdim=True)
    w_smooth = torch.exp(
        -(rough * rough * inv_tau_rough_sq + sdiff * sdiff * inv_tau_sdiff_sq + d_mag * d_mag * inv_tau_step_sq)
    )

    n_seg = height // patch_size
    if n_seg > 0:
        h_lim = n_seg * patch_size
        ws = w_smooth[:, :, :, :h_lim, :].reshape(batch_size, 1, t_frames, n_seg, patch_size, n_w - 1)
        ds = delta[:, :, :, :h_lim, :].reshape(batch_size, channels, t_frames, n_seg, patch_size, n_w - 1)
        seg_w = ws.sum(dim=4, keepdim=True) + 1e-6
        seg_mean = (ws * ds).sum(dim=4, keepdim=True) / seg_w
        conf = (seg_w * 0.25).clamp(0.0, 1.0)
        d_eff_seg = (conf * (0.65 * seg_mean + 0.35 * ds) + (1.0 - conf) * ds).reshape(
            batch_size, channels, t_frames, h_lim, n_w - 1
        )
        d_eff = d_eff_seg if h_lim == height else torch.cat([d_eff_seg, delta[:, :, :, h_lim:, :]], dim=3)
    else:
        d_eff = delta

    corr = (0.5 * strength) * w_smooth * d_eff
    ramp_l = torch.linspace(1.0 / radius, 1.0, radius, device=img_fp32.device, dtype=torch.float32)
    ramp_r = torch.linspace(1.0, 1.0 / radius, radius, device=img_fp32.device, dtype=torch.float32)

    out_grid = grid.clone()
    out_grid[..., :-1, patch_size - radius : patch_size].add_(corr.unsqueeze(-1) * ramp_l)
    out_grid[..., 1:, :radius].sub_(corr.unsqueeze(-1) * ramp_r)
    return out_grid.reshape(batch_size, channels, t_frames, height, width)


def deblock_patch_edges_2d(
    video: torch.Tensor,
    *,
    patch_size: int = 16,
    radius: int = 8,
    strength: float = 0.92,
    tau_rough: float = 22.0,
    tau_sdiff: float = 18.0,
    tau_step: float = 22.0,
    channel_scale_255: tuple[float, ...] | None = None,
) -> torch.Tensor:
    """Pure-spatial, per-frame 2D patch-boundary sawtooth-inverse deblocking on ``[B, C, T, H, W]``.

    Estimates extrapolated DC steps across ``patch_size`` boundaries, pools estimates coherently
    within ``patch_size``-pixel edge segments weighted by a C^inf smoothness gate (preserving
    sharp edges, hair, text, and micro-textures), and applies a linear counter-ramp over
    ``radius`` pixels on each side. Performs zero temporal mixing across frames.
    """
    if video.ndim != 5 or strength <= 0.0 or patch_size < 6:
        return video
    eff_radius = min(max(1, int(radius)), patch_size // 2)
    orig_dtype = video.dtype
    channels = int(video.shape[1])
    if channel_scale_255 is not None and len(channel_scale_255) == channels:
        scale_t = torch.tensor(channel_scale_255, device=video.device, dtype=torch.float32).view(1, channels, 1, 1, 1)
    else:
        scale_t = torch.ones((1, channels, 1, 1, 1), device=video.device, dtype=torch.float32)

    inv_tau_rough_sq = 1.0 / (tau_rough * tau_rough)
    inv_tau_sdiff_sq = 1.0 / (tau_sdiff * tau_sdiff)
    inv_tau_step_sq = 1.0 / (tau_step * tau_step)

    x = video.float().contiguous()
    x = _deblock_patch_edges_1d(
        x, patch_size, eff_radius, strength, scale_t, inv_tau_rough_sq, inv_tau_sdiff_sq, inv_tau_step_sq
    )
    x = _deblock_patch_edges_1d(
        x.transpose(-2, -1).contiguous(),
        patch_size,
        eff_radius,
        strength,
        scale_t,
        inv_tau_rough_sq,
        inv_tau_sdiff_sq,
        inv_tau_step_sq,
    ).transpose(-2, -1)
    return x.contiguous().to(orig_dtype)


def _resolve_channel_scale_255(klvae: nn.Module, channels: int) -> tuple[float, ...]:
    """Map normalized decoder output channels to [0, 255] RGB units for scale-exact gating."""
    transform_rev = getattr(getattr(klvae, "processor", None), "transform_rev", None)
    if transform_rev is None:
        transform_rev = getattr(klvae, "transform_rev", None)
    inv_std = getattr(transform_rev, "std", None)
    if inv_std is not None and len(inv_std) == channels and all(float(s) > 0.0 for s in inv_std):
        return tuple(255.0 / float(s) for s in inv_std)
    return tuple(127.5 for _ in range(channels))


__all__ = ["deblock_patch_edges_2d"]

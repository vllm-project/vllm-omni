# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in WinVAE overlap-free sliding-window + grid-register decoder for MiniMax-H3 Video & Image VAE."""

from .attention import (
    PYTORCH_FALLBACK_BACKEND,
    WIN3D_ATTENTION_BACKENDS,
    Win3DAttentionBackend,
    Win3DTritonConfig,
    has_accelerated_win3d_attention_backend,
    make_triton_win3d_backend,
    resolve_win3d_attention_backend,
    win3d_clamped_gridreg_attn,
    win3d_clamped_gridreg_attn_into,
    win3d_clamped_gridreg_fallback,
    win3d_clamped_gridreg_op,
    win3d_clamped_gridreg_reference,
)
from .deblock import deblock_patch_edges_2d
from .decoder import (
    WinVAEConfig,
    build_grid_anchors,
    compute_split_halo_grid_2d,
    compute_split_halo_slices,
    install_h3_winvae,
    merge_split_halo_grid_2d,
    merge_split_halo_strips,
    resolve_winvae_config,
)
from .image_decoder import install_h3_image_winvae

__all__ = [
    "PYTORCH_FALLBACK_BACKEND",
    "WIN3D_ATTENTION_BACKENDS",
    "Win3DAttentionBackend",
    "Win3DTritonConfig",
    "WinVAEConfig",
    "build_grid_anchors",
    "compute_split_halo_grid_2d",
    "compute_split_halo_slices",
    "deblock_patch_edges_2d",
    "has_accelerated_win3d_attention_backend",
    "install_h3_image_winvae",
    "install_h3_winvae",
    "make_triton_win3d_backend",
    "merge_split_halo_grid_2d",
    "merge_split_halo_strips",
    "resolve_winvae_config",
    "resolve_win3d_attention_backend",
    "win3d_clamped_gridreg_attn",
    "win3d_clamped_gridreg_attn_into",
    "win3d_clamped_gridreg_fallback",
    "win3d_clamped_gridreg_op",
    "win3d_clamped_gridreg_reference",
]

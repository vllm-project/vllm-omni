# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The Wan-family fast path as a :class:`vllm_omni.diffusion.vae_fast_path.VaeFastPath`."""

from __future__ import annotations

import importlib

import torch.nn as nn
from vllm.logger import init_logger

from vllm_omni.diffusion.vae_fast_path import VaeFastPathContext

from .families import find_family
from .install import SPATIAL_LEVEL_ATTR

logger = init_logger(__name__)


class WanFamilyVaeFastPath:
    """Every VAE with a registered WanVaeFamily, on CUDA, ROCm gfx1151, XPU and MUSA."""

    name = "wan_family"

    def matches(self, vae: nn.Module) -> bool:
        return find_family(vae) is not None

    def supported(self, ctx: VaeFastPathContext) -> bool:
        platform = ctx.platform
        if platform is None:
            return False
        if platform.is_cuda() or platform.is_xpu() or platform.is_musa():
            return True
        if platform.is_rocm():
            from vllm.platforms.rocm import on_gfx1151

            return on_gfx1151()
        return False

    def install(self, vae: nn.Module, component: str, level: str, ctx: VaeFastPathContext):
        # Resolved through the package at call time, so the installers stay patchable there.
        package = importlib.import_module(__package__)
        if (
            level == "channels_last"
            and ctx.platform is not None
            and not (ctx.platform.is_cuda() or ctx.platform.is_xpu() or ctx.platform.is_musa())
            and ctx.platform.is_rocm()
        ):
            reason = "ROCm MIOpen convolutions do not preserve channels-last activation layout"
            logger.warning("Skipping Wan VAE %s channels_last fast path: %s", component, reason)
            return package.WanVaeFastPathReport(
                level=level,
                installed=False,
                reason=reason,
            )
        if component == "decoder":
            # LingBot-World installs its own spatial decoder before registry discovery.
            if (
                getattr(vae, "_vllm_omni_wan_spatial_shard_installed", False)
                and getattr(vae, SPATIAL_LEVEL_ATTR, None) is None
                and not package.is_installed(vae)
            ):
                return package.WanVaeFastPathReport(
                    level=level, installed=False, reason="pipeline owns spatial decoder"
                )
            return package.install_wan_vae_fastpath(vae, level=level)
        if component == "encoder":
            return package.install_wan_vae_encoder_fastpath(vae, level=level)
        raise ValueError(f"unknown VAE component {component!r}")


WAN_FAMILY_FAST_PATH = WanFamilyVaeFastPath()

__all__ = ["WAN_FAMILY_FAST_PATH", "WanFamilyVaeFastPath"]

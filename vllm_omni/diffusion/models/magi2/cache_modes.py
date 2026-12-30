# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2 modality policies for a fixed Cache-DiT schedule."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from .kv_storage import KVPolicy

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import DiffusionCacheConfig

    from .modeling import Magi2Transformer


def configure_cache_mode(model: Magi2Transformer, config: DiffusionCacheConfig, options: dict[str, Any]) -> None:
    """Install the model-specific part of a Cache-DiT policy on the unwrapped blocks."""
    from .video_cache import VideoCachePlan

    mode = options.get("magi2_cache_mode")
    legacy = options.get("magi2_audio_never_skip")
    if legacy is not None and type(legacy) is not bool:
        raise ValueError("magi2_audio_never_skip must be a boolean")
    if mode is not None and legacy is not None:
        raise ValueError("Choose magi2_cache_mode or magi2_audio_never_skip")
    if mode not in (None, "recompute", "split", "unified"):
        raise ValueError("magi2_cache_mode must be recompute, split or unified")
    kv_options = ("magi2_kv_offload", "magi2_kv_max_gib", "magi2_kv_headroom_gib")
    if mode != "recompute" and any(key in options for key in kv_options):
        raise ValueError("MAGI-2 KV options require magi2_cache_mode=recompute")
    if legacy:
        model.video_cache_plan = VideoCachePlan(model, config)
    if mode is None:
        return
    if not config.enable_taylorseer or config.taylorseer_order != 2:
        raise ValueError("magi2_cache_mode requires second-order TaylorSeer")
    if mode == "unified":
        return
    policy = None
    if mode == "recompute":
        policy = KVPolicy(
            offload=options.get("magi2_kv_offload", "never"),
            max_gib=options.get("magi2_kv_max_gib"),
            headroom_gib=options.get("magi2_kv_headroom_gib"),
        )
    model.video_cache_plan = VideoCachePlan(model, config, policy=policy)


class SuffixPrediction:
    """Apply first-order TaylorSeer to audio and hold the latest residual for text."""

    def __init__(self, audio_rows: int) -> None:
        self.audio_rows = audio_rows
        self.anchor = -1
        self.residual: torch.Tensor | None = None
        self.slope: torch.Tensor | None = None

    def update(self, step: int, residual: torch.Tensor) -> None:
        """Estimate audio velocity in FP32 across consecutive full-compute anchors."""
        if self.residual is not None and step > 2:
            audio = residual[: self.audio_rows].float()
            self.slope = (audio - self.residual[: self.audio_rows].float()) / (step - self.anchor)
        self.residual = residual
        self.anchor = step

    def predict(self, step: int) -> torch.Tensor:
        if self.residual is None:
            raise RuntimeError("MAGI-2 split prediction requires an earlier full step")
        if self.slope is None:
            return self.residual
        result = self.residual.clone()
        audio = result[: self.audio_rows]
        audio.copy_(audio.float() + self.slope * (step - self.anchor))
        return result

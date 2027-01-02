# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Request-local storage policy for MAGI-2 video keys and values."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from vllm.logger import init_logger

from vllm_omni.platforms import current_omni_platform

from .attention_parallel import agree_enabled
from .parallel import Magi2ParallelGroup

logger = init_logger(__name__)
_GIB = 1024**3
KVMode = Literal["gpu", "cpu", "disabled"]
KVPair = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class KVPolicy:
    """Decide once, before any rank allocates the first layer's video KV."""

    offload: str = "fallback"
    max_gib: float | None = None
    headroom_gib: float | None = None

    def __post_init__(self) -> None:
        if self.offload not in ("fallback", "always", "never", "gpu"):
            raise ValueError("MAGI-2 KV offload must be fallback, always, never or gpu")
        for name, value in (("max_gib", self.max_gib), ("headroom_gib", self.headroom_gib)):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
            ):
                raise ValueError(f"MAGI-2 KV {name} must be a positive finite number")

    def _fits(self, device: torch.device, size: int) -> bool:
        if self.max_gib is not None and size > self.max_gib * _GIB:
            return False
        if device.type != "cuda":
            return True
        if self.headroom_gib is not None:
            reserve = int(self.headroom_gib * _GIB)
        elif size < _GIB // 4:
            reserve = size // 2
        else:
            reserve = min(12 * _GIB, max(4 * _GIB, 2 * size))
        try:
            free = current_omni_platform.get_free_memory(device)
            cached = torch.accelerator.memory_reserved(device) - torch.accelerator.memory_allocated(device)
        except RuntimeError as exc:
            logger.warning_once("MAGI-2 video KV memory query failed: %s", exc)
            return False
        return size + reserve <= free + max(0, cached)

    def select(
        self, k: torch.Tensor, v: torch.Tensor, video_rows: int, layers: int, group: Magi2ParallelGroup
    ) -> KVMode:
        if self.offload == "gpu":
            return "gpu"
        if self.offload == "always":
            return "cpu"
        size = layers * sum(x[:video_rows].nbytes for x in (k, v))
        if agree_enabled(group, self._fits(k.device, size)):
            return "gpu"
        mode: KVMode = "cpu" if self.offload == "fallback" else "disabled"
        if group.rank == 0:
            logger.warning(
                "MAGI-2 video KV exceeded the memory budget on at least one rank (%.2f GiB), mode=%s", size / _GIB, mode
            )
        return mode


def store_kv(k: torch.Tensor, v: torch.Tensor, rows: int, mode: KVMode) -> KVPair:
    """Finish reading the prefix before Ulysses can reuse its exchange buffers."""
    if mode == "gpu":
        return k[:rows].clone(), v[:rows].clone()
    if mode != "cpu":
        raise ValueError("Cannot store MAGI-2 video KV when replay is disabled")

    def to_host(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x, device="cpu", pin_memory=x.is_cuda).copy_(x)

    return to_host(k[:rows]), to_host(v[:rows])


def load_kv(pair: KVPair, device: torch.device) -> KVPair:
    """Stage only the current layer when keys and values were offloaded."""
    k, v = pair
    if k.device == device:
        return pair
    return k.to(device, non_blocking=True), v.to(device, non_blocking=True)

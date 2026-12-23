# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Weight transfers for the opt-in Vidu S3 Pro TP4 profile.

Only immutable checkpoint buffers may survive the lifetime of a stage.
Runtime KV, generated latents and prompt-dependent state stay with the model.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock

import torch
import torch.distributed as dist
from torch import Tensor, nn

from .pro_transfer import MIN_STAGED_BYTES, rank_local, select_experts, upload

_STREAM_EXPERT_BYTES = 9 << 30


def pending_upload_bytes(*modules: nn.Module) -> int:
    """Each stage runs alone. Device-resident buffers are already charged against free memory."""
    return max(
        sum(t.nbytes for t in (*module.parameters(), *module.buffers()) if t.device.type == "cpu") for module in modules
    )


class StreamingStage:
    """Move one frozen backbone or refiner while preserving its CPU source buffers."""

    def __init__(self, module: nn.Module, *, backbone: bool):
        self.module = module
        self.resident = set(select_experts(module.named_buffers(), _STREAM_EXPERT_BYTES)) if backbone else set()
        self.masters: dict[str, Tensor] = {}
        self.offload()

    @torch.no_grad()
    def offload(self) -> None:
        names = {id(t): name for name, t in self.module.named_buffers()}

        def move(t: Tensor) -> Tensor:
            name = names.get(id(t))
            if t.device.type == "cpu" or name in self.resident:
                return t
            if name is not None and name in self.masters:
                return self.masters[name]
            return t.cpu()

        self.module._apply(move)
        self.masters.clear()

    def activate(self, device: torch.device) -> None:
        for name, tensor in self.module.named_buffers():
            if (
                tensor.device.type == "cpu"
                and tensor.nbytes >= MIN_STAGED_BYTES
                and name.endswith((".weight", ".weight_scale", ".channel_scale", ".group_scale", ".inv_smooth"))
            ):
                self.masters[name] = tensor
        try:
            upload(self.module, device)
        except Exception:
            self.offload()
            raise


class StreamingWeights:
    """Serialize stage transitions and prompt updates for one realtime pipeline."""

    def __init__(
        self,
        encoder: nn.Module,
        device: torch.device,
        backbone: StreamingStage,
        refiner: StreamingStage,
        cpu_group: dist.ProcessGroup,
    ):
        self.cpu_group = cpu_group
        self.backbone = backbone
        self.refiner = refiner
        self.encoder = encoder.cpu()
        self.device = device
        self.lock = Lock()
        self.active: StreamingStage | None = None

    def _deactivate(self) -> None:
        if self.active is not None:
            self.active.offload()
            self.active = None

    def close_session(self) -> None:
        with self.lock:
            self._deactivate()

    @contextmanager
    def encode(self) -> Iterator[None]:
        with self.lock, rank_local(self.cpu_group, "text encoding and offload"):
            try:
                with rank_local(self.cpu_group, "text encoder transfer"):
                    self._deactivate()
                    self.encoder.to(self.device)
                yield
            finally:
                self.encoder.cpu()

    @contextmanager
    def use(self, stage: StreamingStage) -> Iterator[None]:
        with self.lock:
            try:
                with rank_local(self.cpu_group, "stage transfer"):
                    if self.active is not stage:
                        self._deactivate()
                        stage.activate(self.device)
                        self.active = stage
                yield
            except Exception:
                self._deactivate()
                raise

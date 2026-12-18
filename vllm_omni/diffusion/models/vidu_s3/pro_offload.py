# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Weight transfers for the opt-in Vidu S3 Pro TP4 profile.

Only immutable checkpoint buffers may survive the lifetime of a stage.
Runtime KV, generated latents and prompt-dependent state stay with the model.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

import torch
import torch.distributed as dist
from torch import Tensor, nn

from .pro_tp4 import rank_local

_MIB = 1 << 20
_CHUNK_BYTES = 4 * _MIB
_MIN_STAGED_BYTES = 256 * 1024
_STREAM_EXPERT_BYTES = 9 * 1024 * _MIB
_OFFLINE_EXPERT_BYTES = 16128 * _MIB


def select_experts(buffers: Iterable[tuple[str, Tensor]], budget: int) -> dict[str, Tensor]:
    """Keep a bounded prefix of complete packed expert buffers in checkpoint order."""
    selected = {}
    for name, tensor in buffers:
        if ".x_mlp.experts.linear_fc" not in name or not name.endswith((".weight", ".group_scale")):
            continue
        if tensor.dtype != torch.uint8 or not tensor.is_contiguous():
            raise ValueError(f"Expected contiguous packed W4A8 expert data for {name}")
        if tensor.untyped_storage().nbytes() != tensor.nbytes:
            raise ValueError(f"Expected independently allocated expert data for {name}")
        if tensor.nbytes > budget:
            break
        selected[name] = tensor.detach()
        budget -= tensor.nbytes
    return selected


def pending_upload_bytes(*modules: nn.Module) -> int:
    """Each stage runs alone. Device-resident buffers are already charged against free memory."""
    return max(
        sum(t.nbytes for t in (*module.parameters(), *module.buffers()) if t.device.type == "cpu") for module in modules
    )


class _Upload:
    """Stage a CPU checkpoint through two pinned slots on the current device stream."""

    def __init__(self, device: torch.device):
        self.device = device
        self.slots = torch.empty((2, _CHUNK_BYTES), dtype=torch.uint8, device="cpu", pin_memory=True)
        self.events = [torch.Event(device=device), torch.Event(device=device)]
        self.copies = 0

    def __call__(self, tensor: Tensor) -> Tensor:
        if tensor.device.type != "cpu":
            return tensor
        if tensor.nbytes < _MIN_STAGED_BYTES or not tensor.is_contiguous():
            return tensor.to(self.device, non_blocking=True)
        result = torch.empty_like(tensor, device=self.device)
        source = tensor.detach().view(torch.uint8).view(-1)
        target = result.view(torch.uint8).view(-1)
        for offset in range(0, source.numel(), _CHUNK_BYTES):
            index = self.copies % len(self.events)
            if self.copies >= len(self.events):
                self.events[index].synchronize()
            chunk = source[offset : offset + _CHUNK_BYTES]
            slot = self.slots[index, : chunk.numel()]
            slot.copy_(chunk)
            target[offset : offset + chunk.numel()].copy_(slot, non_blocking=True)
            self.events[index].record()
            self.copies += 1
        return result


@torch.no_grad()
def upload(module: nn.Module, device: torch.device) -> None:
    """Complete all copies, including the last two pinned chunks, before returning."""
    transfer = _Upload(device)
    try:
        module._apply(transfer)
    finally:
        torch.accelerator.current_stream(device).synchronize()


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
                and tensor.nbytes >= _MIN_STAGED_BYTES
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


def file_identity(path: Path) -> tuple[str, int, int, int, int, int]:
    stat = path.stat()
    return str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _snapshot(path: Path) -> tuple:
    paths = [path, path.parent / "config.json"]
    if path.name.endswith(".index.json"):
        shards = set(json.loads(path.read_text(encoding="utf-8"))["weight_map"].values())
        for name in sorted(shards):
            if Path(name).name != name:
                raise ValueError(f"Invalid shard filename: {name!r}")
            paths.append(path.parent / name)
    return tuple(file_identity(p) for p in paths)


class OfflineStageCache:
    """One stage of one immutable checkpoint, scoped to a single pipeline and TP rank."""

    def __init__(self) -> None:
        self.key: tuple = ()
        self.experts: dict[str, Tensor] = {}
        self.embeddings: tuple[Tensor, ...] = ()
        self.tables: list[dict[str, Tensor]] = []

    def bind(self, path: Path, rank: int, device: torch.device) -> None:
        key = (rank, device, _snapshot(path))
        if self.key != key:
            self.clear()
            self.key = key

    def clear(self) -> None:
        self.key = ()
        self.experts.clear()
        self.embeddings = ()
        self.tables.clear()

    def retain_experts(self, model: nn.Module) -> None:
        self.experts = select_experts(model.named_buffers(), _OFFLINE_EXPERT_BYTES)

    def precompute(self, layers: Sequence[nn.Module], embeddings: tuple[Tensor, ...]) -> None:
        if (
            len(layers) == len(self.tables)
            and len(embeddings) == len(self.embeddings)
            and all(
                before.dtype == after.dtype and torch.equal(before, after)
                for before, after in zip(self.embeddings, embeddings)
            )
        ):
            for layer, tables in zip(layers, self.tables, strict=True):
                for name, tensor in tables.items():
                    layer.register_buffer(name, tensor, persistent=False)
                for name in ("x_adamod", "c_adamod", "a_adamod", "adaln_modulation"):
                    if hasattr(layer, name):
                        setattr(layer, name, None)
            return

        projected = []
        for layer in layers:
            layer.precompute_adaln(embeddings)
            projected.append(
                {
                    name: value.detach()
                    for name, value in layer.named_buffers(recurse=False)
                    if name in ("x_modulation", "c_modulation", "a_modulation", "scale")
                }
            )
        self.embeddings = tuple(t.detach().clone() for t in embeddings)
        self.tables = projected


@contextmanager
def overlap_upload(module: nn.Module, device: torch.device, cpu_group: dist.ProcessGroup) -> Iterator[None]:
    """Only the copy runs in a worker. All collectives stay on the caller thread."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        with rank_local(cpu_group, "starting backbone upload"):
            caller = torch.accelerator.current_stream(device)
            stream = torch.Stream(device=device)
            stream.wait_stream(caller)

            def transfer() -> None:
                with torch.accelerator.device_index(stream.device_index), stream, torch.inference_mode():
                    upload(module, device)

            work = pool.submit(transfer)
        with rank_local(cpu_group, "input preparation and backbone upload"):
            try:
                yield
            finally:
                work.result()
                caller.wait_stream(stream)
                for tensor in (*module.parameters(), *module.buffers()):
                    if tensor.is_cuda:
                        tensor.record_stream(caller)

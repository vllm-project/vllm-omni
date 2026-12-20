# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Weight transfers for the opt-in Vidu S3 Pro TP4 profile.

Only immutable checkpoint buffers may survive the lifetime of a stage.
Runtime KV, generated latents and prompt-dependent state stay with the model.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor, nn

from .pro_transfer import rank_local, select_experts, upload

_OFFLINE_EXPERT_BYTES = 16128 << 20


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

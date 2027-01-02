# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded worker-local cache for one fixed H3 Image checkpoint and processor."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.distributed as dist
from PIL import Image

from vllm_omni.errors import OmniClientError


@dataclass(frozen=True)
class ImageReference:
    moments: torch.Tensor
    grid: torch.Tensor
    visual: tuple[torch.Tensor, list[torch.Tensor]]

    @property
    def nbytes(self) -> int:
        merged, levels = self.visual
        storage = {t.untyped_storage() for t in (self.moments, self.grid, merged, *levels)}
        return sum(x.nbytes() for x in storage)


def image_key(image: Image.Image, salt: str | None) -> bytes:
    """The caller has already applied EXIF orientation and converted to RGB."""
    if salt is not None and not isinstance(salt, str):
        raise OmniClientError("cache_salt must be a string")
    digest = hashlib.sha256()
    digest.update(image.width.to_bytes(8, "big"))
    digest.update(image.height.to_bytes(8, "big"))
    # VAE and vision resize independently. Hash the source RGB in strips to bound temporary storage.
    rows = max(1, (4 * 1024**2) // (3 * image.width))
    if image.height <= rows:
        digest.update(image.tobytes())
    else:
        for top in range(0, image.height, rows):
            strip = image.crop((0, top, image.width, min(top + rows, image.height)))
            digest.update(strip.tobytes())
    if salt is not None:
        digest.update(b"\x01" + salt.encode())
    return digest.digest()


class ReferenceCache:
    """One pipeline instance, serial requests. Never cache sampled or prompt-dependent tensors."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.entries: OrderedDict[bytes, ImageReference] = OrderedDict()
        self.used = 0

    def clear(self) -> None:
        self.entries.clear()
        self.used = 0

    def lookup(self, key: bytes, cpu_group: dist.ProcessGroup) -> ImageReference | None:
        entry = self.entries.get(key)
        flag = torch.tensor([int(entry is not None)], dtype=torch.int32, device="cpu")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=cpu_group)
        if not flag.item():
            return None
        self.entries.move_to_end(key)
        return entry

    def put(self, key: bytes, entry: ImageReference) -> None:
        size = entry.nbytes
        if size > self.capacity:
            return
        if key in self.entries:
            self.used -= self.entries.pop(key).nbytes
        while self.used + size > self.capacity:
            self.used -= self.entries.popitem(last=False)[1].nbytes
        self.entries[key] = entry
        self.used += size

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 NPU memory helpers."""

import json
import logging
import mmap
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

logger = logging.getLogger(__name__)


def _aligned_page_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            previous_start, previous_end = merged[-1]
            merged[-1] = previous_start, max(end, previous_end)
        else:
            merged.append((start, end))
    aligned = []
    for start, end in merged:
        start = (start + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
        end = end // mmap.PAGESIZE * mmap.PAGESIZE
        if start < end:
            aligned.append((start, end))
    return aligned


def _release_pages(mapping: mmap.mmap, fd: int, ranges: list[tuple[int, int]]) -> None:
    if sys.platform != "linux" or mapping.closed:
        return
    # A shard can also contain text weights. Never advise a shared page.
    for start, end in ranges:
        try:
            mapping.madvise(mmap.MADV_DONTNEED, start, end - start)
        except (AttributeError, OSError) as exc:
            logger.debug("MiniMax H3 vision mapping page advice failed: %s", exc)
        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(fd, start, end - start, os.POSIX_FADV_DONTNEED)
            except OSError as exc:
                logger.debug("MiniMax H3 vision file page advice failed for [%d, %d): %s", start, end, exc)


class DormantVisionBlocks:
    """Own validated checkpoint mappings outside module placement and serialization."""

    def __init__(self, shards: dict[str, str], blocks: nn.ModuleList) -> None:
        self._shards: list[tuple[mmap.mmap, int, list[tuple[int, int]]]] = []
        expected = {}
        for index, block in enumerate(blocks):
            if next(block.buffers(), None) is not None:
                raise ValueError("Vision mmap requires parameter-only blocks")
            for name, parameter in block.named_parameters():
                expected[f"model.visual.blocks.{index}.{name}"] = parameter

        seen: set[str] = set()
        with ExitStack() as files:
            for shard in sorted(set(shards.values())):
                path = Path(shard)
                # safe_open validates the complete header, offsets and payload
                # bounds without materializing tensors.
                with safe_open(path, framework="pt") as checkpoint:
                    keys = [key for key in checkpoint.keys() if key.startswith("model.visual.blocks.")]
                if not keys:
                    continue
                if seen.intersection(keys) or not expected.keys() >= set(keys):
                    raise ValueError(f"Unexpected or duplicate vision block keys in {path}")
                if any(shards.get(key) != shard for key in keys):
                    raise ValueError(
                        f"Index requires complete vision block coverage with correct shard assignments in {path}"
                    )
                handle = files.enter_context(path.open("rb"))
                header_size = int.from_bytes(handle.read(8), "little")
                header = json.loads(handle.read(header_size))
                mapping = files.enter_context(mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ))
                offset = 8 + header_size
                ranges = []
                for key in keys:
                    parameter = expected[key]
                    metadata = header[key]
                    if (
                        parameter.dtype != torch.bfloat16
                        or metadata["dtype"] != "BF16"
                        or metadata["shape"] != list(parameter.shape)
                        or parameter.numel() == 0
                    ):
                        raise ValueError(f"Unsupported vision mmap layout for {key}")
                    start, end = metadata["data_offsets"]
                    ranges.append((offset + start, offset + end))
                self._shards.append((mapping, handle.fileno(), _aligned_page_ranges(ranges)))
                seen.update(keys)
            if not expected or seen != expected.keys():
                raise ValueError("Checkpoint does not contain the complete vision block layout")
            if seen != {key for key in shards if key.startswith("model.visual.blocks.")}:
                raise ValueError("Index requires complete vision block coverage")
            self.owned_keys = frozenset(seen)
            self.release()
            self._files = files.pop_all()

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        files = getattr(self, "_files", None)
        if files is not None:
            files.close()

    def release(self) -> None:
        for mapping, fd, ranges in self._shards:
            _release_pages(mapping, fd, ranges)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build a disposable native-layout cache from local immutable Pro weight shards."""

import argparse
import hashlib
import json
import math
import mmap
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# Convert each sign-magnitude nibble to its four-bit two's-complement code.
_nibbles = np.arange(16, dtype=np.int16)
_signed = np.where(_nibbles < 8, _nibbles, -(_nibbles & 7)) & 15
_SIGNED_BYTES = ((_signed[:, None] << 4) | _signed[None, :]).astype(np.uint8)
_SIGNED_BYTES = _SIGNED_BYTES.ravel()
_CHANNEL_GROUPS_PER_TILE = 32


def header(mapping: mmap.mmap) -> tuple[dict, int]:
    span = int.from_bytes(mapping[:8], "little")
    if not 0 < span <= len(mapping) - 8:
        raise ValueError("Invalid safetensors header size")
    return json.loads(mapping[8 : 8 + span]), span + 8


def tensor_range(mapping: mmap.mmap, start: int, tensor: dict) -> tuple[int, int]:
    begin, end = tensor["data_offsets"]
    if (
        tensor["dtype"] != "U8"
        or not 0 <= begin < end <= len(mapping) - start
        or end - begin != math.prod(tensor["shape"])
    ):
        raise ValueError("Invalid U8 safetensors tensor range")
    return start + begin, start + end


def _merge_nibbles(lanes: NDArray[np.uint64]) -> NDArray[np.uint32]:
    # Compress the low nibble of each byte into its consecutive four-bit lane.
    words = lanes & np.uint64(0x0F0F0F0F0F0F0F0F)
    words = (words | (words >> np.uint64(4))) & np.uint64(0x00FF00FF00FF00FF)
    words = (words | (words >> np.uint64(8))) & np.uint64(0x0000FFFF0000FFFF)
    return (words | (words >> np.uint64(16))).astype(np.uint32)


def _pack_matrix(source: NDArray[np.uint8], target: NDArray[np.uint32]) -> None:
    groups, _, blocks, _ = source.shape
    for start in range(0, groups, _CHANNEL_GROUPS_PER_TILE):
        stop = min(start + _CHANNEL_GROUPS_PER_TILE, groups)
        lanes = np.ascontiguousarray(source[start:stop].transpose(0, 2, 3, 1))
        words = _SIGNED_BYTES[lanes].view("<u8")[..., 0]
        target[:, 0, :, start:stop] = _merge_nibbles(words).transpose(1, 2, 0)
        target[:, 1, :, start:stop] = _merge_nibbles(words >> np.uint64(4)).transpose(1, 2, 0)


def _write_packed(
    source: mmap.mmap, offset: int, size: int, shape: list[int], target: Path, workers: ThreadPoolExecutor
) -> None:
    channels, packed_k = shape[-2:]
    groups, blocks = channels // 8, packed_k // 64
    values = np.ndarray((math.prod(shape[:-2]), groups, 8, blocks, 64), dtype=np.uint8, buffer=source, offset=offset)
    # Each K128 block contains 64 low-nibble and 64 high-nibble values.
    # CANN stores eight output channels in each little-endian 32-bit word.
    with target.open("w+b") as fd:
        fd.truncate(size)
        with mmap.mmap(fd.fileno(), size, access=mmap.ACCESS_WRITE) as storage:
            output = np.ndarray((values.shape[0], blocks, 2, 64, groups), dtype="<u4", buffer=storage)
            # Matrices along the leading TP/expert axes write disjoint output slices.
            # Wait for all jobs before closing the mapped output, including on failure.
            jobs = [workers.submit(_pack_matrix, src, dst) for src, dst in zip(values, output, strict=True)]
            wait(jobs)
            for job in jobs:
                job.result()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    index_bytes = (args.source / "model.safetensors.index.json").read_bytes()
    weight_map = json.loads(index_bytes)["weight_map"]
    weights = [
        name
        for name in sorted(weight_map)
        if name.endswith(".weight") and name.removesuffix(".weight") + ".group_scale" in weight_map
    ]
    if not weights:
        raise ValueError("No packed W4 weights in the Pro checkpoint index")
    args.output.mkdir(parents=True)
    entries = {}
    start = time.perf_counter()
    with ExitStack() as stack:
        workers = stack.enter_context(ThreadPoolExecutor(max_workers=8))
        mapped = {}
        for name in weights:
            scale_key = name.removesuffix(".weight") + ".group_scale"
            for key in (name, scale_key):
                filename = weight_map[key]
                if Path(filename).name != filename:
                    raise ValueError(f"Invalid shard filename: {filename!r}")
                if filename not in mapped:
                    fd = stack.enter_context((args.source / filename).open("rb"))
                    mm = stack.enter_context(mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ))
                    h, data_start = header(mm)
                    mapped[filename] = mm, h, data_start
            w, w_header, w_start = mapped[weight_map[name]]
            gs, gs_header, gs_start = mapped[weight_map[scale_key]]
            if Path(name).name != name:
                raise ValueError(f"Invalid weight key: {name!r}")
            shape = w_header[name]["shape"]
            n, k_half = shape[-2:]
            if any(dim <= 0 for dim in shape) or n % 8 or k_half % 64:
                continue
            g_begin, g_end = tensor_range(gs, gs_start, gs_header[scale_key])
            maximum = int(np.frombuffer(gs, dtype=np.uint8, offset=g_begin, count=g_end - g_begin).max())
            if maximum > 18:
                continue
            begin, end = tensor_range(w, w_start, w_header[name])
            size = end - begin
            target = args.output / (name + ".i32")
            _write_packed(w, begin, size, shape, target, workers)
            entries[name] = {
                "checkpoint_shape": shape,
                "vendor_shape": [*shape[:-2], k_half * 2, n // 8],
                "filename": target.name,
                "bytes": size,
                "max_group_scale": maximum,
            }
            if len(entries) % 12 == 0:
                print(
                    json.dumps({"weights_packed": len(entries), "elapsed_s": round(time.perf_counter() - start, 3)}),
                    flush=True,
                )
    outcome = {
        "schema": 1,
        "source_index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "weights": entries,
        "bytes": sum(entry["bytes"] for entry in entries.values()),
        "repack_s": time.perf_counter() - start,
        "unconverted_weights": len(weights) - len(entries),
    }
    pending = args.output / "manifest.tmp"
    pending.write_text(json.dumps(outcome, indent=2) + "\n")
    pending.replace(args.output / "manifest.json")
    print(json.dumps({name: value for name, value in outcome.items() if name != "weights"}), flush=True)


if __name__ == "__main__":
    main()

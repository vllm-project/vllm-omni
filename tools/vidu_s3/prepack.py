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
_signed_bytes = ((_signed[:, None] << 4) | _signed[None, :]).astype(np.uint16).ravel()
_pairs = np.arange(65536, dtype=np.uint16)
_first, _second = _signed_bytes[_pairs & 255], _signed_bytes[_pairs >> 8]
# Each entry packs two channels into one byte per K128 half, in low/high order.
_PACKED_PAIR_CODES = ((_first & 15) | ((_second & 15) << 4) | ((_first & 240) << 4) | ((_second & 240) << 8)).astype(
    "<u2"
)
_CHANNEL_GROUPS_PER_TILE = 16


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


def _pack_matrix(source: NDArray[np.uint8], target: NDArray[np.uint32]) -> None:
    groups = source.shape[0]
    target_bytes = target.view(np.uint8).reshape(*target.shape, 4)
    for start in range(0, groups, _CHANNEL_GROUPS_PER_TILE):
        stop = min(start + _CHANNEL_GROUPS_PER_TILE, groups)
        lanes = np.ascontiguousarray(source[start:stop].transpose(0, 2, 3, 1))
        # [group, K128 block, K64 position, channel pair, K128 half]
        pairs = _PACKED_PAIR_CODES[lanes.view("<u2")].view(np.uint8).reshape(*lanes.shape[:-1], 4, 2)
        # Write [K128 block, K128 half, K64 position, group, byte] directly.
        target_bytes[..., start:stop, :] = pairs.transpose(1, 4, 2, 0, 3)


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
    p.add_argument("output", type=Path, nargs="?", help="output directory (default: ascend_g16 under source)")
    p.add_argument("--workers", type=int, default=16, help="number of CPU worker threads (default: 16)")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    output_dir = args.output if args.output is not None else args.source / "ascend_g16"
    index_bytes = (args.source / "model.safetensors.index.json").read_bytes()
    weight_map = json.loads(index_bytes)["weight_map"]
    weights = [
        name
        for name in sorted(weight_map)
        if name.endswith(".weight") and name.removesuffix(".weight") + ".group_scale" in weight_map
    ]
    if not weights:
        raise ValueError("No packed W4 weights in the Pro checkpoint index")
    output_dir.mkdir(parents=True)
    entries = {}
    start = time.perf_counter()
    with ExitStack() as stack:
        workers = stack.enter_context(ThreadPoolExecutor(max_workers=args.workers))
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
            target = output_dir / (name + ".i32")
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
    pending = output_dir / "manifest.tmp"
    pending.write_text(json.dumps(outcome, indent=2) + "\n")
    pending.replace(output_dir / "manifest.json")
    print(json.dumps({name: value for name, value in outcome.items() if name != "weights"}), flush=True)


if __name__ == "__main__":
    main()

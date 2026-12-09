# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build a disposable native-layout cache from local immutable Pro weight shards."""

import argparse
import ctypes
import hashlib
import json
import math
import mmap
import time
from contextlib import ExitStack
from pathlib import Path


def pointer(mapping: mmap.mmap, offset: int) -> int:
    return ctypes.addressof(ctypes.c_uint8.from_buffer(mapping, offset))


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


def selftest(lib: ctypes.CDLL) -> None:
    width, k_half, leading = 16, 128, 2
    n8 = width // 8
    packed = bytes((j * 129 + 45) % 256 for j in range(leading * width * k_half))
    source = (ctypes.c_uint8 * len(packed)).from_buffer_copy(packed)
    native = (ctypes.c_uint32 * (len(packed) // 4))()
    lib.pack_g16(source, native, leading, width, k_half)
    for expert in range(leading):
        for k in range(k_half * 2):
            for group in range(n8):
                word = 0
                for lane in range(8):
                    byte = packed[(expert * width + group * 8 + lane) * k_half + (k // 128) * 64 + k % 64]
                    nibble = (byte >> (4 if k % 128 >= 64 else 0)) & 15
                    signed = nibble if nibble < 8 else -(nibble & 7)
                    word |= (signed & 15) << (4 * lane)
                assert native[(expert * (k_half * 2) + k) * n8 + group] == word
    assert lib.max_scale(source, len(packed)) == max(packed)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("library", type=Path)
    args = p.parse_args()
    lib = ctypes.CDLL(str(args.library.resolve()))
    lib.pack_g16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
    lib.pack_g16.restype = None
    lib.max_scale.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.max_scale.restype = ctypes.c_uint
    selftest(lib)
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
        mapped = {}
        for name in weights:
            scale_key = name.removesuffix(".weight") + ".group_scale"
            for key in (name, scale_key):
                filename = weight_map[key]
                if Path(filename).name != filename:
                    raise ValueError(f"Invalid shard filename: {filename!r}")
                if filename not in mapped:
                    fd = stack.enter_context((args.source / filename).open("rb"))
                    mm = stack.enter_context(mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_COPY))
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
            maximum = lib.max_scale(pointer(gs, g_begin), g_end - g_begin)
            if maximum > 18:
                continue
            begin, end = tensor_range(w, w_start, w_header[name])
            size = end - begin
            target = args.output / (name + ".i32")
            with target.open("w+b") as fd:
                fd.truncate(size)
                with mmap.mmap(fd.fileno(), size, access=mmap.ACCESS_WRITE) as storage:
                    lib.pack_g16(pointer(w, begin), pointer(storage, 0), math.prod(shape[:-2]), n, k_half)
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

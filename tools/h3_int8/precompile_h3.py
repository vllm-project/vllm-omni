# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compile the three-operand INT8 MiniMax-H3 Ulysses kernels without running DiT."""

import argparse
import os
import time
from pathlib import Path


def compile_shape(n, rows, heads, degree, eps, row_major):
    import torch
    from mindiesd import laser_ulysses as ops
    from mindiesd.laser_rope_pack import _layout, _peak

    h = heads
    local = h // degree
    slots = (rows + 254) // 128
    bf, fp, code = torch.bfloat16, torch.float32, torch.int8
    for rank in range(degree):
        prefix = rank * rows % 128
        left = prefix != 0
        right = rank + 1 < degree and ((rank + 1) * rows) % 128 != 0
        valid = min(n - rows * rank, rows)
        blocks = (prefix + valid + 127) // 128
        _peak.warmup(bf, fp, valid, h, grid=(((valid + 63) // 64) * h,))
        if left or right:
            ops._edges.warmup(
                bf,
                bf,
                bf,
                bf,
                fp,
                valid,
                eps,
                prefix,
                rank,
                blocks,
                h,
                degree,
                left,
                grid=(2 * h * (int(left) + int(right)),),
            )
        ops._encode.warmup(
            bf,
            bf,
            bf,
            bf,
            fp,
            code,
            fp,
            valid,
            eps,
            prefix,
            rank,
            blocks,
            h,
            rows,
            degree,
            slots,
            left,
            right,
            3,
            row_major,
            grid=(blocks * 2 * h,),
        )
        ops._value.warmup(
            bf,
            fp,
            code,
            valid,
            h,
            rows,
            local,
            3,
            row_major,
            grid=(((rows + 63) // 64) * h,),
        )
    padded = ((n + 255) // 256) * 256
    for vt in (False, True):
        _layout.warmup(
            code, code, n, local, padded, vt, (3 if row_major else 1) * local * 128, grid=(padded // 128 * local,)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--valid", type=int, required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--role-first", action="store_true", help="Use the legacy three-role layout.")
    args = parser.parse_args()
    if not 128 <= args.rows <= 16384 or not 7 * args.rows < args.valid <= 8 * args.rows or not args.eps > 0:
        parser.error("expected 8 equal padded shards, valid rows on the final rank, and positive eps")
    root = os.environ.get("TRITON_CACHE_DIR")
    if not root or not Path(root).is_absolute():
        parser.error("set TRITON_CACHE_DIR to the absolute path used by all eight workers")

    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    start = time.perf_counter()
    compile_shape(args.valid, args.rows, 56, 8, args.eps, not args.role_first)
    print(f"H3 Triton compile only: valid={args.valid} rows={args.rows} seconds={time.perf_counter() - start:.3f}")


if __name__ == "__main__":
    main()

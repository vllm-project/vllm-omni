#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Standalone Ascend A3 benchmark and FP64 accuracy check for h3_mod.cpp.

Compares the UB-resident Ascend C `rms_norm_indexed_scale_shift` kernel against
the upstream Triton kernel on MiniMax-H3-Image DiT shapes (H=5376, M=3, bf16)
using alternating AB/BA timing rounds and an exact FP64 CPU reference.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import statistics
import time

DEFAULT_HIDDEN = 5376
DEFAULT_MOD_ROWS = 3
DEFAULT_EPS = 1e-6
DEFAULT_CORES = 40
DEFAULT_ROWS = (1, 41, 16431, 16528)


def partition_rows(total_rows: int, num_cores: int) -> list[tuple[int, int]]:
    """Mirror h3_mod.cpp block-to-row partitioning: returns (begin, count) per core."""
    if total_rows < 0 or num_cores <= 0:
        raise ValueError(f"Invalid partition args: total_rows={total_rows}, num_cores={num_cores}")
    base = total_rows // num_cores
    rem = total_rows % num_cores
    spans: list[tuple[int, int]] = []
    for core_id in range(num_cores):
        begin = core_id * (base + 1) if core_id < rem else rem * (base + 1) + (core_id - rem) * base
        count = base + 1 if core_id < rem else base
        spans.append((begin, count))
    return spans


def aligned_index_copy_slice(row_begin: int, row_count: int) -> tuple[int, int, int]:
    """Mirror h3_mod.cpp 32-byte aligned int32-pair DataCopy math for int64 indices."""
    want = row_begin * 2
    copy_from = (want // 8) * 8
    lead = want - copy_from
    copy_len = ((lead + row_count * 2 + 7) // 8) * 8
    return copy_from, lead, copy_len


def pad_indices_32b(indices):
    """Pad 1-D int64 indices to a multiple of 4 elements (32 B) for safe DataCopy."""
    import torch

    rem = int(indices.numel()) % 4
    if rem == 0:
        return indices.contiguous()
    pad = torch.zeros(4 - rem, dtype=indices.dtype, device=indices.device)
    return torch.cat([indices.contiguous(), pad], dim=0)


def ub_residency_bytes(hidden_dim: int = DEFAULT_HIDDEN, mod_rows: int = DEFAULT_MOD_ROWS) -> dict[str, int | bool]:
    """Compute UB footprint (bytes) and 512-byte GM row alignment for h3_mod.cpp."""
    shift_scale_bf16 = mod_rows * 2 * hidden_dim * 2
    weight_fp32 = hidden_dim * 4
    qx_qy_double_buf = 4 * hidden_dim * 2
    row_bytes = hidden_dim * 2
    return {
        "shift_scale_bf16_bytes": shift_scale_bf16,
        "weight_fp32_bytes": weight_fp32,
        "io_double_buf_bytes": qx_qy_double_buf,
        "resident_plus_io_bytes": shift_scale_bf16 + weight_fp32 + qx_qy_double_buf,
        "row_512b_aligned": (row_bytes % 512) == 0,
    }


def fp64_reference_norm_affine(x, weight, shift, scale, indices, eps: float = DEFAULT_EPS):
    """Exact FP64 reference on CPU for rms_norm_indexed_scale_shift."""
    import torch

    xf = x.double().cpu()
    wf = weight.double().cpu()
    shf = shift.double().cpu()
    scf = scale.double().cpu()
    idx = indices.long().cpu()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = wf * (xf * inv)
    return normed * (1.0 + scf[idx]) + shf[idx]


def compare_against_fp64(got, ref_fp64, baseline=None) -> dict[str, float | int]:
    """Compute FP64 accuracy metrics and optional element-wise win counts vs baseline."""
    got_f = got.double().cpu()
    diff = (got_f - ref_fp64).abs()
    denom = ref_fp64.pow(2).mean().sqrt().item()
    rel_rms = (diff.pow(2).mean().sqrt().item() / denom) if denom > 0 else 0.0
    stats: dict[str, float | int] = {
        "max_abs_vs_fp64": round(diff.max().item(), 8),
        "rel_rms_vs_fp64": round(rel_rms, 10),
    }
    if baseline is not None:
        base_f = baseline.double().cpu()
        diff_mask = got.cpu() != baseline.cpu()
        differing = int(diff_mask.sum().item())
        if differing > 0:
            err_got = diff[diff_mask]
            err_base = (base_f - ref_fp64).abs()[diff_mask]
            stats["differing_vs_baseline"] = differing
            stats["mine_closer_to_fp64"] = int((err_got < err_base).sum().item())
            stats["baseline_closer_to_fp64"] = int((err_base < err_got).sum().item())
            stats["ties"] = int((err_got == err_base).sum().item())
        else:
            stats["differing_vs_baseline"] = 0
            stats["mine_closer_to_fp64"] = 0
            stats["baseline_closer_to_fp64"] = 0
            stats["ties"] = 0
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_lib = str(pathlib.Path(__file__).resolve().parent / "libh3mod.so")
    parser = argparse.ArgumentParser(description="Benchmark h3_mod.cpp vs upstream Triton on Ascend NPU.")
    parser.add_argument("--lib", default=os.environ.get("H3_MOD_LIB", default_lib), help="Path to libh3mod.so")
    parser.add_argument("--device", type=int, default=0, help="NPU device index")
    parser.add_argument("--cores", type=int, default=DEFAULT_CORES, help="AIV vector core count (9362=40, 9382=48)")
    parser.add_argument("--rows", type=int, nargs="+", default=list(DEFAULT_ROWS), help="Sequence lengths T to test")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--rounds", type=int, default=10, help="Alternating AB/BA rounds for median timing")
    parser.add_argument("--iters", type=int, default=5, help="Kernel calls per round")
    parser.add_argument("--output", default="", help="Optional JSON output path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import torch
    import torch_npu  # noqa: F401

    from vllm_omni.diffusion.layers.indexed_modulation import rms_norm_indexed_scale_shift

    torch.npu.set_device(torch.device(f"npu:{args.device}"))
    lib = ctypes.CDLL(args.lib)
    lib.rms_norm_indexed_launch.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_void_p] * 6
        + [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float]
    )

    h, m, eps = DEFAULT_HIDDEN, DEFAULT_MOD_ROWS, DEFAULT_EPS

    def run_ascendc(x, w, sh, sc, idx):
        y = torch.empty_like(x)
        idx_padded = pad_indices_32b(idx)
        stream = torch_npu.npu.current_stream().npu_stream
        lib.rms_norm_indexed_launch(
            args.cores,
            ctypes.c_void_p(stream),
            *[ctypes.c_void_p(t.data_ptr()) for t in (y, x, w, sh, sc, idx_padded)],
            x.shape[0],
            h,
            m,
            ctypes.c_float(eps),
            ctypes.c_float(1.0 / h),
        )
        return y

    def time_once(fn) -> float:
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.iters):
            fn()
        torch.npu.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / args.iters

    report = {
        "device": torch_npu.npu.get_device_name(args.device),
        "cores": args.cores,
        "seed": args.seed,
        "rounds": args.rounds,
        "iters": args.iters,
        "upstream_tiled_env": os.environ.get("VLLM_OMNI_NPU_MODULATION_TILED", "unset"),
        "results": {},
    }

    for seq_len in args.rows:
        torch.manual_seed(args.seed)
        kw = {"dtype": torch.bfloat16, "device": "npu"}
        x = torch.randn(seq_len, h, **kw)
        w = torch.randn(h, **kw)
        sh = torch.randn(m, h, **kw)
        sc = torch.randn(m, h, **kw)
        idx = torch.randint(0, m, (seq_len,), dtype=torch.int64, device="npu")

        base_out = rms_norm_indexed_scale_shift(x, w, sh, sc, idx, eps)
        mine_out = run_ascendc(x, w, sh, sc, idx)
        torch.npu.synchronize()

        ref_fp64 = fp64_reference_norm_affine(x, w, sh, sc, idx, eps)
        row = {
            "ascendc_accuracy": compare_against_fp64(mine_out, ref_fp64, baseline=base_out),
            "upstream_accuracy": compare_against_fp64(base_out, ref_fp64),
        }

        if seq_len >= 1000:
            for _ in range(2):
                rms_norm_indexed_scale_shift(x, w, sh, sc, idx, eps)
                run_ascendc(x, w, sh, sc, idx)
            mine_ms: list[float] = []
            base_ms: list[float] = []
            for r_idx in range(args.rounds):
                if r_idx % 2 == 0:
                    base_ms.append(time_once(lambda: rms_norm_indexed_scale_shift(x, w, sh, sc, idx, eps)))
                    mine_ms.append(time_once(lambda: run_ascendc(x, w, sh, sc, idx)))
                else:
                    mine_ms.append(time_once(lambda: run_ascendc(x, w, sh, sc, idx)))
                    base_ms.append(time_once(lambda: rms_norm_indexed_scale_shift(x, w, sh, sc, idx, eps)))
            med_mine = statistics.median(mine_ms)
            med_base = statistics.median(base_ms)
            row["median_ms_ascendc"] = round(med_mine, 4)
            row["median_ms_upstream"] = round(med_base, 4)
            row["speedup"] = round(med_base / med_mine, 3)
            row["faster_rounds"] = sum(1 for a, b in zip(mine_ms, base_ms) if a < b)

        report["results"][str(seq_len)] = row
        print(f"T={seq_len} " + json.dumps(row), flush=True)

    if args.output:
        pathlib.Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

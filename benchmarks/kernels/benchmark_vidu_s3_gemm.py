# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-GPU Vidu-S3 Pro local GEMM sweep. No checkpoint or process group required.

Run python -m benchmarks.kernels.benchmark_vidu_s3_gemm --dry-run for the matrix.
Timing starts after quantization and routing. See README_vidu_s3_gemm.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

EXPERTS, TOP_K = 256, 8
KERNELS = ("dense", "grouped", "expert", "refiner", "projection")


@dataclass(frozen=True, order=True)
class Case:
    """Local output M,N and reduction K. MoE M includes all routed rows."""

    kernel: str
    m: int
    n: int
    k: int
    group: int = 0
    layout: str = ""


def matrix(tp, grids, captions, routes, tasks):
    """Derive per-rank shapes from the released Pro configs and merge duplicate operations."""
    cases = defaultdict(set)
    h = 4096
    # moe_backbone.MLP and MoE pad the full FFN to a multiple of TP * 128.
    cond = math.ceil(16320 / (tp * 128)) * 128 if tp > 1 else 16320
    expert = math.ceil(1920 / (tp * 128)) * 128

    def add(kernel, m, n, k, name, group=0, layout=""):
        cases[Case(kernel, m, n, k, group, layout)].add(f"{task}.{name}")

    def video_mlp(rows, name):
        f = 24576 // tp if task == "avatar" else 24576
        add("dense", rows, f, h, name + ".fc1")
        add("dense", rows, h, f, name + ".fc2")
        for route in routes:
            for kernel in ("grouped", "expert"):
                add(kernel, rows * TOP_K, expert, h, name + ".experts.fc1", layout=route)
                add(kernel, rows * TOP_K, h, expert, name + ".experts.fc2", layout=route)

    def refiner(rows, name):
        # CP splits video rows only. Neither FFN width nor attention heads are TP-sharded here.
        for op, n, k, group in (
            ("qkv", 3 * h, h, 64),
            ("proj", h, h, 64),
            ("fc1", 21760, h, 128),
            ("fc2", h, 10880, 64),
        ):
            add("refiner", rows, n, k, f"refiner.{name}.{op}", group)

    for task in tasks:
        avatar = task == "avatar"
        for name, lengths in (("caption", captions), ("audio", (8, 25) if avatar else ())):
            for m in lengths:
                add("dense", m, 3 * h // tp, h, name + ".qkv")
                add("dense", m, h, h // tp if avatar else h, name + ".proj")
                add("dense", m, cond, h, name + ".fc1")
                add("dense", m, h, math.ceil(cond / 128) * 128, name + ".fc2")
        if avatar:
            for m in (25, 27):  # two cached DAC tokens after the first window
                refiner(m, "audio")
        for g in grids:
            for m in (g, 3 * g) if avatar else (g,):
                add("projection", m, 3 * h // tp, h, "video.qkv")
                for local in {m // tp, math.ceil(m / tp)} - {0}:
                    add("projection", local, h, h, "video.proj")
            if avatar:
                video_mlp(g, "head")
                video_mlp(3 * g, "body")
                refiner(4 * 4 * g // tp, "window")
            else:
                # Editing's first block runs a replicated FFN on local target/source pairs.
                for local in {g // tp, math.ceil(g / tp)} - {0}:
                    for rows in (local, 2 * local):
                        add("dense", rows, 24576, h, "video.fc1")
                        add("dense", rows, h, 24576, "video.fc2")
                for count in (1, 2):
                    # One or two equal-sized references. Routed video uses the same global counts.
                    video_mlp(count * g, "reference")
                    add("projection", count * g, h, h, "reference.proj")
                    refiner(count * 4 * g // tp, "window")
    return cases


def tiles(case, gemm, moe, device):
    """Use production candidates and pruning. First entry is the numerical reference."""
    m, n, k = case.m, case.n, case.k
    bucket = 1 << (m - 1).bit_length()
    if case.kernel == "refiner":
        base = gemm._int8_tile(m, n, case.group, device)
        configs = gemm.INT8_TILES if min(m, n) >= 128 else []
    elif case.kernel == "dense":
        base = (16, 64, 128, 4, 3)
        configs = gemm._prune_w4a8_tiles(gemm.W4A8_TILES, {"ROW_BUCKET": bucket, "PADDED_K": k})
    elif case.kernel in ("grouped", "expert"):
        bm = moe.expert_tile_rows(m, EXPERTS, device)
        base = (bm, 128 if case.kernel == "expert" else 64, 128, 4, 3)
        configs = moe._prune_grouped_tiles(moe.GROUPED_TILES, {"PADDED_K": k})
    else:
        return [None]
    result = [base]
    for c in configs:
        kw = c.kwargs
        tile = (kw.get("BLOCK_M", base[0]), kw["BLOCK_N"], kw.get("BLOCK_K", base[2]), c.num_warps, c.num_stages)
        if tile not in result:
            result.append(tile)
    return result


def inputs(case, torch, moe, device):
    """Precompute expert-major offsets and synthetic contiguous quantized operands."""
    m, n, k = case.m, case.n, case.k

    def scale(*shape):
        return torch.rand(shape, device=device, dtype=torch.float32).mul_(0.01).add_(0.001)

    def int8(*shape):
        return torch.randint(-127, 128, shape, device=device, dtype=torch.int8)

    x = int8(m, k)
    out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    if case.kernel == "refiner":
        return (x, scale(m, k // case.group), int8(n, k), scale(n, k // case.group), out)
    if case.kernel == "projection":
        return (x, int8(n, k), scale(m), scale(n), out)
    leading = (n,)
    offsets = ()
    if case.layout:
        leading = (EXPERTS, n)
        if case.layout == "uniform":
            ids = torch.arange(m, device=device).remainder(EXPERTS).view(-1, TOP_K)
        else:
            scores = torch.randn((m // TOP_K, EXPERTS), device=device)
            if case.layout == "skew":
                scores[:, :16] += 2.5
            ids = scores.topk(TOP_K, dim=-1).indices
        routing = moe.dispatch(ids.int(), EXPERTS)
        offsets = (routing.row_offsets, routing.tile_offsets)
    if case.kernel == "expert":
        return (x, scale(m), int8(*leading, k), scale(*leading), out, *offsets)
    packed = torch.randint(256, (*leading, k // 2), device=device, dtype=torch.uint8)
    groups = torch.randint(1, 16, (*leading, k // 16), device=device, dtype=torch.uint8)
    return (x, scale(m), packed, groups, scale(*leading), out, *offsets)


def launcher(case, tile, args, torch, gemm, moe):
    """Launch raw JIT kernels directly, bypassing autotuner state and timing only GEMM + epilogue."""
    m, n, k = case.m, case.n, case.k
    bucket = 1 << (m - 1).bit_length()
    if case.kernel == "projection":
        x, w, rs, cs, out = args
        if m <= 16:
            x = torch.cat((x, x.new_zeros((32 - m, k))))

        def project():
            return gemm._scale_accumulator[(math.ceil(m / 64), math.ceil(n / 128))](
                torch._int_mm(x, w.t()), rs, cs, out, m, n, 64, 128, num_warps=8, enable_fp_fusion=False
            )

        return project
    bm, bn, bk, warps, stages = tile
    grid = (math.ceil(m / bm) * math.ceil(n / bn),)
    if case.kernel == "refiner":
        kernel = gemm._grouped_matmul
        params = (m, n, k, k // case.group, case.group, bm, bn, bk, 8, False)
    elif case.kernel == "dense":
        kernel = gemm._packed_matmul
        params = (m, bucket, n, k, bm, bn, bk, 8, False)
    else:
        rows = min(m, math.ceil(m / bm) + EXPERTS - 1)
        cols = math.ceil(n / bn)
        grid = (cols, rows) if bm == 64 else (rows, cols)
        params = (EXPERTS, n, k, EXPERTS.bit_length(), bm, bn, bk)
        if case.kernel == "grouped":
            kernel = moe._grouped_matmul
            params = (bucket, *params, False)
        else:
            kernel = moe._grouped_int8_matmul
    return lambda: kernel[grid](*args, *params, num_warps=warps, num_stages=stages, enable_fp_fusion=False)


def measure(case, options, torch, triton, gemm, moe, device):
    """Check every tile against a fixed tile before collecting GPU event timings."""
    from vllm_omni.platforms import current_omni_platform

    args = inputs(case, torch, moe, device)
    out = args[-3] if case.layout else args[-1]
    configs = tiles(case, gemm, moe, device)
    order = configs.copy()
    random.Random(f"{options.seed}-{case}").shuffle(order)
    ref = None
    results = []
    for tile in [configs[0], *order]:
        run = launcher(case, tile, args, torch, gemm, moe)
        row = {"tile": tile, "baseline": tile == configs[0]}
        try:
            out.fill_(float("nan"))
            current_omni_platform.synchronize()
            start = time.perf_counter()
            compiled = run()
            current_omni_platform.synchronize()
            row["launch_ms"] = (time.perf_counter() - start) * 1000
            if ref is None:
                if not torch.isfinite(out).all().item() or not out.any().item():
                    raise ValueError("invalid reference output")
                ref = out.clone()
                ref_ms = row["launch_ms"]
                continue
            if not torch.equal(out.view(torch.int16), ref.view(torch.int16)):
                row["error"] = "bit mismatch"
            else:
                median, p95 = triton.testing.do_bench(
                    run, warmup=options.warmup_ms, rep=options.rep_ms, quantiles=[0.5, 0.95]
                )
                row.update(
                    median_us=median * 1000,
                    p95_us=p95 * 1000,
                    tops=2 * case.m * case.n * case.k / (median * 1e9),
                    registers=getattr(compiled, "n_regs", None),
                    spills=getattr(compiled, "n_spills", None),
                    shared_bytes=compiled.metadata.shared,
                )
        except Exception as exc:
            if ref is None:
                raise
            row["error"] = f"{type(exc).__name__}: {exc}"[:500]
            row["unsupported"] = isinstance(exc, triton.runtime.errors.OutOfResources)
        results.append(row)
    return {"reference_launch_ms": ref_ms, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", choices=("all", *KERNELS), default="all")
    parser.add_argument("--shapes", choices=("smoke", "production"), default="production")
    parser.add_argument("--task", choices=("avatar", "editing", "both"), default="both")
    parser.add_argument("--tp", type=int, choices=(1, 4), default=4)
    parser.add_argument("--grids", type=int, nargs="+", help="LR tokens per latent frame")
    parser.add_argument("--routes", nargs="+", choices=("random", "skew", "uniform"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-ms", type=int, default=10)
    parser.add_argument("--rep-ms", type=int, default=40)
    parser.add_argument("--output", type=Path, default=Path("vidu-gemm.json"))
    parser.add_argument("--dry-run", action="store_true")
    opts = parser.parse_args()
    smoke = opts.shapes == "smoke"
    grids = opts.grids or ([1032] if smoke else [768, 1024, 1032, 1152])
    if min(*grids, opts.warmup_ms, opts.rep_ms) <= 0:
        parser.error("grid sizes and measurement windows must be positive")
    routes = opts.routes or (["random"] if smoke else ["uniform", "random", "skew"])
    tasks = ["avatar", "editing"] if opts.task == "both" else [opts.task]
    captions = [128] if smoke else [16, 32, 64, 127, 128, 256, 512, 1024, 2048, 4096]
    cases = matrix(opts.tp, grids, captions, routes, tasks)
    cases = {c: sorted(cases[c]) for c in sorted(cases) if opts.kernel in ("all", c.kernel)}
    if smoke:
        cases = {
            c: cases[c]
            for kernel in KERNELS
            for c in [next((s for s in cases if s.kernel == kernel and s.m >= 128), None)]
            if c
        }
    if opts.dry_run:
        print(json.dumps([dict(asdict(c), operations=ops) for c, ops in cases.items()], indent=2))
        return

    import torch
    from vllm.triton_utils import triton

    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm, moe_gemm

    if torch.version.hip or not torch.cuda.is_available():
        parser.error("requires an NVIDIA CUDA GPU")
    device = torch.device("cuda:0")
    prop = torch.cuda.get_device_properties(device)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    sources = [Path(p) for p in (__file__, gemm.__file__, moe_gemm.__file__)]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    meta = dict(
        gpu=prop.name,
        sm=f"{prop.major}{prop.minor}",
        sms=prop.multi_processor_count,
        memory_bytes=prop.total_memory,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton=triton.__version__,
        revision=revision,
        source_sha256=digest,
        options=vars(opts),
        count=len(cases),
    )
    report = {"version": 1, "meta": meta, "cases": []}
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    if opts.output.exists():
        parser.error(f"{opts.output} already exists, choose a fresh --output")
    print(prop.name, Counter(c.kernel for c in cases), flush=True)
    for index, (case, names) in enumerate(cases.items(), 1):
        torch.manual_seed(opts.seed)
        entry = dict(asdict(case), operations=names)
        try:
            entry.update(measure(case, opts, torch, triton, gemm, moe_gemm, device))
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"[:500]
        report["cases"].append(entry)
        tmp = opts.output.with_name(opts.output.name + ".tmp")
        tmp.write_text(json.dumps(report, default=str))
        tmp.replace(opts.output)
        failed = sum("error" in r for r in entry.get("results", []))
        print(f"[{index}/{len(cases)}] {case} failed_trials={failed}", entry.get("error", ""), flush=True)
    if any(
        "error" in c
        or not any("median_us" in r for r in c["results"])
        or any("error" in r and not r.get("unsupported") for r in c["results"])
        for c in report["cases"]
    ):
        raise SystemExit("Incomplete or inconsistent sweep. Inspect the JSON before using the results.")


if __name__ == "__main__":
    main()

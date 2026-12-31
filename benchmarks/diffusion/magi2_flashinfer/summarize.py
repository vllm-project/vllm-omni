# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check both profiles against saved MP4s and rank records before computing speedups."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def check(condition, why):
    if not condition:
        raise ValueError(why)


def profile(folder, mode):
    rows = json.loads((folder / "requests.json").read_bytes())
    check([r["name"] for r in rows] == ["warmup", "warm1", "warm2"], "Expected warmup and two repeats")
    request = rows[0]["request"]
    check(request["num_inference_steps"] == 16 and request["size"] == "1280x720", "Unexpected workload")
    samples = []
    layouts = set()
    for row in rows:
        name = row["name"]
        check(row["request"] == request, "Different request in one profile")
        check(hashlib.sha256((folder / f"{name}.mp4").read_bytes()).hexdigest() == row["sha256"], "MP4 mismatch")
        check(len(row["ranks"]) == 8, "Expected EP8")
        for i, rec in enumerate(row["ranks"]):
            check(json.loads((folder / f"{name}.rank{i}.json").read_bytes()) == rec, "Stale rank record")
            check((rec["rank"], rec["name"], rec["mode"]) == (i, name, mode), "Unexpected rank or profile")
            check(rec["routed_calls"] == 576, "Expected all 36 MoE layers for 16 steps")
            check(rec["precision"] == ("bf16" if mode == "bf16" else "nvfp4"), "Wrong precision")
            check(rec["fused_calls"] == (0 if mode == "bf16" else 576), "Unexpected FlashInfer dispatch")
            check(
                0 <= rec["protected_rows"] < rec["rows"] and (rec["protected_rows"] > 0) == (mode == "mixed"),
                "Invalid non-video coverage",
            )
            layouts.add((rec["gpu"], row["frames"], rec["rows"], rec["protected_rows"]))
        if name != "warmup":
            sample = dict(
                pipeline_s=row["stages"]["magi2_e2e"],
                server_s=row["inference_s"],
                local_expert_s=statistics.median(r["experts_ms"] for r in row["ranks"]) / 1000,
                peak_gib=max(r["peak_gib"] for r in row["ranks"]),
            )
            check(all(math.isfinite(t) and t > 0 for t in sample.values()), "Invalid timing or peak allocation")
            samples.append(sample)
    check(len(layouts) == 1, "GPU or shape changed across ranks or requests")
    gpu, frames, total, protected = layouts.pop()
    stats = {k: statistics.mean(s[k] for s in samples) for k in ("pipeline_s", "server_s", "local_expert_s")}
    return dict(
        gpu=gpu,
        request=request,
        frames=frames,
        rows=total,
        protected_rows=protected,
        max_peak_gib=max(s["peak_gib"] for s in samples),
        warm=samples,
        mean=stats,
    )


def compare(baseline, candidate, mode):
    a = profile(baseline, "bf16")
    b = profile(candidate, mode)
    check(all(a[k] == b[k] for k in ("request", "gpu", "frames", "rows")), "Unmatched runs")
    ratios = {key.removesuffix("_s"): a["mean"][key] / b["mean"][key] for key in a["mean"]}
    return {"bf16": a, mode: b, "speedup_vs_bf16": ratios}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bf16", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("--mode", choices=("mixed", "nvfp4"), default="mixed")
    args = cli.parse_args()
    print(json.dumps(compare(args.bf16, args.candidate, args.mode), indent=2, allow_nan=False))

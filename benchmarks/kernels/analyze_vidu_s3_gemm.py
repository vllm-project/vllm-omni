# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Find smallest tile sets within a worst-case fractional slowdown on every measured GPU.

Example: python -m benchmarks.kernels.analyze_vidu_s3_gemm --results results/*.json --max-regret 0.03
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean


def tile_id(kernel, tile):
    """Mask dimensions determined by production dispatch, not the tuner."""
    if tile is None:
        return "cuBLAS"
    m, n, k, w, s = tile
    if kernel in ("expert", "grouped"):
        m = "routing"
    if kernel == "refiner":
        k = "group"
    return f"{m}x{n}x{k}-w{w}s{s}"


def minimum_cover(allowed):
    """Exact set cover over at most 16 choices. Discard redundant superset constraints."""
    constraints = sorted({frozenset(row) for row in allowed}, key=len)
    if not constraints or not constraints[0]:
        return []
    required = []
    for row in constraints:
        if not any(r <= row for r in required):
            required.append(row)
    options = sorted(set.union(set(), *required))
    for size in range(1, len(options) + 1):
        for subset in combinations(options, size):
            if all(not row.isdisjoint(subset) for row in required):
                return list(subset)
    return []


def summarize(rows, limit):
    """Separate per-shape oracle coverage from reuse of one tile across an M bucket."""
    invalid = {
        tile_id(c["kernel"], r["tile"])
        for _, c in rows
        for r in c.get("results", [])
        if r.get("error") == "bit mismatch"
    }
    valid = []
    failures = Counter()
    unexpected = []
    details = []
    buckets = defaultdict(list)
    for run, c in rows:
        times = {}
        baseline = None
        for r in c.get("results", []):
            tile = tile_id(c["kernel"], r["tile"])
            if "error" in r:
                failures[tile] += 1
                if not r.get("unsupported"):
                    unexpected.append(dict(run=run, tile=tile, error=r["error"]))
                continue
            t = r["median_us"]
            if not math.isfinite(t) or t <= 0:
                raise ValueError(f"Invalid timing in {run}")
            if tile not in invalid:
                times[tile] = t
            if r["baseline"]:
                baseline = t
        key = [run, c["m"], c["n"], c["k"], c["group"], c["layout"]]
        detail = {"case": key, "baseline_us": baseline}
        details.append(detail)
        if not times:
            detail["error"] = c.get("error", "no valid tiles")
            continue
        best = min(times.values())
        losses = {t: max(0, v / best - 1) for t, v in times.items()}
        detail.update(best_us=best, winner=min(times, key=times.get))
        valid.append((detail, losses))
        # Grouped FC1/2 share the same routing threshold. Include BLOCK_M in the key.
        bm = c["results"][0]["tile"][0] if c["layout"] else 0
        bucket = (run, 1 << (c["m"] - 1).bit_length(), c["n"], c["k"], c["group"], bm)
        buckets[bucket].append(losses)
    choices = [{t for t, v in losses.items() if v <= limit + 1e-12} for _, losses in valid]
    keep = minimum_cover(choices)
    regrets = []
    for detail, losses in valid:
        selected = min(set(keep) & losses.keys(), key=lambda t: (losses[t], t))
        detail.update(selected=selected, regret=losses[selected])
        regrets.append(losses[selected])
    fixed = {}
    if valid and len(valid) == len(rows):
        for tile in sorted(set.intersection(*(set(loss) for _, loss in valid))):
            fixed[tile] = max(loss[tile] for _, loss in valid)
    shared = []
    conflicts = []
    for key, group in buckets.items():
        common = set.intersection(*(set(loss) for loss in group))
        worst = {tile: max(loss[tile] for loss in group) for tile in common}
        acceptable = {t for t, v in worst.items() if v <= limit + 1e-12}
        if not acceptable:
            conflicts.append({"bucket": key, "min_regret": min(worst.values(), default=None)})
        shared.append(acceptable)
    return dict(
        cases=len(rows),
        missing=len(rows) - len(valid),
        fixed_worst_regret=fixed,
        failed_tiles=dict(failures),
        unexpected=unexpected,
        mismatches=sorted(invalid),
        oracle_tiles=keep,
        mean_regret=mean(regrets) if regrets else None,
        max_regret=max(regrets, default=None),
        bucket_tiles=minimum_cover(shared),
        bucket_conflicts=conflicts,
        details=details,
    )


def analyze(reports, limit):
    """Reject mixed revisions and partial files so missing cases cannot silently lower regret."""
    groups = defaultdict(list)
    sources = set()
    metadata = {}
    signatures = set()
    for name, data in reports.items():
        meta = data["meta"]
        if data["version"] != 1 or not data["cases"] or len(data["cases"]) != meta["count"]:
            raise ValueError(f"{name}: incomplete or unsupported report")
        opts = meta["options"]
        policy = tuple(opts[k] for k in ("tp", "seed", "warmup_ms", "rep_ms"))
        shapes = tuple(sorted((c["kernel"], c["m"], c["n"], c["k"], c["group"], c["layout"]) for c in data["cases"]))
        signatures.add((policy, shapes))
        sources.add(meta["source_sha256"])
        metadata[name] = meta
        for c in data["cases"]:
            for scope in ("all", f"{meta['gpu']} (SM{meta['sm']})"):
                groups[scope, c["kernel"]].append((name, c))
    if len(signatures) != 1:
        raise ValueError("Use the same shape matrix, TP, seed and timing windows on every GPU")
    if len(sources) != 1:
        raise ValueError("Run all GPUs with identical benchmark and kernel sources")
    result = {}
    for (scope, kernel), rows in sorted(groups.items()):
        result.setdefault(scope, {})[kernel] = summarize(rows, limit)
    return {"max_regret": limit, "runs": metadata, "summary": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", nargs="+", type=Path, required=True)
    parser.add_argument("--max-regret", type=float, default=0.03)
    parser.add_argument("--output", type=Path, default=Path("vidu-analysis.json"))
    opts = parser.parse_args()
    if not math.isfinite(opts.max_regret) or opts.max_regret < 0:
        parser.error("--max-regret must be a finite nonnegative fraction")
    if opts.output.resolve() in {p.resolve() for p in opts.results}:
        parser.error("output must differ from input")
    try:
        report = analyze({str(p): json.loads(p.read_text()) for p in opts.results}, opts.max_regret)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    opts.output.write_text(json.dumps(report, indent=2) + "\n")
    failed = False
    for scope, summary in report["summary"].items():
        print(scope)
        for kernel, s in summary.items():
            failed |= bool(s["missing"] or s["unexpected"])
            print(
                f"  {kernel:12} cases={s['cases']} missing={s['missing']} mismatches={len(s['mismatches'])} "
                f"failed_trials={sum(s['failed_tiles'].values())} bucket_conflicts={len(s['bucket_conflicts'])} "
                f"oracle={','.join(s['oracle_tiles'])}"
            )
    if failed:
        raise SystemExit("Invalid cases or bit mismatches. Treat results as diagnostics only.")


if __name__ == "__main__":
    main()

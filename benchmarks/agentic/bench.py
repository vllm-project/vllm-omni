# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Agentic image benchmark, L1 (tool-call level).

Sends agent-shaped image requests to a ``vllm-omni serve`` endpoint, scores
each result with the sub-type's programmatic checks, and reports quality and
serving numbers together:

* pass rate (all checks) and per-check rates;
* latency p50 / p90 / p99 per request;
* goodput: acceptable images per hour at the given concurrency, and with
  ``--gpu-hour-price`` the cost of one acceptable image.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from benchmarks.accuracy.common import VllmOmniImageClient, ensure_dir, save_image, write_json
from benchmarks.agentic import dataset
from benchmarks.agentic.instances import SUBTYPES, Instance
from benchmarks.agentic.scorers import coloring

# category -> (image, Instance) -> a score exposing .passed, .checks and the
# measurements behind them. Adding a category is one module plus one entry here
# and one in SUBTYPES; nothing else in this file names a category.
SCORERS = {"coloring_page": coloring.score}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", required=True, help="vllm-omni serve URL, e.g. http://localhost:8000")
    p.add_argument("--model", required=True, help="Model name as served.")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument(
        "--dataset",
        nargs="+",
        default=sorted(SUBTYPES),
        metavar="NAME|FILE.jsonl",
        help="Built-in sample by name (%(default)s), or a path to your own exported requests as "
        "JSONL. The file is read where it is and never copied anywhere.",
    )
    p.add_argument("--num-instances", type=int, default=100, help="Per sub-type (default 100).")
    p.add_argument("--smoke", action="store_true", help="10 instances per sub-type, for CI.")
    p.add_argument(
        "--budget",
        default=None,
        metavar="20m",
        help="Wall-clock limit, e.g. 90s, 20m, 1h. The dataset is sampled down to what should "
        "fit, balanced across its own dimensions with a fixed seed; whatever is still running "
        "when the budget expires is finished and the rest is dropped. The report says how much "
        "of the dataset was covered.",
    )
    p.add_argument(
        "--check-dataset",
        action="store_true",
        help="Load the dataset, report what is usable and what was skipped, then stop. "
        "Run this on your own export before spending GPU time on it.",
    )
    p.add_argument("--seed", type=int, default=0, help="Instance set seed; keep 0 for comparable results.")
    p.add_argument("--image-seed", type=int, default=42, help="Generation seed sent with each request.")
    p.add_argument("--num-inference-steps", type=int, default=20)
    p.add_argument("--guidance-scale", type=float, default=None)
    p.add_argument("--concurrency", type=int, default=4, help="Requests in flight (default 4).")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--gpu-hour-price", type=float, default=None, help="USD per GPU-hour, for cost per image.")
    p.add_argument("--num-gpus", type=int, default=1, help="GPUs behind the endpoint, for cost per image.")
    p.add_argument("--output-dir", default="outputs/agentic_bench")
    return p.parse_args(argv)


def run_one(client: VllmOmniImageClient, args: argparse.Namespace, inst: Instance, out: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        image = client.generate_text_to_image(
            model=args.model,
            prompt=inst.prompt,
            width=inst.width,
            height=inst.height,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            seed=args.image_seed,
        )
    except Exception as e:  # noqa: BLE001 -- a failed request is a scored outcome, not a crash
        return {
            "id": inst.id,
            "subtype": inst.subtype,
            "ok": False,
            "error": str(e)[:300],
            "latency_s": time.perf_counter() - t0,
            "passed": False,
        }
    latency = time.perf_counter() - t0
    save_image(out / "images" / f"{inst.id}.png", image)
    score = SCORERS[inst.subtype](image, inst)
    return {
        "id": inst.id,
        "subtype": inst.subtype,
        "ok": True,
        "latency_s": latency,
        "passed": score.passed,
        "score": score.to_dict(),
        "digest": image_digest(image),
        "meta": inst.meta,
    }


def image_digest(image: Image.Image, side: int = 16, levels: int = 8) -> str:
    """Coarse perceptual digest: equal for images that look the same.

    Downscaling to a 16x16 grey thumbnail and quantising to 8 levels collapses
    sampling noise and compression differences while keeping layout and tone,
    so near-duplicates share a digest. Used only to count distinct outputs.
    """
    thumb = np.asarray(image.convert("L").resize((side, side), Image.BILINEAR), dtype=np.uint8)
    return hashlib.sha1((thumb // (256 // levels)).tobytes()).hexdigest()[:16]


def pctl(xs: list[float], p: float) -> float | None:
    """Percentile, as the diffusion serving benchmark reports them."""
    if not xs:
        return None
    return round(float(np.percentile(xs, p * 100)), 2)


def prompt_sensitivity(ok_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Does the model answer distinct prompts with distinct images?

    The per-image checks are structural: they ask whether an image is a usable
    coloring page, never whether it is the page that was asked for. A model
    that returns one generic grid for every prompt therefore scores well while
    being useless. Counting distinct outputs catches that degenerate case
    without a judge; it does not verify subject fidelity, which needs one.
    """
    if not ok_results:
        return {"distinct_ratio": None, "degenerate": None, "images": 0}
    digests = Counter(r["digest"] for r in ok_results if r.get("digest"))
    if not digests:
        return {"distinct_ratio": None, "degenerate": None, "images": len(ok_results)}
    total = sum(digests.values())
    top_share = digests.most_common(1)[0][1] / total
    ratio = len(digests) / total
    return {
        "images": total,
        "distinct_images": len(digests),
        "distinct_ratio": round(ratio, 4),
        "largest_cluster_share": round(top_share, 4),
        # Distinct prompts answered by one repeated image: the pass rate above
        # does not mean what it looks like. Deliberately loose, to flag only
        # unmistakable prompt-independence.
        "degenerate": ratio < 0.5 or top_share > 0.25,
    }


def parse_budget(text: str | None) -> float | None:
    """Seconds from "90s", "20m", "1h", or a bare number."""
    if not text:
        return None
    units = {"s": 1, "m": 60, "h": 3600}
    value, unit = (text[:-1], text[-1].lower()) if text[-1].lower() in units else (text, "s")
    try:
        seconds = float(value) * units[unit]
    except ValueError:
        raise ValueError(f"cannot read budget {text!r}; use 90s, 20m or 1h") from None
    if seconds <= 0:
        raise ValueError("budget must be positive")
    return seconds


def fit_to_budget(instances: list[Instance], budget_s: float, rate_per_s: float, seed: int) -> list[Instance]:
    """Sample down to what the budget should hold, keeping a little headroom.

    The rate is an estimate, so the budget is also enforced as a deadline while
    running. Sampling first is what makes a short run representative instead of
    a prefix of whatever order the dataset happened to be in.
    """
    affordable = max(1, int(budget_s * rate_per_s * 0.9))
    return dataset.sample(instances, affordable, seed=seed)


def breakdowns(ok: list[dict[str, Any]], max_values: int = 8) -> dict[str, dict[str, float]]:
    """Pass rate split by each dimension the instances actually carry.

    Read from ``meta`` rather than named here, so a new category gets its own
    breakdowns for free and none of them has to be a field on ``Instance``. A
    key needs at least two values to be a split at all, and at least one value
    has to repeat: a key with a distinct value on every row identifies the row
    rather than grouping it, which is how an id in ``meta`` stays out of the
    report.
    """
    out: dict[str, dict[str, float]] = {}
    keys = {k for r in ok for k, v in r["meta"].items() if isinstance(v, str)}
    for key in sorted(keys):
        rows = [r for r in ok if isinstance(r["meta"].get(key), str)]
        values = sorted({r["meta"][key] for r in rows})
        if not 2 <= len(values) <= min(max_values, len(rows) - 1):
            continue
        out[key] = {
            v: round(sum(r["passed"] for r in rows if r["meta"][key] == v) / sum(r["meta"][key] == v for r in rows), 4)
            for v in values
        }
    return out


def summarize(results: list[dict[str, Any]], wall_s: float, args: argparse.Namespace) -> dict[str, Any]:
    by_sub: dict[str, Any] = {}
    for sub in sorted({r["subtype"] for r in results}):
        rs = [r for r in results if r["subtype"] == sub]
        ok = [r for r in rs if r["ok"]]
        checks = Counter()
        for r in ok:
            checks.update(k for k, v in r["score"]["checks"].items() if v)
        passed = sum(r["passed"] for r in rs)
        by_sub[sub] = {
            "instances": len(rs),
            "request_errors": len(rs) - len(ok),
            "pass_rate": round(passed / len(rs), 4),
            "prompt_sensitivity": prompt_sensitivity(ok),
            "check_rates": {k: round(v / max(len(ok), 1), 4) for k, v in sorted(checks.items())},
            "pass_rate_by": breakdowns(ok),
        }
    lat = [r["latency_s"] for r in results if r["ok"]]
    passed = sum(r["passed"] for r in results)
    hours = wall_s / 3600
    summary = {
        "model": args.model,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "instance_seed": args.seed,
        "num_inference_steps": args.num_inference_steps,
        "concurrency": args.concurrency,
        "subtypes": by_sub,
        "pass_rate": round(passed / max(len(results), 1), 4),
        "latency_s": {
            "p50": pctl(lat, 0.5),
            "p90": pctl(lat, 0.9),
            "p99": pctl(lat, 0.99),
            "mean": round(float(np.mean(lat)), 2) if lat else None,
        },
        "wall_s": round(wall_s, 1),
        "goodput_images_per_hour": round(passed / hours, 1) if hours else None,
    }
    if getattr(args, "dataset_size", None):
        # How much of the dataset this run actually covered, so a budgeted run
        # is never read as if it had measured everything.
        summary["dataset_coverage"] = {
            "scored": len(results),
            "available": args.dataset_size,
            "fraction": round(len(results) / args.dataset_size, 4),
        }
    if args.gpu_hour_price is not None and passed:
        summary["cost_per_acceptable_image_usd"] = round(args.gpu_hour_price * args.num_gpus * hours / passed, 5)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        budget_s = parse_budget(args.budget)
    except ValueError as e:
        print(f"[agentic] {e}", file=sys.stderr)
        return 2
    n = 10 if args.smoke else args.num_instances
    instances = []
    for spec in args.dataset:
        ds = dataset.load(spec, n=n, seed=args.seed)
        print(f"[agentic] {ds.describe()}", file=sys.stderr)
        instances.extend(ds.instances)
    if not instances:
        print("[agentic] nothing scorable in the dataset", file=sys.stderr)
        return 2
    if args.check_dataset:
        # Everything a team needs to see before committing GPU time: what the
        # requests resolved to, and which dimensions their own fields will
        # produce in the report.
        shapes = Counter(f"{i.width}x{i.height}" for i in instances)
        dims = sorted({k for i in instances for k, v in i.meta.items() if isinstance(v, str)})
        print(f"[agentic] shapes: {dict(shapes.most_common(6))}")
        print(f"[agentic] your fields that can become report dimensions: {dims or 'none'}")
        print(f"[agentic] ready: {len(instances)} requests would run")
        return 0
    out = ensure_dir(
        Path(args.output_dir) / f"{args.model.replace('/', '_')}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    )
    write_json(out / "instances.json", {"instances": [i.to_dict() for i in instances]})
    client = VllmOmniImageClient(args.base_url, api_key=args.api_key, timeout=args.timeout)

    results: list[dict[str, Any]] = []
    asked = args.dataset_size = len(instances)
    t0 = time.perf_counter()
    deadline = t0 + budget_s if budget_s else None

    if deadline:
        # Measure the rate rather than assume one: it depends on the model, the
        # step count, the hardware and the concurrency, none of which this tool
        # can know in advance. One concurrency-sized batch is enough to size the
        # rest, and its results count towards the run.
        probe = instances[: args.concurrency]
        instances = instances[args.concurrency :]
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            results = list(ex.map(lambda i: run_one(client, args, i, out), probe))
        elapsed = time.perf_counter() - t0
        rate = len(probe) / elapsed if elapsed > 0 else 0.0
        remaining = max(0.0, deadline - time.perf_counter())
        instances = fit_to_budget(instances, remaining, rate, args.seed)
        print(
            f"[agentic] {rate * 60:.0f} images/min measured; {len(instances) + len(probe)} of "
            f"{asked} fit the {budget_s / 60:.0f} min budget",
            file=sys.stderr,
        )

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = [ex.submit(run_one, client, args, inst, out) for inst in instances]
        for i, f in enumerate(as_completed(futures), 1):
            results.append(f.result())
            if i % 10 == 0 or i == len(futures):
                print(f"[agentic] {i}/{len(futures)} done, {sum(r['passed'] for r in results)} passed")
            if deadline and time.perf_counter() > deadline:
                # Stop issuing work; whatever is already running is let finish,
                # because cancelling it would waste GPU time already spent.
                dropped = sum(fut.cancel() for fut in futures)
                if dropped:
                    print(f"[agentic] budget reached, dropped {dropped} not yet started", file=sys.stderr)
                break
    wall = time.perf_counter() - t0

    results.sort(key=lambda r: r["id"])
    write_json(out / "results.json", {"results": results})
    summary = summarize(results, wall, args)
    write_json(out / "summary.json", summary)
    print(
        f"[agentic] pass rate {summary['pass_rate']:.1%}, p50 {summary['latency_s']['p50']}s, "
        f"goodput {summary['goodput_images_per_hour']}/h -> {out}"
    )
    for sub, s in summary["subtypes"].items():
        ps = s["prompt_sensitivity"]
        if ps.get("degenerate"):
            print(
                f"[agentic] WARNING {sub}: {ps['distinct_images']} distinct images for {ps['images']} "
                f"prompts (largest cluster {ps['largest_cluster_share']:.0%}). The model is not "
                f"answering the prompt; its pass rate does not support a migration decision."
            )
    return 0

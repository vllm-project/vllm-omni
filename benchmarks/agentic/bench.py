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
import math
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
from benchmarks.agentic.scorers import coloring, photo_edit

# category -> (image, Instance) -> a score exposing .passed, .checks and the
# measurements behind them. Adding a category is one module plus one entry here
# and one in SUBTYPES; nothing else in this file names a category.
SCORERS = {"coloring_page": coloring.score, "photo_edit": photo_edit.score}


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


def _step_id(inst: Instance, step: int) -> str:
    """The id of another step of the same trajectory, by this export's naming."""
    return f"{inst.id.rsplit('-', 1)[0]}-{step}"


def chains(instances: list[Instance]) -> tuple[list[list[Instance]], list[Instance]]:
    """Split into trajectories that must run in order, and calls that need not.

    A step editing an earlier step's output cannot start until that output
    exists, so its whole trajectory is a sequence. Everything else stays
    independent, and the runner parallelises across trajectories rather than
    within one.
    """
    sequential: dict[str, list[Instance]] = {}
    free: list[Instance] = []
    linked = {str(i.meta.get("task")) for i in instances if i.meta.get("source_from_step")}
    for inst in instances:
        task = str(inst.meta.get("task"))
        if task in linked:
            sequential.setdefault(task, []).append(inst)
        else:
            free.append(inst)
    ordered = [sorted(v, key=lambda i: i.meta.get("step", 0)) for v in sequential.values()]
    return ordered, free


def run_one(client: VllmOmniImageClient, args: argparse.Namespace, inst: Instance, out: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    # An instance carrying a source image is an edit: it goes to the edit API
    # and its scorer compares against that image.
    src_path = inst.meta.get("source_image")
    if not src_path and inst.meta.get("source_from_step"):
        # This step edits what an earlier step in the same trajectory produced.
        prior = out / "images" / f"{_step_id(inst, inst.meta['source_from_step'])}.png"
        if not prior.exists():
            return {
                "id": inst.id,
                "subtype": inst.subtype,
                "ok": False,
                # The earlier step failed, so this one never had an input. That
                # is a trajectory outcome, not a model failure.
                "error": f"source step {inst.meta['source_from_step']} produced nothing",
                "latency_s": 0.0,
                "passed": False,
                "meta": inst.meta,
            }
        src_path = str(prior)
    source = Image.open(src_path).convert("RGB") if src_path else None
    try:
        if source is not None:
            image = client.generate_image_edit(
                model=args.model,
                prompt=inst.prompt,
                images=source,
                width=inst.width,
                height=inst.height,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                seed=args.image_seed,
            )
        else:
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
    if src_path and not inst.meta.get("source_image"):
        # Resolved above from an earlier step's output. Record it so the scorer
        # compares against the image this edit was actually given, and so the
        # result says which one that was.
        inst.meta = {**inst.meta, "source_image": src_path}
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


def format_report(summary: dict[str, Any], out: Path) -> str:
    """The report, in the terminal.

    Someone who just spent twenty-five minutes should not have to open a JSON
    file to learn the answer. Trajectories lead where the dataset has them,
    because that is the unit a deliverable succeeds or fails in; image
    acceptance sits under it as the diagnostic that explains why.
    """
    lines: list[str] = []
    w = lines.append
    at = summary.get("agent_tasks")
    bar = "─" * 62
    w(bar)
    w(f"  {summary['model']}  ·  {summary['num_inference_steps']} steps  ·  concurrency {summary['concurrency']}")
    w(bar)

    if at:
        lo, hi = at["task_success_95ci"]
        rate, n = at["task_success_rate"], at["tasks"]
        per = at["images_per_task"]
        w(f"  AGENT TASKS   {rate:>6.1%} delivered   [{lo:.0%}–{hi:.0%}]   {n} trajectories")
        w(f"                median {per['median']} images each, longest {per['max']}")
        if at.get("partial_tasks"):
            # Dropped because some step had no scorer; neither delivered nor failed.
            w(f"                {at['partial_tasks']} more only partly scorable, left out")
        w("")
    verdict = "images" if at else "IMAGES"
    w(f"  {verdict:<13} {summary['pass_rate']:>6.1%} accepted")
    lat = summary["latency_s"]
    w(f"  latency       p50 {lat['p50']}s   p90 {lat['p90']}s   p99 {lat['p99']}s")
    if summary.get("cost_per_acceptable_image_usd") is not None:
        w(f"  cost          ${summary['cost_per_acceptable_image_usd']} per accepted image")
    cov = summary.get("dataset_coverage")
    if cov:
        w(f"  coverage      {cov['scored']}/{cov['available']} of the dataset ({cov['fraction']:.0%})")

    for sub, s in summary["subtypes"].items():
        weak = [(k, v) for k, v in sorted(s["check_rates"].items(), key=lambda kv: kv[1]) if v < 1]
        if weak:
            w("")
            w(f"  what failed   ({sub})")
            for name, rate in weak[:4]:
                w(f"      {name:<18} {rate:>5.0%}")
        for dim, vals in list(s.get("pass_rate_by", {}).items())[:2]:
            if dim == "task":
                continue
            w("")
            w(f"  by {dim}")
            for val, rate in sorted(vals.items(), key=lambda kv: kv[1]):
                w(f"      {val:<18} {rate:>5.0%}")

    if at and at["first_failing_step"]:
        w("")
        w("  tasks broke first at")
        w("      " + "   ".join(f"step {k}: {v}" for k, v in list(at["first_failing_step"].items())[:6]))

    for sub, s in summary["subtypes"].items():
        ps = s["prompt_sensitivity"]
        if ps.get("degenerate"):
            w("")
            w(f"  !! {sub}: {ps['distinct_images']} distinct images for {ps['images']} prompts.")
            w("     The model is not answering the prompt; this rate means nothing.")
    if summary.get("judge_model") is None:
        w("")
        w("  note          structural checks only — no judge, so this is an upper bound")
    w("")
    w(f"  {out}")
    w(bar)
    return "\n".join(lines)


def tasks(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Did the agent's whole task succeed, not how many of its images scored well.

    An agent run makes several image calls toward one deliverable: a coloring
    book, a deck, a set of pages. Those images only mean something together. A
    book whose third page failed is not 95% delivered; it is a book the agent
    has to redo, and the user who sees it gets a broken one.

    So a task counts as succeeded only when every image it asked for was
    accepted. Image acceptance stays in the report as the diagnostic that says
    *why* a task failed, but it is not the headline.

    Returns None when the dataset carries no task links, in which case every
    call stands alone and the image rate already is the answer.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        task = r.get("meta", {}).get("task")
        if task:
            grouped.setdefault(str(task), []).append(r)
    if not grouped:
        return None
    # A trajectory whose steps were not all scored cannot be called delivered
    # or failed: the unscored step might be the one that broke it. Those are
    # reported as partial rather than counted either way.
    expected = {t: int(n) for t, n in ((k, v[0]["meta"].get("task_steps") or 0) for k, v in grouped.items()) if n}
    partial = {t for t, n in expected.items() if len(grouped[t]) < n}
    for t in partial:
        grouped.pop(t, None)
    if not grouped:
        return {"tasks": 0, "partial_tasks": len(partial), "task_success_rate": None}
    sizes = sorted(len(v) for v in grouped.values())
    done = [t for t in grouped.values() if all(r["passed"] for r in t)]
    # Where a task broke: the first failing step matters, because an agent
    # usually cannot carry on past it.
    first_fail = Counter()
    for calls in grouped.values():
        ordered = sorted(calls, key=lambda r: r.get("meta", {}).get("step", 0))
        for i, r in enumerate(ordered, 1):
            if not r["passed"]:
                first_fail[min(i, 10)] += 1
                break
    return {
        "tasks": len(grouped),
        # Trajectories dropped because some step had no scorer for its kind.
        "partial_tasks": len(partial),
        "task_success_rate": round(len(done) / len(grouped), 4),
        "task_success_95ci": wilson(len(done), len(grouped)),
        "images_per_task": {"median": sizes[len(sizes) // 2], "max": sizes[-1]},
        "first_failing_step": dict(sorted(first_fail.items())),
    }


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson interval for k of n, kept inside [0, 1] at the extremes."""
    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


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
        # The headline when the dataset carries trajectories; image acceptance
        # below it is the diagnostic, not the verdict.
        "agent_tasks": tasks(results),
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
            f"{asked} fit the {args.budget} budget",
            file=sys.stderr,
        )

    sequential, free = chains(instances)
    if sequential:
        print(
            f"[agentic] {len(sequential)} trajectories run their steps in order "
            f"(each edits the previous step's output); {len(free)} independent calls",
            file=sys.stderr,
        )

    def run_chain(calls: list[Instance]) -> list[dict[str, Any]]:
        return [run_one(client, args, inst, out) for inst in calls]

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = [ex.submit(run_chain, c) for c in sequential]
        futures += [ex.submit(lambda i=inst: [run_one(client, args, i, out)]) for inst in free]
        for i, f in enumerate(as_completed(futures), 1):
            results.extend(f.result())
            if i % 10 == 0 or i == len(futures):
                unit = "trajectories" if sequential else "calls"
                print(f"[agentic] {i}/{len(futures)} {unit}, {sum(r['passed'] for r in results)} images passed")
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
    print(format_report(summary, out))
    return 0

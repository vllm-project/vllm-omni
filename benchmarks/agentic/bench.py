# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Agentic image benchmark, L1 (tool-call level)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from benchmarks.accuracy.common import ensure_dir, save_image, write_json
from benchmarks.agentic import dataset
from benchmarks.agentic.client import ImageClient
from benchmarks.agentic.scorers import SCORERS
from benchmarks.agentic.steps import SUBTYPES, Step, Trajectory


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
    p.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Image steps to run per --dataset entry: default 100 for a built-in sample, all lines for a file. "
        "Whole tasks are taken, so it may overshoot.",
    )
    p.add_argument(
        "--budget",
        default=None,
        metavar="20m",
        help="Wall-clock limit, e.g. 90s, 20m, 1h. No new trajectory starts after it; those "
        "already running finish and are counted. The report says how much of the dataset was "
        "covered.",
    )
    p.add_argument(
        "--check-dataset",
        action="store_true",
        help="Load the dataset, report what is usable and what was skipped, then stop. "
        "Run this on your own export before spending GPU time on it.",
    )
    p.add_argument("--seed", type=int, default=0, help="Step set seed; keep 0 for comparable results.")
    p.add_argument("--image-seed", type=int, default=42, help="Generation seed sent with each request.")
    p.add_argument("--num-inference-steps", type=int, default=20)
    p.add_argument("--guidance-scale", type=float, default=None)
    p.add_argument(
        "--gen-param",
        action="append",
        metavar="KEY=VALUE",
        default=[],
        help=(
            "Extra generation field, repeatable, e.g. --gen-param true_cfg_scale=4.0. "
            "For running a model at the settings its authors publish; the report records them."
        ),
    )
    p.add_argument(
        "--concurrency", type=int, default=4, help="Trajectories in flight (default 4); steps within one run in order."
    )
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--gpu-hour-price", type=float, default=None, help="USD per GPU-hour, for cost per image.")
    p.add_argument("--num-gpus", type=int, default=1, help="GPUs behind the endpoint, for cost per image.")
    p.add_argument("--output-dir", default="outputs/agentic_bench")
    args = p.parse_args(argv)
    args.gen_param = dict(_split_param(item, p) for item in args.gen_param)
    return args


NAMED_FIELDS = {"model", "prompt", "size", "n", "num_inference_steps", "guidance_scale", "seed", "response_format"}


def _split_param(item: str, parser: argparse.ArgumentParser) -> tuple[str, str]:
    key, sep, value = item.partition("=")
    if not sep or not key.strip():
        parser.error(f"--gen-param expects KEY=VALUE, got {item!r}")
    if key.strip() in NAMED_FIELDS:
        parser.error(f"--gen-param {key.strip()} is set by its own flag; use that instead")
    try:
        parsed = json.loads(value)
    except ValueError:
        return key.strip(), value
    return key.strip(), parsed if json.dumps(parsed) == value else value


def run_trajectory(
    traj: Trajectory,
    client: ImageClient,
    args: argparse.Namespace,
    out: Path,
) -> list[dict[str, Any]]:
    """Run one trajectory's steps in order, handing each output to the next."""
    deadline = getattr(args, "deadline", None)
    if deadline and time.perf_counter() > deadline:
        return []
    produced: dict[int, Path] = {}
    rows: list[dict[str, Any]] = []
    for position, step in enumerate(traj.steps, 1):
        row = run_one(client, args, step, out, produced)
        rows.append(row)
        if row.get("ok"):
            produced[step.meta.get("step", position)] = out / "images" / f"{step.id}.png"
    return rows


def _failed(step: Step, error: str, latency: float) -> dict[str, Any]:
    return {
        "id": step.id,
        "subtype": step.subtype,
        "ok": False,
        "error": error[:300],
        "latency_s": latency,
        "passed": False,
        "meta": step.meta,
    }


def run_one(
    client: ImageClient,
    args: argparse.Namespace,
    step: Step,
    out: Path,
    produced: dict[int, Path] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    src_path = step.meta.get("source_image")
    if not src_path and step.meta.get("source_from_step"):
        prior = (produced or {}).get(step.meta["source_from_step"])
        if prior is None:
            return _failed(step, f"source step {step.meta['source_from_step']} produced nothing", 0.0)
        src_path = str(prior)
    common = {
        "model": args.model,
        "prompt": step.prompt,
        "width": step.width,
        "height": step.height,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "seed": args.image_seed,
        "extra": args.gen_param,
    }
    try:
        if src_path:
            image = client.generate_image_edit(images=Image.open(src_path).convert("RGB"), **common)
        else:
            image = client.generate_text_to_image(**common)
    except Exception as e:  # noqa: BLE001
        return _failed(step, str(e), time.perf_counter() - t0)
    latency = time.perf_counter() - t0
    try:
        save_image(out / "images" / f"{step.id}.png", image)
        digest = image_digest(image)
    except Exception as e:  # noqa: BLE001
        return _failed(step, f"could not save: {e}", latency)
    if src_path and not step.meta.get("source_image"):
        step.meta = {**step.meta, "source_image": src_path}
    try:
        score = SCORERS[step.subtype](image, step)
    except Exception as e:  # noqa: BLE001
        return _failed(step, f"could not score: {e}", latency)
    return {
        "id": step.id,
        "subtype": step.subtype,
        "ok": True,
        "latency_s": latency,
        "passed": score.passed,
        "score": score.to_dict(),
        "digest": digest,
        "meta": step.meta,
    }


def image_digest(image: Image.Image, side: int = 16, levels: int = 8) -> str:
    """Coarse perceptual digest: equal for images that look the same."""
    thumb = np.asarray(image.convert("L").resize((side, side), Image.BILINEAR), dtype=np.uint8)
    return hashlib.sha1((thumb // (256 // levels)).tobytes()).hexdigest()[:16]


def pctl(xs: list[float], p: float) -> float | None:
    """Percentile, as the diffusion serving benchmark reports them."""
    if not xs:
        return None
    return round(float(np.percentile(xs, p * 100)), 2)


def prompt_sensitivity(ok_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Does the model answer distinct prompts with distinct images?"""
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


def blame(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per check: images it rejected, and trajectories it cost."""
    ok = [r for r in results if r.get("ok")]
    if not ok:
        return {}
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in ok:
        task = r.get("meta", {}).get("task")
        if task:
            by_task.setdefault(str(task), []).append(r)
    lost = {t for t, calls in by_task.items() if not all(c["passed"] for c in calls)}

    out: dict[str, dict[str, Any]] = {}
    names = {k for r in ok for k in (r["score"].get("checks") or {})}
    for name in names:
        rejected = [r for r in ok if (r["score"].get("checks") or {}).get(name) is False]
        if not rejected:
            continue
        cost = {t for t in lost if any((c["score"].get("checks") or {}).get(name) is False for c in by_task[t])}
        out[name] = {
            "images": round(len(rejected) / len(ok), 4),
            "trajectories_lost": len(cost) if by_task else None,
        }
    return dict(sorted(out.items(), key=lambda kv: (-(kv[1]["trajectories_lost"] or 0), -kv[1]["images"])))


MAX_VALUES = 8


def _labels(metas: Any) -> list[str]:
    return sorted({k for m in metas for k, v in m.items() if isinstance(v, str)} - dataset.PATHS - {"task"})


def _splits(values: Any, items: int) -> bool:
    """Enough distinct values to compare, few enough to read, and at least one repeated."""
    return 2 <= len(values) <= min(MAX_VALUES, items - 1)


def _per_task(groups: dict[str, list[dict[str, Any]]], key: str) -> dict[str, str]:
    """Each task's value of ``key``, for tasks whose steps all agree on one string."""
    out = {}
    for task, metas in groups.items():
        values = {m.get(key) for m in metas}
        if len(values) == 1 and isinstance(value := next(iter(values)), str):
            out[task] = value
    return out


def dimension_preview(runs: list[Trajectory]) -> dict[str, str]:
    """Which of a team's own fields will become report dimensions, and why not."""
    metas = [s.meta for t in runs for s in t.steps]
    groups = {t.task: [s.meta for s in t.steps] for t in runs}
    verdict: dict[str, str] = {}
    if any(isinstance(m.get("task"), str) for m in metas):
        verdict["task"] = "no: names the trajectory rather than grouping it"
    for key in _labels(metas):
        per_image = {m[key] for m in metas if isinstance(m.get(key), str)}
        per_task = _per_task(groups, key)
        images_ok = _splits(per_image, len(metas))
        tasks_ok = _splits(set(per_task.values()), len(per_task))
        if images_ok and tasks_ok:
            verdict[key] = f"yes: {len(set(per_task.values()))} values across {len(per_task)} trajectories"
        elif len(per_image) < 2:
            verdict[key] = f"no: every step left is {next(iter(per_image), '')!r}, so there is nothing to compare"
        elif len(per_image) > MAX_VALUES:
            verdict[key] = f"no: {len(per_image)} values, too many to read"
        elif images_ok and any(len({m.get(key) for m in g} - {None}) > 1 for g in groups.values()):
            verdict[key] = "images only: it varies within a task, so delivery cannot be split by it"
        elif images_ok:
            verdict[key] = (
                f"images only: {len(per_task)} of {len(groups)} trajectories carry it throughout, "
                "too few to split delivery by it"
            )
        else:
            verdict[key] = f"no: {len(per_image)} values over {len(metas)} steps identifies them rather than grouping"
    return dict(sorted(verdict.items()))


def format_report(summary: dict[str, Any], out: Path) -> str:
    """The report, in the terminal."""
    lines: list[str] = []
    w = lines.append
    at = summary.get("agent_tasks")
    bar = "─" * 62
    w(bar)
    w(f"  {summary['model']}  ·  {summary['num_inference_steps']} steps  ·  concurrency {summary['concurrency']}")
    if summary.get("gen_param"):
        w("  " + "  ".join(f"{k}={v}" for k, v in sorted(summary["gen_param"].items())))
    w(bar)

    if at and not at.get("tasks"):
        w(f"  AGENT TASKS   none fully scorable ({at.get('partial_tasks', 0)} partly scorable, left out)")
        w("")
    elif at:
        lo, hi = at["task_success_95ci"]
        rate, n = at["task_success_rate"], at["tasks"]
        per = at["images_per_task"]
        w(f"  AGENT TASKS   {rate:>6.1%} delivered   [{lo:.0%}–{hi:.0%}]   {n} trajectories")
        w(f"                median {per['median']} images each, longest {per['max']}")
        if at.get("partial_tasks"):
            w(f"                {at['partial_tasks']} more only partly scorable, left out")
        for key, values in (at.get("success_by") or {}).items():
            w("")
            w(f"  trajectories delivered by {key}")
            for value, cell in sorted(values.items(), key=lambda kv: -kv[1]["rate"]):
                w(f"      {value[:20]:<20} {cell['rate']:>5.0%}   of {cell['trajectories']}")
        w("")
    verdict = "images" if at else "IMAGES"
    w(f"  {verdict:<13} {summary['pass_rate']:>6.1%} accepted")
    for sub, s in summary["subtypes"].items():
        if len(summary["subtypes"]) > 1:
            w(f"      {sub[:20]:<20} {s['pass_rate']:>5.0%}   {s['steps']} steps")
    for sub, s in summary["subtypes"].items():
        if s.get("request_errors"):
            w(f"  errors        {s['request_errors']} of {s['steps']} steps produced no scored image ({sub})")
            w(f"                first: {' '.join(s.get('first_error', '').split())[:120]}")
    lat = summary["latency_s"]
    if lat["p50"] is None:
        w("  latency       n/a (no request produced an image)")
    else:
        w(
            f"  latency       p50 {lat['p50']}s   p90 {lat['p90']}s   p99 {lat['p99']}s"
            f"   (incl. queueing, concurrency {summary['concurrency']})"
        )
    if summary.get("images_per_minute"):
        w(f"  throughput    {summary['images_per_minute']} images/min")
    for sub, s in summary["subtypes"].items():
        if s.get("keep_similarity"):
            k = s["keep_similarity"]
            w(f"  preserved     median {k['median']}  p10 {k['p10']}  ({sub}, measured, not gated)")
    if summary.get("cost_per_acceptable_image_usd") is not None:
        w(f"  cost          ${summary['cost_per_acceptable_image_usd']} per accepted image")
    cov = summary.get("dataset_coverage")
    if cov:
        w(f"  coverage      {cov['scored']}/{cov['available']} of the dataset ({cov['fraction']:.0%})")
        if cov["fraction"] < 1:
            w("  !! partial run: compare it only with runs over the same tasks (same --num-steps, no --budget cut)")

    for sub, s in summary["subtypes"].items():
        blamed = s.get("blame") or {}
        if blamed:
            w("")
            w(f"  what failed   ({sub})")
            linked = any(cell["trajectories_lost"] is not None for cell in blamed.values())
            w("      check              images it rejected" + ("   trajectories it cost" if linked else ""))
            for name, cell in list(blamed.items())[:4]:
                took = cell["trajectories_lost"]
                w(f"      {name:<18} {cell['images']:>14.0%}" + (f"   {took:>14}" if linked else ""))
        for dim, vals in s.get("pass_rate_by", {}).items():
            w("")
            w(f"  images by {dim}")
            for val, rate in sorted(vals.items(), key=lambda kv: kv[1]):
                w(f"      {val:<18} {rate:>5.0%} accepted")

    if at and at.get("first_failing_step"):
        w("")
        w("  tasks broke first at")
        w("      " + "   ".join(f"step {k}: {v}" for k, v in list(at["first_failing_step"].items())[:6]))

    for sub, s in summary["subtypes"].items():
        ps = s["prompt_sensitivity"]
        if ps.get("degenerate"):
            w("")
            w(f"  !! {sub}: {ps['distinct_images']} distinct images for {ps['images']} prompts.")
            w("     The model is not answering the prompt; this rate means nothing.")
    w("")
    w("  note          structural checks only: they say an image is usable of its")
    w("                kind, not that it is the image the request described")
    w("")
    w(f"  {out}")
    w(bar)
    return "\n".join(lines)


def tasks(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Did the agent's whole task succeed, not how many of its images scored well."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        task = r.get("meta", {}).get("task")
        if task:
            grouped.setdefault(str(task), []).append(r)
    if not grouped:
        return None
    expected = {t: int(n) for t, n in ((k, v[0]["meta"].get("task_steps") or 0) for k, v in grouped.items()) if n}
    partial = {t for t, n in expected.items() if len(grouped[t]) < n}
    for t in partial:
        grouped.pop(t, None)
    if not grouped:
        return {"tasks": 0, "partial_tasks": len(partial), "task_success_rate": None}
    sizes = sorted(len(v) for v in grouped.values())
    done = [t for t in grouped.values() if all(r["passed"] for r in t)]
    first_fail = Counter()
    for calls in grouped.values():
        ordered = sorted(calls, key=lambda r: r.get("meta", {}).get("step", 0))
        for i, r in enumerate(ordered, 1):
            if not r["passed"]:
                first_fail[min(i, 10)] += 1
                break
    return {
        "tasks": len(grouped),
        "partial_tasks": len(partial),
        "task_success_rate": round(len(done) / len(grouped), 4),
        "task_success_95ci": wilson(len(done), len(grouped)),
        "images_per_task": {"median": sizes[len(sizes) // 2], "max": sizes[-1]},
        "first_failing_step": dict(sorted(first_fail.items())),
        "success_by": delivery_by(grouped),
    }


def delivery_by(grouped: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Delivery rate split by each dimension the trajectories carry."""
    groups = {t: [r["meta"] for r in rows] for t, rows in grouped.items()}
    out: dict[str, dict[str, Any]] = {}
    for key in _labels(m for metas in groups.values() for m in metas):
        per_task = _per_task(groups, key)
        values = sorted(set(per_task.values()))
        if not _splits(values, len(per_task)):
            continue
        out[key] = {}
        for value in values:
            members = [t for t, v in per_task.items() if v == value]
            delivered = sum(all(r["passed"] for r in grouped[t]) for t in members)
            out[key][value] = {"rate": round(delivered / len(members), 4), "trajectories": len(members)}
    return out


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson interval for k of n, kept inside [0, 1] at the extremes."""
    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def breakdowns(ok: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Pass rate split by each dimension the steps actually carry."""
    out: dict[str, dict[str, float]] = {}
    for key in _labels(r["meta"] for r in ok):
        rows = [r for r in ok if isinstance(r["meta"].get(key), str)]
        values = sorted({r["meta"][key] for r in rows})
        if not _splits(values, len(rows)):
            continue
        out[key] = {
            v: round(sum(r["passed"] for r in rows if r["meta"][key] == v) / sum(r["meta"][key] == v for r in rows), 4)
            for v in values
        }
    return out


def _without_home(row: dict[str, Any]) -> dict[str, Any]:
    """The row with the user's home directory in meta paths shown as ``~``, for sharing."""
    home = str(Path.home())
    meta = {k: (v.replace(home, "~", 1) if isinstance(v, str) else v) for k, v in row.get("meta", {}).items()}
    return {**row, "meta": meta}


def _revision() -> str | None:
    """The benchmark's git commit, when run from a checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def summarize(results: list[dict[str, Any]], wall_s: float, args: argparse.Namespace) -> dict[str, Any]:
    by_sub: dict[str, Any] = {}
    for sub in sorted({r["subtype"] for r in results}):
        rs = [r for r in results if r["subtype"] == sub]
        ok = [r for r in rs if r["ok"]]
        checks = Counter()
        for r in ok:
            checks.update(k for k, v in r["score"]["checks"].items() if v)
        passed = sum(r["passed"] for r in rs)
        checks_ok = [r for r in ok if r.get("passed")]
        by_sub[sub] = {
            "steps": len(rs),
            "request_errors": len(rs) - len(ok),
            "pass_rate": round(passed / len(rs), 4),
            "checks_pass_rate": round(len(checks_ok) / max(len(ok), 1), 4),
            "prompt_sensitivity": prompt_sensitivity(ok),
            "check_rates": {k: round(v / max(len(ok), 1), 4) for k, v in sorted(checks.items())},
            "blame": blame(rs),
            "pass_rate_by": breakdowns(ok),
        }
        failed = [r for r in rs if not r["ok"]]
        if failed:
            by_sub[sub]["first_error"] = failed[0].get("error", "")
        keep = [r["score"]["keep_similarity"] for r in ok if r["score"].get("keep_similarity") is not None]
        if keep:
            by_sub[sub]["keep_similarity"] = {"median": pctl(keep, 0.5), "p10": pctl(keep, 0.1), "n": len(keep)}
    lat = [r["latency_s"] for r in results if r["ok"]]
    passed = sum(r["passed"] for r in results)
    hours = wall_s / 3600
    summary = {
        "model": args.model,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "instance_seed": args.seed,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": getattr(args, "guidance_scale", None),
        "image_seed": getattr(args, "image_seed", None),
        "gen_param": dict(getattr(args, "gen_param", {}) or {}),
        "concurrency": args.concurrency,
        "datasets": list(getattr(args, "dataset", []) or []),
        "budget": getattr(args, "budget", None),
        "num_gpus": getattr(args, "num_gpus", None),
        "gpu_hour_price": getattr(args, "gpu_hour_price", None),
        "benchmark_revision": _revision(),
        "subtypes": by_sub,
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
        "images_per_minute": round(len([r for r in results if r["ok"]]) / (wall_s / 60), 2) if wall_s else None,
    }
    if getattr(args, "dataset_size", None):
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
    n = args.num_steps
    ds_trajectories: list[Trajectory] = []
    for spec in args.dataset:
        try:
            ds = dataset.load(spec, n=n, seed=args.seed)
        except ValueError as e:
            print(f"[agentic] {e}", file=sys.stderr)
            return 2
        print(f"[agentic] {ds.describe()}", file=sys.stderr)
        ds_trajectories.extend(ds.trajectories)
    steps = [s for t in ds_trajectories for s in t.steps]
    repeated = [i for i, c in Counter(s.id.lower() for s in steps).items() if c > 1]
    repeated += [t for t, c in Counter(t.task for t in ds_trajectories).items() if c > 1]
    if repeated:
        print(f"[agentic] ids or tasks repeat across --dataset entries ({repeated[0]!r}); make them unique",
              file=sys.stderr)  # fmt: skip
        return 2
    if not steps:
        print("[agentic] nothing scorable in the dataset", file=sys.stderr)
        return 2
    if args.check_dataset:
        shapes = Counter(f"{i.width}x{i.height}" for i in steps)
        print(f"[agentic] shapes: {dict(shapes.most_common(6))}")
        verdict = dimension_preview(ds_trajectories)
        if verdict:
            print("[agentic] your own fields, and whether the report can split by them:")
            for key, why in verdict.items():
                print(f"             {key:<20} {why}")
        else:
            print("[agentic] your own fields: none beyond the reserved keys")
        print(f"[agentic] ready: {len(ds_trajectories)} trajectories, {len(steps)} steps would run")
        return 0
    out = ensure_dir(
        Path(args.output_dir) / f"{args.model.replace('/', '_')}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    )
    write_json(out / "steps.json", {"steps": [_without_home(i.to_dict()) for i in steps]})
    client = ImageClient(args.base_url, api_key=args.api_key, timeout=args.timeout)

    results: list[dict[str, Any]] = []
    args.dataset_size = len(steps)
    t0 = time.perf_counter()
    deadline = t0 + budget_s if budget_s else None
    args.deadline = deadline

    runs = ds_trajectories
    budget_note = f", stopping after {args.budget}" if deadline else ""
    print(
        f"[agentic] {len(runs)} trajectories, {len(steps)} steps{budget_note} "
        f"(a trajectory is delivered only if every step passes)",
        file=sys.stderr,
    )
    verdict = dimension_preview(runs)
    using = [k for k, v in verdict.items() if v.startswith("yes")]
    print(f"[agentic] splitting the report by: {', '.join(using) or 'nothing (no usable labels)'}", file=sys.stderr)
    for key, why in verdict.items():
        if not why.startswith("yes"):
            print(f"[agentic]   not {key}: {why.split(': ', 1)[1]}", file=sys.stderr)

    collected = set()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = [ex.submit(run_trajectory, c, client, args, out) for c in runs]
        for i, f in enumerate(as_completed(futures), 1):
            results.extend(f.result())
            collected.add(f)
            if i % 10 == 0 or i == len(futures):
                left = f", {deadline - time.perf_counter():.0f}s left" if deadline else ""
                print(
                    f"[agentic] {i}/{len(futures)} trajectories, "
                    f"{sum(r['passed'] for r in results)} images passed{left}"
                )
            if deadline and time.perf_counter() > deadline:
                dropped = sum(fut.cancel() for fut in futures)
                if dropped:
                    print(f"[agentic] budget reached, dropped {dropped} not yet started", file=sys.stderr)
                break
    for f in futures:
        if f not in collected and not f.cancelled():
            results.extend(f.result())
    wall = time.perf_counter() - t0

    results.sort(key=lambda r: r["id"])
    write_json(out / "results.json", {"results": [_without_home(r) for r in results]})
    summary = summarize(results, wall, args)
    write_json(out / "summary.json", summary)
    print(format_report(summary, out))
    return 0

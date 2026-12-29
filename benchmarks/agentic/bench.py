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
from benchmarks.agentic.scorers import coloring, photo_edit
from benchmarks.agentic.steps import SUBTYPES, Step, Trajectory

# category -> (image, Step) -> a score exposing .passed, .checks and the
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
    p.add_argument(
        "--num-steps",
        type=int,
        default=100,
        help="Image steps to run, per sub-type (default 100). Trajectories are taken whole, so this may overshoot.",
    )
    p.add_argument("--smoke", action="store_true", help="10 steps per sub-type, for CI.")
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
    p.add_argument("--concurrency", type=int, default=4, help="Requests in flight (default 4).")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--gpu-hour-price", type=float, default=None, help="USD per GPU-hour, for cost per image.")
    p.add_argument("--num-gpus", type=int, default=1, help="GPUs behind the endpoint, for cost per image.")
    p.add_argument("--output-dir", default="outputs/agentic_bench")
    args = p.parse_args(argv)
    args.gen_param = dict(_split_param(item, p) for item in args.gen_param)
    return args


def _split_param(item: str, parser: argparse.ArgumentParser) -> tuple[str, str]:
    key, sep, value = item.partition("=")
    if not sep or not key.strip():
        parser.error(f"--gen-param expects KEY=VALUE, got {item!r}")
    return key.strip(), value


def run_trajectory(
    traj: Trajectory,
    client: VllmOmniImageClient,
    args: argparse.Namespace,
    out: Path,
) -> list[dict[str, Any]]:
    """Run one trajectory's steps in order, handing each output to the next.

    ``produced`` is how a step reaches an earlier one's image. Carrying it
    here rather than rebuilding a filename lets a dataset name its steps
    anything: the earlier code derived sibling ids by splitting on the last
    ``-``, so an id not ending in ``-<step>`` quietly looked for a file nobody
    had written and was reported as the model producing nothing — a failure
    pointing at the wrong culprit.
    """
    produced: dict[int, Path] = {}
    rows: list[dict[str, Any]] = []
    for position, step in enumerate(traj.steps, 1):
        row = run_one(client, args, step, out, produced)
        rows.append(row)
        if row.get("ok"):
            produced[step.meta.get("step", position)] = out / "images" / f"{step.id}.png"
    return rows


def run_one(
    client: VllmOmniImageClient,
    args: argparse.Namespace,
    step: Step,
    out: Path,
    produced: dict[int, Path] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    # An instance carrying a source image is an edit: it goes to the edit API
    # and its scorer compares against that image.
    src_path = step.meta.get("source_image")
    if not src_path and step.meta.get("source_from_step"):
        # This step edits what an earlier step in the same trajectory produced.
        prior = (produced or {}).get(step.meta["source_from_step"])
        if prior is None:
            return {
                "id": step.id,
                "subtype": step.subtype,
                "ok": False,
                # The earlier step failed, so this one never had an input. That
                # is a trajectory outcome, not a model failure.
                "error": f"source step {step.meta['source_from_step']} produced nothing",
                "latency_s": 0.0,
                "passed": False,
                "meta": step.meta,
            }
        src_path = str(prior)
    source = Image.open(src_path).convert("RGB") if src_path else None
    try:
        if source is not None:
            image = client.generate_image_edit(
                model=args.model,
                prompt=step.prompt,
                images=source,
                width=step.width,
                height=step.height,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                seed=args.image_seed,
                extra=args.gen_param,
            )
        else:
            image = client.generate_text_to_image(
                model=args.model,
                prompt=step.prompt,
                width=step.width,
                height=step.height,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                seed=args.image_seed,
                extra=args.gen_param,
            )
    except Exception as e:  # noqa: BLE001 -- a failed request is a scored outcome, not a crash
        return {
            "id": step.id,
            "subtype": step.subtype,
            "ok": False,
            "error": str(e)[:300],
            "latency_s": time.perf_counter() - t0,
            "passed": False,
            # Carried even here. Without it the row has no task, so its
            # trajectory looks short, is classified partly scorable, and is
            # dropped from both sides of the delivery rate -- a run whose
            # every second trajectory hit a server error would report 100%
            # delivered.
            "meta": step.meta,
        }
    latency = time.perf_counter() - t0
    save_image(out / "images" / f"{step.id}.png", image)
    if src_path and not step.meta.get("source_image"):
        # Resolved above from an earlier step's output. Record it so the scorer
        # compares against the image this edit was actually given, and so the
        # result says which one that was.
        step.meta = {**step.meta, "source_image": src_path}
    score = SCORERS[step.subtype](image, step)
    row: dict[str, Any] = {
        "id": step.id,
        "subtype": step.subtype,
        "ok": True,
        "latency_s": latency,
        "checks_passed": score.passed,
        "score": score.to_dict(),
        "digest": image_digest(image),
        "meta": step.meta,
    }
    row["passed"] = acceptance(row)
    return row


def acceptance(row: dict[str, Any]) -> bool:
    """Accepted = the image is a usable artefact of its kind.

    These checks ask whether an image is well formed and changed what it was
    told to change. They cannot ask whether the change is the *right* one — a
    model answering every prompt with the same tidy grid passes them — so the
    rate here is an upper bound, and the report says so.
    """
    return bool(row.get("ok") and row.get("checks_passed"))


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


def blame(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per check: images it rejected, and trajectories it cost.

    The report had the two halves and no bridge between them. It said 14% of
    images failed and 33% of tasks did not arrive, and left the reader to
    guess which check was responsible for the gap -- which is the only
    question a rate like that leads to. A check can reject few images and
    still sink most trajectories, if it rejects one image in each.

    ``trajectories_lost`` is None when the results carry no task links: every
    image then stands alone, and a count of 0 would read as "cost nothing".
    """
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


def dimension_preview(runs: list[Trajectory], max_values: int = 8) -> dict[str, str]:
    """Which of a team's own fields will become report dimensions, and why not.

    ``--check-dataset`` used to list every string field in ``meta``, which is
    not the question anyone was asking: of four fields listed for one real
    export, one became a dimension. A field is reported here under the same
    rules the report applies, so what it promises is what arrives.
    """
    steps = [s for t in runs for s in t.steps]
    verdict: dict[str, str] = {}
    keys = {k for s in steps for k, v in s.meta.items() if isinstance(v, str)} - dataset.PATHS
    for key in sorted(keys):
        if key == "task":
            verdict[key] = "no: names the trajectory rather than grouping it"
            continue
        per_image = {s.meta[key] for s in steps if isinstance(s.meta.get(key), str)}
        uniform = {
            t.task: next(iter(vals))
            for t in runs
            if len(vals := {s.meta.get(key) for s in t.steps}) == 1 and isinstance(next(iter(vals)), str)
        }
        per_task = set(uniform.values())
        images_ok = 2 <= len(per_image) <= min(max_values, len(steps) - 1)
        tasks_ok = 2 <= len(per_task) <= min(max_values, max(len(uniform) - 1, 0))
        if images_ok and tasks_ok:
            verdict[key] = f"yes: {len(per_task)} values across {len(uniform)} trajectories"
        elif len(per_image) < 2:
            # Named, because the file may well carry several values and have
            # been reduced to one by the categories this run cannot score. A
            # team reading "one value only" of a field it knows it varied has
            # to go and find out which.
            only = next(iter(per_image), "")
            verdict[key] = f"no: every step left is {only!r}, so there is nothing to compare"
        elif len(per_image) > max_values:
            verdict[key] = f"no: {len(per_image)} values, too many to read"
        elif not tasks_ok and images_ok:
            verdict[key] = (
                f"images only: {len(per_task)} values across {len(uniform)} whole trajectories, "
                "so delivery cannot be split by it"
            )
        else:
            verdict[key] = f"no: {len(per_image)} values over {len(steps)} steps identifies them rather than grouping"
    return verdict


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
    if summary.get("gen_param"):
        w("  " + "  ".join(f"{k}={v}" for k, v in sorted(summary["gen_param"].items())))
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
        # Delivery split the way image acceptance already was: one overall rate
        # cannot say which kind of task the model is fit for.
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
    lat = summary["latency_s"]
    # Latency is per request as a client sees it, so it includes queueing
    # behind the other requests in flight; throughput is what the server does.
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
            # A slow model reaches fewer tasks inside the same budget, so two
            # runs with different coverage were measured on different tasks.
            w("  !! partial run: compare it only with runs over the same tasks (same --num-steps, no --budget cut)")

    for sub, s in summary["subtypes"].items():
        # Failure rates, not pass rates. The heading said "what failed" over a
        # column of pass rates, so the best-behaved check read as the worst:
        # ink_amount at 99% looked like the leading cause of failure when it
        # had rejected one image out of 169.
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
            if dim == "task":
                continue
            w("")
            # Named apart from the delivery split above, which carries the same
            # dimension over a different unit -- trajectories there, images
            # here. Two sections both headed "by tier" invited reading one as
            # the other.
            w(f"  images by {dim}")
            for val, rate in sorted(vals.items(), key=lambda kv: kv[1]):
                w(f"      {val:<18} {rate:>5.0%} accepted")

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
    w("")
    w("  note          structural checks only: they say an image is usable of its")
    w("                kind, not that it is the image the request described")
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
        "success_by": delivery_by(grouped),
    }


def delivery_by(grouped: dict[str, list[dict[str, Any]]], max_values: int = 8) -> dict[str, dict[str, Any]]:
    """Delivery rate split by each dimension the trajectories carry.

    Delivery is the headline, so it needs the same splits image acceptance
    already had: one overall number cannot say which kind of task a model is
    fit for. A model can deliver two thirds of one kind and none of another
    and still read as "60% delivered".

    A dimension belongs to a trajectory only when every one of its steps
    agrees on the value. A trajectory that mixes two kinds has no single kind,
    and guessing from its first step would file a mixed book under whatever
    page happened to be first.
    """
    out: dict[str, dict[str, Any]] = {}
    keys = {k for calls in grouped.values() for r in calls for k, v in r["meta"].items() if isinstance(v, str)}
    for key in sorted(keys - {"task"} - dataset.PATHS):
        uniform: dict[str, str] = {}
        for task, calls in grouped.items():
            values = {r["meta"].get(key) for r in calls}
            if len(values) == 1 and isinstance(next(iter(values)), str):
                uniform[task] = next(iter(values))
        values = sorted(set(uniform.values()))
        if not 2 <= len(values) <= min(max_values, max(len(uniform) - 1, 0)):
            continue
        out[key] = {}
        for value in values:
            members = [t for t, v in uniform.items() if v == value]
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


def breakdowns(ok: list[dict[str, Any]], max_values: int = 8) -> dict[str, dict[str, float]]:
    """Pass rate split by each dimension the steps actually carry.

    Read from ``meta`` rather than named here, so a new category gets its own
    breakdowns for free and none of them has to be a field on ``Step``. A
    key needs at least two values to be a split at all, and at least one value
    has to repeat: a key with a distinct value on every row identifies the row
    rather than grouping it, which is how an id in ``meta`` stays out of the
    report.
    """
    out: dict[str, dict[str, float]] = {}
    keys = {k for r in ok for k, v in r["meta"].items() if isinstance(v, str)} - dataset.PATHS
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
        checks_ok = [r for r in ok if r.get("checks_passed")]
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
        # Content consistency: measured beside the verdict, never part of it.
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
        # Also apparatus: run a model at non-default settings and the number
        # belongs to those settings, not to the model.
        "gen_param": dict(getattr(args, "gen_param", {}) or {}),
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
        "images_per_minute": round(len([r for r in results if r["ok"]]) / (wall_s / 60), 2) if wall_s else None,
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
    n = 10 if args.smoke else args.num_steps
    ds_trajectories: list[Trajectory] = []
    for spec in args.dataset:
        ds = dataset.load(spec, n=n, seed=args.seed)
        print(f"[agentic] {ds.describe()}", file=sys.stderr)
        ds_trajectories.extend(ds.trajectories)
    steps = [s for t in ds_trajectories for s in t.steps]
    if not steps:
        print("[agentic] nothing scorable in the dataset", file=sys.stderr)
        return 2
    if args.check_dataset:
        # Everything a team needs to see before committing GPU time: what the
        # requests resolved to, and which dimensions their own fields will
        # produce in the report.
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
    write_json(out / "steps.json", {"steps": [i.to_dict() for i in steps]})
    client = VllmOmniImageClient(args.base_url, api_key=args.api_key, timeout=args.timeout)

    results: list[dict[str, Any]] = []
    args.dataset_size = len(steps)
    t0 = time.perf_counter()
    deadline = t0 + budget_s if budget_s else None

    # No up-front trimming: the dataset is already a balanced sample shuffled
    # whole trajectory by whole trajectory, so whatever prefix the deadline
    # allows is itself balanced. Estimating a size first needed a rate, and the
    # only moment to measure one is before the server has warmed up — that
    # measured 3 images/min for a model that steadily serves far more, and
    # spent a 20-minute budget on 85% of the data. Running until the clock runs
    # out uses the whole budget and needs no estimate at all.
    runs = ds_trajectories
    steps = sum(len(c) for c in runs)
    budget_note = f", stopping after {args.budget}" if deadline else ""
    print(
        f"[agentic] {len(runs)} trajectories, {steps} steps{budget_note} "
        f"(a trajectory is delivered only if every step passes)",
        file=sys.stderr,
    )
    # Said on every run, not only under --check-dataset. A team that labelled
    # its export and then cannot find the label in the report has to guess
    # whether the label was wrong or the benchmark ignored it.
    verdict = dimension_preview(runs)
    using = [k for k, v in verdict.items() if v.startswith("yes")]
    print(f"[agentic] splitting the report by: {', '.join(using) or 'nothing (no usable labels)'}", file=sys.stderr)
    for key, why in verdict.items():
        if not why.startswith("yes"):
            print(f"[agentic]   not {key}: {why.split(': ', 1)[1]}", file=sys.stderr)

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = [ex.submit(run_trajectory, c, client, args, out) for c in runs]
        for i, f in enumerate(as_completed(futures), 1):
            results.extend(f.result())
            if i % 10 == 0 or i == len(futures):
                # The remaining time is the number a person watching actually
                # needs: it says whether the budget will cover the dataset
                # while there is still time to change the run.
                left = f", {deadline - time.perf_counter():.0f}s left" if deadline else ""
                print(
                    f"[agentic] {i}/{len(futures)} trajectories, "
                    f"{sum(r['passed'] for r in results)} images passed{left}"
                )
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

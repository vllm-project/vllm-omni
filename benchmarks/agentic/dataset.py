# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Where the requests come from.

This benchmark owns a format and a loader, not a corpus. The built-in sets
under ``steps.py`` are reference samples — enough to exercise a scorer and
to compare two models on something — but the requests that decide anything are
the ones a team already serves. Those stay with the team: a file is read where
it sits and is never copied into this repository, a report, or anywhere but the
endpoint the user named.

Two sources, one entry point::

    load("coloring_page")        # built-in reference sample
    load("./my_requests.jsonl")  # a team's own exported requests

A JSONL file is one object per line::

    {"id": "req-001", "category": "coloring_page",
     "prompt": "Black and white coloring page of ...", "aspect_ratio": "3:4"}

``id``, ``category`` and ``prompt`` are required. Give the shape as
``aspect_ratio`` ("3:4"), as ``size`` ("896x1152"), or leave it out for square.
Anything else in the object is carried through in ``meta``, where a scorer can
read it and the report groups by it — so a team's own dimensions (campaign,
language, source system) show up in the breakdown without touching this file.

``category`` picks the scorer, which is why it is required: guessing one would
score an image against the wrong contract.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from benchmarks.agentic.steps import SUBTYPES, Step, Trajectory  # noqa: F401  (SUBTYPES: built-in sample names)

DEFAULT_SIZE = (1024, 1024)
MEGAPIXELS = 1.05  # what diffusion models are generally tuned for
MULTIPLE = 64  # most of them require it, and all of them tolerate it
RESERVED = {
    "id",
    "category",
    "prompt",
    "size",
    "aspect_ratio",
    "task",
    "step",
    "task_steps",
    "source_image",
    "source_from_step",
    "keep_mask",
}
# String fields in meta that are file paths, never labels to group a report by.
PATHS = {"source_image", "keep_mask"}


def group(steps: list[Step]) -> list[Trajectory]:
    """One trajectory per task, its steps in order.

    A file stores one step per line because that is a convenient shape for a
    file, not because a step is the unit of anything. Grouping here rather
    than in the runner keeps that storage detail out of the rest: everything
    downstream — sampling, the budget, the worker pool, the report — already
    treats the task as indivisible.
    """
    by_task: dict[str, list[Step]] = {}
    for step in steps:
        by_task.setdefault(str(step.meta.get("task") or step.id), []).append(step)
    return [
        Trajectory(task=task, steps=sorted(calls, key=lambda s: s.meta.get("step", 0)))
        for task, calls in by_task.items()
    ]


@dataclass
class Dataset:
    trajectories: list[Trajectory]
    source: str
    skipped: dict[str, int] = field(default_factory=dict)

    @property
    def steps(self) -> list[Step]:
        return [s for t in self.trajectories for s in t.steps]

    def describe(self) -> str:
        categories = sorted({s.subtype for s in self.steps})
        out = (
            f"{len(self.trajectories)} trajectories, {len(self.steps)} steps "
            f"from {self.source}, categories: {', '.join(categories) or 'none'}"
        )
        if self.skipped:
            out += "; skipped " + ", ".join(f"{n} {why}" for why, n in sorted(self.skipped.items()))
        return out


def sample(trajectories: list[Trajectory], n: int, seed: int = 0) -> list[Trajectory]:
    """Trajectories adding up to about ``n`` steps, balanced across dimensions.

    Three properties, all of which a budget depends on:

    * **Whole.** A trajectory is taken entirely or not at all, so the count
      may overshoot ``n``. Half a coloring book scores nothing: its pages only
      mean something together.
    * **Balanced.** Strata are the combinations of whatever string fields the
      first step carries, so a dataset that is 80% one plan and 20% another is
      not sampled down to only the common one. Taking the first n instead
      would measure whatever happens to sort first.
    * **Shuffled afterwards, deterministically.** A run that stops at a
      deadline keeps a prefix of this order, and a prefix of a shuffled
      balanced sample is still balanced. Without the shuffle, a truncated run
      would report whichever stratum came first.

    Same trajectories and seed give the same sample, so two models are
    compared on the same requests.
    """
    total = sum(len(t) for t in trajectories)
    if n >= total:
        picked = list(trajectories)
    else:
        strata: dict[tuple, list[Trajectory]] = {}
        for traj in trajectories:
            head = traj.steps[0]
            key = (
                head.subtype,
                *(v for k, v in sorted(head.meta.items()) if isinstance(v, str) and k != "task" and k not in PATHS),
            )
            strata.setdefault(key, []).append(traj)
        rng = random.Random(seed)
        for members in strata.values():
            rng.shuffle(members)
        picked, taken = [], 0
        order = sorted(strata, key=lambda k: (-len(strata[k]), k))
        while taken < n:
            took = False
            for key in order:
                if not strata[key]:
                    continue
                traj = strata[key].pop()
                picked.append(traj)
                taken += len(traj)
                took = True
                if taken >= n:
                    break
            if not took:
                break
    # Shuffled whole, so a run cut short at a deadline loses whole trajectories
    # rather than page 14 of a book whose first thirteen pages it already paid
    # for.
    picked = list(picked)
    random.Random(seed).shuffle(picked)
    return picked


def load(spec: str, n: int = 100, seed: int = 0) -> Dataset:
    """A built-in sample by name, or a team's own requests by path.

    ``n`` applies to both.
    """
    if spec in SUBTYPES:
        built_in = group(SUBTYPES[spec](n=n, seed=seed))
        return Dataset(trajectories=built_in, source=f"built-in sample '{spec}'")
    path = Path(spec)
    if not path.exists():
        raise ValueError(f"no built-in dataset '{spec}' and no file at that path. Built-ins: {sorted(SUBTYPES)}")
    ds = from_jsonl(path)
    ds.trajectories = sample(ds.trajectories, n, seed=seed)
    return ds


def shape_of(record: dict) -> tuple[int, int, float]:
    """Width, height, and the aspect the request asked for.

    The aspect comes from the request, not from the size we pick for it, so a
    ratio with no exact servable size is still scored against what was wanted
    rather than against our rounding.
    """
    size = record.get("size")
    if isinstance(size, str) and "x" in size.lower():
        try:
            w, h = (int(v) for v in size.lower().split("x", 1))
            if w > 0 and h > 0:
                return w, h, w / h
        except ValueError:
            pass
    ratio = record.get("aspect_ratio")
    if isinstance(ratio, str) and ":" in ratio:
        try:
            a, b = (float(v) for v in ratio.split(":", 1))
            if a > 0 and b > 0:
                w, h = size_for_ratio(a / b)
                return w, h, a / b
        except ValueError:
            pass
    w, h = DEFAULT_SIZE
    return w, h, w / h


def size_for_ratio(target: float, megapixels: float = MEGAPIXELS) -> tuple[int, int]:
    """The servable size closest in ratio to what was asked for.

    Computed rather than looked up, because a table of "near enough" sizes
    drifts from its ratios (896x1152 is 0.778, not 3:4). The search is over
    candidate widths, keeping area near a megapixel.
    """
    area = megapixels * 1_000_000
    best, best_err = DEFAULT_SIZE, float("inf")
    for w in range(MULTIPLE * 4, 2049, MULTIPLE):
        h = max(MULTIPLE, round(w / target / MULTIPLE) * MULTIPLE)
        err = abs(w / h - target) / target
        # Among sizes that match the ratio equally well, prefer the one whose
        # area is nearest the target, so a request does not silently get a
        # 4 MP image because it happened to divide evenly.
        score = (round(err, 4), abs(w * h - area))
        if score < (round(best_err, 4), abs(best[0] * best[1] - area)):
            best, best_err = (w, h), err
    return best


def _resolve(dataset_file: Path, value: str) -> Path:
    """A path from a record, relative to the dataset file unless absolute."""
    p = Path(value)
    return p if p.is_absolute() else dataset_file.parent / p


def from_jsonl(path: Path, known: set[str] | None = None) -> Dataset:
    """Read a team's exported requests. Unusable lines are counted, never guessed at.

    What can be imported is decided by what can be scored, which the caller
    passes in (default: every registered scorer).
    """
    from benchmarks.agentic.bench import SCORERS

    if known is None:
        known = set(SCORERS)
    skipped: dict[str, int] = {}
    steps: list[Step] = []
    seen: set[str] = set()

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                skip("unparsable lines")
                continue
            if not isinstance(rec, dict):
                skip("not an object")
                continue
            prompt = rec.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                skip("no prompt")
                continue
            category = rec.get("category")
            if not isinstance(category, str) or category not in known:
                # The category picks the scorer. Guessing one would score the
                # image against a contract nobody asked for.
                skip(f"no scorer for category {category!r}")
                continue
            # A file the run would open later is checked now, so a wrong path
            # is a counted skip here rather than a crash halfway through.
            missing = [
                key for key in ("source_image", "keep_mask") if rec.get(key) and not _resolve(path, rec[key]).exists()
            ]
            if missing:
                skip(f"{missing[0]} not found")
                continue
            # A scorer that compares against the edited image declares it needs one.
            if getattr(SCORERS.get(category), "needs_source", False) and not (
                rec.get("source_image") or rec.get("source_from_step")
            ):
                skip(f"{category} without source_image or source_from_step")
                continue
            rid = str(rec.get("id") or f"line-{lineno}")
            if rid in seen:
                skip("duplicate id")
                continue
            seen.add(rid)
            w, h, aspect = shape_of(rec)
            meta = {k: v for k, v in rec.items() if k not in RESERVED}
            # An agent making several calls toward one deliverable is one task.
            # Keeping that link is what lets the report say whether the book was
            # finished, not just how many of its pages scored well.
            if rec.get("task"):
                meta["task"] = str(rec["task"])
                meta["step"] = int(rec.get("step") or 0)
                # How many calls the trajectory made in all, including any this
                # run cannot score. Without it a task that lost a step to a
                # missing scorer would be reported as if it had been measured
                # whole, which is the one way trajectory results can flatter a
                # model: the dropped step might be the one that broke it.
                if rec.get("task_steps"):
                    meta["task_steps"] = int(rec["task_steps"])
            # An edit needs the image it edits. The path is resolved relative to
            # the dataset file, so an export and its images move together and
            # neither is copied into this repository.
            if rec.get("source_image"):
                meta["source_image"] = str(_resolve(path, rec["source_image"]))
            elif rec.get("source_from_step"):
                # An agent refining its own output: the source does not exist
                # until the earlier step has run, so the runner resolves it.
                meta["source_from_step"] = int(rec["source_from_step"])
            if rec.get("keep_mask"):
                meta["keep_mask"] = str(_resolve(path, rec["keep_mask"]))
            steps.append(
                Step(
                    id=rid,
                    subtype=category,
                    prompt=prompt.strip(),
                    width=w,
                    height=h,
                    target_aspect=aspect,
                    # Everything the team added travels with the request: a
                    # scorer can read it, and the report groups by it.
                    meta=meta,
                )
            )
    return Dataset(trajectories=group(steps), source=str(path), skipped=skipped)

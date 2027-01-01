# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Where the requests come from."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from benchmarks.agentic.scorers import SCORERS
from benchmarks.agentic.steps import SUBTYPES, Step, Trajectory

DEFAULT_SIZE = (1024, 1024)
MEGAPIXELS = 1.05
MULTIPLE = 64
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
ID_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
PATHS = {"source_image", "keep_mask"}


def group(steps: list[Step]) -> list[Trajectory]:
    """One trajectory per task, its steps in order."""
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
    total_steps: int | None = None

    @property
    def steps(self) -> list[Step]:
        return [s for t in self.trajectories for s in t.steps]

    def describe(self) -> str:
        categories = sorted({s.subtype for s in self.steps})
        out = (
            f"{len(self.trajectories)} trajectories, {len(self.steps)} steps "
            f"from {self.source}, categories: {', '.join(categories) or 'none'}"
        )
        if self.total_steps and self.total_steps > len(self.steps):
            out += f" (sampled from {self.total_steps}; pass a larger --num-steps for more)"
        if self.skipped:
            out += "; skipped " + ", ".join(f"{n} {why}" for why, n in sorted(self.skipped.items()))
        return out


def sample(trajectories: list[Trajectory], n: int, seed: int = 0) -> list[Trajectory]:
    """Trajectories adding up to about ``n`` steps, balanced across dimensions."""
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
    random.Random(seed).shuffle(picked)
    return picked


def load(spec: str, n: int | None = None, seed: int = 0) -> Dataset:
    """A built-in sample by name (``n`` steps, default 100), or a team's own requests by path (all, or ``n``)."""
    if spec in SUBTYPES:
        built_in = group(SUBTYPES[spec](n=n or 100, seed=seed))
        return Dataset(trajectories=built_in, source=f"built-in sample '{spec}'")
    path = Path(spec)
    if not path.exists():
        raise ValueError(f"no built-in dataset '{spec}' and no file at that path. Built-ins: {sorted(SUBTYPES)}")
    ds = from_jsonl(path)
    ds.total_steps = len(ds.steps)
    ds.trajectories = sample(ds.trajectories, n or ds.total_steps, seed=seed)
    return ds


def shape_of(record: dict) -> tuple[int, int, float]:
    """Width, height, and the aspect the request asked for."""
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
    """The servable size closest in ratio to what was asked for."""
    area = megapixels * 1_000_000
    best, best_err = DEFAULT_SIZE, float("inf")
    for w in range(MULTIPLE * 4, 2049, MULTIPLE):
        h = max(MULTIPLE, round(w / target / MULTIPLE) * MULTIPLE)
        err = abs(w / h - target) / target
        score = (round(err, 4), abs(w * h - area))
        if score < (round(best_err, 4), abs(best[0] * best[1] - area)):
            best, best_err = (w, h), err
    return best


def _is_box(box: object) -> bool:
    if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
        return False
    left, top, right, bottom = box
    return 0 <= left < right <= 1 and 0 <= top < bottom <= 1


def _integer(value: object) -> int:
    """A whole number as written; 1.9 and true are not steps."""
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError(f"not an integer: {value!r}")
    return int(value)


def _resolve(dataset_file: Path, value: str) -> Path:
    """A path from a record, relative to the dataset file unless absolute."""
    p = Path(value)
    return p if p.is_absolute() else dataset_file.parent / p


def from_jsonl(path: Path) -> Dataset:
    """Read a team's exported requests. Unusable lines are counted, never guessed at."""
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
            if not isinstance(category, str) or category not in SCORERS:
                skip(f"no scorer for category {category!r}")
                continue
            box = rec.get("keep_box")
            if box is not None and not _is_box(box):
                skip("keep_box is not [left, top, right, bottom] within 0-1")
                continue
            bad_type = [key for key in ("source_image", "keep_mask") if rec.get(key) and not isinstance(rec[key], str)]
            if bad_type:
                skip(f"{bad_type[0]} is not a path")
                continue
            missing = [
                key for key in ("source_image", "keep_mask") if rec.get(key) and not _resolve(path, rec[key]).exists()
            ]
            if missing:
                skip(f"{missing[0]} not found")
                continue
            if getattr(SCORERS.get(category), "needs_source", False) and not (
                rec.get("source_image") or rec.get("source_from_step")
            ):
                skip(f"{category} without source_image or source_from_step")
                continue
            rid = str(rec.get("id") or f"line-{lineno}")
            if not (len(rid) <= 128 and rid[0].isalnum() and set(rid) <= ID_CHARS):
                skip("id is not a safe file name")
                continue
            if rid.lower() in seen:
                skip("duplicate id")
                continue
            seen.add(rid.lower())
            try:
                numbers = {k: _integer(rec[k]) for k in ("step", "task_steps", "source_from_step") if rec.get(k)}
            except (TypeError, ValueError):
                skip("non-integer step, task_steps or source_from_step")
                continue
            w, h, aspect = shape_of(rec)
            meta = {k: v for k, v in rec.items() if k not in RESERVED}
            if rec.get("task"):
                meta["task"] = str(rec["task"])
                meta["step"] = numbers.get("step", 0)
                if "task_steps" in numbers:
                    meta["task_steps"] = numbers["task_steps"]
            if rec.get("source_image"):
                meta["source_image"] = str(_resolve(path, rec["source_image"]))
            elif "source_from_step" in numbers:
                meta["source_from_step"] = numbers["source_from_step"]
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
                    meta=meta,
                )
            )
    tasks = {s.meta["task"] for s in steps if s.meta.get("task")}
    for s in [s for s in steps if not s.meta.get("task") and s.id in tasks]:
        skip("id equals a task name")
        steps.remove(s)
    while True:
        numbered = {(s.meta.get("task"), s.meta.get("step")) for s in steps if s.meta.get("task")}
        bad = [s for s in steps if _dangling(s, numbered)]
        if not bad:
            break
        for s in bad:
            skip("source_from_step names no earlier step of its task")
        steps = [s for s in steps if s not in bad]
    return Dataset(trajectories=group(steps), source=str(path), skipped=skipped)


def _dangling(step: Step, numbered: set) -> bool:
    ref = step.meta.get("source_from_step")
    if ref is None:
        return False
    return ref >= step.meta.get("step", 0) or (step.meta.get("task"), ref) not in numbered

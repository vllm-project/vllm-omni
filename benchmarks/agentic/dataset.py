# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Where the requests come from.

This benchmark owns a format and a loader, not a corpus. The built-in sets
under ``instances.py`` are reference samples — enough to exercise a scorer and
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

from benchmarks.agentic.instances import SUBTYPES, Instance  # noqa: F401  (SUBTYPES: built-in sample names)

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
}


@dataclass
class Dataset:
    instances: list[Instance]
    source: str
    skipped: dict[str, int] = field(default_factory=dict)

    def describe(self) -> str:
        categories = sorted({i.subtype for i in self.instances})
        out = f"{len(self.instances)} requests from {self.source}, categories: {', '.join(categories) or 'none'}"
        if self.skipped:
            out += "; skipped " + ", ".join(f"{n} {why}" for why, n in sorted(self.skipped.items()))
        return out


def sample(instances: list[Instance], n: int, seed: int = 0) -> list[Instance]:
    """At most ``n`` instances, balanced across the dataset's own dimensions.

    Two properties, both of which a budget depends on:

    * **Balanced.** Strata are the combinations of whatever string fields the
      instances carry, so a dataset that is 80% one plan and 20% another is not
      sampled down to only the common one. Taking the first n instead would
      measure whatever happens to sort first.
    * **Shuffled afterwards, deterministically.** A run that stops at a deadline
      keeps a prefix of this order, and a prefix of a shuffled balanced sample
      is still balanced. Without the shuffle, a truncated run would report
      whichever stratum came first.

    Same instances and seed give the same sample, so two models are compared on
    the same requests.
    """
    if n >= len(instances):
        picked = list(instances)
    else:
        # The unit is the task, not the call. Half a coloring book scores
        # nothing: its pages only mean something together, so a trajectory is
        # taken whole or not at all.
        units: dict[str, list[Instance]] = {}
        for inst in instances:
            units.setdefault(str(inst.meta.get("task") or inst.id), []).append(inst)
        strata: dict[tuple, list[list[Instance]]] = {}
        for calls in units.values():
            head = calls[0]
            key = (head.subtype, *(v for k, v in sorted(head.meta.items()) if isinstance(v, str) and k != "task"))
            strata.setdefault(key, []).append(calls)
        rng = random.Random(seed)
        for group in strata.values():
            rng.shuffle(group)
        picked, taken = [], 0
        order = sorted(strata, key=lambda k: (-len(strata[k]), k))
        while taken < n:
            took = False
            for key in order:
                if not strata[key]:
                    continue
                calls = strata[key].pop()
                # Overshooting by part of a task is better than splitting it.
                picked.extend(calls)
                taken += len(calls)
                took = True
                if taken >= n:
                    break
            if not took:
                break
    # Shuffle whole tasks, keeping each task's calls in order and together, so
    # a run cut short at a deadline loses whole tasks rather than page 14 of a
    # book whose first thirteen pages it already paid for.
    units_out: dict[str, list[Instance]] = {}
    for inst in picked:
        units_out.setdefault(str(inst.meta.get("task") or inst.id), []).append(inst)
    keys = list(units_out)
    random.Random(seed).shuffle(keys)
    return [inst for k in keys for inst in sorted(units_out[k], key=lambda i: i.meta.get("step", 0))]


def load(spec: str, n: int = 100, seed: int = 0) -> Dataset:
    """A built-in sample by name, or a team's own requests by path."""
    if spec in SUBTYPES:
        return Dataset(instances=SUBTYPES[spec](n=n, seed=seed), source=f"built-in sample '{spec}'")
    path = Path(spec)
    if not path.exists():
        raise ValueError(f"no built-in dataset '{spec}' and no file at that path. Built-ins: {sorted(SUBTYPES)}")
    return from_jsonl(path)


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

    Computed rather than looked up in a table, because a table of "near enough"
    sizes drifts from the ratios it claims: an end-to-end run caught 3:4 mapped
    to 896x1152, which is 0.778 and fails the scorer's own 3% aspect check. The
    search is over candidate widths, keeping area near a megapixel, and it
    returns whichever grid point is truest to the ratio.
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


def from_jsonl(path: Path, known: set[str] | None = None) -> Dataset:
    """Read a team's exported requests. Unusable lines are counted, never guessed at.

    What can be imported is decided by what can be scored, which the caller
    passes in. Deriving it from the built-in samples instead would refuse any
    category that has a scorer but no sample of ours — exactly the case for a
    team importing their own workload.
    """
    if known is None:
        from benchmarks.agentic.bench import SCORERS

        known = set(SCORERS)
    skipped: dict[str, int] = {}
    instances: list[Instance] = []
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
                skip("unparseable lines")
                continue
            if not isinstance(rec, dict):
                skip("not an object")
                continue
            prompt = rec.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                skip("no prompt")
                continue
            category = rec.get("category")
            if category not in known:
                # The category picks the scorer. Guessing one would score the
                # image against a contract nobody asked for.
                skip(f"no scorer for category {category!r}")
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
                src = Path(rec["source_image"])
                meta["source_image"] = str(src if src.is_absolute() else (path.parent / src))
            elif rec.get("source_from_step"):
                # An agent refining its own output: the source does not exist
                # until the earlier step has run, so the runner resolves it.
                meta["source_from_step"] = int(rec["source_from_step"])
            instances.append(
                Instance(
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
    return Dataset(instances=instances, source=str(path), skipped=skipped)

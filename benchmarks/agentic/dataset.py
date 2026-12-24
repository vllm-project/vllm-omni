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

from benchmarks.agentic.instances import SUBTYPES, Instance

DEFAULT_SIZE = (1024, 1024)
MEGAPIXELS = 1.05  # what diffusion models are generally tuned for
MULTIPLE = 64  # most of them require it, and all of them tolerate it
RESERVED = {"id", "category", "prompt", "size", "aspect_ratio"}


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
        strata: dict[tuple, list[Instance]] = {}
        for inst in instances:
            key = (inst.subtype, *(v for _, v in sorted(inst.meta.items()) if isinstance(v, str)))
            strata.setdefault(key, []).append(inst)
        rng = random.Random(seed)
        for group in strata.values():
            rng.shuffle(group)
        # Round-robin, so every stratum contributes before any contributes twice.
        picked = []
        order = sorted(strata, key=lambda k: (-len(strata[k]), k))
        while len(picked) < n:
            took = False
            for key in order:
                if strata[key]:
                    picked.append(strata[key].pop())
                    took = True
                    if len(picked) == n:
                        break
            if not took:
                break
    random.Random(seed).shuffle(picked)
    return picked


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
    """Read a team's exported requests. Unusable lines are counted, never guessed at."""
    known = SUBTYPES.keys() if known is None else known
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
                    meta={k: v for k, v in rec.items() if k not in RESERVED},
                )
            )
    return Dataset(instances=instances, source=str(path), skipped=skipped)

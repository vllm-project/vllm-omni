# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Synthetic benchmark steps shaped like agent image tool calls.

Agents do not send short user prompts to an image tool. They write a long,
specific English prompt (production median about 450 characters) that spells
out style, layout and constraints, and they ask for a page format, not a pixel
size. Steps here are expanded from templates with a fixed seed, so a given
version of the benchmark is always the same set. No instance is derived from a
real user prompt.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

# Page formats agents ask for, with the closest size a diffusion model serves
# well (multiples of 64, about 1 MP).
PAGE_FORMATS = {
    "us_letter_portrait": {"aspect": 8.5 / 11, "size": (896, 1152), "label": "US Letter portrait (8.5x11 in)"},
    "a4_portrait": {"aspect": 210 / 297, "size": (768, 1088), "label": "A4 portrait"},
    "square": {"aspect": 1.0, "size": (1024, 1024), "label": "square 1:1"},
}

SUBJECTS = {
    "animals": [
        "a fox sitting in a meadow",
        "an elephant family at a watering hole",
        "a sea turtle swimming over coral",
        "two kittens playing with a ball of yarn",
        "an owl on a branch under the moon",
        "a horse in a barnyard",
    ],
    "vehicles": [
        "a fire truck parked by a station",
        "a steam train crossing a bridge",
        "a hot air balloon over hills",
        "a tractor on a farm",
        "a rocket launching from a pad",
    ],
    "fantasy": [
        "a friendly dragon guarding a castle",
        "a unicorn in an enchanted forest",
        "a mermaid on a rock",
        "a wizard's tower with floating books",
        "a fairy house in a mushroom",
    ],
    "nature": [
        "a garden full of sunflowers and butterflies",
        "a mountain lake with pine trees",
        "a tropical beach",
        "a treehouse in an oak tree",
    ],
    "holidays": [
        "a decorated Christmas tree with presents",
        "a Halloween pumpkin patch",
        "an Easter basket with eggs",
        "a snowman in a winter village",
    ],
    "food": ["a cupcake shop window", "a fruit basket with a smiling pineapple", "a pizza with toppings"],
    "patterns": ["a symmetrical mandala with floral motifs", "a geometric tile pattern", "a paisley pattern"],
}

AUDIENCES = {
    "toddler": {
        "complexity": "simple",
        "style": "very thick, bold outlines, large simple shapes, minimal detail, no small parts",
    },
    "kids": {
        "complexity": "medium",
        "style": "clean medium-weight outlines, clear shapes with some detail, friendly cartoon style",
    },
    "adult": {
        "complexity": "detailed",
        "style": "fine, intricate line work with many small enclosed areas and decorative detail",
    },
}

TEMPLATE = (
    "Black and white coloring book page for {audience_label}: {subject}. {style}. "
    "Pure black line art on a plain white background, every shape fully closed so it can be colored in. "
    "No color, no gray tones, no shading, no hatching, no solid black areas, no text, no border, no watermark. "
    "Centered composition that fills the page with a small white margin. Format: {page_label}, print-ready."
)

AUDIENCE_LABELS = {"toddler": "toddlers (ages 2-4)", "kids": "children (ages 5-9)", "adult": "adults"}


@dataclass
class Step:
    """One image request, and everything needed to score what comes back.

    Only fields every category needs are named here; anything one category
    cares about goes in ``meta``, which the scorer reads and the report groups
    by. ``target_aspect`` is separate from ``width``/``height`` on purpose: a
    model serves sizes that are multiples of 64, a request asks for a page
    format, and the check has to be against what was asked for.
    """

    id: str
    subtype: str
    prompt: str
    width: int
    height: int
    target_aspect: float
    meta: dict

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trajectory:
    """One task's steps, in order: the unit everything above an image uses.

    It is what a deliverable succeeds or fails as — every step has to pass —
    and it is also the unit of work, which is what keeps those two from
    drifting apart. A task whose steps happen not to depend on each other is
    still one trajectory, because it is still delivered as one thing.
    """

    task: str
    steps: list[Step]

    def __len__(self) -> int:
        return len(self.steps)

    def __iter__(self):
        return iter(self.steps)


def coloring_page_steps(n: int = 100, seed: int = 0) -> list[Step]:
    """``n`` coloring-page generate calls, spread evenly over audience and format."""
    rng = random.Random(seed)
    pool = [(cat, s) for cat, subjects in SUBJECTS.items() for s in subjects]
    audiences = list(AUDIENCES)
    formats = list(PAGE_FORMATS)
    out = []
    for i in range(n):
        cat, subject = pool[rng.randrange(len(pool))]
        audience = audiences[i % len(audiences)]
        fmt = formats[(i // len(audiences)) % len(formats)]
        if cat == "patterns" and audience == "toddler":
            audience = "adult"  # an intricate pattern for toddlers is a contradiction, not a test
        a, f = AUDIENCES[audience], PAGE_FORMATS[fmt]
        prompt = TEMPLATE.format(
            audience_label=AUDIENCE_LABELS[audience],
            subject=subject,
            style=a["style"].capitalize(),
            page_label=f["label"],
        )
        out.append(
            Step(
                id=f"coloring_page-{i:03d}",
                subtype="coloring_page",
                prompt=prompt,
                width=f["size"][0],
                height=f["size"][1],
                target_aspect=f["aspect"],
                meta={"subject": cat, "audience": audience, "format": fmt, "complexity": a["complexity"]},
            )
        )
    return out


SUBTYPES = {"coloring_page": coloring_page_steps}

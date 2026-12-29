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

from benchmarks.agentic.sources import COLORS, PRODUCTS, keep_box, source_paths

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


PAGES_PER_BOOK = 4


def coloring_page_steps(n: int = 100, seed: int = 0) -> list[Step]:
    """Coloring books adding up to at least ``n`` pages.

    A book is one task: one theme, one audience, one page format, up to
    ``PAGES_PER_BOOK`` different subjects from the theme. Books cycle evenly
    over audience and format, and each (theme, audience, format) is used once
    before any repeats, so no prompt repeats until the combinations run out.
    """
    rng = random.Random(seed)
    audiences = list(AUDIENCES)
    formats = list(PAGE_FORMATS)
    used: dict[tuple[str, str, str], int] = {}
    books_per_theme: dict[str, int] = {}
    out: list[Step] = []
    book = 0
    while len(out) < n:
        audience = audiences[book % len(audiences)]
        fmt = formats[(book // len(audiences)) % len(formats)]
        # An intricate pattern for toddlers is a contradiction, not a test.
        themes = [t for t in SUBJECTS if not (t == "patterns" and audience == "toddler")]
        rng.shuffle(themes)
        theme = min(themes, key=lambda t: (used.get((t, audience, fmt), 0), books_per_theme.get(t, 0)))
        used[(theme, audience, fmt)] = used.get((theme, audience, fmt), 0) + 1
        books_per_theme[theme] = books_per_theme.get(theme, 0) + 1
        subjects = rng.sample(SUBJECTS[theme], min(PAGES_PER_BOOK, len(SUBJECTS[theme])))
        a, f = AUDIENCES[audience], PAGE_FORMATS[fmt]
        task = f"coloring_book-{book:02d}"
        for page, subject in enumerate(subjects, 1):
            prompt = TEMPLATE.format(
                audience_label=AUDIENCE_LABELS[audience],
                subject=subject,
                style=a["style"].capitalize(),
                page_label=f["label"],
            )
            out.append(
                Step(
                    id=f"{task}-p{page}",
                    subtype="coloring_page",
                    prompt=prompt,
                    width=f["size"][0],
                    height=f["size"][1],
                    target_aspect=f["aspect"],
                    # audience is left out: it maps one-to-one to complexity,
                    # which the scorer reads, and would repeat its breakdown.
                    meta={
                        "task": task,
                        "step": page,
                        "task_steps": len(subjects),
                        "subject": theme,
                        "format": fmt,
                        "complexity": a["complexity"],
                    },
                )
            )
        book += 1
    return out


EDIT_SIZE = (1024, 1024)

SCENES = [
    "a wooden kitchen table beside a sunny window, with a softly blurred kitchen behind it",
    "a white marble countertop in a bright, minimal bathroom",
    "a checked picnic blanket on green grass in a park on a summer afternoon",
    "a tidy desk in a modern office, with a laptop and a lamp out of focus in the background",
    "a sandy beach at sunset, with gentle waves in the distance",
    "a snowy windowsill, with a cozy room and string lights blurred behind it",
]

PROPS = [
    "a small potted succulent",
    "a stack of two hardcover books",
    "a pair of sunglasses",
    "a lit white candle in a glass holder",
    "a folded linen napkin",
    "a few scattered autumn leaves",
]

LIGHTS = [
    "warm late afternoon, with an orange sky and long shadows",
    "a cool overcast day, with grey-blue tones",
    "dusk, with a pink and purple sky",
]

# Three rounds of an agent refining its own image. Each names what to change
# and what must stay, as agents do; the product never moves, so one keep box
# holds for every round.
#
# The source is a flat illustration, so every round asks to keep that style.
# Asking for a photorealistic result as well contradicts "keep the product
# exactly as it is": a model that obeys re-renders the product with shading,
# and the preservation check cannot tell that apart from redrawing it.
EDIT_ROUNDS = [
    (
        "background",
        "Replace the plain background so the {product} is standing on {scene}. "
        "Draw the new background in the same flat illustration style as the {product}. "
        "Keep the {product} itself exactly as it is: same flat colours, pattern, shape, size and position "
        "in the frame, with no added shading. No text, no watermark.",
    ),
    (
        "add_object",
        "Add {prop} on the left side of the image, next to the {product} but not touching or covering it, "
        "drawn in the same flat illustration style. Do not change the {product} or move it; keep the rest "
        "of the scene as it is. No text, no watermark.",
    ),
    (
        "relight",
        "Change the time of day of the background to {light}, by changing the background colours only. "
        "Keep the composition, the {product} and every other object in exactly the same place, shape and "
        "flat illustration style; do not add shading to the {product}. No text, no watermark.",
    ),
]


def photo_edit_steps(n: int = 100, seed: int = 0) -> list[Step]:
    """Edit trajectories adding up to at least ``n`` steps.

    A trajectory is one drawn product photo edited three times, each round
    editing the previous round's output. The source is drawn (see
    ``sources.py``), so the box to keep is exact and an edit-only model can
    run the sample. Each of the 36 product and colour pairs is used once
    before any repeats, so no instruction repeats within 36 trajectories.
    """
    rng = random.Random(seed)
    products, colors = list(PRODUCTS), list(COLORS)
    out: list[Step] = []
    t = 0
    while len(out) < n:
        product = products[t % len(products)]
        color = colors[(t + t // len(products)) % len(colors)]
        name = PRODUCTS[product].format(color=color)
        fill = {
            "scene": rng.choice(SCENES),
            "prop": rng.choice(PROPS),
            "light": LIGHTS[t % len(LIGHTS)],
        }
        task = f"product_edit-{t:02d}"
        src, mask = source_paths(product, color, EDIT_SIZE)
        box = list(keep_box(product))
        for i, (edit, template) in enumerate(EDIT_ROUNDS, 1):
            meta: dict = {
                "task": task,
                "step": i,
                "task_steps": len(EDIT_ROUNDS),
                "product": product,
                "edit": edit,
                "keep_box": box,
                # The product's own pixels: the box also holds background,
                # which every round is allowed to change.
                "keep_mask": str(mask),
            }
            if i == 1:
                meta["source_image"] = str(src)
            else:
                meta["source_from_step"] = i - 1
            out.append(
                Step(
                    id=f"{task}-e{i}",
                    subtype="photo_edit",
                    prompt=template.format(product=name, **fill),
                    width=EDIT_SIZE[0],
                    height=EDIT_SIZE[1],
                    target_aspect=EDIT_SIZE[0] / EDIT_SIZE[1],
                    meta=meta,
                )
            )
        t += 1
    return out


SUBTYPES = {"coloring_page": coloring_page_steps, "photo_edit": photo_edit_steps}

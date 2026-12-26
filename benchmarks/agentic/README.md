# Agentic Image Benchmark

Measures image models the way an LLM agent uses them: as a tool called with a long, explicit
prompt and a page format, whose output must be usable without a human looking at it.
Quality and serving are scored together, so the headline number is **acceptable images per
hour** (and, with a GPU price, **cost per acceptable image**).

Status: first slice. One category (`coloring_page`), structural checks only.

Deferred to follow-up PRs, in this order, so each stays reviewable: the
instruction-following judge (without which the acceptance rate is an upper
bound, see below), the `photo_edit` and `poster_ad` categories, reading a
team's own recorded requests, and the serving trace. See the RFC for the
roadmap.

## Run

```bash
vllm-omni serve <model> --port 8000   # any supported text-to-image model

python benchmarks/agentic/run_agentic_bench.py \
  --base-url http://localhost:8000 --model <model> \
  --num-instances 100 --concurrency 4 --gpu-hour-price 2.0
# --dataset ./my_requests.jsonl  scores your own requests instead
# --smoke: 10 instances, for CI
```

Writes `instances.json`, `results.json` (per image: latency, every check, pass/fail),
`summary.json` and the images under `outputs/agentic_bench/<model>_<timestamp>/`.

## Fitting a time budget

```bash
--budget 20m
```

The dataset is sampled down to what should fit, balanced across its own
dimensions with a fixed seed, and the run stops at the deadline whatever
happens. The report carries `dataset_coverage`, so a budgeted run is never read
as having measured everything.

Balanced sampling is what makes a short run worth reading. On a real export
where one plan was 105 of 120 requests, a 2-minute budget kept **all 15** of
the minority plan and sampled the common one down to 48 — taking the first 63
instead would have left about 8, doubling that plan's interval. The sample is
shuffled afterwards with the same seed, so even a run cut short at the deadline
holds a balanced prefix rather than whichever stratum sorted first.

The rate is measured, not assumed: one concurrency-sized batch runs first, and
its results count toward the run.

Measured on 2×H100 serving MiniMax-H3-Image at 6 steps, so adjust for your own
hardware:

| Concurrency | Throughput | p50 latency |
| --- | --- | --- |
| 2 | 1,945/h | 2.9s |
| **4** | **2,495/h** | **4.8s** |
| 8 | 2,520/h | 9.5s |
| 16 | 2,501/h | 17.2s |

Four requests already saturate the GPU here. Beyond that, throughput is flat
and latency grows in step, so raising concurrency buys queueing rather than
images. Acceptance was 91.7% at every level — quality is independent of load,
but the latency that gates goodput is not.

## Datasets: bring your own

This benchmark owns a format and a loader, not a corpus. The built-in sets are
reference samples; the requests that decide anything are the ones you already
serve.

```bash
--dataset coloring_page          # built-in sample (default)
--dataset ./my_requests.jsonl    # your own, read where it sits
```

One JSON object per line. `id`, `category` and `prompt` are required; give the
shape as `aspect_ratio` ("3:4"), as `size` ("896x1152"), or leave it out for
square:

```json
{"id": "req-001", "category": "coloring_page", "prompt": "Black and white coloring page of ...",
 "aspect_ratio": "3:4", "campaign": "spring", "tier": "free"}
```

**Any extra field travels with the request** into `meta`, where a scorer can
read it and the report groups by it. The example above makes `campaign` and
`tier` dimensions in the output, with nothing in this repository knowing those
names.

`category` picks the scorer, so it is required and never guessed: a record
whose category has no scorer is counted and named in the load report rather
than scored against the wrong contract. Unparseable lines, duplicate ids and
empty prompts are reported the same way.

The file is read where it is and never copied into this repository, a report,
or anywhere but the endpoint you named.

### Importing your own requests

Export whatever your system already records. A conversion is usually a few
lines — the only work is mapping your category names onto ones that have a
scorer here:

```python
import json

CATEGORY = {"coloring": "coloring_page", "colouring_book": "coloring_page"}

with open("my_requests.jsonl", "w") as out:
    for row in your_export():                       # however you read it
        category = CATEGORY.get(row["kind"])
        if category is None:
            continue                                 # no scorer for it yet
        out.write(json.dumps({
            "id": row["request_id"],
            "category": category,
            "prompt": row["prompt"],
            "aspect_ratio": row.get("aspect_ratio"),  # or "size": "896x1152"
            # anything else you keep becomes a report dimension:
            "tier": row["plan"],
            "surface": row["product_area"],
        }) + "\n")
```

Check it before spending GPU time. This needs no endpoint:

```bash
python benchmarks/agentic/run_agentic_bench.py \
  --base-url http://unused --model x \
  --dataset ./my_requests.jsonl --check-dataset
```

```
[agentic] 120 requests from ./my_requests.jsonl, categories: coloring_page
[agentic] shapes: {'1024x1024': 69, '960x1280': 47, '1024x576': 2}
[agentic] your fields that can become report dimensions: ['surface', 'tier']
[agentic] ready: 120 requests would run
```

It names your own fields back to you, so you can see which splits the report
will carry before committing to a run. Anything unusable is listed with the
reason rather than dropped silently.

## Built-in samples

`instances.py` expands templates with a fixed seed (`--seed 0` is the reference set), so the
same version always produces the same instances. Prompts are written the way agents write them
(about 480 characters, with explicit style and constraints) and cover three audiences
(toddler, kids, adult) and three page formats (US Letter, A4, square). No instance is derived
from a real user prompt.

## What the pass rate does and does not mean

The checks below are **structural**: they ask whether an image is a usable
coloring page, never whether it is the page that was asked for. A model that
returns one generic grid of shapes for every prompt passes them.

Each run therefore also reports `prompt_sensitivity` per category, from a coarse
perceptual digest of every output: how many distinct images answered the
prompts, and the share taken by the largest group of lookalikes. When one image
answers many distinct prompts the run prints a warning and sets
`degenerate: true`, meaning the pass rate above it does not support a migration
decision.

This catches the degenerate case without a judge. It does **not** verify that an
image depicts its subject; a model producing varied but wrong images passes it.
Subject fidelity needs an instruction-following judge, which is not wired here
yet. Treat the pass rate as necessary, not sufficient.

## Coloring page checks

All are pure pixel functions (`scorers/coloring.py`), with no judge model:

| Check | Passes when |
| --- | --- |
| `no_color` | at most 2% of pixels are saturated |
| `no_shading` | at most 3% of pixels are gray away from the lines (anti-aliasing is ignored) |
| `ink_amount` | 2–35% of the page is ink: not blank, not a black page |
| `no_solid_fill` | at most 2% of the page is solid black wider than an outline stroke |
| `enough_regions` | enough closed regions to color: 5 / 12 / 25 for simple / medium / detailed |
| `aspect_ratio` | within 3% of the requested page format |

The morphology scales with resolution, so a 2K page is judged like a 1K one. The thresholds are
v0.1 defaults and still need calibrating against human judgements of real model outputs.

## Tests

`tests/benchmarks/test_agentic_image_bench.py` (CPU only): drawn pages that must pass or fail
each check, the digest and prompt-sensitivity diagnostic, determinism of the instance set, and
the goodput and cost arithmetic.

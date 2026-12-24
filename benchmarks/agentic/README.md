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

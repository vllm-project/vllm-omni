# Agentic Image Benchmark

An agent calls an image tool several times to build one thing — a book, a deck, a set of pages —
and nobody looks at the images before they are used. So this scores the **whole task**, not each
image: a task counts as delivered only if **every** one of its images passes.

One run tells you what share of tasks arrive usable, how fast, and what an acceptable image
costs.

## Run it

```bash
vllm-omni serve <model> --port 8000
```

**Step 1 — check your data.** Free, and talks to nothing:

```bash
python benchmarks/agentic/run_agentic_bench.py \
  --base-url unused --model unused --dataset ./my.jsonl --check-dataset
```

**Step 2 — run it:**

```bash
python benchmarks/agentic/run_agentic_bench.py \
  --base-url http://localhost:8000/v1 --model <model> \
  --dataset ./my.jsonl --budget 20m --gpu-hour-price 2.0
```

Without `--dataset` it uses a built-in sample, so you can try it with nothing of your own.

Everything lands in `outputs/agentic_bench/<model>_<timestamp>/`. The terminal prints a summary;
the files hold the rest:

| File | What is in it |
|---|---|
| `images/` | every image produced, named by `id` |
| `results.json` | one row per image: latency, every check, and the **measured value behind it** — `closed_regions: 8` where 12 was the floor — plus your own labels |
| `summary.json` | every rate in the report, and some it does not print |
| `steps.json` | the requests as the benchmark resolved them |

## Your data

One JSON object per line. **`prompt` and `category` are the only required keys.**

```json
{"id": "book7-1", "category": "coloring_page", "task": "book7", "step": 1, "task_steps": 2,
 "prompt": "A colouring book page of a fox. Line art only, no shading...", "tier": "eco"}
{"id": "book7-2", "category": "coloring_page", "task": "book7", "step": 2, "task_steps": 2,
 "prompt": "A colouring book page of the same fox asleep...", "tier": "eco"}
```

| Key | What it does |
|---|---|
| `prompt` | sent to the model |
| `category` | picks the scorer — `coloring_page` or `photo_edit` |
| `id` | unique; names the output image |
| `size` / `aspect_ratio` | `1024x1024`, or `3:4` for the nearest size the server can make |
| `task` | **the lines sharing a `task` are one deliverable** |
| `step` `task_steps` | its position, and how many steps the task has in all |
| `source_image` | a path — this step edits that file |
| `source_from_step` | this step edits what step N of the same task produced |

Anything else you put on a line is your own label. See below.

## Your own labels

Add a field like `"tier": "eco"` to every line, and the report compares by it — no code change.

**It only works if the label has at least two different values in the data that actually ran.**
A whole class from one school cannot be split by school.

Every run tells you which labels it used and why it dropped the rest:

```
[agentic] splitting the report by: tier
[agentic]   not call_kind: every step left is 'coloring_page', so there is nothing to compare
[agentic]   not task: names the trajectory rather than grouping it
```

`--check-dataset` says the same thing before you spend anything.

## Reading the report

```
  AGENT TASKS    66.7% delivered   [49%–81%]   30 trajectories
                median 6 images each, longest 8
                6 more only partly scorable, left out

  trajectories delivered by tier
      eco                    70%   of 27
      auto                   33%   of 3

  images         85.8% accepted
  latency       p50 9.69s   p90 9.78s   p99 9.84s
  cost          $0.00205 per accepted image
  coverage      169/169 of the dataset (100%)

  what failed   (coloring_page)
      check              images it rejected   trajectories it cost
      enough_regions                12%                9
      no_solid_fill                  2%                4

  images by tier
      auto                 65% accepted
      eco                  89% accepted
```

| Line | Means |
|---|---|
| `AGENT TASKS … delivered` | **the headline**: tasks where every image passed. `[49%–81%]` is the 95% interval — 30 tasks is not many |
| `only partly scorable` | tasks that mixed in a category with no scorer. Neither passed nor failed, so left out |
| `images … accepted` | single images. Always higher than delivery, because one bad image sinks its whole task |
| `what failed` | which check to go and fix. The second column is the bridge to the headline: of the 10 tasks that did not arrive, 9 lost an image to `enough_regions`. A check can reject few images and still cost many tasks, if it rejects one in each. Checks that never rejected anything are not listed |
| `cost` | per **acceptable** image — failed images burn GPU too, so they are in the numerator of the price |
| `coverage` | how much of your dataset was reached before the budget ran out |

The checks are programmatic: they say an image is a usable artefact of its kind, not that it is
the image the prompt described. So the acceptance rate is an **upper bound**. A VLM judge that
closes the gap is a follow-up.

## Flags

| Flag | Default | What it does |
|---|---|---|
| `--base-url` `--model` | *required* | the model under test |
| `--dataset` | a built-in sample | your `.jsonl`. Repeatable |
| `--check-dataset` | — | load, report, stop. Talks to nothing |
| `--budget` | none | `90s`, `20m`, `1h`. Stops at the deadline, ends early if the data runs out |
| `--num-steps` | 100 | how many images to run. Tasks are taken whole, so it may overshoot |
| `--concurrency` | 4 | tasks in flight |
| `--num-inference-steps` | 20 | denoising steps |
| `--gen-param K=V` | — | any other generation field, repeatable |
| `--image-seed` `--seed` | 42, 0 | reruns repeat; keep `--seed` at 0 to compare models on the same tasks |
| `--gpu-hour-price` `--num-gpus` | — | turns the run into cost per acceptable image |
| `--smoke` | — | 10 images per category, for CI |

## Each model at its own settings

Holding every model to one set of flags measures the flags.

```bash
# MiniMax-H3-Image fixes its step count and rejects anything else
--num-inference-steps 6

# Qwen-Image-Edit's own script: 50 steps, true CFG, a whitespace negative prompt
--num-inference-steps 50 --gen-param true_cfg_scale=4.0 --gen-param 'negative_prompt= '
```

The report records what was sent, because a score belongs to its settings: dropping just that
whitespace `negative_prompt` moved one model from 71.9% to 51.7% on the same data.

## Categories

`category` on each line picks the checks. Two exist:

| Category | Mode | What it checks |
|---|---|---|
| `coloring_page` | generate | no colour, no shading, ink amount, no solid fill, enough closed regions, aspect |
| `photo_edit` | edit | the edit changed something, aspect, and — where the data names a region to keep — that it survived |

**If neither fits your workload**, name it anyway and run `--check-dataset`: those lines are
counted and named, and the rest of your dataset still runs. You will see

```
[agentic] 36 trajectories, 169 steps ...; skipped 26 no scorer for category 'poster_ad'
```

which tells you how much of your workload this measures and how much it does not. Scoring the
rest means either a scorer for that category, or the VLM judge in the follow-up — which asks
whether the image matches the prompt and so needs no category-specific checks.

---

## Extending it

*The rest of this page is for changing the benchmark, not for running it.*

### Adding a category

1. a file under `scorers/` with a function `score(image, step)`
2. it returns an object with `.passed` (true or false) and `.to_dict()` (the numbers behind it)
3. one line in `SCORERS` in `bench.py`

Nothing else in the runner mentions a category by name, and the report finds its dimensions
from `meta`.

### Only check what is true for every image of that kind

Our own export has a `product_photo` category, and most product photos are shot on white — so a
white-background check sounds right. But one of them asks for

> a woven clothing label sewn onto **cream** heavyweight cotton fabric

Cream is the correct answer there. The check would fail a good image, say nothing about why, and
show up as the model being worse than it is. A check you leave out costs you a little
information; a check that is wrong costs you the result.

### Why `photo_edit` only checks part of the frame

Say the request is "put the sofa in a park, leave the sofa alone". You want to check the sofa
survived. Compare the **whole** image and you get the answer backwards:

| the model | whole-frame comparison | the truth |
|---|---|---|
| repaints the background properly | the image changed a lot → low score | did the job |
| hands your input straight back | nothing changed at all → perfect score | did nothing |

So the check only looks at the region the dataset names with `keep_box`, and says nothing about
the rest. No region named, no preservation check — a missing check is safer than a backwards one.

This was real: before the fix it scored a model that redraws at 6.8% and one that often returns
its input at 41.7%, exactly reversing the published ranking.

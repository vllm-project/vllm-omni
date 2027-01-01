# Agentic Image Benchmark

Measures what an image model on vLLM-Omni delivers for an **agent** workload, and what it costs.

- An agent builds one deliverable (a coloring book, a deck, an edited product photo) from several
  image calls, and does not look at the images. So the unit is the **task**: a task is delivered
  only if **every** one of its images passes.
- One run reports task delivery rate, image acceptance, which check failed, throughput, latency
  and **cost per acceptable image**, directly comparable with a hosted API's per-image price.

## Architecture

```mermaid
flowchart LR
    subgraph Input
        B["Built-in samples<br/>steps.py + sources.py"]
        J["Your JSONL<br/>(BYOW)"]
    end
    D["dataset.py<br/>load, validate,<br/>group into tasks"]
    R["bench.py runner<br/>tasks in parallel,<br/>steps in order"]
    S[("vLLM-Omni endpoint<br/>/v1/images/generations<br/>/v1/images/edits")]
    C["scorers/<br/>coloring.py<br/>photo_edit.py"]
    O["results.json<br/>one row per image"]
    M["summarize<br/>delivery, acceptance, blame,<br/>breakdowns, throughput, cost"]
    P["summary.json +<br/>terminal report"]
    B --> D
    J --> D
    D --> R
    R -- request --> S
    S -- image --> R
    R -- "output feeds the<br/>next step of the task" --> R
    R --> C --> O --> M --> P
```

| File | Role |
| --- | --- |
| `run_agentic_bench.py` | CLI entry point |
| `dataset.py` | Loads a built-in sample or a JSONL file, skips unusable lines with a reason, groups steps into tasks, samples to a budget |
| `steps.py` | Built-in samples: `coloring_page` (coloring books) and `photo_edit` (three edit rounds per product) |
| `sources.py` | Draws the edit sources and their masks at load time, so no image files ship |
| `client.py` | OpenAI-compatible image client; passes model-specific fields (`--gen-param`) through |
| `bench.py` | Runs tasks (each step's output can feed the next), scores, summarizes and prints the report |
| `scorers/` | One module per category: `score(image, step)` returns pass/fail plus the measured values |

The runner talks to any OpenAI-compatible images endpoint, so the same run works against a
hosted API for comparison.

## Tutorial: evaluate a model

Run from the repository root. The benchmark needs `numpy`, `pillow`, `scipy` and `requests`.

### 1. Serve the model

```bash
# Generation and editing; the configuration measured below (2 GPUs)
vllm serve MiniMaxAI/MiniMax-H3-Image --omni --port 8000 \
  --num-gpus 2 --tensor-parallel-size 2 --usp 1 --text-encoder-tp-size 2

# Editing only; the 4-GPU configuration measured below (CFG-parallel 2 x Ulysses 2)
vllm serve Qwen/Qwen-Image-Edit --omni --port 8001 --model-class-name QwenImageEditPipeline \
  --num-gpus 4 --cfg-parallel-size 2 --ulysses-degree 2
```

The runs quoted below used a pre-release build, vLLM-Omni `0.1.dev4171+gc958c8f5f`. That build
rejects the released `model_index.json`, which names `MiniMaxAI/MiniMax-H3` as the text-encoder
source although the repository bundles `text_encoder/`, so those servers loaded a copy of the
weights with that source removed. vLLM-Omni v0.36.0 uses the bundled text encoder and serves the
released weights, unmodified, with the flags above.

### 2. Check the data (no requests sent)

```bash
python benchmarks/agentic/run_agentic_bench.py \
  --base-url unused --model unused --check-dataset
```

```text
[agentic] 27 trajectories, 101 steps from built-in sample 'coloring_page', categories: coloring_page
[agentic] 34 trajectories, 102 steps from built-in sample 'photo_edit', categories: photo_edit
[agentic] your own fields, and whether the report can split by them:
             complexity           yes: 3 values across 27 trajectories
             edit                 images only: ... so delivery cannot be split by it
             format               yes: 3 values across 27 trajectories
             product              yes: 6 values across 34 trajectories
             subject              yes: 7 values across 27 trajectories
[agentic] ready: 61 trajectories, 203 steps would run
```

Without `--dataset`, both built-in samples load (synthetic, deterministic, no prompt repeated):

- `coloring_page`: 27 coloring books of 3–4 pages, 101 generations.
- `photo_edit`: 34 product photos (6 drawn products in different colours), each edited three times in a row (replace the
  background, add an object, change the time of day), 102 edits.

A model that only generates takes `--dataset coloring_page`; one that only edits,
`--dataset photo_edit`.

### 3. Run it

Use the model's published settings (see [Per-model settings](#per-model-settings)):

```bash
python benchmarks/agentic/run_agentic_bench.py \
  --base-url http://localhost:8000/v1 --model MiniMaxAI/MiniMax-H3-Image \
  --dataset coloring_page --num-inference-steps 6 \
  --gpu-hour-price 2.0 --num-gpus 2
```

On H100 this takes about 3 minutes. Everything lands in
`outputs/agentic_bench/<model>_<timestamp>/`.

### 4. Read the report

Output of the command above (abridged):

```text
  AGENT TASKS    92.6% delivered   [77%–98%]   27 trajectories
                median 4 images each, longest 4

  trajectories delivered by subject
      animals               100%   of 4
      ...
      patterns               50%   of 4

  images         97.0% accepted
  latency       p50 5.69s   p90 11.72s   p99 14.01s   (incl. queueing, concurrency 4)
  throughput    31.35 images/min
  cost          $0.00219 per accepted image
  coverage      101/101 of the dataset (100%)

  what failed   (coloring_page)
      check              images it rejected   trajectories it cost
      enough_regions                 3%                2

  tasks broke first at
      step 1: 1   step 2: 1
```

Throughput and latency depend on what else the machine is doing. Re-runs on 2027-01-01 gave
47.3 images/min on the same server and 47.7 on vLLM-Omni v0.36.0 (p50 4.58 s and 4.55 s;
$0.00145 and $0.00144 per accepted image), with every delivery, acceptance and failure figure
identical.

Read it top down:

1. **`AGENT TASKS … delivered`** is the headline: 25 of 27 books came out with every page usable.
   The bracket is the 95% interval; 27 tasks is not many.
2. **`delivered by …`** says which kind of task to worry about: here, intricate patterns.
3. **`what failed`** names the check to look at, and how many tasks it cost.
4. **`throughput`** and **`cost`** are what a deployment pays. Latency includes queueing behind
   the other requests in flight, so compare models on throughput.
5. Then open `images/` and look at the failures: a check is evidence, not a verdict.

| Line | Meaning |
| --- | --- |
| `AGENT TASKS … delivered` | tasks where every image passed, with 95% interval |
| `only partly scorable` | tasks with fewer scorable steps than their `task_steps` (a step skipped at load); excluded |
| `images … accepted` | per-image rate across all tasks |
| `what failed` | per check: share of images rejected, and number of tasks it caused to fail. Checks that rejected nothing are omitted |
| `preserved` | edits only: how closely the `keep_box` / `keep_mask` region matches the source (1 = identical). Measured, not gated; low when a model moves or re-renders the subject |
| `latency` | per request as the client sees it, including queueing |
| `throughput` | images the server finished per minute |
| `cost` | GPU price × GPUs × wall time ÷ accepted images; failed images cost GPU time too |
| `coverage` | share of the dataset reached. Below 100% the run is marked partial |

The checks are programmatic: they say an image is a valid artefact of its kind, not that it is
the image the prompt asked for. Treat acceptance as an **upper bound** until a VLM judge is
added.

### 5. Compare two models

Compare only runs over the **same tasks**: same dataset and `--seed`, and no `--budget` cut
(a slow model reaches fewer tasks in the same time, and the report marks such a run partial).
Each model runs at its own published settings (MiniMax-H3-Image is fixed at 6 steps;
Qwen-Image-Edit uses 50 steps with true CFG), so throughput and cost compare model + settings +
GPUs rather than serving efficiency. Look at `preserved` and at the images themselves too: the
checks do not see quality problems such as noise that builds up over edit rounds, and
`preserved` is most telling in round 1 (later rounds compare against the previous round's
output).

### 6. Run your own workload

Export your agent's image requests as JSONL (see [Your data](#your-data)), check them, then run:

```bash
python benchmarks/agentic/run_agentic_bench.py \
  --base-url unused --model unused --dataset ./my.jsonl --check-dataset

python benchmarks/agentic/run_agentic_bench.py \
  --base-url http://localhost:8000/v1 --model <model> \
  --dataset ./my.jsonl --budget 20m --gpu-hour-price 2.0
```

Add the model's own settings from [Per-model settings](#per-model-settings) (for
MiniMax-H3-Image, `--num-inference-steps 6`).

The file is read where it is and nothing is uploaded anywhere but the endpoint you name.

---

## Reference

### Your data

One JSON object per line (do not wrap an object across lines). Only `prompt` and `category` are
required.

```json
{"id": "book7-1", "category": "coloring_page", "task": "book7", "step": 1, "task_steps": 2, "prompt": "A colouring book page of a fox. Line art only, no shading.", "tier": "eco"}
{"id": "book7-2", "category": "coloring_page", "task": "book7", "step": 2, "task_steps": 2, "prompt": "A colouring book page of the same fox asleep. Line art only, no shading.", "tier": "eco"}
```

| Key | Meaning |
| --- | --- |
| `prompt` | sent to the model |
| `category` | selects the scorer: `coloring_page` or `photo_edit` |
| `id` | unique; names the output image |
| `size` / `aspect_ratio` | `1024x1024`, or `3:4` for the nearest supported size |
| `task` | lines sharing a `task` form one deliverable |
| `step` / `task_steps` | position in the task / total steps |
| `source_image` | path of the image this step edits |
| `source_from_step` | this step edits the output of an earlier step N of the same task |
| `keep_box` | `[left, top, right, bottom]` in 0–1: region the edit must preserve |
| `keep_mask` | path to a mask (white = keep), narrowing `keep_box` to the subject's own pixels |

Any other key (e.g. `"tier": "eco"`) is a label, and the report splits by it automatically when
it has at least two distinct values in the steps that ran. Each run, and `--check-dataset`, says
which labels it used and why it dropped the rest. Lines with a category that has no scorer are
skipped and counted, and the rest still runs.

### Output files

| File | Contents |
| --- | --- |
| `images/` | every image, named by `id` |
| `results.json` | one row per image: latency, each check with its measured value (e.g. `closed_regions: 8`, floor 12), your labels |
| `summary.json` | all rates, including ones the terminal does not print |
| `steps.json` | the requests as resolved |

### Flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `--base-url` `--model` | *required* | model under test |
| `--dataset` | both built-in samples | one or more `.jsonl` files or built-in names, space-separated |
| `--check-dataset` | — | load, report, exit; sends no requests |
| `--budget` | none | `90s`, `20m`, `1h`; no new task starts after it, running ones finish and are counted |
| `--num-steps` | 100 / all | images to run per `--dataset` entry: 100 for a built-in sample, every line for a file; whole tasks are taken, so may overshoot |
| `--concurrency` | 4 | tasks in flight |
| `--num-inference-steps` | 20 | denoising steps |
| `--gen-param K=V` | — | extra generation field; repeatable |
| `--image-seed` `--seed` | 42, 0 | reproducibility; keep `--seed 0` to compare models on the same tasks |
| `--gpu-hour-price` `--num-gpus` | —, 1 | enables cost per acceptable image |

### Per-model settings

Run each model at its published settings; the report records what was sent, because a score
belongs to its settings.

```bash
# MiniMax-H3-Image: 6 fused output heads; the server rejects any other step count
--num-inference-steps 6

# Qwen-Image-Edit: 50 steps, true CFG, whitespace negative prompt
--num-inference-steps 50 --gen-param true_cfg_scale=4.0 --gen-param 'negative_prompt= '
```

### Categories

| Category | Mode | Checks |
| --- | --- | --- |
| `coloring_page` | generate | no colour, no shading, ink amount, no solid fill, enough closed regions, aspect; line width and region size limits follow `complexity` |
| `photo_edit` | edit | image changed, aspect. Preservation of the `keep_box` / `keep_mask` region is measured and reported, not gated |

## Extending it

### Adding a category

1. Add `scorers/<name>.py` with `score(image, step)`.
2. Return an object with `.passed` and `.to_dict()` (the measured values).
3. Register it in `SCORERS` in `scorers/__init__.py`. If it compares against the edited image, set
   `score.needs_source = True` so lines without a source are skipped at load time.

The runner and report need no other change.

### Scorer rules

- Only check what holds for **every** image of the category. A check that is usually true
  (e.g. white background for product photos) fails correct images and understates the model.
- Prefer no check over a wrong one.
- `photo_edit` measures preservation only inside `keep_box`. Whole-frame comparison rewards a
  model that returns its input unchanged and penalises one that edits properly.
- A box also holds background; when the background may change, give `keep_mask` too, or an
  untouched subject on a darker background scores as not preserved.
- Preservation is reported, not gated, as EdiVal and Emu Edit report content consistency. A
  pixel comparison needs the subject to stay in place; a model that keeps the product but
  re-composes the scene (Qwen-Image-Edit) would fail on every round one.
- No `keep_box` or `keep_mask`, no preservation score.

# Agentic Image Benchmark

An LLM agent calls an image tool while building something else, and nobody looks at the result
before it is used. What it delivers is not an image but a **trajectory** — one task's ordered
image steps. A book whose third page failed is not 95% delivered; it is a book to redo.

So a trajectory counts as delivered only if **every** step passes. One run answers what share of
tasks arrive usable, and with a GPU price, what an acceptable image costs.

The checks here are programmatic: they say an image is a usable artefact of its kind, not that
it is the image the request described. The acceptance rate is therefore an **upper bound**, and
the report says so. A VLM judge closing that gap is a follow-up.

## Quickstart

```bash
vllm-omni serve <model> --port 8000

# 1. look at your dataset first — costs nothing, touches no endpoint
python benchmarks/agentic/run_agentic_bench.py \
  --base-url unused --model unused --dataset ./my_requests.jsonl --check-dataset

# 2. run it
python benchmarks/agentic/run_agentic_bench.py \
  --base-url http://localhost:8000/v1 --model <model> \
  --dataset ./my_requests.jsonl --budget 20m --gpu-hour-price 2.0
```

Results land in `outputs/agentic_bench/<model>_<timestamp>/`: the images, `steps.json`,
`results.json` (per image: latency, every check, pass/fail) and `summary.json`.

## Your dataset

One JSON object per line. Only `prompt` and `category` are required.

```json
{"id": "book7-1", "category": "coloring_page", "task": "book7", "step": 1, "task_steps": 2,
 "prompt": "A colouring book page of a fox in a clearing. Line art only, no shading...",
 "aspect_ratio": "3:4", "tier": "eco"}
```

Ten keys mean something to the runner:

| Key | What it does |
|---|---|
| `prompt` | sent to the model |
| `category` | picks the scorer. Must name one that exists |
| `id` | unique, names the output file. Any string |
| `size` / `aspect_ratio` | `1024x1024`, or `3:4` for the nearest servable size |
| `task` | **which trajectory this step belongs to** |
| `step` | its position in that trajectory |
| `task_steps` | how many steps it has in all, so a short one is reported as partly scorable rather than delivered |
| `source_image` | a path: this step edits that file |
| `source_from_step` | this step edits what step N of the same trajectory produced |

A step with a source goes to the edit endpoint. If the step it depends on produced nothing, this
one is recorded as a trajectory outcome, not as a model failure.

## Your own labels

**Every other key travels into `meta`, and the report splits by it** — no code change needed.

Put the label on **every step**, because that is where a flat file can carry it:

```json
{"id": "a-1", "task": "a", "step": 1, "task_steps": 2, "tier": "eco",  ...}
{"id": "a-2", "task": "a", "step": 2, "task_steps": 2, "tier": "eco",  ...}
{"id": "b-1", "task": "b", "step": 1, "task_steps": 2, "tier": "eco",  ...}
{"id": "b-2", "task": "b", "step": 2, "task_steps": 2, "tier": "eco",  ...}
{"id": "c-1", "task": "c", "step": 1, "task_steps": 2, "tier": "auto", ...}
{"id": "c-2", "task": "c", "step": 2, "task_steps": 2, "tier": "auto", ...}
```

Three trajectories, two tiers. Say `a` and `c` deliver and `b` does not:

```
  trajectories delivered by tier     <- whole tasks: every step passed
      eco                    50%   of 2
      auto                  100%   of 1

  images by tier                     <- single images
      eco                  75% accepted
      auto                100% accepted
```

They are not the same number, and the gap is the point: `eco` images are at 75% but `eco`
*trajectories* at 50%, because one bad image takes its whole trajectory with it.

### Which labels work

| Rule | Why |
|---|---|
| a **string** | a number or a list has no obvious grouping — bucket it yourself |
| **2 or more** values | one value is nothing to compare |
| **fewer values than trajectories** | a value per trajectory identifies them rather than groups them, which keeps ids and timestamps out |
| **at most 8** values | beyond that it is a wall, not a comparison |
| for the delivery split: **every step of a trajectory agrees** | one that mixes two has no single value |

**Every run says which labels it is using, and why it dropped the rest:**

```
[agentic] splitting the report by: tier
[agentic]   not call_kind: one value only, nothing to compare
[agentic]   not task: names the trajectory rather than grouping it
```

`--check-dataset` prints the same verdicts before any GPU time is spent.

## The flags

| Flag | Default | What it does |
|---|---|---|
| `--base-url` `--model` | *required* | the model under test |
| `--dataset` | built-ins | a `.jsonl` path or a built-in name. Repeatable |
| `--check-dataset` | — | load, report, stop. Touches no endpoint |
| `--num-steps` | 100 | how many steps to run. Trajectories are whole, so it may overshoot |
| `--budget` | none | wall clock (`90s`, `20m`, `1h`). Stops at the deadline, ends early if the data runs out |
| `--concurrency` | 4 | trajectories in flight. One worker takes a whole trajectory |
| `--num-inference-steps` | 20 | denoising steps |
| `--gen-param K=V` | — | any other generation field, repeatable |
| `--image-seed` | 42 | sent with each request, so a rerun repeats |
| `--seed` | 0 | which trajectories get sampled. Keep at 0 to compare models on the same ones |
| `--gpu-hour-price` `--num-gpus` | — | turns the run into cost per acceptable image |
| `--smoke` | — | 10 steps per category, for CI |
| `--output-dir` `--timeout` | `outputs/…`, 600 | where it lands, per-request seconds |

## Time budget

`--budget 20m` stops at the deadline: whatever is in flight finishes, the rest is dropped.
Nothing is estimated up front — the dataset is already a balanced sample shuffled whole
trajectory by whole trajectory, so any prefix is itself balanced. `dataset_coverage` in the
report says how much was reached.

> An earlier version measured a rate first and trimmed to fit. The only moment to measure one is
> before the server has warmed up: it read 3 images/min for a model steadily serving far more,
> and spent a 20-minute budget on 85% of the data.

## Each model at its own settings

Holding every model to one set of flags measures the flags.

```bash
# MiniMax-H3-Image's PDD release fixes the step count and rejects anything else
--num-inference-steps 6

# Qwen-Image-Edit's own script: 50 steps, true CFG, a whitespace negative prompt
--num-inference-steps 50 --gen-param true_cfg_scale=4.0 --gen-param 'negative_prompt= '
```

The report records what was sent, because a score belongs to its settings. Dropping just that
whitespace `negative_prompt` moved one model from 71.9% to 51.7% on the same data: the server
validates it away, but the pipeline uses it to decide whether CFG runs at all.

## Categories

| Category | Mode | Checks |
|---|---|---|
| `coloring_page` | generate | no colour, no shading, ink amount, no solid fill, enough closed regions, aspect |
| `photo_edit` | edit | the edit changed something, aspect, and — where the dataset names a region to keep — that it survived |

Preservation is checked only on a named region. Applied to the whole frame it is inverted: a
model that regenerates the image to make the edit scores low everywhere, while one that returns
its input scores perfectly.

**Adding one:** a module under `scorers/` exposing `score(image, step)` that returns an object
with `.passed` and `.to_dict()`, plus one entry in `SCORERS`. Nothing else names a category.

Resist a check that is right for most images of a kind but wrong for the rest: a wrong
structural check is worse than none, because it rejects correct images silently.

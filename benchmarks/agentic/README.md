# Agentic Image Benchmark

Measures image models the way an LLM agent uses them: a tool called while building something
else, whose output nobody inspects before it is used. The unit is the **trajectory** — one
task's ordered image steps — because that is what an agent delivers. A book whose third page
failed is not 95% delivered; it is a book the agent has to redo.

Quality and serving are reported together, so a run answers what share of **tasks** arrive
usable, and with a GPU price, **what an acceptable image costs**.

Scoring here is programmatic: each category's checks say whether an image is a usable artefact
of its kind. They cannot say whether it is the image the request described — a model answering
every prompt with the same tidy grid passes them — so the acceptance rate is an **upper bound**,
and the report says so. A VLM judge that closes that gap is a follow-up.

## Run

```bash
vllm-omni serve <model> --port 8000

python benchmarks/agentic/run_agentic_bench.py \
  --base-url http://localhost:8000/v1 --model <model> \
  --num-steps 100 --concurrency 4 --gpu-hour-price 2.0
```

Writes `steps.json`, `results.json` (per image: latency, every check, pass/fail),
`summary.json` and the images under `outputs/agentic_bench/<model>_<timestamp>/`.

`--smoke` runs 10 steps per category, for CI.

## The flags

| Flag | Default | What it does |
|---|---|---|
| `--base-url` | *required* | The model under test, e.g. `http://localhost:8000/v1` |
| `--model` | *required* | Its name as served |
| `--dataset` | built-in samples | A `.jsonl` path, or a built-in name. Repeatable |
| `--num-steps` | 100 | How many image steps to run. Trajectories are taken whole, so this may overshoot |
| `--budget` | none | Wall-clock limit (`90s`, `20m`, `1h`). Stops at the deadline; finishes early if the data runs out |
| `--concurrency` | 4 | Trajectories in flight. One worker takes a whole trajectory |
| `--check-dataset` | — | Load, report, and stop. Touches no endpoint |
| `--smoke` | — | 10 steps per category, for CI |
| `--num-inference-steps` | 20 | Denoising steps |
| `--gen-param K=V` | — | Any other generation field, repeatable. See below |
| `--image-seed` | 42 | Sent with each request, so a rerun repeats |
| `--seed` | 0 | Which trajectories get sampled. Keep at 0 to compare models on the same ones |
| `--gpu-hour-price` | none | With `--num-gpus`, turns the run into cost per acceptable image |
| `--num-gpus` | 1 | GPUs behind the endpoint, for that cost |
| `--output-dir` | `outputs/agentic_bench` | Where the run lands |
| `--timeout` | 600 | Per-request seconds |

Run `--help` for the full list.

## The unit is the trajectory

A trajectory is one task's steps, in order. It is delivered only if **every** step passes, and
it is also the unit of work: a worker takes a whole trajectory, and a step that edits an earlier
step's output waits for it. A task whose steps happen not to depend on each other is still one
trajectory, because it is still delivered as one thing.

Sampling, the time budget and the worker pool all take trajectories whole, so a count may
overshoot `--num-steps` rather than split one.

## Scoring a trajectory of edits

A step may edit an image rather than generate one. Give it a source and it goes to the edit
endpoint:

- `source_image` — a path, absolute or relative to the dataset file;
- `source_from_step` — the number of an earlier step in the same trajectory, resolved at run
  time from what that step produced.

If the earlier step produced nothing, the later step is recorded as a trajectory outcome
(`source step N produced nothing`), not as a model failure.

## Bringing your own requests

The benchmark owns the format and the loader, not the corpus. Export one JSON object per line:

```json
{"id": "any-unique-string", "category": "photo_edit", "task": "t-17", "step": 2,
 "prompt": "change the background to a park", "size": "512x512",
 "source_from_step": 1, "edit_kind": "background_change"}
```

Ten keys are reserved and mean something to the runner:

| Key | Meaning |
|---|---|
| `id` | unique; names the output file. Any string — nothing is parsed out of it |
| `category` | picks the scorer |
| `prompt` | sent to the model |
| `size` or `aspect_ratio` | `1024x1024`, or `3:4` for the nearest servable size at that ratio |
| `task` | **which trajectory this step belongs to.** Steps sharing a `task` are one deliverable |
| `step` | its position in that trajectory |
| `task_steps` | how many steps the trajectory has, so a short one is reported as partly scorable rather than delivered |
| `source_image` | a path: this step edits that file |
| `source_from_step` | this step edits what step N of the same trajectory produced |

## Your own labels

**Every other key travels with the request into `meta`, and the report splits by it.** This is
how a team gets the benchmark to answer questions about its own workload without changing any
code here.

Put the label on **every step of a trajectory** — the runner reads it from the steps, because
that is where a flat file can carry it:

```json
{"id": "a-1", "category": "coloring_page", "task": "a", "step": 1, "task_steps": 2,
 "prompt": "...", "tier": "eco"}
{"id": "a-2", "category": "coloring_page", "task": "a", "step": 2, "task_steps": 2,
 "prompt": "...", "tier": "eco"}

{"id": "b-1", "category": "coloring_page", "task": "b", "step": 1, "task_steps": 2,
 "prompt": "...", "tier": "eco"}
{"id": "b-2", "category": "coloring_page", "task": "b", "step": 2, "task_steps": 2,
 "prompt": "...", "tier": "eco"}

{"id": "c-1", "category": "coloring_page", "task": "c", "step": 1, "task_steps": 2,
 "prompt": "...", "tier": "auto"}
{"id": "c-2", "category": "coloring_page", "task": "c", "step": 2, "task_steps": 2,
 "prompt": "...", "tier": "auto"}
```

Three trajectories: `a` and `b` are `eco`, `c` is `auto`. Say `a` and `c` deliver and `b` does
not. The report then grows two sections for `tier` — one per unit:

```
  trajectories delivered by tier        <- whole tasks: every step passed
      eco                    50%   of 2      (a delivered, b did not)
      auto                  100%   of 1      (c delivered)

  images by tier                        <- single images
      eco                  75% accepted      (3 of a's and b's 4 images)
      auto                100% accepted      (both of c's)
```

Both are worth reading, and they are not the same number: `eco` images are at 75% while `eco`
*trajectories* are at 50%, because one bad image takes its whole trajectory down with it. That
gap is the thing this benchmark exists to show, and it widens with trajectory length.

### Which labels become a split

Four rules, and `--check-dataset` applies the same ones, so what it promises is what arrives:

| Rule | Why |
|---|---|
| The value must be a **string** | A number or a list has no obvious grouping. Bucket it yourself: `"length": "long"` |
| At least **two values** | One value is nothing to compare |
| **Fewer values than trajectories** | A different value on every trajectory identifies them rather than grouping them — which is how an id or a timestamp stays out of the report |
| At most **eight values** | Beyond that the section is a wall rather than a comparison |

For the delivery split there is a fifth: **every step of a trajectory must agree on the value**.
One that mixes two has no single value, and filing it under whatever its first step said would
be a guess. A label that varies within a trajectory can still split the image rate.

Ask before you run:

```bash
python benchmarks/agentic/run_agentic_bench.py \
  --base-url unused --model unused --dataset ./my_requests.jsonl --check-dataset
```

```
[agentic] 36 trajectories, 169 steps from ./my_requests.jsonl, categories: coloring_page
[agentic] your own fields, and whether the report can split by them:
             call_kind            no: one value only, nothing to compare
             task                 no: names the trajectory rather than grouping it
             tier                 yes: 2 values across 36 trajectories
[agentic] ready: 36 trajectories, 169 steps would run
```

If a label you expected is missing, this is where it says why.

`category` selects the scorer, so it has to name one that exists (`coloring_page`,
`photo_edit`). A record naming anything else is counted and named rather than guessed at.

## Fitting a time budget

```bash
--budget 20m
```

The run stops at the deadline: whatever is in flight finishes, the rest is dropped. Nothing is
estimated up front — the dataset is already a balanced sample shuffled whole trajectory by whole
trajectory, so whatever prefix the deadline allows is itself balanced. The report carries
`dataset_coverage`, so a budgeted run is never read as having measured everything.

Earlier this measured a rate first and trimmed the dataset to fit. The only moment to measure
one is before the server has warmed up: that read 3 images/min for a model steadily serving far
more, and spent a 20-minute budget on 85% of the data.

## Running a model at its published settings

Models disagree about how they should be called, and holding them to one set of flags measures
the flags. `--gen-param KEY=VALUE` is repeatable and passes fields through to the request:

```bash
# MiniMax-H3-Image's PDD release fixes the step count and rejects anything else
--num-inference-steps 6

# Qwen-Image-Edit's own script uses 50 steps, true CFG and a whitespace negative prompt
--num-inference-steps 50 --gen-param true_cfg_scale=4.0 --gen-param 'negative_prompt= '
```

The report records what was sent, because a score belongs to its settings. Dropping just that
whitespace `negative_prompt` moved one model from 71.9% to 51.7% on the same data: the server
validates it away, but the pipeline uses it to decide whether classifier-free guidance runs.

## Categories

| Category | Mode | Checks |
|---|---|---|
| `coloring_page` | generate | no colour, no shading, ink amount, no solid fill, enough closed regions, aspect |
| `photo_edit` | edit | the edit changed something, aspect, and — where the dataset names a region to keep — that it survived |

Preservation is checked only on a region the dataset names. Applied to the whole frame it is
inverted: a model that regenerates the image to make the edit scores low everywhere, while one
that returns its input scores perfectly.

## Adding a category

One module under `scorers/` exposing `score(image, step)` that returns an object with `.passed`
and `.to_dict()`, plus one entry in `SCORERS` in `bench.py`. Nothing else in the runner names a
category, and the report finds its dimensions from `meta`.

Resist putting a check in that is right for most images of a kind but wrong for the rest: a
wrong structural check is worse than none, because it rejects correct images silently.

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

Reserved keys: `id`, `category`, `prompt`, `size`, `aspect_ratio`, `task`, `step`,
`task_steps`, `source_image`, `source_from_step`. **Everything else travels with the request**
into `meta`, where a scorer can read it and the report groups by it — a field with at least two
values and one repeat becomes a breakdown, including a breakdown of the delivery rate. No code
change is needed to report along your own dimensions.

`category` selects the scorer, so it has to name one that exists (`coloring_page`,
`photo_edit`). A record naming anything else is counted and named rather than guessed at.

Check an export before spending GPU time on it:

```bash
python benchmarks/agentic/run_agentic_bench.py \
  --base-url unused --model unused --dataset ./my_requests.jsonl --check-dataset
```

It reports what loaded, what was skipped and why, the sizes the requests resolved to, and which
of your fields will become report dimensions. It touches no endpoint.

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

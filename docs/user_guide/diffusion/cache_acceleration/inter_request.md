# Inter-Request Cache Reuse Guide

## Table of Content

- [Overview](#overview)
- [How It Works](#how-it-works)
- [Quick Start](#quick-start)
- [Example Scripts](#example-scripts)
- [Configuration Parameters](#configuration-parameters)
- [Combined with Cache-DiT](#combined-with-cache-dit)
- [Persistent Cache](#persistent-cache)
- [Best Practices](#best-practices)
- [Troubleshooting](#troubleshooting)

---

## Overview

The **inter-request cache** (Chorus Stage-1) accelerates text-to-image generation by reusing
DiT computation results across different requests. When multiple requests share the same or
semantically similar prompts, previously computed denoising latents can be reused, avoiding
redundant computation and providing significant end-to-end speedup.

### Three Cache Tiers

| Tier | Match Condition | Speedup | Quality |
| ------ | ---------------- | --------- | --------- |
| **Exact hit** | Identical prompt + seed + params | Skip all DiT steps | Replay the cached output |
| **Semantic hit** | Compatible sampling settings and sufficient CLIP similarity | Resume from a cached step | Output can change |
| **Miss** | No match | No speedup (compute & cache) | Normal |

Only **text-prompt** requests with an **explicit seed** and a worker-created
random number generator are eligible. The offline image and video examples
pass the seed alone whenever inter-request caching is enabled.
See [Cache safety](#cache-safety) for exclusions.

Cross-request reuse currently applies to full, non-streaming pipeline requests.
Waves with cross-stage payloads, scheduler-managed KV metadata or an attention
schedule follow their normal forward path. Pipelines without a denoising-step
hook also follow their normal forward path. Pipelines with a registration hook but
without a supported resume loop can replay exact hits.

The engine rejects this backend with `hsdp_data_parallel` or DLO AllGather
across data-parallel ranks. With DLO and multiple data-parallel ranks, use
rank-local weight transfer.

The standard Qwen-Image deterministic Euler loop supports semantic resume.
Wan2.2 full-pipeline text-to-video supports semantic resume with its Euler solver.
The default Wan UniPC solver needs its previous model predictions and timestep history.
A similar prompt therefore runs the full schedule from fresh noise under UniPC. An
identical seeded request can still replay the completed video.

---

## How It Works

1. **Exact matching**: Each request's full parameter set (prompt, seed, dimensions, guidance
   scale, steps, etc.) is hashed into a cache key. An exact match replays the completed pipeline output without
   running DiT. For decoded Wan video, the cache retains the tensor and its media
   description. Transport preparation then uses the current request's settings.

2. **Semantic matching (optional)**: When CLIP is configured, a text embedding is computed for
   the incoming prompt and compared (via vectorized cosine similarity) against all cached prompt
   embeddings with compatible negative prompts, guidance and noise schedules. If the
   pipeline supports resume and similarity exceeds the threshold, the cached entry's per-step latents are used
   to **resume** denoising from an intermediate step rather than starting from scratch.

3. **Hybrid similarity** combines text similarity with a sigmoid penalty based on
   text-to-image similarity. With `inter_request_use_t2i_penalty=True` and a full CLIP
   model, a background worker encodes the cached CPU copy of an already decoded
   RGB image. This requires no extra VAE decode. Semantic matching uses text alone
   for explicit latent outputs, videos, and models without an image encoder.
   It also uses text alone while encoding is pending or if both workers are busy
   when an image is stored.

---

## Quick Start

### Basic Usage

Inter-request caching is off by default. Use `--enable-inter-request-cache` with
`vllm serve --omni` or the offline image and video examples. In Python, pass
`enable_inter_request_cache=True` to `Omni`. In deployment YAML, set
`enable_inter_request_cache: true` on the diffusion stage alongside `cache_config`.

```python
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

omni = Omni(
    model="Qwen/Qwen-Image",
    enable_inter_request_cache=True,
    cache_config={
        "inter_request_max_entries": 1000,
        "inter_request_max_memory_gb": 16.0,
        "inter_request_persistent_cache_dir": "./persistent_cache",
    },
)

# First request: cache miss, computes and stores
outputs = omni.generate(
    "a cup of coffee on the table",
    OmniDiffusionSamplingParams(num_inference_steps=50, seed=142),
)

# Same prompt + params: exact hit, skips all DiT computation
outputs = omni.generate(
    "a cup of coffee on the table",
    OmniDiffusionSamplingParams(num_inference_steps=50, seed=142),
)
```

### With Semantic Matching (CLIP)

```python
omni = Omni(
    model="Qwen/Qwen-Image",
    enable_inter_request_cache=True,
    cache_config={
        "inter_request_max_entries": 1000,
        "inter_request_max_memory_gb": 16.0,
        "inter_request_persistent_cache_dir": "./persistent_cache",
        "inter_request_clip_model_path": "/path/to/clip-vit-large-patch14",
        "inter_request_clip_threshold": 0.65,
        "inter_request_clip_min_skip": 5,
        "inter_request_clip_max_skip_ratio": 0.5,
    },
)
```

---

## Example Scripts

### Offline Inference

```bash
python3 examples/offline_inference/text_to_image/text_to_image.py \
    --model /path/to/Qwen-Image \
    --enable-inter-request-cache \
    --persistent-cache-dir ./persistent_cache \
    --max-entries 1000 \
    --max-memory-gb 16.0 \
    --clip-model-path /path/to/clip-vit-large-patch14 \
    --clip-threshold 0.65
```

```bash
python3 examples/offline_inference/text_to_video/text_to_video.py \
    --model Wan-AI/Wan2.2-T2V-A14B-Diffusers \
    --enable-inter-request-cache \
    --persistent-cache-dir ./persistent_cache \
    --seed 42
```

### Online Serving

Start one model at a time with `vllm serve --omni`. Run the corresponding `curl`
command twice in another terminal to exercise exact replay. Keep the prompt,
seed and sampling parameters identical and send both requests to the same replica.
Check the worker log for `Inter-request cache HIT` on the second request.

#### Images

```bash
vllm serve Qwen/Qwen-Image --omni --port 8091 --enable-inter-request-cache
```

```bash
curl -fsS http://127.0.0.1:8091/v1/images/generations \
    -H 'Content-Type: application/json' \
    -d '{"prompt":"A cup of coffee on a table","size":"512x512","seed":42}' \
    -o image.json
```

#### Videos

```bash
vllm serve Wan-AI/Wan2.2-T2V-A14B-Diffusers --omni --port 8091 --enable-inter-request-cache
```

Send multipart form data to `POST /v1/videos/sync` to receive MP4 bytes directly.
Use `POST /v1/videos` with the same fields for an asynchronous job.

```bash
curl -fsS http://127.0.0.1:8091/v1/videos/sync \
    -F 'prompt=A sailboat crossing a lake' -F 'size=832x480' \
    -F 'num_frames=81' -F 'seed=42' -o video.mp4
```

#### Optional cache settings

Both servers accept JSON via `--cache-config`. For example, to enable semantic
matching for Qwen-Image, point the server to a local CLIP checkpoint.

```bash
vllm serve Qwen/Qwen-Image --omni --port 8091 --enable-inter-request-cache \
    --cache-config '{"inter_request_clip_model_path": "/path/to/clip-vit-large-patch14", "inter_request_clip_threshold": 0.65}'
```

The standalone `run_server_with_cache.py` and `run_server_with_cache_video.py`
scripts enable inter-request caching by default. These unauthenticated helpers
are for local diagnostics only. The JSON endpoint `/v1/videos/generations`
is specific to the video helper.

---

## Configuration Parameters

Use the following keys in `cache_config` to tune the cache after enabling it.

| Parameter | Type | Default | Description |
| ----------- | ------ | --------- | ------------- |
| `inter_request_max_entries` | int | 100 | Maximum number of cached entries (LRU eviction) |
| `inter_request_max_memory_gb` | float | 4.0 | Maximum total memory for cached latents (GB). Without LMCache, entries beyond the budget are LRU-evicted entirely; `0` is only meaningful in LMCache mode (embedding shells only, heavy tensors tiered to disk) |
| `inter_request_persistent_cache_dir` | str \| None | None | Directory for snapshots that can be reused across restarts with matching inference settings |
| `inter_request_clip_model_path` | str \| None | None | Path to CLIP model for semantic matching; if None, only exact matching is used |
| `inter_request_clip_threshold` | float | 0.75 | CLIP text similarity threshold (τ) for semantic hit |
| `inter_request_clip_min_skip` | int | 5 | Minimum denoising steps to skip on a semantic hit |
| `inter_request_clip_max_skip_ratio` | float | 0.5 | Maximum skip ratio of total steps (when similarity ≈ 1.0) |
| `inter_request_use_t2i_penalty` | bool | True | Enable t2i sigmoid penalty in hybrid similarity scoring |
| `inter_request_lmcache_disk_dir` | str \| None | None | Root dir for LMCache CPU→disk tiering (see below); None disables tiering |
| `inter_request_lmcache_max_cpu_gb` | float | 5.0 | LMCache CPU pool size (GB) |
| `inter_request_lmcache_max_disk_gb` | float | 100.0 | Per-rank spill budget (GB), split equally between final tensors and LMCache steps |
| `inter_request_max_stored_steps` | int | 0 | Max per-entry step latents stored (0 = all steps); semantic-hit resume is clamped to this |

### CLI Flags (example scripts)

The offline image example supports all flags below. The offline video example
uses the first five and always disables the image penalty. For `vllm serve`,
use the corresponding keys in `--cache-config`.

| Flag | Maps to |
| ------ | --------- |
| `--persistent-cache-dir` | `inter_request_persistent_cache_dir` |
| `--max-entries` | `inter_request_max_entries` |
| `--max-memory-gb` | `inter_request_max_memory_gb` |
| `--clip-model-path` | `inter_request_clip_model_path` |
| `--clip-threshold` | `inter_request_clip_threshold` |
| `--clip-min-skip` | `inter_request_clip_min_skip` |
| `--clip-max-skip-ratio` | `inter_request_clip_max_skip_ratio` |
| `--no-t2i-penalty` | Sets `inter_request_use_t2i_penalty=False` |

---

## Combined with Cache-DiT

To combine inter-request reuse with [Cache-DiT](cache_dit.md), add
`--cache-backend cache_dit` on the CLI or `cache_backend="cache_dit"` in Python.
Other intra-request backends are unsupported and raise an error.

```bash
python3 examples/offline_inference/text_to_image/text_to_image.py \
    --model /path/to/Qwen-Image \
    --cache-backend cache_dit --enable-inter-request-cache \
    --persistent-cache-dir ./persistent_cache \
    --clip-model-path /path/to/clip-vit-large-patch14 \
    --clip-threshold 0.65
```

This applies cross-request reuse (exact/semantic hit) first, then intra-request
cache-dit acceleration (DBCache + TaylorSeer + SCM) for the remaining denoising steps.

Existing `cache_backend` values `inter_request` and `inter_request+cache_dit`
still enable reuse. The backend selector also accepts `cache_dit+inter_request`.
Combining any of these names with `--no-enable-inter-request-cache` or
`enable_inter_request_cache=False` raises a configuration error.

---

## Persistent Cache

Without LMCache, an entry that exceeds the entire memory budget is skipped
on insertion or snapshot restore. This leaves existing entries intact.

At clean shutdown, `inter_request_persistent_cache_dir` saves resident entries
as atomic snapshots containing the final output, available step latents,
embeddings and cache key. Startup loads complete snapshots under
`<dir>/<model-config-digest>/rank-<rank>/`. The digest covers the pipeline,
checkpoint, revision, dtype, quantization, parallel topology, startup LoRA
configuration and, for the composite backend, Cache-DiT settings.
If a quantization plugin has settings that cannot be fingerprinted, the
backend uses memory only.

Startup LoRA paths, scales, backend, application mode and fixed-adapter
status separate disk caches. Use a new path or cache directory if you
replace weights in place. Snapshots created before startup LoRA became part
of the digest are ignored, even when the service starts without an adapter.

## LMCache CPU→Disk Tiering (optional)

Set `inter_request_lmcache_disk_dir` to enable a process-local spill tier
(`pip install 'vllm-omni[inter_request]'`). Each rank owns a separate engine
and directory under `<dir>/<model-config-digest>/rank-<rank>/`.

- The entry limit counts both resident entries and entries backed by disk.
  Reaching the limit keeps resident tensors in memory until the byte budget
  is exceeded or another key needs the slot.
- Each process owns a subdirectory of `final_direct/`. Final tensors use
  half of `inter_request_lmcache_max_disk_gb` per rank. Files that exceed
  the remaining space after serialization are skipped. A skipped write
  can still serve hits while the tensor is resident. Eviction, replacement
  and clearing remove the associated files. Clean shutdown removes the
  process subdirectory.
- LMCache uses the other half for step latents under `steps/`. The
  in-memory index marks an entry recoverable after its writes complete.
- Under load, each rank can hold up to two in-flight writes. A full queue or
  failed write leaves the entry usable while its tensors remain in memory;
  after eviction it becomes a cache miss.
- Spill metadata lives in the running process. Clean shutdown drains writes;
  only entries retained in the snapshot directory can be loaded on restart.

## Cache Safety

The inter-request cache deliberately **refuses** to serve or store:

- **Image-conditioned requests** (`multi_modal_data` in the prompt, e.g.
  Qwen-Image-Edit / Wan2.2-i2v) — the conditioning image is not part of the
  key, so reuse could return an edit of the wrong source image.
- **Non-text prompts** (token / embedding / custom prompt objects) — no
  stable text identity.
- **Seedless requests**. Caching could silently make random samples deterministic.
- **Caller-provided generators**, including lists and requests that also
  specify a seed. An initial seed cannot identify the current generator state.
  This exclusion survives transfer to a separate worker process.
- **LoRA stacks**. Both lookup and storage are disabled when the normalized
  request still contains a list of adapters. The HTTP API normalizes a
  one-element array to a single adapter, which can use the cache. Its
  identity includes the adapter name, ID, path and scale.

---

## Best Practices

- **Start without CLIP**: Exact matching alone provides large speedup for repeated prompts
  with zero quality loss. Add CLIP semantic matching only when prompt diversity is expected.
- **Tune the threshold**: Lower `clip_threshold` → more semantic hits but potentially lower
  quality. `0.60–0.75` is a good range for most use cases.
- **Set `max_memory_gb` appropriately**: Cached latents can be large. Monitor memory usage
  and adjust the limit to avoid OOM.
- **Use persistent cache in production**: Set `persistent_cache_dir` to a stable path so the
  cache survives restarts and warms up quickly.

---

## Troubleshooting

### "CLIP model path does not exist" warning

The CLIP model path must be a local directory (not a HuggingFace repo ID). Download the model
first:

```bash
huggingface-cli download openai/clip-vit-large-patch14 --local-dir /path/to/clip-vit-large-patch14
```

### Semantic hits never trigger

- Verify the CLIP model loaded successfully (check logs for "CLIP model loaded successfully").
- Check that the model and solver support step resume. A Wan request using UniPC runs the full schedule for similar prompts.
- For a supported loop, compare the measured similarity with `clip_threshold`.
- Ensure cached entries have `clip_embedding` (entries cached before CLIP was configured will
  not be semantically searchable; clear the cache and re-populate).

### Cache not persisting across restarts

Ensure `inter_request_persistent_cache_dir` points to a writable directory and that the
process has permission to create files there.

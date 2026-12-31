# Feature Compatibility

This guide explains the compatibility matrix of different diffusion features in vLLM-Omni. You can use cache methods together with parallelism methods and other features to achieve optimal speed and efficiency.

## Overview

vLLM-Omni supports combining:

- **Cache methods** (TeaCache, Cache-DiT) with **Parallelism methods** (Ulysses-SP, Ring-Attention, CFG-Parallel, Tensor Parallelism), subject to the [incompatibilities](#incompatibilities) below
- **Multiple parallelism methods** together (e.g., Ulysses-SP + Ring-Attention, CFG-Parallel + Sequence Parallelism)
- **LoRA adapters** with most acceleration features
- **CPU offloading** with other memory optimization features

See the feature compatibility matrix in [Table](diffusion_features.md#feature-compatibility)

## Common Combinations

### 1. Cache + Sequence Parallelism (Recommended)

Best for: **Large images (>1536px) or videos**

Combines cache acceleration with sequence parallelism for maximum speedup on single-device-challenging workloads.

**Using TeaCache + Ulysses-SP:**

```bash
python examples/offline_inference/text_to_image/text_to_image.py \
  --model Qwen/Qwen-Image \
  --prompt "A beautiful mountain landscape" \
  --cache-backend tea_cache \
  --ulysses-degree 2
```

**Using Cache-DiT + Ring-Attention:**

```bash
python examples/offline_inference/text_to_image/text_to_image.py \
  --model Qwen/Qwen-Image \
  --prompt "A futuristic city" \
  --cache-backend cache_dit \
  --ring-degree 2
```

### 2. Cache + CFG-Parallel

Best for: **Image editing with Classifier-Free Guidance**

Accelerates both the diffusion process and CFG computation.

```bash
python examples/offline_inference/image_to_image/image_edit.py \
  --model Qwen/Qwen-Image-Edit \
  --prompt "make it sunset" \
  --negative-prompt "low quality, blurry" \
  --image input.png \
  --cache-backend cache_dit \
  --cfg-parallel-size 2 \
  --cfg-scale 4.0
```

### 3. CFG-Parallel + Sequence Parallelism

Best for: **Large resolution image editing with CFG**

Combines both CFG branch splitting and sequence parallelism for maximum GPU utilization.

**CFG-Parallel + Ulysses-SP:**

```bash
python examples/offline_inference/image_to_image/image_edit.py \
  --model Qwen/Qwen-Image-Edit \
  --prompt "transform into autumn scene" \
  --negative-prompt "low quality" \
  --image input.png \
  --cfg-parallel-size 2 \
  --ulysses-degree 2 \
  --cfg-scale 4.0
```

Cache-DiT is intentionally omitted from this combination: it rejects CFG
parallelism combined with sequence or tensor parallelism. See
[Incompatibilities](#incompatibilities) for the alternatives.

### 4. Hybrid Ulysses + Ring + Vae tiling

Best for: **Very large images or videos on multiple devices**

Combines Ulysses-SP (all-to-all) with Ring-Attention (ring P2P) for scalable parallelism.

```bash
python examples/offline_inference/text_to_image/text_to_image.py \
  --model Qwen/Qwen-Image \
  --prompt "Epic fantasy landscape" \
  --cache-backend cache_dit \
  --ulysses-degree 2 \
  --ring-degree 2 \
  --num-inference-steps 50 \
  --width 2048 \
  --height 2048 \
  --vae-use-tiling
```

### 5. Cache + Tensor Parallelism

Best for: **Large models that don't fit in single GPU memory**

Reduces per-GPU memory usage while maintaining cache acceleration.

```bash
python examples/offline_inference/text_to_image/text_to_image.py \
  --model Tongyi-MAI/Z-Image-Turbo \
  --prompt "A cat reading a book" \
  --cache-backend tea_cache \
  --tensor-parallel-size 2 \
  --num-inference-steps 9 \
```

## Online Serving

### Cache + Sequence Parallelism

```bash
# TeaCache + Ulysses-SP
vllm serve Qwen/Qwen-Image --omni --port 8091 \
  --cache-backend tea_cache \
  --cache-config '{"rel_l1_thresh": 0.2}' \
  --usp 2

# Cache-DiT + Ring-Attention
vllm serve Qwen/Qwen-Image --omni --port 8091 \
  --cache-backend cache_dit \
  --cache-config '{"Fn_compute_blocks": 1, "max_warmup_steps": 8}' \
  --ring 2
```

### Cache + CFG-Parallel

```bash
vllm serve Qwen/Qwen-Image-Edit --omni --port 8091 \
  --cache-backend cache_dit \
  --cfg-parallel-size 2
```

### Multiple Parallelism Methods

```bash
# CFG-Parallel + Ulysses-SP (4 GPUs total; Cache-DiT is not included)
vllm serve Qwen/Qwen-Image-Edit --omni --port 8091 \
  --cfg-parallel-size 2 \
  --usp 2

# Hybrid Ulysses + Ring (4 GPUs total)
vllm serve Qwen/Qwen-Image --omni --port 8091 \
  --cache-backend cache_dit \
  --usp 2 \
  --ring 2
```

Cache-DiT is omitted from the first command because it cannot be combined with
CFG parallelism and Ulysses-SP; see
[Incompatibilities](#incompatibilities).

### MixFusion (Mixed-Resolution Step Batching)

Best for: **Serving Qwen-Image with concurrent requests at different resolutions**

MixFusion packs mixed-resolution requests into a single denoise step batch
(ragged latents) instead of splitting them into separate resolution groups,
raising throughput when traffic mixes resolutions.

```bash
# Server-level enablement
vllm serve Qwen/Qwen-Image --omni --port 8091 \
  --enable-mixfusion \
  --mixfusion-min-chunk-tokens 256 \
  --mixfusion-max-chunks 128
```

| Flag | Default | Effect |
| --- | --- | --- |
| `--enable-mixfusion` / `--no-enable-mixfusion` | off | Let the scheduler pack mixed-resolution requests into one step batch |
| `--mixfusion-min-chunk-tokens` | 256 | Minimum packed-chunk token count below which a candidate is not packed |
| `--mixfusion-max-chunks` | 128 | Maximum number of chunks in one packed forward |

MixFusion requires a pipeline that declares `supports_mixfusion` (currently
Qwen-Image only). On any other pipeline, server-level `--enable-mixfusion`
fails at startup; a request-level `extra_args={"enable_mixfusion": True}` is a
safe no-op and requests keep batching by resolution.

MixFusion only mixes resolutions in step execution. When server-level
`--enable-mixfusion` is set, step execution is enabled automatically (a
warning is logged if it was off), so the command above works without
`--step-execution`. Request-level `extra_args` in request mode remain a no-op.

Constraints on the packed path:

- **Model configuration**: the loaded model must expose a packing plan and
  a request-layout declaration. SP, CFG parallel and conflicting forward
  hooks keep requests on ordinary dense scheduling; the engine reports the
  reason at initialization.
- **Request inputs**: currently Qwen-Image text-to-image requests are eligible.
  Other inputs keep the ordinary pipeline's support and compatibility limits.
- **Chunk policy**: the scheduler checks the full candidate batch. Requests
  that cannot join it remain waiting; a request that cannot meet the limits
  alone uses dense execution. Dense batches retain resolution constraints.
- **CFG**: sequential true-CFG is supported; CFG parallel is not packed.
- **Attention backend**: native multi-document varlen is optional. Dense
  backends use attention-only buckets (equal image lengths with text masks,
  or exact joint lengths without masks). Mixed-resolution scheduling remains
  enabled, including on NPU; there is no varlen-kernel speedup on this path.
- **Runtime validation**: the worker builds a layout for the scheduler's
  selected batch using actual prepared tensors. Chunk size is recomputed when
  the layout changes, including removal of requests that fail preparation.
  Unexpected token-count or runtime-capability changes fail explicitly rather than
  silently splitting the denoise batch.

## Limitations

### Incompatibilities

- **TeaCache + Cache-DiT**: These two cache methods cannot be used together. Only one cache backend can be active at a time. Attempting to enable both will result in an error.

- **Cache-DiT + CFG-Parallel + Sequence/Tensor Parallelism**: The shared Cache-DiT backend rejects CFG parallelism combined with sequence or tensor parallelism for every Cache-DiT pipeline. Cache decisions are kept local to each CFG branch and are not synchronized across shards of that branch, so shards could choose different middle-block skips and leave collectives unbalanced. It raises `ValueError` when `cfg_parallel_size > 1` together with `sequence_parallel_size > 1` or `tensor_parallel_size > 1`. Disable Cache-DiT or set `sequence_parallel_size=1` and `tensor_parallel_size=1`. CFG parallelism alone and sequence or tensor parallelism alone remain supported with Cache-DiT where the model supports them.

### Partial Support

- **SoulX-FlashHead Lite** accepts a recording or incremental Python audio. Enable step execution together with `diffusion_streaming_output=True` to receive up to 24 frames and the corresponding audio per step. Ulysses splits the spatial tokens of each frame. Cache-DiT requires one GPU and `max_num_seqs=1`. Its default four warmup steps cover a whole chunk. The synchronous HTTP endpoint returns one MP4. See the [H20 recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Soul-AILab/SoulX-FlashHead-Lite-H20.md).
- **SoulX-FlashHead Pro** uses the Wan VAE and emits up to 28 frames per chunk. Both variants accept incremental 16 kHz speech through AsyncOmni with streaming step execution. Pro was tested on one GPU without Cache-DiT.

- **Tensor Parallelism — Text Encoder Not Sharded**: TP currently only shards the DiT blocks. Each TP rank retains a **full copy of the text encoder weights**, leading to significant GPU memory overhead proportional to TP degree. Tracked in [Issue #771](https://github.com/vllm-project/vllm-omni/issues/771).

- **CPU Offloading — Strategies Are Mutually Exclusive**: Distributed layerwise, layerwise, and model-level offload should not be enabled together. Selection priority is distributed layerwise, then layerwise, then model-level.

- **CPU Offloading — VAE stays on GPU**: Both offloading strategies keep the VAE on GPU at all times. For high-resolution generation, VAE decode can still cause OOM. Mitigate by combining with `vae_use_tiling=True` or VAE Patch Parallelism.

- **VAE Patch Parallelism — DistributedVaeExecutor Required**: VAE Patch Parallelism is only enabled for models that have `DistributedVaeExecutor`. Unsupported models will silently ignore `vae_patch_parallel_size`, and use sequential vae tiling instead.

### Configuration Constraints

- **GPU Count Must Match Parallel Degrees**: Total GPU count must satisfy:
  ```text
  total_gpus = ulysses_degree × ring_degree × allgather_degree × cfg_parallel_size × tensor_parallel_size
  ```
  Any mismatch will cause a configuration error at startup. `allgather_degree > 1` may be combined with `ulysses_degree > 1`, but not with `ring_degree > 1`.

- **VAE Patch Parallel Size ≤ DiT Process Group Size**: `vae_patch_parallel_size` reuses the DiT process group and cannot exceed it. Larger values are automatically clamped with a warning.

- **Model-Specific TP Constraints**: Some models impose divisibility constraints on TP size. For example, Z-Image Turbo (`num_heads=30`) only supports `tensor_parallel_size=2`. Check [Supported Models](diffusion_features.md#supported-models) for per-model constraints.

- **AURA_v2 Stage1 — Native Hybrid Prefix Cache, No Async Scheduling**: The AURA_v2 thinker (`AuraQwen3_5ForConditionalGeneration`) uses Qwen3.5 hybrid attention. It sets `uses_native_kv_cache_only`, and the shipped profiles set Stage1 `enable_prefix_caching: true`, so hits reuse vLLM's KV and GDN state. The omni single-group output cache does not apply. The shipped profiles keep Stage1 `async_scheduling: false`. The MRV2 two-token processor does not read the output list, so that setting is conservative and not measured for V2. The shipped profile keeps Stage1 temperature at 0.2 and sets `async_chunk: true` for Talker to Code2Wav. See [Full-Duplex Runtime (AURA_v2)](../design/aura_v2_duplex.md).

## Troubleshooting

### Performance Not Scaling

**Symptoms:** Adding more GPUs doesn't improve speed proportionally

**Solutions:**

1. Check GPU communication bandwidth (use `nvidia-smi topo -m`)
2. Reduce parallelism degree if communication overhead is high
3. For very long sequences, prefer Ring-Attention over Ulysses-SP
4. Ensure batch size is large enough to saturate GPUs

### Out of Memory with Parallelism

**Symptoms:** OOM errors when combining methods

**Solutions:**

1. Enable Tensor Parallelism to shard weights
2. Reduce resolution or batch size
3. Combine with memory efficient methods, such as cpu offloading

### Configuration Errors

**Symptoms:** Errors about invalid parallel configuration

**Solutions:**

1. Verify total GPU count matches: `ulysses × ring × cfg × tp`
2. Check model supports all enabled methods
3. Ensure divisibility constraints (e.g., Z-Image TP=1 or 2 only)

## See Also

- [Diffusion Acceleration Overview](diffusion_features.md) - Main acceleration guide

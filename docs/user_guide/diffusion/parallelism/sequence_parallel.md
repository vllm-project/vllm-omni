# Sequence Parallelism Guide

## Table of Content

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Example Script](#example-script)
- [Best Practices](#best-practices)
- [Troubleshooting](#troubleshooting)
- [Summary](#summary)

---

## Overview

Sequence parallelism splits the input along the sequence dimension across multiple GPUs, allowing each device to process only a portion of the sequence. vLLM-Omni provides 1.5x-3.6x speedup for large images and videos using DeepSpeed Ulysses, Ring-Attention, or hybrid approaches. Use sequence parallelism when generating high-resolution images/videos that don't fit on a single GPU or require faster inference.

See supported models list in [Diffusion Features - Supported Models](../../diffusion_features.md#supported-models).

**Supported Methods:**

- **DeepSpeed Ulysses Sequence Parallel (Ulysses-SP)** ([paper](https://arxiv.org/pdf/2309.14509)): Uses all-to-all communication for subset of attention heads per device
- **Ring-Attention** ([paper](https://arxiv.org/abs/2310.01889)): Uses ring-based P2P communication with sharded sequence dimension throughout
- **Hybrid Ulysses + Ring**: Combines both for larger scale parallelism (`ulysses_degree × ring_degree`)
- **AllGather-KV**: Keeps Q sequence-sharded and all-gathers only K/V per attention layer. Especially useful for GQA denoisers where K/V have substantially fewer heads than Q (BAGEL first).
- **Ulysses × AllGather-KV**: A two-dimensional topology where Ulysses shards attention heads and AllGather-KV makes K/V global (`ulysses_degree × allgather_degree`)

---

## Quick Start

### Basic Usage - Ulysses-SP

Simplest working example with Ulysses Sequence Parallel:

```python
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.diffusion.data import DiffusionParallelConfig

omni = Omni(
    model="Qwen/Qwen-Image",
    parallel_config=DiffusionParallelConfig(ulysses_degree=2)  # Enable Ulysses-SP
)

outputs = omni.generate(
    "A cat sitting on a windowsill",
    OmniDiffusionSamplingParams(num_inference_steps=50, width=1024, height=1024),
)
```

!!! note "Experimental UAA mode"
    `ulysses_mode="advanced_uaa"` is an experimental extension to Ulysses-SP. It lets Ulysses attention handle arbitrary sequence lengths and arbitrary attention head counts without relying on `attention_mask`-based token padding.

    In hybrid Ulysses + Ring mode, Ring still requires every rank in the same ring group to observe the same post-Ulysses sequence length. If that condition is not met, vLLM-Omni raises a validation error instead of entering the ring kernel with inconsistent shapes.

To enable the experimental UAA mode, use a model/configuration that requires it. For example, `Tongyi-MAI/Z-Image-Turbo` has 30 attention heads, so `ulysses_degree=4` requires UAA because 30 is not divisible by 4:

```python
omni = Omni(
    model="Tongyi-MAI/Z-Image-Turbo",
    parallel_config=DiffusionParallelConfig(
        ulysses_degree=4,
        ulysses_mode="advanced_uaa",
    ),
)
```

### Alternative Methods

**Ring-Attention** (better for very long sequences):

```python
omni = Omni(
    model="Qwen/Qwen-Image",
    parallel_config=DiffusionParallelConfig(ring_degree=2)  # Enable Ring-Attention
)
```

**Hybrid Ulysses + Ring** (for larger scale):

```python
omni = Omni(
    model="Qwen/Qwen-Image",
    parallel_config=DiffusionParallelConfig(ulysses_degree=2, ring_degree=2)  # 4 GPUs total
)
```

**AllGather-KV** (BAGEL first):

```python
omni = Omni(
    model="ByteDance-Seed/BAGEL-7B-MoT",
    deploy_config="vllm_omni/deploy/bagel_allgather_kv4.yaml",
    parallel_config=DiffusionParallelConfig(allgather_degree=4),
)
```

AllGather-KV trades replicated full-sequence K/V memory for lower communication
volume. Plain AllGather-KV sets `ulysses_degree=1` and `ring_degree=1`; the
general strategy may be combined with Ulysses as described below, but not with
Ring. For parallel degree `P` and GQA head ratio `R = Hq / Hkv`, its per-rank
communication volume relative to Ulysses is `P / (R + 1)` (ignoring collective
implementation overhead). BAGEL has `R=7`, so `allgather_degree=4` communicates
half as many bytes as Ulysses-SP 4.

BAGEL's complete-request `generate_image` path launches asynchronous K/V
All-Gathers between independent K, V, and Q projections, so the communication
can be fully hidden when the V/Q projection window covers the collective
latency. When `step_execution=False`, `cfg_parallel_size=1`, and no custom
scheduler, trajectory collection, or frame conditioning is requested, it also
keeps the latent shard local across the denoising loop and gathers once for VAE
decode. Stepwise `denoise_step` and CFG-parallel execution still gather the
latent every step. Both optimizations apply to plain AllGather-KV only
(`ulysses_degree=1`); Ulysses × AllGather-KV runs BAGEL on the regular path
without them. Full K/V must fit on each rank, sequence shards must be equal
and unmasked, and quantized QKV projections must expose independent projection
slices to use the overlap path. A ready-made recipe is
`vllm_omni/deploy/bagel_allgather_kv4.yaml`.

**Ulysses × AllGather-KV** (4 GPUs total, no Ring in the attention computation):

```python
omni = Omni(
    model="Qwen/Qwen-Image",
    parallel_config=DiffusionParallelConfig(ulysses_degree=2, allgather_degree=2)
)
```

### Ulysses × AllGather-KV

This topology reaches larger SP degrees without putting Ring Attention on the
critical path. Each rank starts from `[B, S / (U × A), H, D]` and the forward is:

```text
Ulysses all-to-all (U group):  Q, K, V → [B, S / A,     H / U, D]
K/V AllGather     (A group):   K, V    → [B, S,         H / U, D]
local-Q / global-KV attention: O       → [B, S / A,     H / U, D]
reverse Ulysses all-to-all:    O       → [B, S / (U × A), H,    D]
```

The kernel always sees a local-Q/global-KV problem, so the full global sequence
is materialized in a single, ordered K/V tensor. That matters for attention
backends that need stable global K/V indexing — sparse-mask generation in
particular — which is awkward under Ring Attention because Ring keeps K/V
block-local and owns distributed attention itself.

Choosing between the two 4-GPU options is mostly about the attention backend: if
the backend can consume a global K/V tensor, prefer Ulysses × AllGather-KV; if
the sequence is large enough that materializing global K/V does not fit, use
Ulysses × Ring instead.

Constraints:

- `ring_degree` must be `1` — composing all three SP dimensions is not supported.
- Non-causal attention only.
- Every rank's region must be equally long, so the shared sequence must be evenly
  shardable across the SP group (or the model's `_sp_plan` must use `auto_pad`).
  A mismatch fails fast instead of corrupting the collective.
- Both plain AllGather-KV and Ulysses × AllGather-KV merge a 2D text-padding
  mask (`joint_attn_mask`) with the image mask (`attn_mask`) in `joint_strategy`
  order (`front` or `rear`). For example, Qwen-Image uses the text mask when
  prompts have different lengths. If either mask is missing, all keys on that
  side are treated as valid.
- The image mask must cover the gathered *global* image keys on every rank.
  `mask_sp_padding=True` builds this mask automatically. Ulysses × AllGather-KV
  rejects masks that cover only the local shard.
- With a separate 2D `joint_attn_mask`, a 4D `attn_mask` raises
  `NotImplementedError`. A full-key `(B, K_full)` mask that already includes
  joint keys raises `ValueError`. Without a separate joint mask, plain
  AllGather-KV still accepts a full-key mask. Both strategies continue to
  slice 4D masks to the local query range.
- Not supported with Scheduler-paged KV or with `diffusion_attention_backend="TRTLLM_ATTN"`.

---

## Example Script

### Offline Inference

Use Python script under `examples/offline_inference/text_to_image/text_to_image.py`:

**Ulysses-SP:**

```bash
python examples/offline_inference/text_to_image/text_to_image.py \
    --model Qwen/Qwen-Image \
    --prompt "A cat sitting on a windowsill" \
    --ulysses-degree 2 \
    --width 1024 --height 1024
```

**Ring-Attention:**

```bash
python examples/offline_inference/text_to_image/text_to_image.py \
    --model Qwen/Qwen-Image \
    --prompt "A cat sitting on a windowsill" \
    --ring-degree 2 \
    --width 1024 --height 1024
```

**Hybrid Ulysses + Ring:**

```bash
# Hybrid: 2 Ulysses × 2 Ring = 4 GPUs total
python examples/offline_inference/text_to_image/text_to_image.py \
    --model Qwen/Qwen-Image \
    --prompt "A cat sitting on a windowsill" \
    --ulysses-degree 2 --ring-degree 2 \
    --width 1024 --height 1024
```

**Ulysses × AllGather-KV:**

```bash
# 2 Ulysses × 2 AllGather-KV = 4 GPUs total, ring_degree stays 1
python examples/offline_inference/text_to_image/text_to_image.py \
    --model Qwen/Qwen-Image \
    --prompt "A cat sitting on a windowsill" \
    --ulysses-degree 2 --allgather-degree 2 \
    --width 1024 --height 1024
```

### Online Serving

**Ulysses-SP:**

```bash
# Text-to-image (requires >= 2 GPUs)
vllm serve Qwen/Qwen-Image --omni --port 8091 --usp 2
```

**Ulysses-SP with UAA mode** (for models with non-divisible head counts):

```bash
vllm serve Tongyi-MAI/Z-Image-Turbo --omni --port 8091 --usp 4 --ulysses-mode advanced_uaa
```

**Ring-Attention:**

```bash
# Text-to-image (requires >= 2 GPUs)
vllm serve Qwen/Qwen-Image --omni --port 8091 --ring 2
```

**Hybrid Ulysses + Ring:**

```bash
# Text-to-image (requires >= 4 GPUs)
vllm serve Qwen/Qwen-Image --omni --port 8091 --usp 2 --ring 2
```

**AllGather-KV:**

```bash
vllm serve ByteDance-Seed/BAGEL-7B-MoT --omni --port 8091 \
    --deploy-config vllm_omni/deploy/bagel_allgather_kv4.yaml
```

**Ulysses × AllGather-KV:**

```bash
# Text-to-image (requires >= 4 GPUs); --ring must stay 1
vllm serve Qwen/Qwen-Image --omni --port 8091 --usp 2 --allgather-degree 2
```

---

## Configuration Parameters

In `DiffusionParallelConfig`:

| Parameter | Type | Default | Description |
| ----------- | ------ | --------- | ------------- |
| `ulysses_degree` | int | 1 | Number of GPUs for Ulysses-SP. Uses all-to-all communication. |
| `ring_degree` | int | 1 | Number of GPUs for Ring-Attention. Uses P2P ring communication. |
| `allgather_degree` | int | 1 | Number of GPUs for AllGather-KV sequence parallelism. Gathers K/V in an orthogonal group so every rank runs local-Q/global-KV attention. May be combined with `ulysses_degree`, but not with `ring_degree > 1`. |
| `ulysses_mode` | str | `"strict"` | Ulysses attention mode. Set to `"advanced_uaa"` to handle arbitrary sequence lengths and head counts without padding. |
| `ulysses_a2a_backend` | str | `"auto"` | Strict Ulysses all-to-all transport: `auto`, `nccl` or `copy_engine` (see below). On NPU, `copy_engine` selects platform SHMEM. |
| `ulysses_overlap_chunks` | int | `0` | Overlap the Ulysses exchange with attention in this many head groups. Use `0` to disable overlap. |
| `mask_sp_padding` | bool | `False` | When the sequence length is not divisible by the SP size, tokens are auto-padded with zeros. Set to `True` to mask those padding tokens (strict, but uses the slower varlen attention path); the default `False` leaves them unmasked, keeping the fast path with negligible numerical impact. |

**Notes:**

- Total sequence parallel size equals `ulysses_degree × ring_degree × allgather_degree`
- Degrees must evenly divide the sequence length for optimal performance (or use `ulysses_mode="advanced_uaa"` for Ulysses-SP)
- `mask_sp_padding` is an experimental feature, currently only supported by `Wan2.2`, `Wan2.2 Vace`, `Qwen-Image`, `Flux 2`, and `HunyuanVideo 1.5`

The shared `ulysses_a2a_backend="auto"` selector uses the copy engine where supported and NCCL otherwise.
Qwen-Image-2.1 and Turbo default to NCCL on CUDA at every resolution. Setting `--ulysses-overlap-chunks`
above zero keeps the shared selector for these models.

The shared selector follows vLLM's custom all-reduce rules: NVIDIA CUDA, the whole Ulysses group on one node, full
NVLink connectivity for more than two GPUs (two GPUs may use PCIe P2P; check with `nvidia-smi topo -p2p r`), GPU P2P access and torch symmetric memory, plus
strict pure Ulysses without CUDA graphs. The choice and any reason for NCCL are logged once per group. Set `--ulysses-a2a-backend` to override (an unsupported explicit
`copy_engine` raises):

```bash
vllm serve Qwen/Qwen-Image --omni --ulysses-degree 2 --ulysses-a2a-backend copy_engine
```

On NPU, the flag retains the existing
[NPU symmetric-memory requirements](../../../design/feature/sequence_parallel.md#npu-symmetric-memory-ulysses).

`additional_config.hccl_expansion_mode` optionally selects the engine for
Ulysses and AllGather-KV groups: `2` for AICPU or `3` for AIV. Omit it to keep
the runtime's HCCL default. Use the same configuration on all ranks and check
the group creation debug logs for the effective override.

On A5, mode 3 requires `ulysses_overlap_chunks=0`. Use mode 2 for native
Ulysses chunking. The worker checks this before creating process groups.

### Tune Ulysses overlap on Ascend

Use strict Ulysses with eager execution, no Ring and no KV AllGather.
With 56 heads and four ranks, each rank receives 14 heads. To send two
heads first, ten in the middle and two last, add these options to the
DiT stage of your `vllm serve` command.

```bash
--ulysses-overlap-chunks 3 \
--additional-config '{"ulysses_overlap_chunk_sizes":[2,10,2]}'
```

Use identical settings on every rank. Set a positive chunk count and
supply one positive integer per chunk in `ulysses_overlap_chunk_sizes`.
Explicit sizes are rejected with Ring, KV AllGather or non-strict Ulysses.
If the sizes do not add up to a layer's local head count, that layer uses
the standard exchange and logs a warning once.

Without explicit chunk sizes, heads must divide evenly and each tensor slice
per peer must reach 3 MiB. Explicit chunk sizes allow smaller slices, such as
`[1,12,1]` on four ranks or `[1,5,1]` on eight. Small transfers can cost
more than they save. Measure the complete request on your hardware.

The first call checks equality with the standard exchange on all ranks.
A mismatch disables overlap for that configuration.

## Best Practices

### When to Use

**Good for:**

- Large images (1024x1024 or higher) or videos
- Fast inter-GPU communication, larger bandwidth (e.g., NVLink)

**Not for:**

- Small images (<1024px) - overhead exceeds benefit, use single GPU with cache instead

---

## Compiling FA4 Ring attention

On Blackwell, Ring prefers vLLM's bundled FlashAttention dispatcher. When it
selects FA4, compiled Ring uses the bundled FA4 kernel. Ring can also use
standalone CuTe FA4 when the bundled dispatcher is unavailable.

With `torch.compile` enabled and PyTorch 2.14 or newer, set the following before
starting workers to enable experimental native P2P compilation:

```bash
export TORCHDYNAMO_ENABLE_P2P_COMPILATION=1
```

## Troubleshooting

### Common Issue 1: Performance Not Scaling

**Symptoms**: Adding GPUs doesn't improve speed proportionally, or higher parallelism degree is slower

**Diagnosis:**

```bash
# Check GPU topology
nvidia-smi topo -m

```

**Solutions:**

1. Check inter-GPU communication - NVLink is better than PCIe
2. Reduce parallelism degree if over-parallelized:

```python
# If 4 GPUs is slower than 2
parallel_config=DiffusionParallelConfig(ulysses_degree=2)
```

1. Try to switch between Ring-Attention and Ulysses-SP

- Ring-Attention has advantages, like communication-computation overlap, but the block-wise loop overhead is relatively higher, especially for short sequences
- Ulysses-SP: can benefit from larger bandwidth (such as NVLink), with two major constraints, the sequence length should be divisible by usp size, and the number of heads should be divisible by usp size (or use `ulysses_mode="advanced_uaa"`)

### Common Issue 2: Out of Memory (OOM)

**Symptoms**: CUDA OOM errors or process crashes with memory errors

**Solutions:**

1. Increase parallelism degree to split sequence more:

```python
parallel_config=DiffusionParallelConfig(ulysses_degree=4)  # From 2
```

1. Combine with other parallelism method, e.g., tensor parallel, and memory optimization methods, e.g., cpu offloading.

## Summary

1. ✅ **Enable Sequence Parallelism** - Set `ulysses_degree` or `ring_degree` for long sequence generation
2. ✅ **UAA mode** - Use `ulysses_mode="advanced_uaa"` when head count is not divisible by `ulysses_degree`
3. ✅ **Troubleshooting** - Check GPU topology with `nvidia-smi topo -m`, reduce degree if performance doesn't scale

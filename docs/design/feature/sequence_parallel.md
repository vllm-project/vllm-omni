# Sequence Parallel

This section describes how to add Sequence Parallel (SP) to a diffusion transformer model. We use the Qwen-Image transformer and Wan2.2 transformer as reference implementations.

---

## Table of Contents

- [Overview](#overview)
- [Packed QKV exchanges](#packed-qkv-exchanges)
- [UAA Mode (Experimental)](#uaa-mode-experimental)
- [Approach 1: Non-Intrusive `_sp_plan` (Recommended)](#approach-1-non-intrusive-_sp_plan-recommended)
- [Approach 2: Intrusive Modification (For Complex Cases)](#approach-2-intrusive-modification-for-complex-cases)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Reference Implementations](#reference-implementations)
- [Summary](#summary)

---

## Overview

### What is Sequence Parallel?

**Terminology Note:** Our "Sequence Parallelism" (SP) corresponds to "Context Parallelism" (CP) in the [diffusers library](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/_modeling_parallel.py). We use "Sequence Parallelism" to align with vLLM-Omni's terminology.

Diffusion transformers process long sequences of image patches or video frames. For high-resolution generation, these sequences can become very large. Enabling SP allows each GPU to process only a portion of the sequence, with attention mechanisms (Ulysses/Ring) handling cross-GPU communication transparently.

### Architecture

The major APIs for Sequence Parallel:

```python
from vllm_omni.diffusion.distributed.sp_plan import (
    SequenceParallelInput,   # For sharding (splitting) tensors
    SequenceParallelOutput,  # For gathering tensors
)
from vllm_omni.diffusion.distributed.sp_sharding import sp_shard, sp_gather
```

| Method/Class | Purpose | Behavior |
| -------------- | --------- | ---------- |
| `SequenceParallelInput` | Declare input sharding in `_sp_plan` | Auto-shards tensors at module input |
| `SequenceParallelOutput` | Declare output gathering in `_sp_plan` | Auto-gathers tensors at module output |
| `sp_shard()` | Manual tensor sharding | Splits tensor across SP workers |
| `sp_gather()` | Manual tensor gathering | Gathers sharded tensors from all workers |

### NPU symmetric-memory Ulysses

On NPU, `--ulysses-a2a-backend copy_engine` uses Python and Triton-Ascend to read peer
symmetric memory directly into the final attention layout. It requires
TorchNPU's NPUSHMEM allocator and the native SHMEM runtime. The backend
loads the runtime from the installed `cann-shmem` wheel, or from the loader
search path for a separately installed `libshmem.so`. Triton uses its normal
JIT toolchain; no repository C++/AscendC extension is built.

The backend requires eager execution, strict Ulysses (`ulysses_mode='strict'`),
`ulysses_degree > 1`, `ring_degree = 1`, `allgather_degree >= 1`,
`pipeline_parallel_size = 1`, `data_parallel_size = 1`, and a Ulysses group
with a strictly ascending constant-stride rank layout within one HCCS domain.
Full-WORLD Ulysses and composed multi-dimensional topologies — `CFG × Ulysses`,
`TP × Ulysses` (strided subgroups), and `Ulysses × AllGather-KV` — are
supported. Pipeline parallelism (`PP > 1`) and data parallelism (`DP > 1`) are
rejected up front because TorchNPU's NPUSHMEM allocator (`symm_mem.empty`) is
WORLD-collective.

Each subgroup binds its own SHMEM team via `aclshmem_team_split_strided` and
synchronizes on its active NPU stream with `aclshmemx_barrier_on_stream`
(full-WORLD workspaces keep `aclshmemx_barrier_all_on_stream`), so disjoint
subgroups execute steady-state cached exchanges independently without
cross-group blocking. SHMEM team handles are cached per
`(device, (pe_start, pe_stride, pe_size))` rather than destroyed on workspace
growth or reset because `cann-shmem` recycles destroyed team slots without
resetting their device-side sync counters. Every rank in a Ulysses group must
issue matching exchanges on one stream; stream validation queries TorchNPU's
low-level `_npu_getCurrentStream` binding directly rather than rebuilding a
Python `Stream` wrapper on each exchange. A publication barrier precedes peer
reads and a reuse barrier follows them. Outputs own their storage; one staging
workspace per `(device, group_name)` is reused across layers. Equal-shape
grouped QKV forward exchanges always stage into an interleaved `[B, S, 3, H, D]`
layout independent of per-rank input strides (a single copy for packed views and
view-wise copies into unbound staging views otherwise), while unequal-head GQA
uses separate concatenated Q/K/V staging. Local preflight precedes collective
workspace setup. Once the workspace exists, input validation remains recoverable
and zero-token exchanges skip the data-transfer barriers; a cold zero-token call
still participates in collective workspace setup with sibling ranks. Failure
isolation is scoped by failure site, and every fatal path raises
`DistributedExecutionError` (`BaseException`, see
`vllm_omni/diffusion/distributed/errors.py`) so it bypasses request-level
`except Exception` handlers and forces the worker process to exit rather than
attempt recovery:

- **Stream setup or collective initialization failure**: records process-wide
  `_FAILED_INIT_KEY`, retains the failed instance until process exit, and
  blocks subsequent construction, cache lookups, reuse, and teardown barriers
  across both new and already-issued handles.
- **Nonempty exchange preparation/synchronization, subgroup HCCL overflow, or
  teardown failure**: marks the affected workspace unusable and retains its
  storage until process exit, blocking reuse of that workspace. Subsequent
  cache lookups and clears also fail if `_WORKSPACES` contains an unusable
  entry.
- **Active `DistributedExecutionError` unwinding**: `close()` and
  `clear_ulysses_symmetric_memory_workspace()` visited while a
  `DistributedExecutionError` is actively unwinding retain the live handles
  they visit without fencing, synchronizing, or releasing them and preserve the
  original exception; callers must still let `DistributedExecutionError`
  propagate to terminate the worker rather than catching it and continuing with
  unrelated direct handles.

Because `symm_mem.empty` (`aclshmem_malloc`) is WORLD-collective, all `WORLD`
ranks must coordinate initial workspace setup and normal shutdown before
destroying process groups (subject to the fatal-unwind exception above). Direct
callers own collective teardown via `workspace.close()`, whereas the cached
dispatcher registers workspaces in `_WORKSPACES` and releases them via
`clear_ulysses_symmetric_memory_workspace()` (exposed through
`clear_a2a_permute_workspaces()`). Both direct
`NPUUlyssesSymmetricMemory(capacity_bytes, group=...)` construction and the
cached dispatcher (`_get_workspace`) perform one `WORLD` `ReduceOp.MAX` for
subgroup workspaces and skip that reduction for full-`WORLD` workspaces, but
their sizing, lifecycle, and overflow contracts differ:

- **Direct construction (`NPUUlyssesSymmetricMemory`)** reduces the requested
  `capacity_bytes` as supplied (without `64 MiB` rounding) for subgroups; direct
  full-`WORLD` callers skip `ReduceOp.MAX` and must supply matching sizes across
  ranks. Capacity is fixed; oversized exchanges raise `ValueError`.
- **Cached dispatcher (`_get_workspace` / `ulysses_qkv_fwd*` / `ulysses_o_rev`)**
  rounds the required byte count up to a `64 MiB` multiple before allocation
  (and before `WORLD` `ReduceOp.MAX` for subgroups). Cached full-`WORLD`
  workspaces grow dynamically on larger requests. Cached subgroup workspace
  capacity is fixed from the `WORLD` maximum of the first exchange after
  initialization (or after a collective `clear_a2a_permute_workspaces()` at a
  `WORLD` boundary), so if every rank's leading exchange fits within `64 MiB` —
  such as a single `gate_compress` tensor or a zero-token prefill — capacity
  stays at the `64 MiB` floor; post-init subgroup exchanges exceeding active
  capacity run subgroup-local HCCL `all_to_all_4D` (with a one-time warning)
  instead of entering an uncoordinated `WORLD` reallocation.

### NPU chunked HCCL overlap

`--ulysses-overlap-chunks N` splits the rank-local heads into `N` groups and
overlaps each group's exchange with attention on the compute stream. On CUDA
this rides the copy-engine transport described above. Ascend has no copy
engines, so on NPU the same pipeline uses asynchronous HCCL
`all_to_all_single` collectives on a side stream. The default
(`auto`/`nccl`) exchange works without the symmetric-memory transport or
`cann-shmem`.

Equal groups are the default. The strategy factory accepts explicit
`ulysses_overlap_chunk_sizes` only for strict Ulysses without Ring or KV AllGather.
With explicit sizes, MiniMax-H3 keeps Q/K/V in BSND layout. Each destination
rank owns the same ordered chunk sizes. The runner uses their
prefix sums to pack slices within each rank's head block and to restore
the same slices on return. A layer with a different local head count
keeps the standard exchange. Chunk sizes are part of the staging layout key.

The first-use equality check distinguishes the order of chunk sizes.

Ordering is asymmetric because the two directions have different primitives.
Attention completion is propagated to the side stream with an `NPU Event`
(events recorded on the compute stream are observed faithfully). An HCCL
work submitted with `async_op=True` is not observed by a later stream event,
so communication completion is taken from the returned `Work` objects with
`wait()`. Whether the host blocks during this wait depends on the runtime.

The same exactness guard as the CUDA path applies: the first call for each
attention kernel and shape runs both the overlapped and the standard exchange
on every rank and keeps the overlap only if all ranks are bit-identical.
Each HCCL collective incurs a fixed cost (about 0.2 ms on one HCCS domain).
When only a chunk count is supplied, NPU skips equal splitting below 3 MiB
per peer per tensor. Graph capture disables both forms of overlap.

## Packed QKV exchanges

Set `VLLM_OMNI_PACKED_QKV=1` before worker startup to opt into a packed
Q/K/V exchange. The option is platform-neutral and defaults to off. All ranks
in each Ulysses group must use the same setting; changing it requires rebuilding
the attention strategies, normally by restarting the workers.

In strict Ulysses, eligible `[B, S_local, H, D]` Q/K/V tensors copy directly
into a destination-major `[world_size, B, S_local, H_local, 3, D]` wire
buffer. One ordinary `torch.distributed.all_to_all_single` exchanges Q/K/V;
the receive buffer is unpacked into three contiguous attention inputs.
The reverse output exchange restores `[B, S_local, H, D]` in one collective.
This changes three forward plus one reverse exchanges into one forward plus
one reverse exchange. The logical payload is unchanged.

The path requires all of the following:

- `ulysses_degree > 1` and the standard head-to-sequence layout
  (`scatter_idx=2`, `gather_idx=1`).
- Strict Ulysses mode, equal positive Q/K/V shapes, matching dtypes and devices,
  and a head count divisible by `ulysses_degree`.
- Inference tensors without gradients and no `gate_compress` tensor.
- A process-group backend that supports `all_to_all_single` for those tensors.

The existing strict-mode requirement for equally sized local sequence shards
still applies. Strided producers, batch sizes greater than one, masked padding,
and replicated joint Q/K/V in either the front or rear position preserve their
existing ordering and metadata. Each call owns its staging and output storage;
later calls cannot overwrite a previous result. The implementation uses the
process group's normal collective backend without peer-memory mappings or a
persistent workspace.

Advanced UAA, unequal Q/K/V shapes (including GQA), gradients, and compressed
gates retain their existing exchanges. An explicitly selected
`--ulysses-a2a-backend` keeps precedence.

Benchmark with the flag off and on using the same model, precision, topology,
sequence shape, concurrency, and warmup. Larger messages and staging copies can
offset the reduction in collective launches; fewer collectives alone do not
guarantee lower end-to-end latency or peak memory. Collect profiler-disabled
serving measurements separately from traces, and include packing/unpacking
copies when comparing communication costs. Enabling the option on another
platform does not establish correctness or a performance gain for that backend.

### Fused ROCm staging (experimental)

For packed exchanges on ROCm, also set
`VLLM_OMNI_ROCM_FUSED_QKV_PACK=1` before worker startup to enable optional
Triton layout kernels. Both `VLLM_OMNI_PACKED_QKV` and the fusion option
default to off; use the same values on every Ulysses rank.

One pack kernel replaces three input copies, and one unpack kernel replaces
three output materializations. The destination-major wire layout, payload,
ordinary collective, reverse output exchange, precision and attention
arithmetic stay unchanged. Projection GEMMs are not fused.

The fusion requires BF16, FP16, FP32 or int32 ROCm inference tensors with
positive strides, no lazy negative/conjugate views, and bounded signed-32-bit
wire and address spans. Unsupported inputs or missing Triton retain the
portable packed staging path. The option does not override transport
selection or head-chunk overlap routing.

Assess fused staging against the same packed exchange with only the fusion
switch changed.

---

## UAA Mode (Experimental)

`ulysses_mode="advanced_uaa"` enables the experimental UAA ("Ulysses Anything Attention") feature, which lets Ulysses attention handle arbitrary sequence lengths and arbitrary attention head counts. The same idea is also supported by [Cache-DiT](https://cache-dit.readthedocs.io/en/latest/user_guide/CONTEXT_PARALLEL/#uaa-ulysses-anything-attention).

Use it when plain Ulysses-SP would otherwise fail because:

- the local sequence shards are not evenly divisible after split hooks, or
- the attention head count is not divisible by `ulysses_degree`.

### Design Summary

1. **Strict mode stays unchanged.**
   `ulysses_mode="strict"` keeps the original fast path and still requires divisible sequence/head shapes.

2. **UAA uses variable all-to-all split sizes for sequence shards.**
   Before the Ulysses Q/K/V exchange, each rank all-gathers its local sequence length and uses those lengths as `all_to_all_single(..., output_split_sizes=seq_lens)`. This lets Ulysses gather the full sequence even when each rank started with a different local shard length.

3. **UAA pads heads only inside the Ulysses exchange.**
   If `head_cnt % ulysses_degree != 0`, UAA pads the head dimension up to the next multiple of `ulysses_degree`, performs the forward/reverse all-to-all, then slices the temporary head padding away after the reverse exchange. The same rule is applied to joint attention tensors.

4. **Hybrid Ulysses + Ring is still shape-constrained.**
   Ring attention expects every rank in a ring group to exchange exactly the same post-Ulysses sequence shape. UAA therefore validates those shapes before entering the ring path and raises a clear error if ring peers disagree on `S_global`.

5. **Tiny scalar gathers stay out of TorchDynamo tracing.**
   `_all_gather_int()` is marked with `@torch.compiler.disable` so the scalar `item()` conversions used by UAA metadata collection do not get traced into `torch.compile`.

### UAA vs `auto_pad`

- `auto_pad=True` pads sequence tokens in `_sp_plan` and requires attention backends that support `attention_mask`.
- `advanced_uaa` does not depend on mask-based token padding inside Ulysses attention. It is therefore a better fit for non-divisible head counts and uneven Ulysses shard sizes.
- `auto_pad=True` remains incompatible with Ring attention because the ring backend does not consume arbitrary
  `attention_mask` values. A model with contiguous suffix padding may instead publish `valid_kv_length`; Ring trims
  each circulated K/V block against that global valid prefix.
- `advanced_uaa` is still experimental and hybrid mode remains limited by Ring's equal-shape requirement.

---

## Approach 1: Non-Intrusive `_sp_plan` (Recommended)

The `_sp_plan` mechanism allows SP **without modifying `forward()` logic**. The framework automatically registers hooks to shard inputs and gather outputs at module boundaries.

**When to use:**

- Standard transformer architectures
- Tensor operations happen at `nn.Module` boundaries
- Predictable sharding/gathering patterns

This is the ideal approach for integrating sequence parallelism into new models, as it is easier to maintain and ensure compatibility with other types of acceleration.

MixFusion's packed-layout hooks reuse this mechanism: a model declares `_mixfusion_plan` instead of `_sp_plan`, and the framework applies the hooks at initialization in the same way (see [MixFusion layout abstraction](diffusion_continuous_batching.md#layout-abstraction)).

**How it works:**

1. Declare `_sp_plan` dict in your transformer class
2. Framework automatically applies hooks when `sequence_parallel_size > 1`
3. Hooks shard/gather tensors at specified module boundaries
4. Attention layers handle cross-GPU communication internally

```python
class StandardTransformer(nn.Module):
    _sp_plan = {
        # Shard hidden_states at first transformer block input
        "blocks.0": {
            "hidden_states": SequenceParallelInput(split_dim=1, expected_dims=3),
        },
        # Gather at final output projection
        "proj_out": SequenceParallelOutput(gather_dim=1, expected_dims=3),
    }
```

`StandardTransformer` has a transformer blocks list `self.blocks = nn.ModuleList([...])`, and a projection output layer `self.proj_out`. The `_sp_plan` above defines that when SP is enabled, sharding the input tensor to the first transformer block, and gathering the sharded tensor at the final output projection layer.

**Requirements:**

- Tensor operations that need sharding/gathering must happen at **`nn.Module` boundaries**
- Inline Python operations (e.g., `torch.cat`, `pad_sequence`) **cannot be hooked**

**Solution for inline operations:** Extract into a submodule (see Step 2 below).

### Step 1: Understand Module Boundaries

Identify where tensors need to be sharded or gathered in your model's forward pass:

```python
class MyTransformer(nn.Module):
    def __init__(self):
        self.patch_embed = PatchEmbed()      # ← Boundary 1
        self.pos_embed = RoPE()              # ← Boundary 2
        self.blocks = nn.ModuleList([...])   # ← Boundary 3
        self.norm_out = LayerNorm()
        self.proj_out = Linear()             # ← Boundary 4

    def forward(self, x):
        x = self.patch_embed(x)              # ← Shard before this?
        pos = self.pos_embed(x)              # ← Shard RoPE outputs?
        for block in self.blocks:
            x = block(x, pos)                # ← Blocks process sharded x
        x = self.norm_out(x)
        output = self.proj_out(x)            # ← Gather after this?
        return output
```

### Step 2: Handle Inline Operations

If your `forward()` contains inline tensor operations, **extract them into submodules**.

#### Example: Z-Image concatenates image + text features inline

```python
# ❌ BAD: Inline operation - hooks cannot intercept
class ZImageTransformer(nn.Module):
    def forward(self, x, cap_feats):
        # This concatenation happens inline - _sp_plan can't shard it!
        unified = torch.cat([x, cap_feats], dim=1)

        for layer in self.layers:
            unified = layer(unified)

        return unified

# ✅ GOOD: Extract into submodule
class UnifiedPrepare(nn.Module):
    """Submodule to concatenate image and text features."""
    def forward(self, x, cap_feats):
        return torch.cat([x, cap_feats], dim=1)

class ZImageTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.unified_prepare = UnifiedPrepare()  # Now a module!
        self.layers = nn.ModuleList([...])

    def forward(self, x, cap_feats):
        # Now _sp_plan can shard the output of unified_prepare!
        unified = self.unified_prepare(x, cap_feats)

        for layer in self.layers:
            unified = layer(unified)

        return unified
```

**Other common cases:**

- `pad_sequence()` → `PadSequenceModule`
- `torch.cat()` → `ConcatModule`
- `tensor.reshape()` → `ReshapeModule`
- Complex preprocessing → `PreprocessModule`

### Step 3: Write `_sp_plan` for Your Model

Create a class-level `_sp_plan` dictionary specifying where to shard/gather tensors.

Typically, there are two patterns for diffusion models:

#### Pattern 1: Shard at first block, gather at output projection

Most common pattern for standard transformers:

```python
from vllm_omni.diffusion.distributed.sp_plan import (
    SequenceParallelInput,   # For sharding (splitting) tensors
    SequenceParallelOutput,  # For gathering tensors
)
class StandardTransformer(nn.Module):
    _sp_plan = {
        # Shard hidden_states at first transformer block input
        "blocks.0": {
            "hidden_states": SequenceParallelInput(split_dim=1, expected_dims=3),
        },
        # Gather at final output projection
        "proj_out": SequenceParallelOutput(gather_dim=1, expected_dims=3),
    }
```

#### Pattern 2: Shard RoPE embeddings separately

When RoPE is computed in a separate module:

```python
from vllm_omni.diffusion.distributed.sp_plan import (
    SequenceParallelInput,   # For sharding (splitting) tensors
    SequenceParallelOutput,  # For gathering tensors
)
class TransformerWithRoPE(nn.Module):
    _sp_plan = {
        # Shard RoPE module OUTPUTS (returns tuple of cos, sin)
        "rope": {
            0: SequenceParallelInput(split_dim=1, expected_dims=4, split_output=True),  # cos
            1: SequenceParallelInput(split_dim=1, expected_dims=4, split_output=True),  # sin
        },
        # Shard transformer block INPUT
        "blocks.0": {
            "hidden_states": SequenceParallelInput(split_dim=1, expected_dims=3),
        },
        # Gather at output
        "proj_out": SequenceParallelOutput(gather_dim=1, expected_dims=3),
    }
```

**Pattern 3: Shard RoPE for Dual Stream Attention**
In some cases, different streams in attention may need to handle sequence parallelism differently. For example, we may want to shard the image embeddings, while replicating the text embeddings to correctly configure joint attention.

```python
class DualStreamTransformer(nn.Module):
    """
    Dual-stream model where we need to replicate the text components, but shard
    the image components to correctly handle sequence parallelism.
    """
    _sp_plan = {
        # In this case, the rope_preparer returns a tuple of len 4, where the
        # first 2 items correspond to the text, and the second 2 correspond to
        # visual inputs, so we only shard the second.
        "rope_preparer": {
            # Outputs 0, 1 (text) - NOT sharded (replicated)
            # Outputs 2, 3 (image) - sharded
            2: SequenceParallelInput(split_dim=0, expected_dims=2, split_output=True),  # img_cos
            3: SequenceParallelInput(split_dim=0, expected_dims=2, split_output=True),  # img_sin
        },
        # Shard transformer block INPUT
        "transformer_blocks.0": {
            "hidden_states": SequenceParallelInput(split_dim=1, expected_dims=3),
        },
        # Gather at output
        "proj_out": SequenceParallelOutput(gather_dim=1, expected_dims=3),
    }
```

NOTE: be careful to test adequately when refactoring classes that take this style of plan, as changing the order of the return values will break sequence parallelism.

### API Reference

**SequenceParallelInput Parameters:**

| Parameter | Type | Description |
| ----------- | ------ | ------------- |
| `split_dim` | int | Dimension to split (usually `1` for sequence) |
| `expected_dims` | int \| None | Expected tensor rank for validation (optional) |
| `split_output` | bool | `False`: shard **input** params; `True`: shard **output** tensors |
| `auto_pad` | bool | Auto-pad if sequence not divisible by world_size (default: `False`) |
| `clone_shard` | bool | Give multi-rank shards their own contiguous storage (default: `False`); single-rank inputs are unchanged |

With `clone_shard=True`, memory savings require callers to drop their references to the full tensor.
Other references to the same storage also keep the full allocation alive.

**SequenceParallelOutput Parameters:**

| Parameter | Type | Description |
| --- | --- | --- |
| `gather_dim` | int | Dimension to gather (usually `1` for sequence) |
| `expected_dims` | int \| None | Expected tensor rank for validation (optional) |

**Module Naming Conventions:**

| Key | Meaning | Python equivalent |
| ----- | --------- | ------------------- |
| `""` | Root model | `model` |
| `"blocks.0"` | First element of ModuleList | `model.blocks[0]` |
| `"blocks.*"` | All elements of ModuleList | `for b in model.blocks` |
| `"rope"` | Named submodule | `model.rope` |
| `"outputs.main"` | ModuleDict entry | `model.outputs["main"]` |

**Dictionary Value Types:**

| Key type | `split_output` | Description |
| --- | --- | --- |
| `"param_name"` (str) | `False` | Shard **input parameter** by name |
| `0`, `1`, ... (int) | `True` | Shard **output tuple** by index |

---

## Approach 2: Intrusive Modification (For Complex Cases)

For models with dynamic sharding logic that cannot be expressed via `_sp_plan`, manually insert shard/gather calls.

**When to use:**

- Dynamic/conditional sharding logic
- Complex tensor manipulations that can't be encapsulated
- Temporary workaround during development

```python
from vllm_omni.diffusion.distributed.sp_sharding import sp_shard, sp_gather

def forward(self, hidden_states, ...):
    if self.parallel_config.sequence_parallel_size > 1:
        hidden_states = sp_shard(hidden_states, dim=1)

    # ... computation ...

    if self.parallel_config.sequence_parallel_size > 1:
        output = sp_gather(output, dim=1)

    return output
```

---

## Testing

After implementing Sequence Parallel support, thoroughly test your implementation to ensure correctness and performance across different configurations.

**Test Different `sp_size`:**

Test your model with various sequence parallel world sizes to verify correctness and identify optimal configurations:

```bash
cd examples/offline_inference/text_to_image
python text_to_image.py \
    --model Your-org/your-model \
    --prompt "a cup of coffee on the table" \
    --num-inference-steps 50 \
    --ulysses-degree 2 \
    --ring-degree 2 \
    --output sp_test_image_ulysses=2_ring=2.png
```

**Verify:**

1. **Correctness:** Output should be identical across all `sp_size` values
2. **Speed:** Throughput should remain stable or improve (especially for large sequences)
3. **Logs:** Check for any shape mismatch or communication errors

**Test with Tensor Parallel:**

Sequence Parallel can be combined with other parallelism strategies:

```bash
cd examples/offline_inference/text_to_image
python text_to_image.py \
    --model Your-org/your-model \
    --prompt "a cup of coffee on the table" \
    --num-inference-steps 50 \
    --ulysses-degree 2 \
    --tensor-parallel-size 2 \
    --output sp_test_image_ulysses=2_tp=2.png
```

---

## Troubleshooting

### Issue: Shape mismatch errors

**Symptoms:** `RuntimeError: shape mismatch` during forward pass.

**Causes & Solutions:**

- **RoPE dimension mismatch:**

**Problem:** RoPE embeddings not sharded, but hidden_states is sharded.

**Solution:** Shard RoPE outputs in `_sp_plan`:

```python
_sp_plan = {
    "rope": {
        0: SequenceParallelInput(split_dim=1, expected_dims=4, split_output=True),
        1: SequenceParallelInput(split_dim=1, expected_dims=4, split_output=True),
    },
    ...
}
```

- **Sequence Length not divisible by sp_size:**

**Problem:** strict Ulysses sequence parallel requires divisible shapes. If the shard length is uneven, or if the model head count is not divisible by `ulysses_degree`, the strict path will raise an error.

**Solutions:**

1. Use `ulysses_mode="advanced_uaa"` for Ulysses-SP when you want the experimental uneven-shape path without relying on attention-mask padding.
2. If the model already uses `_sp_plan` token padding and the attention backend supports `attention_mask`, set `auto_pad=True` and add attention-mask plumbing.

> **Experimental Feature:** `ulysses_mode="advanced_uaa"` is experimental. It is intended to relax Ulysses divisibility constraints, but hybrid Ulysses + Ring still requires equal post-Ulysses sequence lengths inside each ring group.
>
> **Experimental Feature:** `auto_pad=True` is an experimental feature and may be changed in the future. We plan to improve this solution to involve minimal changes to model files. More details are [here](https://github.com/vllm-project/vllm-omni/issues/1324).

**Constraints of auto_pad:**

| Constraint | Description |
| --- | --- |
| **Attention Backend Compatibility** | The attention backends must support `attention_mask`. Currently only `TORCH_SDPA` and `FLASH_ATTN` (default for diffusion models) are supported. |
| **Ring Attention Limitation** | Ring attention does not support arbitrary `attention_mask` values, so `auto_pad=True` remains incompatible. Contiguous suffix padding is supported when the model publishes the global `valid_kv_length` prefix. |

Enable `auto_pad=True` for all sequence-dimension inputs in `_sp_plan`:

```python
_sp_plan = {
    "rope": {
        0: SequenceParallelInput(split_dim=1, expected_dims=4, split_output=True, auto_pad=True),
        1: SequenceParallelInput(split_dim=1, expected_dims=4, split_output=True, auto_pad=True),
    },
    "blocks.0": {
        "hidden_states": SequenceParallelInput(split_dim=1, expected_dims=3, auto_pad=True)
    },
    ...
}
```

Create an attention mask dynamically when padding is applied:

```python
from vllm_omni.diffusion.forward_context import get_forward_context
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata

# In model forward(), before transformer blocks:
hidden_states_mask = None
ctx = get_forward_context()
if ctx.sp_original_seq_len is not None and ctx.sp_padding_size > 0:
    batch_size = hidden_states.shape[0]
    padded_seq_len = ctx.sp_original_seq_len + ctx.sp_padding_size
    hidden_states_mask = torch.ones(batch_size, padded_seq_len, dtype=torch.bool, device=hidden_states.device)
    hidden_states_mask[:, ctx.sp_original_seq_len:] = False

# Pass mask to attention layers
attn_metadata = AttentionMetadata(attn_mask=hidden_states_mask) if hidden_states_mask is not None else None
output = self.attn(query, key, value, attn_metadata)
```

**Important Quality Considerations:**

While `auto_pad` enables generation for irregular resolutions, be aware of potential quality impacts:

| Aspect | Impact |
| --- | --- |
| **Training Distribution** | Models perform best on aspect ratios seen during training (e.g., 1:1, 16:9, 4:3). Unusual ratios like 700x400 (1.75:1) may produce lower quality results. |
| **Padding Overhead** | Padded positions consume compute even when masked. For best efficiency, prefer resolutions divisible by `sp_size`. |

**Recommendations for users:**

- Use standard aspect ratios when possible (e.g., 768x432 for 16:9 instead of 700x400)
- Ensure post-patch dimensions are divisible by `sp_size` for optimal quality
- Test generation quality when using unusual resolutions

### Issue: Inline operations not sharded

**Symptoms:** Some tensors remain full-sized, not sharded.

**Causes & Solutions:**

- **Operations happen inline in `forward()`, not at module boundaries:**

**Problem:**

```python
def forward(self, x, cap):
    unified = torch.cat([x, cap], dim=1)  # ← Inline operation!
    # _sp_plan can't hook this
```

**Solution:** Extract into submodule:

```python
class ConcatModule(nn.Module):
    def forward(self, x, cap):
        return torch.cat([x, cap], dim=1)

class MyModel(nn.Module):
    _sp_plan = {
        "concat": {
            0: SequenceParallelInput(split_dim=1, expected_dims=4, split_output=True),
            1: SequenceParallelInput(split_dim=1, expected_dims=4, split_output=True),
        },
        ...
    }
    def __init__(self):
        self.concat = ConcatModule()  # Now hookable!

    def forward(self, x, cap):
        unified = self.concat(x, cap)  # ← Can be sharded via _sp_plan
```

---

### MAGI-2 ownership

The model pads the token axis once and uses the same contiguous slices
for all 40 layers. For uneven Ulysses layouts, pad complete groups of
queries and their one KV head. Expert heads have a separate padding
boundary. A rank without real heads must still join both exchanges.
The reverse exchange drops virtual heads. Ring forwards the KV partition
even on ranks without any real query rows. It merges normalization
statistics before applying the sink once.

For unchunked strict Ulysses with TP1 and four or eight CUDA ranks,
`BaseParallel.resolve` uses the shared transport probe. Automatic selection
requires one host, full NVLink connectivity, peer access and symmetric memory
for copy-engine transfers. Other automatic layouts use NCCL. Explicit
copy-engine selection and overlap require a compatible strict, pure Ulysses
group. QKV and MoE exchange equal splits with the same contiguous rank
ownership. Each expert head travels as an integral number of narrower lanes.
The zero-copy workspace belongs to this group and stream. Chunked overlap
compares against plain exchange across all ranks before reusing a decision.

## Reference Implementations

Complete examples in the codebase:

| Model | Path | Pattern | Notes |
| ------- | ------ | --------- | ------- |
| **MAGI-2** | `vllm_omni/diffusion/models/magi2/attention_parallel.py` | GQA and head-sharded MoE | Compose Ulysses with either Ring or AllGather-KV. Exclude padding and apply the attention sink once across all KV partitions. Expert exchange uses the full SP group. |
| **LongCat** | `vllm_omni/diffusion/models/longcat_image/longcat_image_transformer.py` | Dual-stream | Text components replicated, image components sharded |
| **Qwen-Image** | `vllm_omni/diffusion/models/qwen_image/qwen_image_transformer.py` | Dual-stream + preprocessing | auto_pad, separate RoPE |
| **Wan2.2** | `vllm_omni/diffusion/models/wan2_2/wan2_2_transformer.py` | Dual-Transformer + RoPE | Video transformer |
| **Z-Image** | `vllm_omni/diffusion/models/z_image/z_image_transformer.py` | Unified sequence | Concatenated input |
| **SP Plan Types** | `vllm_omni/diffusion/distributed/sp_plan.py` | Type definitions | SequenceParallelInput/Output |
| **Hook Implementation** | `vllm_omni/diffusion/hooks/sequence_parallel.py` | Hook mechanics | How hooks work |
| **Tests** | `tests/diffusion/distributed/test_sp_plan_hooks.py` | Test examples | Validation patterns |

---

## Summary

Adding Sequence Parallel support to a transformer:

1. ✅ **Choose approach** - Use `_sp_plan` for standard cases, intrusive modification for complex cases
2. ✅ **Identify sharding boundaries** - Where should tensors be split/gathered? And which module boundaries need to be moved to facilitate this?
3. ✅ **Extract inline operations** - Move `torch.cat`, `pad_sequence`, etc. to submodules
4. ✅ **Define `_sp_plan`** - Declare shard/gather points as class attribute
5. ✅ **Use `auto_pad` for variable lengths** - Support non-uniform sequences
6. ✅ **Test** - Verify with different `ulysses_degree` and `ring_degree` combinations

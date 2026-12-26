# GPU Memory Calculation and Configuration

This guide explains how to calculate GPU memory requirements and properly configure `gpu_memory_utilization` for vLLM-Omni stages.

## Overview

`gpu_memory_utilization` is a cache-sizing budget, written as a fraction of the
device's total memory. It is not a hard runtime limit. What it does depends on the
stage:

| Stage | Effect |
| --- | --- |
| Autoregressive, or generation with a vLLM-managed KV cache | Sizes the KV cache |
| Generation without a vLLM-managed KV cache, such as Qwen3-Omni Code2Wav | No KV cache is allocated from it, but the startup free-memory check uses it |
| Diffusion with `diffusion_kv_mode: paged_scheduler` | Sizes the paged KV pool |
| Diffusion with the default `dense_legacy` mode, such as OmniVoice | Does not size or pre-allocate memory |

With `--parallel-stage-init`, every local stage's value, including a
`dense_legacy` one, is also counted by the
[startup admission check](#initializing-stages-that-share-a-gpu-in-parallel).

`paged_scheduler` needs model support and cannot be turned on for every pipeline
just to reserve memory. See [Scheduler-Managed Paged KV Cache](../user_guide/diffusion/paged_kv_cache.md)
for the supported models.

For example, `0.8` gives a cache-sized stage a budget of 80% of the device. The KV
cache is allocated at startup from what weights and other allocations leave of that
budget, so `nvidia-smi` often shows the stage near 80%, but usage can still grow past
it. A stage without a sized cache reserves nothing from the value. With `1.0`, the
cache takes nearly all free memory and leaves no room for other stages.

## How Memory is Calculated

### Memory Allocation Formula

For stages that support automatic KV-cache sizing, vLLM-Omni calculates the
requested memory as:

```text
requested_memory = total_gpu_memory × gpu_memory_utilization
```

This value is a budget from which model weights, activation peaks, and other
non-cache allocations are subtracted. What remains goes to the KV cache.
`dense_legacy` diffusion stages skip this calculation.

On discrete CUDA and ROCm GPUs, Omni caps the budget of autoregressive and generation
stages when it exceeds the free memory, for example because other stages already
occupy the GPU:

```text
requested_memory = min(requested_memory, free_memory)
```

The worker logs a warning when it caps the budget. Initialization can still fail
if the remaining budget cannot hold the required cache. Raising
`gpu_memory_utilization` does not increase a budget already capped to free memory.

There is one exception. If vLLM turns the [extensible KV cache](#extensible-kv-cache)
off during startup, it checks the budget again without capping it, and a budget above
free memory raises `ValueError`. On CUDA and ROCm this happens by default for
generation stages without a KV cache, and for any stage whose driver does not support
the extensible cache.

XPU does not cap: a budget above free memory raises `ValueError` at startup.

On integrated GPUs, GPU allocations share memory with the host OS and other
processes, and the budget is not capped either. With the
[extensible KV cache](#extensible-kv-cache) off, a budget above free memory raises
`ValueError`. With it on, there is no such check, and the cache can take nearly all
the memory left after warmup. In both cases, set `gpu_memory_utilization` low enough
to leave headroom for the host, other stages, and runtime allocations.

`paged_scheduler` diffusion stages never cap the budget. On NPU, a budget above free
memory raises `ValueError` at startup. On CUDA it is not checked, so a value that is
too high can run out of memory when the pool is allocated or later.

Setting `kv_cache_memory_bytes` sizes the KV cache directly and skips the memory
profiling that would otherwise derive it from `gpu_memory_utilization`. It does not
skip the startup free-memory check on platforms that have one.

### Extensible KV Cache

On CUDA and ROCm, vLLM's extensible KV cache is on by default. Autoregressive stages
then set the final cache size after warmup and CUDA graph capture, from the memory
actually in use, instead of from a startup estimate. It is off on other platforms,
when `kv_cache_memory_bytes` is set, and for LLM stages that share a GPU with other
LLM stages under
[`--parallel-stage-init`](#initializing-stages-that-share-a-gpu-in-parallel). Some KV
connectors also turn it off, and vLLM turns it off during startup for stages without a
KV cache or with an unsupported driver.

It also changes the default for autoregressive and generation stages: an unset
`gpu_memory_utilization` means `1.0` when the extensible cache is on, and a lower
fraction when it is off. Set the value explicitly for every stage that shares a GPU,
including stages without a KV cache.

### Memory Components

The total memory used by a stage includes:

1. **Model Weights**: The size of the model parameters loaded on the GPU
2. **KV Cache**: Memory for storing key-value cache during generation
3. **Activation and Workspace Memory**: Temporary memory for intermediate computations
4. **Allocator and CUDA Graph Pools**: Cached PyTorch allocations and captured graph memory
5. **Non-Torch Memory**: Memory allocated by CUDA libraries and other system components

With the [extensible KV cache](#extensible-kv-cache) on, autoregressive stages set the
final cache size after warmup, so CUDA graphs captured by then are already counted.
The rest of this section describes sizing with it off.

When a stage captures CUDA graphs, the pool the runner captures through its
CUDA-graph dispatcher is profiled during startup and subtracted from the KV cache
budget, so `gpu_memory_utilization` covers those graphs as well. Set
`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` to skip that profiling pass and leave the pool unreserved. A stage tuned
before this reserve existed keeps its previous KV cache size by raising
`gpu_memory_utilization` by the graph pool's share of the device. The startup log
prints the value to use when the raised budget still fits in the memory free at
startup, and otherwise says that no value restores the previous size, for example
when co-located stages already hold part of the device. On CUDA and ROCm, the reserve also covers the
talker MTP graphs, which are profiled with the rest, and, on stages that size a KV
cache, the graphs of models that implement both `capture_auxiliary_graphs` and
`release_auxiliary_graphs`, which are captured once while profiling, released, and
captured again at warmup.
Graphs a model captures on its own outside these paths, or on a stage without a KV
cache, are not part of it, and stages using them need those pools free on top of
their utilization.

### Example Calculation

For a GPU with 80GB total memory on a stage that supports automatic sizing:

- `gpu_memory_utilization: 0.8` → 64GB memory budget
- `gpu_memory_utilization: 0.6` → 48GB memory budget
- `gpu_memory_utilization: 0.15` → 12GB memory budget

## Setting Up `gpu_memory_utilization`

### Step 1: Determine GPU Memory

First, check your GPU's total memory:

```bash
# Using nvidia-smi
nvidia-smi --query-gpu=memory.total --format=csv

# Or using Python
python -c "import torch; print(f'{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')"
```

### Step 2: Estimate Model Memory Requirements

#### For Autoregressive (AR) Stages

AR stage memory commonly includes:

- Large model weights
- KV cache for attention
- Activation buffers

#### For Non-Autoregressive (NAR) Stages

Non-diffusion NAR stages take `gpu_memory_utilization` from the model's deploy
YAML when you do not set it. For example, the Qwen3-Omni-MoE Code2Wav stage uses
`0.06` on CUDA. If the YAML does not set it either, the stage gets the same
[vLLM default](#extensible-kv-cache) as an AR stage. On CUDA and ROCm, that default
needs most of the device to be free at startup when the stage has no KV cache, so set
a small value if the stage shares a GPU.

What the value does depends on whether the stage's attention layers use vLLM's KV
cache manager:

- If they do, the budget sizes that cache, as for an AR stage. Count it when the
  stage shares a GPU. Startup does not profile the activation memory of these
  stages, so leave extra room for it.
- If they do not, or the stage has no attention layers, no KV cache is profiled
  or allocated. Weights, activations, workspaces, and graph pools determine actual
  usage, so lowering the value does not cap it. Measure peak usage instead. By
  default, the value must still fit in the free memory at startup.

#### For Diffusion Stages

Model weights, shape-dependent activations and workspaces, and CUDA graph or
allocator caches determine what a `dense_legacy` diffusion stage uses. Plan its
capacity from peak usage measured after representative warmup and inference, not
from `gpu_memory_utilization`.

### Step 3: Consider Multi-Stage Scenarios

Keep the sum of `gpu_memory_utilization` over the cache-sized stages on a device
below `1.0`, and leave room for the measured peak of the other stages on it. This
is not an isolation guarantee: graphs captured outside the startup reserve,
runtime workspaces, and the PyTorch caching allocator can still grow after
startup. Use GPU-level isolation such as
[NVIDIA MIG](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/) when
workloads must not contend for memory.

#### Example: Two stages on GPU 0

```yaml
stages:
  - stage_id: 0
    devices: "0"
    gpu_memory_utilization: 0.6  # 60% cache-sizing budget on GPU 0

  - stage_id: 1
    devices: "0"
    gpu_memory_utilization: 0.3  # 30% cache-sizing budget on GPU 0
    # Total: 90% of GPU 0; check whether the remaining 10% is enough headroom
```

**Important:** Stages on discrete GPUs with separate memory pools can budget
independently, while leaving headroom on each GPU. Devices that share a host memory
pool must also account for their combined allocations and host memory use; separate
device IDs do not make those budgets independent.

#### Initializing stages that share a GPU in parallel

Stages on the same GPU initialize one after another by default. On a GPU dedicated
to the deployment, `vllm serve --omni --parallel-stage-init` (or
`parallel_stage_init=True` in the Python API) overlaps them:

- Before any stage starts, each GPU must fit the sum of `gpu_memory_utilization`
  times its capacity, plus 2 GiB per stage that captures CUDA graphs, plus 1 GiB
  external reserve and 1 GiB safety margin. Otherwise startup fails with
  `StageAdmissionError`. The reserve and margin are per GPU, but each stage
  process also holds memory outside its share (about 0.75 GiB for Qwen3-Omni:
  CUDA context, kernel modules, stream pool), so leave more headroom as more
  stages share a GPU.
- Every local stage must set `gpu_memory_utilization`, or startup fails. This
  covers LLM stages and diffusion stages, including `dense_legacy` ones, which are
  counted although they do not size a cache from the value. Add it to deploy
  configs that omit it, such as the one for OmniVoice.
- Each stage measures its KV cache budget under an exclusive device lock, over
  that profiling window only, so memory its peers allocate before or after the
  window is not charged to it. If a peer's concurrent warmup temporarily capped
  this stage's `requested_memory` at `init_device`, the exclusive window
  restores it up to the stage's admitted share (bounded by quiescent free
  memory). Non-torch memory the stage itself allocated before the window, such
  as kernel modules loaded by its first kernel launches (about 0.2 GiB per
  stage for Qwen3-Omni), is not charged either; like the CUDA context, it sits
  outside the stage's `gpu_memory_utilization` share, so a stage gets slightly
  more KV cache than when stages start one after another.
- LLM stages that share a GPU with other LLM stages do not use vLLM's extensible
  KV cache, which is sized after warmup from the device's free memory and would
  count the peers' memory. Their KV cache is sized from the profiling above.
  Diffusion stages finish initializing first and don't count. A stage that requests
  `enable_extensible_kv_cache`, or whose KV connector needs it, fails at startup.
- Startup log lines that read the device's free memory can include the peers'
  memory: "Free memory on device ... on startup", the CUDA graph capture size
  and the `--kv-cache-memory` suggestion. Start the stages one after another to
  read them.
- A process started with `--stage-id` (including `--headless` or standalone
  `--stage-id <N>`) launches one stage, so `vllm serve` accepts
  `--parallel-stage-init`, logs a warning, and degrades to serial init;
  overlapping initialization across separate `vllm serve` processes on the same
  GPU is not supported, so those stages still initialize one after another.
- It is not supported with Ray executors or across nodes, and it disables
  NVIDIA MPS. Platforms whose workers size the KV cache their own way log a
  warning; put their stages on separate GPUs.

### Step 4: Account for Tensor Parallelism

For models that implement tensor-parallel weight sharding, setting
`tensor_parallel_size > 1` splits supported tensors across multiple GPUs and
usually reduces per-GPU weight memory. Not every stage implementation shards
all weights, and the reduction is not necessarily linear, so measure per-GPU
usage for the selected model.

#### Example: 2-way tensor parallelism

```yaml
stages:
  - stage_id: 0
    devices: "0,1"  # Uses both GPUs
    tensor_parallel_size: 2
    gpu_memory_utilization: 0.6  # 60% cache-sizing budget per GPU
```

## Examples

### Qwen3-Omni-MoE on 2x H100-80GB

```yaml
base_config: /path/to/vllm_omni/deploy/qwen3_omni_moe.yaml

stages:
  - stage_id: 0  # Thinker stage with TP=2
    devices: "0,1"
    tensor_parallel_size: 2
    gpu_memory_utilization: 0.6

  - stage_id: 1  # Talker stage
    devices: "1"
    gpu_memory_utilization: 0.3

  - stage_id: 2  # Code2Wav stage
    devices: "0"
    gpu_memory_utilization: 0.1
```

**Note:** Stage 0 uses GPUs 0 and 1, so the budgets of the cache-sized stages sum
to `0.6` on GPU 0 and `0.9` on GPU 1. Code2Wav has no KV cache, so its `0.1` does
not reserve 8GB on GPU 0; leave room for its measured peak instead.

## Troubleshooting

### Warning or error about insufficient free memory

The stage's budget exceeds the free memory on the GPU when it starts.
Autoregressive and generation stages on discrete CUDA and ROCm GPUs log a warning and
usually continue with the capped budget described above. The error comes from:

- XPU
- Integrated GPUs with the extensible KV cache off
- `paged_scheduler` diffusion stages on NPU
- CUDA or ROCm stages where vLLM turned the extensible KV cache off during startup,
  such as generation stages without a KV cache

On CUDA, `paged_scheduler` stages skip this check and can run out of memory instead;
the same solutions apply.

**Solutions:**

1. Free up memory by closing other processes
2. Reduce `gpu_memory_utilization` for this stage
3. Use a GPU with more memory
4. Move the stage to a different GPU

### Error: OOM during inference

The stage initialized but ran out of memory during processing.

**Solutions:**

1. For AR and LLM-generation stages, reduce `max_num_batched_tokens` or
   `max_num_seqs`
2. For cache-sized stages, lower `gpu_memory_utilization` to reduce the KV cache
3. For dense diffusion, reduce model- or workload-specific memory such as
   batch size, request shapes, or CUDA graph captures
4. Enable quantization or offloading if supported

### Memory Not Fully Utilized

Low startup usage is expected when a stage has no automatically sized KV cache.
For cache-sized stages, you can:

1. Increase `gpu_memory_utilization` to allow a larger KV cache
2. Increase `max_num_batched_tokens` for better batching
3. Check if other stages are limiting throughput

Do not treat low startup usage as capacity that another unisolated workload can
safely consume. Measure representative peak usage, including warmup and varied
request shapes.

## Useful formula for Memory Calculation

### KV Cache Memory

The KV cache size depends on:

- Number of cached tokens across sequences
- Number of layers
- Number of key-value heads per rank and head dimension
- Cache data type
- Tensor-parallel sharding or replication
- Cache block size and allocation rounding

For conventional attention with equal key and value head widths, an approximate
per-rank formula before block rounding is:

```text
kv_cache_memory ≈ cached_tokens × num_layers × 2 × kv_heads_per_rank × head_dim × cache_dtype_size
```

The factor of 2 accounts for keys and values. Other layouts, such as MLA, store
different state, and backends may override head slots or add padding. Use the
reported cache specifications, page sizes, and allocation logs for capacity
planning.

### Model Weight Memory

Approximate raw parameter storage before tensor-parallel sharding and
quantization metadata is:

```text
model_memory ≈ num_parameters × dtype_size
```

For example:

- 7B parameters in FP16: ~14GB
- 7B parameters in FP32: ~28GB
- 7B parameters in INT8: ~7GB

### Activation Memory

Activation memory varies with:

- Batch size
- Sequence length
- Model architecture
- CUDA graph capture shapes and backend workspaces

Measure activation and workspace peaks with representative batch sizes, input
shapes, and output lengths; there is no reliable fixed percentage across AR,
audio, image, and video pipelines.

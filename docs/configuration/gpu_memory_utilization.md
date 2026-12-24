# GPU Memory Calculation and Configuration

This guide explains how to calculate GPU memory requirements and properly configure `gpu_memory_utilization` for vLLM-Omni stages.

## Overview

`gpu_memory_utilization` is a critical parameter that controls how much GPU memory each stage can use. It's specified as a fraction between 0.0 and 1.0, where:

- `0.8` means 80% of the GPU's total memory
- `1.0` means 100% of the GPU's total memory (not recommended, leaves no buffer)

## How Memory is Calculated

### Memory Allocation Formula

For each stage, vLLM-Omni calculates the requested memory as:

```text
requested_memory = total_gpu_memory × gpu_memory_utilization
```

On discrete GPUs, when other stages already occupy the same GPU, Omni caps this requested budget:

```text
requested_memory = min(requested_memory, free_memory)
```

The worker logs a warning when it caps the budget. Model and runtime allocations
are subtracted from that budget when sizing the KV cache. Initialization can
still fail if the remaining budget cannot hold the required cache. Raising
`gpu_memory_utilization` does not increase a budget already capped to free memory.

On integrated GPUs, GPU allocations share memory with the host OS and other
processes. Omni preserves upstream startup validation: if the requested budget
exceeds free memory, initialization raises `ValueError` instead of capping the
budget. Reduce `gpu_memory_utilization` for each stage and leave headroom for the
host, other stages, and runtime allocations. A budget equal to free memory passes
this check, but the check itself does not reserve any headroom.

### Memory Components

The total memory used by a stage includes:

1. **Model Weights**: The size of the model parameters loaded on the GPU
2. **KV Cache**: Memory for storing key-value cache during generation
3. **Activation Memory**: Temporary memory for intermediate computations
4. **System Overhead**: Memory used by CUDA, PyTorch, and other system components
5. **Non-Torch Memory**: Memory allocated outside of PyTorch (e.g., CUDA graphs)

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

### Startup Budget Snapshot

With `--log-stats`, each GPU worker logs one immutable startup budget snapshot
at stage readiness and when a remote replica attaches. The record includes the
stage, rank, device, total/free memory, requested budget, weights, pre-profile
buffers, the profiling-window activation component, non-Torch memory, CUDA and
auxiliary graph reserves, profiled usage, available KV bytes, and any shortfall.

The activation component in this record is the profiling `torch_peak_increase`
used by the KV calculation. The separate transient peak headroom used by the
upstream warm-up recommendation is retained as a distinct diagnostic field.
Automatic sizing also records the uncapped `total_memory *
gpu_memory_utilization` target and whether the effective requested budget was
capped below it, which makes co-located-stage compression distinguishable from
the configured target.

For automatic sizing, the record satisfies:

```text
requested_memory + shortfall = profiled_usage + available_kv_cache_memory
```

When `kv_cache_memory_bytes` is set explicitly, it is reported as an explicit
override and profile-derived fields may be `None`. Generation stages without a
KV cache and unsupported platform probes use an explicit mode or `None`. NVML
process accounting is optional and is not used to replace the device-level
budget calculation when NVML is unavailable. A snapshot captured before a
later initialization failure is retained in the worker diagnostics.

### Example Calculation

For a GPU with 80GB total memory:

- `gpu_memory_utilization: 0.8` → 64GB available for the stage
- `gpu_memory_utilization: 0.6` → 48GB available for the stage
- `gpu_memory_utilization: 0.15` → 12GB available for the stage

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

AR stages typically need more memory due to:

- Large model weights
- KV cache for attention
- Activation buffers

#### For Diffusion/Generation Stages

Diffusion stages (like code2wav) typically need less memory:

- Smaller model components
- Different memory access patterns

**Typical values:**

- `0.1 - 0.3` for most diffusion stages

### Step 3: Consider Multi-Stage Scenarios

When multiple stages share the same GPU, you must ensure the sum of their `gpu_memory_utilization` values doesn't exceed 1.0.

#### Example: Two stages on GPU 0

```yaml
stages:
  - stage_id: 0
    devices: "0"
    gpu_memory_utilization: 0.6  # Uses 60% of GPU 0

  - stage_id: 1
    devices: "0"
    gpu_memory_utilization: 0.3  # Uses 30% of GPU 0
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

When using `tensor_parallel_size > 1`, the model is split across multiple GPUs, so each GPU needs less memory.

#### Example: 2-way tensor parallelism

```yaml
stages:
  - stage_id: 0
    devices: "0,1"  # Uses both GPUs
    tensor_parallel_size: 2
    gpu_memory_utilization: 0.6  # 60% per GPU
    # Model is split, so each GPU uses ~30% of model memory
```

## Examples

### Qwen3-Omni-MoE on 2x H100-80GB

```yaml
base_config: /path/to/vllm_omni/deploy/qwen3_omni_moe.yaml

stages:
  - stage_id: 0  # Thinker stage with TP=2
    devices: "0,1"
    tensor_parallel_size: 2
    gpu_memory_utilization: 0.6  # 48GB per GPU

  - stage_id: 1  # Talker stage
    devices: "1"
    gpu_memory_utilization: 0.3  # 24GB on GPU 1

  - stage_id: 2  # Code2Wav stage
    devices: "0"
    gpu_memory_utilization: 0.1  # 8GB on GPU 0
```

**Note:** Stage 0 uses GPUs 0 and 1, so the combined utilization is `0.7` on
GPU 0 and `0.9` on GPU 1. Keep the sum of all resident stages below `1.0` on
each device.

## Troubleshooting

### Error: "Free memory is less than desired GPU memory utilization"

This means the GPU doesn't have enough free memory when the stage starts.
Integrated GPUs raise this error when the requested budget exceeds free memory;
discrete GPUs use the capped budget described above.

**Solutions:**

1. Free up memory by closing other processes
2. Reduce `gpu_memory_utilization` for this stage
3. Use a GPU with more memory
4. Move the stage to a different GPU

### Error: OOM during inference

The stage initialized but ran out of memory during processing.

**Solutions:**

1. Reduce `max_num_batched_tokens`
2. Reduce `max_num_seqs` in engine_args
3. Lower `gpu_memory_utilization` slightly
4. Enable quantization if supported

### Memory Not Fully Utilized

If you see low memory usage, you can:

1. Increase `gpu_memory_utilization` to allow larger KV cache
2. Increase `max_num_batched_tokens` for better batching
3. Check if other stages are limiting throughput

## Useful formula for Memory Calculation

### KV Cache Memory

The KV cache size depends on:

- Number of sequences in batch
- Sequence length (prompt + generation)
- Model hidden size
- Number of attention heads
- Number of layers

approximate Formula:

```text
kv_cache_memory ≈ batch_size × seq_len × hidden_size × num_layers × 2 × dtype_size
```

2 for k & v

### Model Weight Memory

```text
model_memory ≈ num_parameters × dtype_size
```

For example:

- 7B parameters in FP16: ~14GB
- 7B parameters in FP32: ~28GB
- 7B parameters in INT8: ~7GB

### Activation Memory

Activation memory is typically smaller but varies with:

- Batch size
- Sequence length
- Model architecture

It's usually 10-30% of model weight memory during inference.

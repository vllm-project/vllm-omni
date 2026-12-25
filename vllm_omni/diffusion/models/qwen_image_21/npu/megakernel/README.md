# Qwen-Image-2.1 DiT block on Ascend 910B

On a single device this opt-in path runs one target-only denoising block in
one mixed Cube/Vector launch. CATLASS handles the five linear projections and
FlashAttention. Ascend C handles normalization, prepared modulation, RoPE,
prefix KV assembly, SwiGLU and residuals. The caller supplies the shared
modulation and the prefix cache from prefill. The default Omni path is unchanged.

## Build once and check multiple shapes

After an editable install, follow the [NPU installation guide](../../../../../../docs/getting_started/installation/npu.md)
to set up CANN and CATLASS. Run
`python tools/build_megakernel.py qwen_image_21:bf16` from the repository
root to build or incrementally update the library next to the model code.
Restart the worker to use the new library.

The commands below build a separate library for standalone testing.

Initialize CANN and a Python environment with PyTorch, torch-npu and
safetensors. Use CATLASS revision `41bf90da655bba3c66d0acd7e00abe33960ecfd6`
including `examples/23_flash_attention_infer/fai_kernel.cpp`. This prototype
includes the implementation of example 23 as a device function, so that
example's internal API matters. Install this checkout of vLLM-Omni, then run
from `vllm_omni/diffusion/models/qwen_image_21/npu`.

```bash
cmake -S megakernel/bf16 -B build -DCATLASS_ROOT=/path/to/catlass -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
python -m megakernel.check --library build/libqwen21_block.so --transformer /path/to/Qwen-Image-2.1-Turbo/transformer
```

After installing the optional target, test its packaged library with
synthetic weights and inputs (seed 42) from any directory.

```bash
python -m vllm_omni.diffusion.models.qwen_image_21.npu.megakernel.check --synthetic
```

The same library handles single-device and sequence-parallel calls. Its
`q21_launch_zn_v2` and `q21_launch_sp_v2` entry points take a runtime Cube
count. The standalone plans also accept the original 24-Cube ABI. Rebuild older
libraries for the model integration, which requires the v2 entry points.

The [shared NPU package](../../../../../platforms/npu/megakernel/README.md)
owns device selection, packing, launch bindings, Ulysses exchange and the
CATLASS device functions. The model owns the BF16 block order, weights,
scratch layout and the choice of SP schedule. A standalone W8A8 projection
is available in the shared package. The Qwen fused block accepts BF16 only.

The binary fixes the architecture (`dav-2201`), BF16 data type, hidden width
4096, 32 heads of width 128, FFN width 12288 and tile sizes. The target
length `M` and prefix length `P` are runtime arguments. For aligned image
sizes, `M = (height // 16) * (width // 16)`. A 544 × 544 image gives 1156
rows, so the GEMMs process nine full 128-row tiles and a four-row tail
along M. Attention uses the exact query and KV lengths, with storage for
`ceil((M + P) / 128)` KV pages.

## How the launch is scheduled

The runtime selects the largest supported mixed grid that fits the
reported 910B resources. A full 910B2 uses 24 Cube and 48 Vector workers.
A 910B4 with 20 Cube and 40 Vector cores uses the same code with a smaller
grid. GEMM and vector loops use launch dimensions, and FA scratch covers
the largest grid. Unsupported devices fall back to the regular model path.
SP ranks agree on availability once before choosing a collective schedule.

CATLASS preloads the next GEMM tile using L1 tiles of 128 × 256 × 256
and L0 tiles of 128 × 256 × 64. Cube cores hand off groups of 384 rows
to Vector cores, which process Q/K normalization and RoPE across 32
heads, residuals or SwiGLU while the next group runs. Gate and up
projections alternate by group. Each phase drains after 12 groups and
at its tail, keeping the outstanding signal count below 15. Attention
still needs the full K/V and the kernel uses global scratch memory.

## Call from eager inference

```python
import torch
from megakernel import BlockWeights, DecodePlan

with torch.inference_mode():
    # Once after loading the block. Keep these tensors alive across requests.
    weights = BlockWeights.from_block(block).pack()

    # Once per request geometry. Repeat the last line for each block and step.
    plan = DecodePlan("build/libqwen21_block.so", target_freqs, prefix_len)
    y = plan(x, weights, prepared_modulation, prefix_k, prefix_v)
```

Pack the five projection matrices once per layer from BF16 ND or FRACTAL_NZ.
The result has plain tensor storage with explicit CATLASS zN indexing
`[out_channels // 16, in_channels, 16]`. Both 1D Q/K norm vectors are
shared. Repack after a weight update. Keeping the original projections
for prefill and a second set for decode costs 416 MiB per block or 13 GiB
for all 32 blocks, plus temporary storage during packing. Check available
memory before packing a full model.

Use a complex target RoPE tensor `[M, 64]`, BF16 hidden states `[1, M, 4096]`
and cached keys (already rotated) and values `[1, P, 32, 128]`. The four
`[1, 1, 4096]` modulation tensors are the two pairs of `1 + scale` and
`tanh(gate)` in block order. Supply each layer's own weights and KV cache.
Reuse the plan, including its scratch space, sequentially across layers
and steps on the same device and stream. Create a new plan when prefix
length or target positions change. For example, 768 × 1024 and 1024 × 768
have the same M but require different RoPE values. Neither requires a build.
At `M=4096, P=41` the plan allocates a 352 MiB scratch buffer, plus RoPE
and metadata. Concurrent streams need separate plans.

The single-device plan requires an Ascend 910B with at least 20 Cube and 40 Vector
cores, batch 1, TP1/SP1, contiguous BF16 tensors, unmasked attention, and
`M > 0`, `P >= 0`, `M + P <= 131072` subject to device memory. It omits
prefill, quantization, LoRA and graph capture. The ctypes bridge
synchronizes the stream before launch.

## Integrate with QwenImage21Transformer2DModel

With the optional library installed, set the following on every worker
before model construction. The default configuration skips library loading.

```python
od_config.enforce_eager = True
od_config.extras["qwen_image_21_megakernel"] = True
```

Use the default attention configuration. Explicit opt-in on NPU checks
the library at initialization. A missing or incompatible library on any
SP rank raises a build error on all ranks. With the library installed,
unsupported hardware and incompatible configurations keep the normal path.
Use a static, unquantized BF16 model, batch 1, TP1, no offload, LoRA,
HSDP, cache acceleration or graph capture. The model retains the packed
weights after first decode and invalidates them on weight reload, sleep
or detection of a dynamically wrapped LoRA layer.
Do not update weights in place during inference. Budget an extra 13 GiB per
rank for 32 layers. Request geometry owns the stream-specific scratch and
RoPE. Prefill still computes the prefix KV with the original projections.
Single-card masked decode uses the original block loop.

## Sequence parallelism

The model's SP hooks shard target tokens and their RoPE and gather after
the output projection. Each rank keeps the full prefix KV. The CATLASS
launch before attention computes local QKV without that prefix. After the
reverse exchange the local attention result feeds the output projection
and MLP. Both paths use the same device functions as single-card decode.

| Mode | Attention | Local CATLASS launches for 32 blocks |
| --- | --- | ---: |
| `split` | Omni parallel attention | 64 |
| `bridge` | Omni parallel attention | 33 |
| `packed` | One QKV all-to-all, NPU FA and one reverse exchange per layer | 33 |
| `overlap` | Two asynchronous groups of heads per layer | 33 |

The count excludes attention, layout operations and communication. The
bridge writes the rounded residual and reuses it in UB for the next norm.
The output projection and MLP use the outgoing layer's weights. The next
QKV projection and Q/K norms use the incoming layer's weights. Separate
attention metadata protects the caller's joint tensors from in-place slicing.
The packed send layout is `[chunk, destination, QKV, token, head, 128]`.
Each peer adds only its own slice of the replicated prefix to K/V. The
second exchange can run during the first FA, and the first reverse exchange
can run during the second FA. This is scheduling intent. Actual overlap
depends on HCCL, the stream implementation and tensor sizes.

The packed paths require unmasked strict Ulysses with evenly divisible heads.
For strict Ulysses on two or four devices, `auto` uses `packed` below 512
local tokens and `overlap` otherwise. This 910B2 heuristic is evaluated
at runtime. Other supported SP layouts use the
bridge. Enable `mask_sp_padding` in the parallel config
to mask synthetic rows when a target does not divide evenly. Ring uses the
existing Omni backend and requires support for the attention operation
on the selected device. The model's existing restrictions on padded
Ring inputs and combined Ring and Ulysses apply.

Run these commands from `qwen_image_21/npu` with a working Omni environment.

```bash
torchrun --standalone --nproc-per-node=2 -m megakernel.benchmark_usp build/libqwen21_block.so "$MODEL" --sides 512 1024 1536 528
torchrun --standalone --nproc-per-node=2 -m megakernel.benchmark_usp build/libqwen21_block.so "$MODEL" --ring 2 --sides 1024
```

The benchmark loads two distinct checkpoint layers by default. It broadcasts
synthetic inputs, compares to an unsharded reference and the native SP block
loop, changes the input and replays it. Split and bridge outputs must match
exactly. Each sample is the maximum synchronized wall time across ranks.
The benchmark alternates measurement order and excludes packing and setup.
The layer comparisons do not measure final image quality.

The single-device check compares checkpoint weights and synthetic inputs
against PyTorch and torch-npu fused attention, checks for finite output,
requires relative L2 error below 1% and tests exact replay.

## Compare with the Omni eager block

Use an environment where this checkout of vLLM-Omni and its NPU dependencies
are importable. Pass the model root to the benchmark. Run from `qwen_image_21/npu`.

```bash
OMP_NUM_THREADS=4 python -m megakernel.benchmark build/libqwen21_block.so /path/to/Qwen-Image-2.1-Turbo
```

`benchmark.py` calls `QwenImage21TransformerBlock` and `DecodePlan` with the
same weights, activations, modulation, target positions and prefix KV. The
default sweep uses checkpoint layer 0, seed 42, synthetic inputs, 128 prefix
tokens and six image sizes. Use `--prefix` or `--layer` to change the workload.
Omni uses NZ projection weights by default in this test, matching the eligible
NPU loader path. Use `--omni-layout nd` for a plain-layout control. The
candidate packs the same projection values for both layouts. The benchmark
reports this preparation time separately for each case. Production use
would amortize it across steps and requests.

Each path runs an untimed numerical comparison, five warmups and eight
groups of ten calls. The order alternates between groups. Each group is
timed with a host clock and NPU synchronization at both boundaries.
`Q21_BENCH` reports the median group mean in ms per call and the underlying
samples. Speedup is Omni latency divided by MegaKernel latency. Timing includes
the public Python wrappers and the candidate's per-call stream synchronization.
Model loading, format conversion and plan creation are excluded. The reported
workspace size covers only the kernel scratch buffer. These measurements exclude end-to-end generation and image quality.

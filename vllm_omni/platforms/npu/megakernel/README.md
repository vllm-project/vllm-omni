# Reusable CATLASS components for Ascend 910B

This package has two entry points. Use `LinearPlan` for a standalone projection,
or include the device functions in a model-specific translation unit to fuse
work into a single mixed Cube/Vector launch. The
[Qwen-Image-2.1 block](../../../diffusion/models/qwen_image_21/npu/megakernel/bf16/block.cpp)
shows the latter approach. It builds independently of the standalone library.

## Build and check the standalone projections

Use CANN 9.1.0, CATLASS revision `41bf90da655bba3c66d0acd7e00abe33960ecfd6`
and an environment with this vLLM-Omni checkout, PyTorch and torch-npu.
After sourcing the CANN environment, run from the repository root.

```bash
cmake -S vllm_omni/platforms/npu/megakernel -B build/linear \
    -DCATLASS_ROOT=/path/to/catlass -DCMAKE_BUILD_TYPE=Release
cmake --build build/linear --parallel 2
python -m vllm_omni.platforms.npu.megakernel.check_linear build/linear/libomni_linear.so
```

The checker covers partial tiles, multiple N panels, more than 12 row
groups and a 4096-wide projection. It compares BF16 to PyTorch linear and
both W8A8 activation paths to CPU dot products with the same two scales.

## Reuse in Python

```python
import torch
import torch_npu
from vllm_omni.platforms.npu.megakernel import LinearPlan, pack_zn

# x is BF16 [M, K] and w is BF16 [N, K] on the current NPU.
lib = "build/linear/libomni_linear.so"
with torch.inference_mode():
    bf = LinearPlan(lib, x.device)
    packed_bf = pack_zn(w)
    int8 = LinearPlan(lib, x.device, precision="w8a8")
    w8, ws = torch_npu.npu_dynamic_quant(w, dst_type=torch.int8)
    packed_w8 = pack_zn(w8)

    # Reuse each plan, packed weight and weight scale on the same stream.
    y = bf(x, packed_bf)
    y8 = int8(x, packed_w8, weight_scale=ws)
    x8, xs = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
    y8_fixed = int8(x8, packed_w8, input_scale=xs, weight_scale=ws)
```

The projection requires positive M, K and N, with K and N divisible by
256 and tensor element offsets below 2^32. All inputs must be contiguous,
32-byte aligned and on the plan's device. Pack weights once after loading
or updating them. `pack_zn` handles BF16 and INT8 and keeps channel order.
For offline packing on CPU, move the result to the NPU before the call.

| Mode | Packed weight | Accumulation and output |
| --- | --- | --- |
| `bf16` | BF16 [N/16, K, 16] | BF16 output |
| `w8a8` | INT8 [N/32, K, 32] | INT32 partial sums, FP32 scaling, BF16 output |

W8A8 uses symmetric INT8 without a zero point. The scale tensors are
FP32 per token [M] and per output channel [N]. Keep K at most 131071
to avoid INT32 overflow. The plan reuses a 4 × M × N byte scratch buffer.
Dynamic activation quantization is a separate torch-npu operation. To load
prequantized weights, supply their original scales and skip weight quantization.
Qwen's BF16 decode stack requires unquantized weights.

MXFP8 needs a kernel and weight packer that consume block scales along K.
A single scale applied after the dot product cannot implement that operation.
This Atlas A2 build rejects `mxfp8`.

## Add a fused model

1. Keep the block orchestration, tensor layout, model configuration and
   precision-specific weight handling under the model's backend directory.
   Include `cmake/catlass.cmake` and call
   `omni_catlass_library(target block.cpp ATTENTION)`. Omit `ATTENTION` if
   the block delegates attention to the framework.
2. Use `KERNEL_TYPE_MIX_AIC_1_2` with a valid synchronization base. In
   `omni::npu`, call `project<Bf16>` or `project<W8A8>` on both core types.
   Each Vector worker must call `wait_for_rows()` once per 384-row group,
   consume its rows, then call `drain(group_index, end, m)`, including for
   the tail. See [linear.cpp](linear.cpp) for INT32 dequantization.
3. The BF16 helpers support normalization, residuals and SwiGLU.
   `prepare_qkv<Heads>` supports 8, 16, 24 or 32 heads of width 128.
   Use `plan_rope<Heads>` with a table of `Heads * 128 + 64` uint32 entries.
   For CATLASS example 23 FA, allocate `AttentionMeta` and
   `page_count(m+p)` int32 entries, then use the scratch size returned by
   `plan_attention<Heads>`. This FA expects one unmasked sequence with equal
   Q and KV head counts and contiguous 128-token pages.
4. For strict Ulysses, `UlyssesExchange` consumes the send layout emitted by
   `prepare_qkv` with nonzero peers. The underlying memory order is
   [chunk, destination, QKV, local token, head, D]. Each rank keeps the
   prefix KV. The model controls the schedule and mask fallback.

## Synchronization and buffer lifetime

The host flushes torch-npu's task queue before a raw CANN submission.
The single-device path synchronizes the stream first. The SP path uses
the current raw stream getter when available, with stream synchronization
as a fallback. A getter that skips waiting for the host queue could launch
a consumer before PyTorch has submitted its producer.

Inside the mixed launch, mode 0 joins all producers and mode 2 signals
the paired consumers. A 384-row group covers three 128-row tiles, one
complete swizzle band. Every core joins the barrier even on a short tail.
GEMM keeps the next tile prefetched across each handoff. Gate and up
projections alternate by group. Draining every 12 groups keeps the number
of outstanding signals below the hardware limit of 15.

Each Vector worker owns a row. Row operations reuse local storage after
consumers finish, and FA can reuse the same unified buffer. Q/K preparation
reduces each head as two 64-lane sums, combines them in FP32 and rounds
intermediates to BF16 at the same points as the model. The RoPE tables
use adjacent pairs and pre-expanded cosine and signed sine values.

For Ulysses, enqueue independent head chunks before waiting for the first
reader. Concatenate strided K/V views directly with the replicated prefix
to avoid two intermediate copies. torch-npu may tag the result with its
five-dimensional NCDHW format. Only that case needs a conversion before
the four-dimensional BSND buffer can be passed to the projection kernel.

## Hardware selection

CMake targets Atlas A2 (`dav-2201`). The runtime checks the SoC family and
the reported Cube and Vector counts once per device. It chooses 24/48 if
available, otherwise 20/40. Smaller allocations and other families are
unsupported. The launch count is a runtime argument. Both grids share the
same code and FA scratch upper bound. The original 24-Cube ABI can only
run with that grid. An architecture with different instructions or tiling
requirements needs its own build target and validation. Keep hardware
selection in the platform package so model code can share it.

# Qwen-Image-2.1 BF16 split decode on Ascend 910B

Step 0 runs the original DiT block loop to build the prefix KV cache.
For each eligible single-device decode layer, `catlass` submits
three kernels on the same NPU stream.

| Stage | Device entry | Work |
| --- | --- | --- |
| Pre-attention | `q21_pre` | Normalize and modulate, project QKV, normalize Q/K, apply RoPE and assemble prefix KV |
| Attention | `q21_fa` | CATLASS FlashAttention over target queries and prefix plus target KV |
| Post-attention | `q21_post` | Output projection and gated residual, normalization and modulation, gate/up with SwiGLU, down projection and gated residual |

[DecodePlan](bf16/binding.py) binds Q, K, V and attention output as views
over one workspace. It synchronizes the stream once before the layer.
The three calls share pointers with no intermediate copies or host waits.
The stages run in stream order. Inside pre and post, Cube produces one
row group while Vector can process an earlier one. The
[shared NPU components](../../../../../platforms/npu/monokernel/README.md)
implement those pipelines.

## Image size and scratch memory

An image of height and width divisible by 16 has
`M = (height / 16) * (width / 16)` target rows. Each row has 4096 BF16
elements (8 KiB). A 2048 × 2048 image has 16384 rows. The per-core
Unified Buffer (UB) holds Vector tiles of 4096 elements even at that
resolution. SwiGLU processes the 12288-wide FFN in three such tiles.

The larger cost is in device memory. At each Cube/Vector drain boundary,
pre and post reuse their temporary projections. On A2 a window holds up
to 12 groups of 384 rows. With `W = min(M, 4608)`, the three launches
share this workspace, from low to high addresses.

| Launch | First M rows | Following scratch | Live attention inputs |
| --- | --- | --- | --- |
| Pre | Normalized input | 3W rows for packed QKV | M queries and two paged KV panels |
| FA | Attention output | FA scratch reuses the packed projection area | All queries and all prefix and target KV |
| Post | Attention output, then normalized rows | 6W rows for gate and up, reusing dead FA inputs as needed | None |

The planner puts Q after the larger of the packed projection and FA
scratch. Each KV panel holds `M + P` rows rounded up to 128, where P
counts prefix tokens. The same offsets work for a partial final window.
The first call to `q21_plan_v2` queries the metadata size. The second
populates the metadata and returns the FA scratch size. The checker uses
1024 × 1152 for exactly one projection window and 1024 × 1168 for a
64-row tail. It uses the model's RoPE coordinates for odd grid sizes.

Windowing keeps attention global. Full Q, KV and attention output still
scale with the sequence length. Prefix caches, model weights and VAE
memory are separate from this workspace.

For untiled VAE decode, the pipeline checks free and reusable allocator
memory against an estimate based on the output area, batch size and
channels of the last upsampling block. The VAE interpolates in FP32.
The estimate allows four FP32 feature maps for the interpolation,
residuals, convolution scratch and allocator rounding. With 288 channels
and a single 2048 × 2048 image this works out to 18 GiB.
If space is tight it drops the
13 GiB of packed projections before decoding the image. The original
weights remain resident. The next eligible decode repacks them once.
This estimate cannot guarantee that the request fits. Use
`--vae-use-tiling` to explicitly trade full-frame VAE processing for lower
peak memory. Tiling may change the output pixels.

## Build and enable

See the [installation guide](../../../../../../docs/getting_started/installation/npu.md)
for the tested CANN and CATLASS versions. Use a CATLASS source tree that
includes FlashAttention example 23. In an editable checkout, run these
commands from the root.

```bash
source /usr/local/Ascend/cann/set_env.sh
export CATLASS_ROOT=/path/to/catlass
python tools/build_monokernel.py qwen_image_21:bf16
export MODEL=/path/to/Qwen-Image-2.1-Turbo
vllm serve "$MODEL" --omni --enforce-eager --monokernel
```

The only registered plan is `catlass`. To pin it by name, append
`--additional-config '{"monokernel_plan":"catlass"}'`. The name
requires the switch. In Python set `od_config.enforce_eager = True`
and `od_config.monokernel = True` before constructing the transformer.
The default configuration skips library loading. Repeat the build command
after native edits and restart the workers. Image size changes need no build.
The builder detects the current NPU. Use `--arch 2201` to compile for 910B
on a host without a card. Rebuild libraries that lack `q21_plan_v2` and
restart the workers. Ascend 950DT requires a separate 3510 implementation.

## Code and lifetime

- [monokernel.py](../../monokernel.py) selects the model's executor and
  validates static configuration. Each SP rank must have a supported
  device, enough cores and a matching library, or initialization fails.
- [CatlassExecutor](plans/catlass.py) returns a callable or `None`
  for each decode. The latter preserves the ordinary loop, for example
  for a masked single-device request or a batch larger than one.
- [weights.py](weights.py) maps block weights to five packed projections
  and two norm tensors. The first eligible decode packs the model once.
  Allow about 13 GiB extra per rank for 32 layers, plus scratch. Level 2 sleep,
  weight reload and detected dynamic LoRA wrappers drop the packed copy.
- [block.hpp](bf16/block.hpp) composes device functions and defines
  prefix and SP writes. [block.cpp](bf16/block.cpp) exposes `q21_plan_v2`,
  `q21_launch_pre_v2`, `q21_launch_fa_v2`, `q21_launch_post_v2` and
  `q21_launch_sp_v2`. [usp.py](usp.py) schedules local work and collectives.

Use eager, unquantized BF16, batch 1, TP1, default attention and a
causal prefix cache. Disable LoRA, offload, HSDP and cache acceleration.
Single-device decode uses contiguous hidden states `[1,M,4096]`, prefix
keys and values `[1,P,32,128]` and four modulation tensors `[1,1,4096]`.
The cached keys already include RoPE. The FFN width is 12288.
The runtime requires `M > 0`, `P >= 0` and `M + P <= 131072`, subject
to device memory. Reuse a plan on its original stream within the same
request geometry. A change in target positions requires updated RoPE even
if M stays the same, as for 768 x 1024 and 1024 x 768.

## Check and benchmark

Run from the repository root after building.

```bash
LIB=vllm_omni/diffusion/models/qwen_image_21/npu/monokernel/bf16/2201/libqwen21_block.so
python -m benchmarks.monokernel.qwen_image_21.check --synthetic
python -m benchmarks.monokernel.qwen_image_21.check --transformer "$MODEL/transformer"
python -m benchmarks.monokernel.qwen_image_21.benchmark "$LIB" "$MODEL"
```

The checker compares against PyTorch and torch-npu fused attention,
requires finite outputs and relative L2 error below 1%, and checks exact
replay. The benchmark compares an eager Omni block to a split block with
the same weights, inputs and prefix. It excludes packing and plan setup.
It measures layer latency only.

## Sequence parallelism

The model's SP hooks shard target tokens and their RoPE and gather after
the output projection. Each rank keeps the full prefix KV. The CATLASS
workspace on each rank holds `M + 6W` rows, where M and W use the local
target length. QKV and collective buffers are allocated separately. The
launch before attention computes local QKV without that prefix. After the
reverse exchange the local attention result feeds the output projection
and MLP. Both paths use the same device functions as single-card decode.
The exchange can return an NCDHW tensor. Only that case needs a fresh
4-D BSND buffer before the output projection.

| Mode | Attention | Local CATLASS launches for 32 blocks |
| --- | --- | ---: |
| `split` | Omni parallel attention | 64 |
| `bridge` | Omni parallel attention | 33 |
| `packed` | One QKV all-to-all, NPU FA and one reverse exchange per layer | 33 |
| `overlap` (layer benchmark only) | Two asynchronous groups of heads per layer | 33 |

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
On two or four devices with strict Ulysses, the default
`--ulysses-overlap-chunks 0` selects one packed exchange without chunk
overlap. Any nonzero chunk count or explicit `ulysses_overlap_chunk_sizes`
selects `bridge`. Omni attention then owns the per-peer size threshold,
joint KV checks, first-use cross-rank equality check and fallback to the
standard exchange. Other supported SP layouts also use `bridge`.
Enable `mask_sp_padding` in the parallel config
to mask synthetic rows when a target does not divide evenly. Ring uses the
existing Omni backend and requires support for the attention operation
on the selected device. The model's existing restrictions on padded
Ring inputs and combined Ring and Ulysses apply.

Run the distributed layer benchmark from the same checkout.

```bash
torchrun --standalone --nproc-per-node=2 -m benchmarks.monokernel.qwen_image_21.benchmark_usp "$LIB" "$MODEL" --sides 512 1024 1536 528
torchrun --standalone --nproc-per-node=2 -m benchmarks.monokernel.qwen_image_21.benchmark_usp "$LIB" "$MODEL" --ring 2 --sides 1024
```

# Qwen-Image-2.1 BF16 split decode on Ascend 910B

Step 0 runs the original DiT block loop to build the prefix KV cache.
For each eligible single-device decode layer, `catlass_split` submits
three kernels on the same NPU stream.

| Stage | Device entry | Work |
| --- | --- | --- |
| Pre-attention | `q21_pre` | Normalize and modulate, project QKV, normalize Q/K, apply RoPE and assemble prefix KV |
| Attention | `q21_fa` | CATLASS FlashAttention over target queries and prefix plus target KV |
| Post-attention | `q21_post` | Output projection and gated residual, normalization and modulation, gate/up with SwiGLU, down projection and gated residual |

[DecodePlan](bf16/binding.py) binds Q, K, V and attention output as views
over one workspace. It synchronizes the stream once before the layer.
The three calls share pointers with no intermediate copies or host waits.
The first M rows hold the normalized input, followed by 3M packed QKV
rows, M query rows, then two page-aligned KV panels. FA writes back into
the first M rows. Post reuses the first 7M rows of scratch.
The stages run in stream order. Inside pre and post, Cube produces one
row group while Vector can process an earlier one. The
[shared NPU components](../../../../../platforms/npu/monokernel/README.md)
implement those pipelines.

## Build and enable

Follow the [installation guide](../../../../../../docs/getting_started/installation/npu.md)
for CANN 9.1.0 and CATLASS revision
`41bf90da655bba3c66d0acd7e00abe33960ecfd6` including FlashAttention
example 23. In an editable checkout, run these commands from the root.

```bash
source /usr/local/Ascend/cann/set_env.sh
export CATLASS_ROOT=/path/to/catlass
python tools/build_monokernel.py qwen_image_21:bf16
export MODEL=/path/to/Qwen-Image-2.1-Turbo
vllm serve "$MODEL" --omni --enforce-eager --monokernel
```

The only registered plan is `catlass_split`. To pin it by name, append
`--additional-config '{"monokernel_plan":"catlass_split"}'`. The name
requires the switch. In Python set `od_config.enforce_eager = True`
and `od_config.monokernel = True` before constructing the transformer.
The default configuration skips library loading. Repeat the build command
after native edits and restart the workers. Image size changes need no build.

## Code and lifetime

- [monokernel.py](../../monokernel.py) selects the model's executor and
  validates static configuration. An unavailable plan or library fails
  initialization. Each SP rank must have a compatible library.
- [CatlassSplit](plans/catlass_split.py) returns a callable or `None`
  for each decode. The latter preserves the ordinary loop, for example
  for a masked single-device request or unsupported core count.
- [weights.py](weights.py) maps block weights to five packed projections
  and two norm tensors. The first eligible decode packs the model once.
  Allow about 13 GiB extra per rank for 32 layers, plus scratch. Level 2 sleep,
  weight reload and detected dynamic LoRA wrappers drop the packed copy.
- [block.hpp](bf16/block.hpp) composes device functions and defines
  prefix and SP writes. [block.cpp](bf16/block.cpp) exposes `q21_plan`,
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
LIB=vllm_omni/diffusion/models/qwen_image_21/npu/monokernel/bf16/libqwen21_block.so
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
On two or four devices with strict Ulysses, the default
`--ulysses-overlap-chunks 0` selects one packed exchange without chunk
overlap. A value of 2 selects two equal head chunks. Explicit
`ulysses_overlap_chunk_sizes`, other chunk counts and other supported SP
layouts delegate attention to the Omni backend in bridge mode.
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

# Reusable CATLASS components for Ascend 910B

The NPU package supplies device code and Python runtime helpers. Each
model builds only its own translation unit. See the
[Qwen-Image-2.1 implementation](../../../diffusion/models/qwen_image_21/npu/monokernel/README.md)
for a three-launch decode plan.

## Compose a model

1. Define the model's layout, weight mapping, attention contract and
   launch boundaries beside its transformer. Include
   [cmake/catlass.cmake](cmake/catlass.cmake) and call
   `omni_catlass_library(target block.cpp ATTENTION)`. Omit `ATTENTION`
   for a model that delegates attention to the framework.
2. Choose device functions in [include/monokernel](include/monokernel).
   `primitives/` contains BF16 GEMM, FlashAttention, normalization, RoPE,
   residual and SwiGLU operations. `pipeline/` handles communication
   between Cube and Vector cores. `fused/` pairs each GEMM with the
   Vector work that can consume completed rows.
3. Bind the model's C entry points with [MonoKernelPlan](runtime.py).
   Pack projections once with [pack_zn](weight.py). Keep packed weights
   with the model and allocate scratch per request and stream. Invalidate
   derived weights on reload. [UlyssesExchange](ulysses.py) handles the
   optional packed QKV exchange.

## Where Cube and Vector run concurrently

| Device function | Cube producer | Vector consumer |
| --- | --- | --- |
| [QkvNormRope](include/monokernel/fused/qkv_norm_rope.hpp) | QKV projection | Normalize Q/K, apply RoPE, store through a model callback |
| [GateUpSwiGLU](include/monokernel/fused/gate_up_swiglu.hpp) | Gate and up projections | Apply SiLU to gate and multiply by up |
| [ProjectionResidual](include/monokernel/fused/proj_residual_norm.hpp) | Output or down projection | Apply gate, add residual, optionally normalize and scale |

Each calls [gemm_vector](include/monokernel/pipeline/gemm_vector.hpp) on
both core types in a mixed `KERNEL_TYPE_MIX_AIC_1_2` launch. Initialize
the synchronization base before calling it. Cube publishes one flag per
384 rows (three 128-row tiles), after both projections for gate/up.
Vector can consume one group while Cube produces the next. Every Vector
worker waits once per group, including a short tail. Both sides drain
every 12 groups and at the end before scratch is reused. Changing the
producer's grouping requires the same change on the consumer.

Gate/up overwrites the gate panel with the SwiGLU output after each pair
of projections. Its Vector tile width must divide the FFN width.
The projection and residual helper can update the residual in place and
optionally emit a normalized input for the next projection.

The current QKV helper uses 128-wide heads. The model chooses the prefix
layout and output addresses. For CATLASS example 23 FlashAttention,
allocate `AttentionMeta` and `page_count(m+p)` int32 entries and use
the scratch size returned by `plan_attention<Heads>`. This implementation
requires an unmasked sequence, equal Q and KV head counts and contiguous
128-token pages.

## Hardware and streams

[The device registry](arch/registry.py) maps 910B models to 2201 and
selects 24 Cube / 48 Vector cores when available, otherwise 20 / 40.
Both grids share a binary. The build tool accepts an offline target,
but the worker always checks the actual device and the library's
`omni_monokernel_arch()` value before launching kernels.

[CMake](cmake/catlass.cmake) uses the same target for `CATLASS_ARCH`
and `--npu-arch=dav-<target>`. The [2201 build settings](arch/2201.cmake)
select CATLASS example 23. The [device policy](include/monokernel/arch/atlas_a2/policy.hpp)
binds GEMM dispatch, tile sizes, row groups and grid limits. The shared
Vector helpers derive the UB limit from the selected architecture tag.
For another architecture, provide its own policy and attention adapter,
verify the synchronization and packing contracts, and register it only
after testing the kernels. Ascend 950 (3510) is currently unsupported.

Resolve the current torch-npu stream and flush framework
submissions before using raw CANN launchers. The single-device Qwen
binding synchronizes once before its three calls. The sequence-parallel
path uses the raw stream getter when available and synchronizes otherwise.

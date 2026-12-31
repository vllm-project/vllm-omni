# Diffusion Attention Backend Selection

This document defines the selection and extension contract for diffusion
attention backends. User-facing backend choices, installation, and tuning are
in the [attention backend guides](../../user_guide/diffusion/attention_backends.md).

The [execution contract PoC](attention_execution_contract_poc.md) describes the
experimental post-selection capability and lifecycle contract from RFC #7226.

## Scope

The contract applies to DiT and other diffusion attention layers. It is
separate from vLLM's autoregressive attention selector.

The selection path has four responsibilities:

1. normalize user configuration into `AttentionConfig` and a complete-backend
   `AttentionSpec` or selected-block `BlockSparseAttentionSpec`;
2. resolve a spec for an attention role;
3. ask the active platform to validate an explicit backend or choose a
   hardware default; and
4. load the selected `AttentionBackend` class from the registry path.

## Resolution contract

`get_attn_backend_for_role()` resolves configuration in this order:

1. exact `per_role[role]`;
2. category `per_role[role_category]`;
3. `default`;
4. platform default.

An explicit resolution returns both the backend class and its typed spec.
A platform-default resolution returns the class and `None`.
Layers must therefore treat the spec as optional and must not infer that a
missing spec means SDPA.

Class resolution is cached by backend name, head size, and whether TRTLLM may
be selected automatically. Logging is cached separately by role and source so
the startup record identifies why each role received its backend.

## Registry and platform boundary

`DiffusionAttentionBackendEnum` maps stable configuration names to default
qualified class paths. `register_diffusion_backend()` may replace a path at
runtime without changing the public enum value.

The active `OmniPlatform` owns compatibility policy through
`resolve_diffusion_attn_backend()`. Dense requests delegate to each platform’s
existing `get_diffusion_attn_backend_cls()` implementation. It must:

- validate explicit selections and fail with an actionable error when the
  requested kernel cannot run;
- choose only an available, compatible default when no backend is explicit;
- account for head size and other platform-visible constraints; and
- return a qualified class path implementing `AttentionBackend`.

Model metadata `default_attention_backends` keys match either a CUDA compute
capability major or a non-CUDA platform name from
`OmniPlatform.get_platform_name()` (such as `"npu"`), with `None` as the
cross-platform default. Platforms enforce hardware restrictions through
`validate_diffusion_attn_backend()` (for example, Ascend 310P rejects
`FLASH_ATTN` so model defaults fall back to the platform `TORCH_SDPA` path).
On supported Ascend NPUs, `FlashAttentionImpl.forward_fa_npu` runs native
`torch_npu.npu_fusion_attention` in `BSND` layout for unmasked, noncausal 4D
dense calls when `mindiesd` is absent, while retaining
`mindiesd.attention_forward` when `mindiesd` is installed.

Hub preflight and execution share the same version resolver. FlashAttention 2
tries versions 1, 2, then 3 so Torch stable-ABI builds remain available when
older per-Torch builds do not match. An explicit selection still fails when
no compatible published build resolves.

Explicit backend validation must avoid initializing unrelated runtimes. The
cuDNN version probe belongs to automatic Blackwell fallback selection.

The selector must not duplicate device capability or package-availability
policy that belongs to the platform.

For `method="block_sparse"`, the platform requires an explicit provider and
checks that the shared method is on a supported platform (CUDA or XPU) before
loading it. Provider adapters own their own platform and dependency checks; see
[shared block-sparse attention on XPU](xpu_block_sparse.md). It resolves the
registered backend and calls its adapter's `validate_selection()` with the
unchanged implementation ID and head size (`-1` for capability queries).
Dense availability and head-size checks do not establish sparse support and
are not applied to this path. Missing adapters and provider errors propagate;
there is no fallback. Platforms may override the method-aware entry point.
Actual tensor compatibility is established during sparse request preparation,
not by selection or capability queries.

For model-facing capability queries, the selected-block method exposes
`BlockSparseBackend` rather than the provider's dense capability surface. The
execution adapter and any strict Ulysses wrapper establish the actual prepared
execution path. Scheduling must preserve that distinction; see the
[proposed composition with RFC #8382](fa4_subblock_poc.md#composition-with-scheduling-and-sparse-plugins).

### Declared mask fallback

A backend whose kernel takes no mask may declare, through
`AttentionBackend.get_mask_fallback_backend()`, the backend that serves its
masked calls. The `Attention` layer then routes every local call that carries
an `attn_mask` or `full_attn_spans` to that backend's implementation and keeps
every other call on the selected backend. A dense 4D mask that the fallback
backend reports it cannot consume is not routed there; it follows the normal
dense-4D routing and fail-closed contract. This is an opt-in by the backend, not
a runtime substitution by the layer:

- the named backend must support both masks and piecewise spans;
- the declaring backend reports the resulting capability from
  `supports_attention_mask()` / `supports_piecewise_spans`, which models and
  parallel strategies probe to choose an attention path;
- its user guide documents the fallback and its performance and quality effect;
- a backend that declares nothing keeps the default contract and raises at its
  first masked call.

Ring attention never takes masks, so the fallback applies to local and
post-Ulysses calls only. `SAGE_ATTN_3` on XPU declares `FLASH_ATTN`.

## Typed backend options

Backend-specific settings remain typed fields on `AttentionSpec` rather than
unstructured keyword dictionaries:

- `quant` is consumed by FlashInfer, TRTLLM and FLASH_ATTN with backend-specific
  value validation;
- `skip_softmax` is consumed by TRTLLM; and
- `block_sparse` is consumed by block-sparse backends such as RainFusion; and
- `fastvideo_vsa_topk` is consumed by FastVideo VSA; and
- `sparge` is consumed by the XPU SPARGE INT8 sparse attention backend.
- `sla` is consumed by MindIE-SD SLA on MiniMax-H3 main DiT blocks.

A backend reads only the fields it owns and rejects incompatible values. New
options should be added to a shared typed spec only when more than one backend
shares their semantics; otherwise add a dedicated typed block.

For FLASH_ATTN MindIE execution options, configuration validation resolves
`quant.precision` or the global `diffusion_kv_cache_dtype` before checking option
compatibility. FP8 modes require FP8, and MXFP4 options require MXFP4. Options
without a matching selected precision are rejected for default, per-role and
scheduled specs. Skip-step, skip-layer and model opt-outs do not change this
configuration contract; they may still select native attention at execution.

For ROCm `FLASH_ATTN`, explicit `fp8` selects the AITER per-tensor path for
dense BSHD inputs with head dimensions 96, 128, 192, 256.
It uses separate scalar descales for Q, K and V
and restores the caller's dtype before projection. Causal attention requires
at least as many keys as queries. The bottom-right mask allows query `i`
to attend to keys `j <= i + kv_len - q_len` with zero-based indices.
For 128 queries and 192 keys, the first query can attend to keys 0 through 64
and the last query can attend to all 192 keys.
D128 uses separate rotation and quantization so that the per-tensor scale
comes from the stored BF16 or FP16 values supplied to the quantizer. AITER's
`quantize_fp8_rotated` computes partial maxima during rotation. Before switching
to that helper, compare its FP8 values and scales with the two-step path on
both supported architectures and input dtypes.
The Triton v3 route preserves the logical head dimension and softmax scale.
Triton reads adjacent head scales with unit stride. Materialize each scalar
as a contiguous batch-by-KV-head tensor with identical values.
Unsupported metadata must not silently switch a quantized call to SDPA.
See the [attention precision limits](../../user_guide/diffusion/attention_backends.md).

MAGI-2 selects RF-v2 for BF16 by default and RF-v3 for mixed precision.
It uses mode 0 for BF16 and mode 6 for mixed precision with external sinks.
Generic RainFusion retains its existing precision defaults.
MAGI-2 uses the standard self-attention config and keeps its THD
custom kernel, distributed execution and sink normalization. With RainFusion
selected, only the trimmed self-attention block delegates to MindIE-SD
through the same RainFusion function as MiniMax-H3 and Wan. The MAGI-2
pipeline resolves a single RainFusionConfig at initialization. The shared
function delegates RF-v2 and RF-v3 kernel selection to MindIE-SD. Generic
RainFusion keeps its equal-head input checks and single output.

## Model integration contract

Each diffusion attention call declares a stable role and, when appropriate, a
broader category. Model-specific roles permit precise overrides; categories
preserve common `self` or `cross` policies. A model also decides whether its
path is compatible with automatic TRTLLM selection, because only the model
knows whether masking and packing satisfy the kernel contract.

### Model-owned implementation specializations

Use `Attention(..., impl_overrides={backend_name: implementation_class})`
when a model needs different computation within an existing backend contract.
The model defines the implementation in its own directory and passes it when
constructing the layer:

```python
# MyModelVSAImpl is a model-owned subclass of FastVideoVSAImpl.
self.attention = Attention(
    num_heads=num_heads,
    head_size=head_size,
    softmax_scale=head_size**-0.5,
    causal=False,
    role="self",
    impl_overrides={"FASTVIDEO_VSA": MyModelVSAImpl},
)
```

The override is applied after role/platform selection, keyed by the selected
backend's `get_name()`. It must subclass the **selected implementation**;
incompatible platform implementations raise `TypeError`. Unselected overrides
have no effect. Backend capabilities, constructor options, and shared
parallel dispatch remain unchanged and must be honored by the specialization.

For explicit block-sparse attention, the model owns tiling, routing and any
compression correction. The shared provider layer consumes that mask, its
logical block size and valid-token counts. It owns kernel availability,
provider-specific sparse metadata, transport padding and execution. The cuDNN
provider consumes tile64 or tile128 directly; selecting it does not change
the model's top-k policy. Startup checks and execution use the same provider
resolution path.

Qwen-Image-2.1 publishes a zero-based denoising index in
`ForwardContext.denoise_step_idx` before running the transformer. Both CFG
branches see the same index. In step execution, Qwen defers new first-step
requests while a batch is decoding. The runner advances each scheduled request
once per iteration, so requests admitted together share an index even if their
total step counts differ. After prefix-length grouping, each transformer forward
requires a common index. Mixed indices within a group raise a `ValueError`
before step publication, including in native precision. On exit the pipeline restores the
previous index directly, preserving the worker's paged-KV activation scope.

The explicit Triton provider accepts H3 tile64/128 on SM80+ in BF16.
For tile128 it expands the selected mask into 64-token compute blocks
without recomputing top-k or splitting the softmax reduction. Ada tile128
auto selection uses this provider. Explicit unsupported precision and
missing-kernel errors remain startup failures, not runtime fallbacks.

Use a new backend for a new provider/capability contract. `custom_attention`
instead owns communication and requires `skip_sequence_parallel=True`.

## MiniMax-H3 SLA

`SLA_ATTN` is an NPU-only provider contract for MiniMax-H3. Its implementation
owns the MindIE-SD call, while each H3 attention block registers that same
provider module as `sla_module` so checkpoint loading and offload include
`proj_l`. Projection weights are required unless explicit `sla.zero_init`
permits zero defaults. The text refiner must resolve to a dense backend.
The default sparse branch is BF16. Explicit `sla.precision=fp8` uses
block-scaled E4M3 Q/K/V and MindIE-SD quantized BlockSparseAttention, while
retaining BF16 inputs and the existing linear correction. Missing provider
FP8 support is an error.
Both precision modes require a head dimension of 64 or 128. They accept one
square request with BF16 Q/K/V and structural suffix padding. Padding is removed
before block selection, quantization and linear reduction.
Optional `sla.protect_prefix_kv` uses validated H3 layout
metadata for a single target video tail. The sparse branch retains the prefix
KV blocks for every query and applies top-k to the remaining video blocks.
The BF16 protected path uses the existing A5 sparse-attention kernel and
preserves `sla_module.proj_l` ownership. Pure Ulysses uses the shared dispatcher.
Ring, AllGather-KV, reference isolation/reuse,
and attention schedules are rejected. No dense fallback or training-specific
token routing is introduced. See the [SLA guide](../../user_guide/diffusion/attention_backends/sla_attn.md).

## MindIE-SD benchmarking

The shared diffusion `Attention` layer dispatches eligible RainFusion self-attention to SD. H3 can relabel tokens before sharding; SD owns both A2A directions and the SP coordinator drains its state before teardown. Reference isolation declines delegation before allocation and rejects hoisting; incompatible reordered calls raise. See the [configuration contract](../../user_guide/diffusion/parallelism/mindiesd.md). Record hot synchronized DiT/E2E samples, inputs, topology, revisions and SDK path evidence; CPU tests do not qualify NPU numerics or performance.

## Adding or changing a backend

An implementation change is complete only when it:

1. implements the `AttentionBackend` interface and exposes a stable enum name;
2. adds platform validation and default routing where appropriate;
3. defines and validates any typed configuration;
4. tests explicit selection, default selection, and incompatible paths;
5. documents installation, fallback behavior, and quality implications in the
   corresponding user guide; and
6. updates the overview matrix without moving algorithm details back into the
   landing page.

## FastVideo VSA model metadata

FastWan's text-to-video and image-to-video modes both use `Wan22Pipeline`.
It operates on a flattened DiT sequence but partitions tokens in the original
latent video grid. Wan integrations therefore attach the
post-patch `(T, H, W)` shape as `vsa_dit_seq_shape` attention metadata. The
backend validates that `T * H * W` equals the sequence length, derives the
runtime block count, and selects the configured top-k key/value blocks for
each query block.

Checkpoint-specific compensation remains model-owned. Wan layers pass an
optional learned `gate_compress` projection through attention metadata when
the checkpoint contains those weights. Checkpoints without the projection do
not allocate or execute it. When top-k selects every block, native checkpoints
route to SDPA, while FastVideo DMD checkpoints preserve the VSA all-block path
to retain checkpoint semantics.

MiniMax-H3 supplies `MiniMaxH3VSAImpl` through `impl_overrides`.
`models/minimax_h3/attention/fastvideo_h3.py` owns its prefix layout, video tiling, and
learned compression gate. Pooling, block-map construction, and tile64/tile128
provider calls are shared through `attention/ops/block_sparse.py`.

### ClusterVSA scheduling on SM120

H3 knows the number of dense prefix blocks only after tiling. It passes that
count in logical tiles as a scheduling hint. The boolean map still defines
which keys participate, including for prefix queries. An explicit provider
wins over the shape-dependent [automatic selection](../../user_guide/diffusion/attention_backends/fastvideo_vsa.md#clustervsa-on-sm120).

For each head a 128-thread CTA covers 64 queries. Each warp owns 16 rows,
uses a ballot to scan the boolean map in groups of 32 keys and visits only
selected blocks. TMA loads directly from BSHD. Q reuses the K buffer and
advances its barrier phase once before the KV loop. The next K transfer
overlaps softmax and PV, and the next V transfer overlaps QK. Logical
tile128 uses two physical query tiles and both halves of each selected KV
tile under a single softmax per query. Valid sizes mask keys only.

Dense prefix rows can have much longer KV loops than video rows. ClusterVSA
splits each prefix row's KV range over four CTAs. After PV, the two BF16
tile buffers hold the FP32 partial output. The CTAs synchronize, rescale
their local sums and outputs to the same maximum via distributed shared
memory, and write disjoint output rows. A second barrier keeps peer storage
alive through the last read. Empty partitions participate with zero weight.
Video rows use independent CTAs. Both launches run on the calling stream.

## CosyVoice3 Ascend graph region

CosyVoice3 has an opt-in, model-owned NPU graph adapter around the complete
Flow Euler solve. The adapter directly calls the FIA inference API for dense,
noncausal FP16/BF16 DiT attention with a boolean key-padding mask. It converts
keep-mask semantics to FIA's blocked-mask semantics and preserves masking of
padded query outputs in the model. FIA also serves the adapter's eager warmup
and graph-limit fallback paths. Selecting another backend does not replace FIA
while the adapter is enabled. Disable the adapter to exercise the generic
backend path. The ordinary selector and other models are unchanged.
See the [CosyVoice3 serving guide](../../user_guide/examples/online_serving/text_to_speech.md#ascend-stage-1-graph-regions)
for enablement, supported dtypes, capture limits, and failure behavior.

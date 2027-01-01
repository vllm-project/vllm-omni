---
title: Diffusion Model Integration
kind: module
status: draft
owners:
  - "@fhfuih"
  - "@Bounty-hunter"
  - "@timzsu"
primary_code_paths:
  - vllm_omni/diffusion/models/**
  - vllm_omni/diffusion/model_loader/**
primary_code_path_owners:
  # Additional owner for model pipelines, not the shared loader
  - paths:
      - vllm_omni/diffusion/models/**
    owners:
      - "@wtz2333"
related_code_paths:
  - vllm_omni/diffusion/layers/**
  - vllm_omni/diffusion/lora/**
  - vllm_omni/diffusion/utils/**
depends_on:
  - diffusion_runtime.md
  - ../input_output_modality_contracts.md
validation_paths:
  - tests/diffusion/models/**
  - tests/diffusion/model_loader/**
  - tests/diffusion/layers/**
  - tests/diffusion/lora/**
upstream_refs:
  - diffusers.DiffusionPipeline
last_reviewed: 2026-07-16
---

# Diffusion model integration

Diffusion model integration owns pipeline contracts, registration, checkpoint
loading, adapters, shared layers, and model-specific processing.

## Custom pipeline startup contract

When `custom_pipeline_args` contains `pipeline_class`, startup resolves and
validates the selected class before creating a diffusion worker. The loader
constructs it with `od_config=...`, and also supplies `checkpoint_loader` when
the constructor declares that keyword. The class must accept those loader
arguments, and an explicitly supplied worker extension must provide a
synchronous `re_init_pipeline(custom_pipeline_args)` method that accepts the
custom arguments as one positional argument. The check is static and does not
construct the pipeline or load weights. Native custom arguments without a
`pipeline_class` entry remain unchanged.

## Candidate invariants

### DIFF-MODEL-INV-001: Pipelines implement one runtime contract

**Rule:** A pipeline MUST declare its supported modalities, configuration,
inputs, outputs, loading path, and runtime capabilities (including its
merged-LoRA capability via `SupportsMergedLoRA` or an explicit registry entry in
`vllm_omni/lora/capability.py`).

### DIFF-MODEL-INV-002: Registration is the selection boundary

**Rule:** Runtime code MUST select model implementations through the registry or
loader contract rather than scattered model-name conditionals.

### DIFF-MODEL-INV-003: Model code does not schedule requests

**Rule:** Pipeline code MUST NOT own admission, batching, cancellation, or
cross-stage routing.

### DIFF-MODEL-INV-004: Shared behavior stays shared

**Rule:** Model directories SHOULD contain only genuine model differences.

### DIFF-MODEL-INV-005: Rank-local work stays in step

**Rule:** A pipeline that runs work on a subset of ranks MUST publish that
work's failure to every rank before the next collective, so that no rank
waits on a collective whose peer has already left. The publication reaches
the peers only while every rank that ran the work can still get to the
publication point.

**Why:** The failure is not reported, it is only felt by the peers. The rank
that failed returns to its caller, while its peers block in the next
collective until the collective timeout expires, or - when the failed rank's
process has already died - continue with an empty payload and report
success. The process stays alive and keeps answering health checks, so the
server keeps dispatching work that cannot finish, and every later request
fails for the same reason.

**How to apply:** Wrap rank-local work in a try, publish the exception through
the pipeline's rank-failure helper, and call that helper on every rank
immediately after the rank-local work and before the next collective. The
helper is itself a collective, so every rank must call it even when it did no
rank-local work; a rank that skips it desynchronizes the group.

The publication is not unconditional. A failure that happens while a peer is
still inside a collective strands that peer: the peer blocks in the collective
until the timeout and never reaches the publication point, so the failure
stays unreported. The same holds when the failing rank skips a collective its
peers still have to run. A pipeline that has to publish such a failure has to
exchange the peers' status before they enter the collective they would
otherwise block in.

MiniMax-H3's `encode_prompt` runs the text encoder on the first
`text_encoder_tp_size` DiT ranks and broadcasts the result to the others. The
preparation step already published its failures this way, but the encoder
forward did not, so an encoder operator failure on rank 0 left the other
ranks in the broadcast without the failure.

The publishing helper has to match the set of ranks that ran the work. A
rank-0-only broadcast carries rank 0's failure and ignores every other rank's
payload, so it is the wrong helper as soon as more than one rank runs the
work: with `text_encoder_tp_size > 1` a non-zero encoder rank can fail while
rank 0 succeeds, and the rank-0 broadcast drops that failure. The surviving
ranks then enter the output broadcast, which every DiT rank has to join,
without the failure: they either wait there until the collective times out
or, when the failed rank's process has already died, continue with an empty
payload. That is the same divergence as the rank-0 case, not a smaller one.
When the failing rank is not fixed, the helper has to collect the per-rank
failure status and let every rank raise the same failure.

The encoder's own collectives limit what the publication can reach. With
`text_encoder_tp_size == 1` the encoder has no peer, so every failure of the
encoder work is publishable. With more than one encoder rank only a failure
that happens after the encoder ranks have completed their last internal
collective reaches the peers; a failure that strands a peer inside one of
those collectives, or between two of them, is not published.

## Safe-change guide

Test registry selection, checkpoint loading, minimal inference, input and output
contracts, and every declared optional capability.

Qwen-Image-Edit-Plus initializes its Qwen2.5-VL encoder on CPU before sharding
and moving it to the execution device. Its non-persistent FP32 RoPE frequency
buffers must match Diffusers' CPU initialization: computing them on the
accelerator can change BF16 conditioning and image accuracy. The DiT retains
the loader's device context and the selected compilation and attention modes.

HunyuanImage3 uses `OmniDiffusionConfig.revision` for model configuration,
generation configuration, tokenizer, and weight loading, including preprocessing.
The shared-weight runtime pins remote loads to the commit resolved by AR;
local checkpoint directories must remain immutable throughout the session.

MiniMax-H3-Image resolves all requested release assets from the Hub, including
the PDD configuration and fused heads, tokenizer, processor, and VAE. Finding
`model_index.json` in a cold or partially populated cache does not establish
that these other required assets are available.

## Regenerate IC

IC owns its Ref2VA checkpoint, HyperFlow endpoints, silence and window schedule.
It shares the H3 draft, token budget, denoise and decode paths with the FL2VA
refiner. Both the draft and aligned output count toward each window's budget.
For variable-length MP4s, IC blends matching frames before the shared encoder
and copies AAC once. The HTTP layer passes `output_size` separately from `size`.

## HunyuanImage3 AR KV token identity

The HunyuanImage3 AR-to-DiT bridge carries the original prompt and generated
token IDs alongside display text. Scheduler preparation and worker execution
use those generated IDs for CoT sections, then build the uncached image suffix
with the existing template. Decoding and re-encoding generated text is not an
identity operation, even when the token count stays the same.

Before importing AR KV, the conditional prefix must match the original AR
sequence token by token. Dense reuse is bounded by the actual key and value
coverage of every decoder layer; native transfer uses confirmed computed-token
coverage. The closing CoT token remains outside the reused prefix. Dropping
cached thought tokens or receiving incomplete image/CFG coverage is rejected
before injection. Full recomputation can still drop thoughts. Standalone text
requests and AR outputs without a completed CoT retain their template path.

## Shared RMSNorm residual precision on NPU

The shared `RMSNorm.forward_npu` uses `torch_npu.npu_add_rms_norm` when `x`
and `residual` have the same dtype. With different dtypes, it materializes
`residual + x` using PyTorch's dtype promotion, then calls `npu_rms_norm`
with gamma converted to the sum's dtype. The returned residual and normalized
output preserve the promoted dtype.

Selection is automatic. Matching BF16 inputs use fusion, which can normalize
the sum before BF16 rounding; this policy does not enforce the native rounding
boundary for that case. Calls without a residual still use `npu_rms_norm`.

## MAGI-2 Preview on Ascend with MindIE-SD

Preview checks the [MindIE-SD d256 operators](https://gitcode.com/Ascend/MindIE-SD/blob/d82eda8123b861ea3e43b3848aa5672799d05830/mindiesd/layers/mhmoe/local_moe_ffn.py)
before allocating the transformer. For unquantized weights, all ranks
must run on Ascend 950 (A5) and agree that the BF16 operator is
available. Otherwise the group uses native NPU MoE and separate shared
projections. Cross-card expert gathering keeps the native BF16 layout
and rejects quantized weights before transformer construction.
With quantized weights, every rank must support the selected expert
precisions or the whole group fails before loading weights. MXFP8
attention also requires A5 on every rank, even with floating weights.
It can run with native BF16 MoE. Errors after backend selection propagate.
Base keeps its own dispatch. See the [Preview precision policy](../../../user_guide/quantization/mxfp4.md#magi-2-preview-on-ascend-950)
and [grouped MX weight preparation](../../feature/quantization.md#grouped-mx-weight-preparation-on-ascend).

Shard before conversion. Online loading transposes routed matrices to
`[N, K]` and prepares floating shards on the worker NPU even with CPU offload.
Serialized loading copies payloads and E8M0 scales directly. Split row-parallel
weights at K/2 for W4 and K for W8, and scales at K/32. Split column-parallel
Q/K/V weights and scales at identical segment boundaries.

Omni exchanges routed heads, selects Top-6 with bias and normalizes the
unbiased FP32 scores with route scale 4.9. SD receives FP32 probabilities
and int32 indices shaped `[heads, tokens, 6]`. Shared tokens stay local during
SP. Keep empty video, audio and text groups in the bank order.

- `local_moe_ffn_bf16` takes routed weights in `[experts, K, N]` order
  and interleaved shared FC1 rows.
- `local_moe_ffn_mixed_w4a4_w8a8` takes packed bytes and scales. Preserve
  W8 E4M3FN bits. Stack global before modality banks, grouping gate rows
  before up rows in each FC1 bank for both weights and scales.

SD performs expert activation quantization, SwiGLU and aggregation. Only
the routed output goes through the inverse exchange and merge projection.
Add the shared output once after TP reduction.

Outside MoE, copy nonempty FP4 activation slices and weight banks before
`npu_quant_matmul` to avoid packed storage offsets. After plain or overlapped
Ulysses, MXFP8 attention rotates Q/K, scales Q/K over K and V over tokens,
and pads each sequence to 64-token alignment. Remove the zero-key contribution
from the normalizer before applying the learned sink.

## MAGI-2 TurboVAE on Ascend

Acceleration requires a MindIE-SD build that includes
[MindIE-SD !1174](https://gitcode.com/Ascend/MindIE-SD/merge_requests/1174).
The older `mindiesd==3.3.4` CPython 3.12 aarch64 wheel lacks
`channel_rms_norm_act`. Installations without this operator use PyTorch.

Ascend A2 and A3 use the native PyTorch path even when MindIE-SD provides
the operator. The 512-channel kernel can exceed the unified buffer on A3.
The decoder also uses PyTorch if it cannot identify the device as A5.

On Ascend A5 with a compatible build, eager NPU inference calls
`channel_rms_norm_act(..., fused=None)` automatically. MindIE-SD selects
the fused kernel or its PyTorch implementation for each call. The kernel
targets BF16 NCTHW tensors with 64, 128, 256 or 512 channels. It rounds
normalized values to BF16 before optional SiLU or ReLU. Small numerical
differences are possible.

The decoder keeps its original PyTorch path when the operator cannot be
imported, on other devices, with gradients enabled and during `torch.compile`
tracing. Errors from the operator propagate.

## Weight reloading

Pipelines that support live RL weight updates opt in with
`supports_weight_reload`. The shared loader integration records upstream vLLM
reload metadata before external checkpoint loading and postprocessing. Their
`load_weights` implementation must dispatch through parameter weight loaders so
upstream WTE can track layer completion and preserve live storage. See the
[weight-transfer contract](../../feature/weight_transfer.md#diffusion-loading-contract)
for support limits and validation requirements.

## Exact conditioning projection reuse

Models with repeated conditioning projections can use `ExactProjectionCache`
from `vllm_omni.diffusion.cache`. It stores actual projection outputs for identical
conditioning tensors and unchanged weights, with a byte budget and TP-wide hit
coordination. It has no model names, sampling schedules, projection layouts, or
artifact formats built in. MiniMax-H3 is its first model integration.

Keep one cache per model instance and prepare each conditioning tensor once
before its projections. For a leaf linear with fixed SiLU preprocessing:

```python
from torch.nn.functional import silu

from vllm_omni.diffusion.cache import ExactProjectionCache

cache = ExactProjectionCache(max_bytes=256 * 1024**2)

# Inside an inference forward, with gradients disabled:
cache.prepare(conditioning)
modulation = cache.project(
    "block.0.modulation",
    projection,
    conditioning,
    lambda: projection(silu(conditioning)),
)
```

The original computation must depend only on the supplied conditioning tensor,
the leaf projection's weights/buffers, and fixed preprocessing. Include prompt,
guidance, modality, or other request-dependent conditioning in the actual input;
a timestep-only key is unsafe when those affect the result. Do not mutate the
input between `prepare` and `project`, or modify outputs returned on cache hits.
Use separate cache instances for concurrent forwards with different inputs.

Call `clear()` when loading or switching adapters, changing projection behavior,
or moving the model. Weight-version checks invalidate individual entries.
Compilation, gradient-enabled execution, projection hooks, and unversioned
inference weights use the original computation. Validate cold/warm parity,
invalidation, and rank-local misses when integrating another model.
Hook checks include global hooks and hooks on wrapped submodules. Numerical
settings are captured at each projection call, so entering an autocast context
after `prepare()` cannot reuse an output from a different precision.

Validated offline results can be supplied through `_lookup_precomputed()`;
this extension is consulted only at TP1 on runtime-cache misses. Artifact
validation, weight binding, and model-specific layouts remain in the adapter.
H3's adapter retains its main/Ref2VA sidecars and their eager-only admission.

The cache retains projection results and leaves all original weights available.
It does not reduce weight residency or cancel layerwise prefetch. A future
integration that skips weight transfers must coordinate with `OffloadPlan`
before prefetch and provide a safe miss path; moving weight storage currently
causes conservative cache invalidation.

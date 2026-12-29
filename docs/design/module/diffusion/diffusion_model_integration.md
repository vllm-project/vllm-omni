---
title: Diffusion Model Integration
kind: module
status: draft
owners:
  - "@fhfuih"
  - "@Bounty-hunter"
  - "@wtomin"
  - "@RuixiangMa"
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

Preview on Ascend 950 uses the [public MindIE-SD local FFN operators](https://gitcode.com/Ascend/MindIE-SD/blob/d82eda8123b861ea3e43b3848aa5672799d05830/mindiesd/layers/mhmoe/local_moe_ffn.py)
from `mindiesd.layers.mhmoe`. The pipeline checks d256 ACLNN availability
before allocating the transformer. Missing operators and backend failures
propagate. MAGI-2 Base keeps its own dispatch.

### Grouped weights and precision

The [Preview policy](../../../user_guide/quantization/mxfp4.md#magi-2-preview-on-ascend-950)
uses component routing and the [grouped MX contract](../../feature/quantization.md#grouped-mx-weight-preparation-on-ascend).
`transformer.shared_experts` selects both global and modality-specific
shared projections. All other grouped modules resolve under `transformer`.
The five MoE modules in a fused call must agree on serialization mode.
Uniform MX expert checkpoints can be inspected with the weight loader,
but the d256 pipeline rejects uniform MX expert execution.

| Component | BF16 | Mixed |
| --- | --- | --- |
| Routed gate, up and down | BF16 | W4A4, 7.25 clip |
| Global and modality shared FC1 and FC2 | BF16 | W8A8, OCP |
| Other grouped projections | BF16 | W4A4 |
| Packed attention | BF16 | MXFP8 when requested |

Shard weights before conversion. Online loading transposes routed
matrices to logical [N, K] and prepares floating shards on the worker
NPU, including when destination parameters are on CPU. Serialized
loading copies prepared weights and E8M0 scales without requantization.
Row-parallel K slicing uses K/2 for W4, K for W8 and K/32 for scales.
Column-parallel Q/K/V rows and scales use the same segment boundaries.

### Fused multi-head MoE

Omni performs the head exchange, FP32 sigmoid routing and Top-6 selection.
Bias only affects selection. Normalize unbiased selected scores and apply
the 4.9 route scale. Pass FP32 probabilities and int32 indices as
[heads, tokens, 6]. There are 256 experts per head and 12 heads globally.
The shared input remains local during SP. Its token count can differ
from the routed count. Preserve zero-length modalities in the
video, audio and text group sizes.

- `local_moe_ffn_bf16` takes routed weights in [experts, K, N] order
  and interleaved shared FC1 rows. The routed projection is
  256 → 1280 → 256. The shared projection is 3072 → 1280 → 3072.
- `local_moe_ffn_mixed_w4a4_w8a8` consumes packed uint8 payloads
  and corresponding `w_gate_scale`, `w_up_scale`, `w_down_scale`,
  `w_shared_fc1_scale` and `w_shared_fc2_scale`. Preserve E4M3FN bits
  when viewing the W8 payload as bytes. Stack the global bank first,
  then the three modality banks. Within each FC1 bank place all gate
  rows before all up rows and apply the same permutation to the scales.

SD owns expert activation quantization, SwiGLU and aggregation.
Only the routed output passes through the inverse head exchange
and merge projection. Add the combined shared result once after TP reduction.

### Projections and attention

Outside the expert kernel the NPU backend runs per-modality
`npu_quant_matmul` in token order. Empty groups keep their bank indices.
The multi-bank FP4 path copies each nonempty activation slice and its
weight bank to separate storage before the packed matmul. This avoids
passing storage offsets into the packed operation and costs two copies
per nonempty group.
Packed self-attention uses `npu_fused_infer_attention_score_v2` after
plain or overlapped Ulysses. MXFP8 uses the common seeded Q/K rotation,
K-axis scales for Q/K and token-axis scales for V. Align each sequence
to 64 tokens separately. Remove the zero-key contribution from the
normalizer before applying the learned sink. Positive softcap is unsupported.

### Validation

The CPU tests record the public keyword arguments and cover config
validation, layout and errors. The Ascend tests require installed kernels.
They exercise both BF16 bias sources and compare mixed online and
serialized outputs with each other and a native reference.

```bash
pytest -q tests/diffusion/models/magi2/test_sd_quant_config.py
pytest -q tests/diffusion/models/magi2/{test_sd_local_moe_npu,test_sd_mx_npu}.py
```

## MAGI-2 TurboVAE on Ascend

Acceleration requires a MindIE-SD build that includes
[MindIE-SD !1174](https://gitcode.com/Ascend/MindIE-SD/merge_requests/1174).
The older `mindiesd==3.3.4` CPython 3.12 aarch64 wheel lacks
`channel_rms_norm_act`. Installations without this operator use PyTorch.

With a compatible build, eager NPU inference calls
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

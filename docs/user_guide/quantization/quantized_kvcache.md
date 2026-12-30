# Diffusion Attention Runtime Quantization

## Overview

In DiT-based image and video generation, attention can take a large share of
denoising time, especially for high-resolution or long-frame workloads.
vLLM-Omni supports online Q/K/V quantization for eligible diffusion attention
paths while keeping model weights in their original dtype.

Runtime attention precision is configured through the historically named
`diffusion_kv_cache_dtype` field on `OmniDiffusionConfig` (CLI:
`--diffusion-kv-cache-dtype`). Despite the `kv_cache` name, this setting is a
**dense diffusion attention compute selector** in the current implementation;
it does not change the dtype or allocation of a persistent KV cache.

Do not use vLLM's `--kv-cache-dtype` for this feature. That upstream option
controls autoregressive language-model KV-cache storage and is intentionally
separate from Omni's diffusion setting.

In vLLM-Omni diffusion pipelines, this is a runtime FA path: Q/K/V tensors are
quantized for the current attention call and then discarded. It does not
quantize model weights, does not write a persistent FP8 KV buffer, and is
separate from [FP8 W8A8](fp8.md), [Int8 W8A8](int8.md), or pre-quantized
checkpoint formats.

The platform implementations use different quantization runtimes:

- CUDA SM90 calls vLLM's upstream dynamic per-tensor `scaled_fp8_quant` for
  Q, K and V separately. The upstream operator computes the scales and
  converts the inputs to FP8. Omni passes those FP8 tensors and their scales
  to FA3, broadcasting each scalar to `(batch_size, num_kv_heads)`.
- ROCm uses AITER for dense attention. It rotates Q and K, applies
  independent FP8 scales to Q, K and V, and returns the original BF16 or FP16
  dtype for the output projection.
- Ascend NPU passes the BF16/FP16 Q/K/V and `precision=fp8`, `mxfp8`, or
  `mxfp4` to MindIE-SD `quant_attention`, which performs the vendor-side
  quantization and attention within that runtime call.

Persistent KV storage quantization is a separate cache lifecycle and is not
part of this option.

CUDA FP8 attention returns the input dtype (BF16 or FP16), casting FA3's BF16
output back to FP16 when needed by the model's output projection. The current
CUDA path requires dense inputs without caller masks, packed-sequence
metadata, or piecewise spans. Dynamic quantization adds reductions,
conversions, and kernel launches, so enabling it can increase latency,
especially for short sequences. Faster generation or lower peak memory use
is not guaranteed.

On Ascend, FP8/MXFP8/MXFP4 also accept the single-document suffix-padding metadata
emitted by MiniMax-H3. The backend trims the valid Q and K/V prefixes
independently before quantization, so padding does not participate in scale
calculation or attention. It restores the padded query shape by appending the
original query suffix unchanged; the suffix is not replaced with zeros and lies
outside the valid output rows.
MXFP4 requires MindIE-SD to preserve the original sequence lengths when adding
internal alignment padding, as in the revision specified under
[Requirement and interface test](#requirement-and-interface-test).
Arbitrary packed documents and caller masks remain unsupported. H3 end-to-end
quality and performance still require validation on the target NPU.

If neither `diffusion_kv_cache_dtype` nor a backend-specific quantization
precision is set, attention runs in the native dtype.

Quantized attention is not supported on layers that execute ring attention.
Enabling ring for the DiT does not block quantization on layers that skip
sequence parallelism, such as MiniMax-H3's `minimax_h3.token_refiner`, or on
explicit cross-attention layers that do not use ring. This applies to both
baseline precision selection and attention schedule profiles; the selected
backend must still support the precision and input layout.

## Hardware Support

| Device | Dense FP8 | Dense MXFP8/MXFP4 | BSA FP8/MXFP4 |
| -------- | ------------ | ------------------- | ---------------- |
| Ascend NPU | ✅ | ✅ | ✅ |
| NVIDIA GPU (SM90 Hopper) | ✅ | ❌ | ❌ |
| AMD ROCm (gfx942 and gfx950) | D96, D128 and D256 experimental. D192 initially tested on gfx950 only | ❌ | ❌ |
| Intel XPU | ❌ | ❌ | ❌ |

Legend: `✅` supported, `❌` unsupported.

Dense FP8 is available through CUDA FA3 on SM90, the NPU Flash Attention
backend and opt-in ROCm AITER. See the [ROCm input constraints](../diffusion/attention_backends.md)
before enabling this path. Initial operator tests used MI350X. Model quality and
latency still need validation. MXFP and BSA
variants remain NPU-only.

## Model Type Support

### Diffusion Model

| Model | Scope | Status | Notes |
| --- | --- | --- | --- |
| Wan2.2 | Self-attention on Ascend NPU | NPU interface and T2V smoke tested | Compare quality and latency against a BF16 baseline before production use |
| Wan2.2 | Self-attention on CUDA SM90 | Full-video E2E exercised | Experimental: quality differences and latency overhead observed |
| Other diffusion models | Eligible DiT full-attention FA on Ascend NPU, CUDA SM90 or supported ROCm devices | Not tested | Validate `diffusion_kv_cache_dtype="fp8"` and the skip-step/layer settings for each model |

### Multi-Stage Omni/TTS Model (Qwen3-Omni, Qwen3-TTS)

Not tested for FP8 FA. Treat any use as experimental unless a model-specific
guide documents support.

### Multi-Stage Diffusion Model (BAGEL, GLM-Image)

Not tested. If the diffusion stage uses a supported Flash Attention backend,
`diffusion_kv_cache_dtype` may apply in theory; validate quality and latency for
each stage and model.

## Configuration

Offline diffusion example:

```bash
python examples/offline_inference/image_to_video/image_to_video.py \
    --model <your-wan2.2-model> \
    --prompt "A cat sitting on a surfboard at the beach" \
    --height 1280 \
    --width 720 \
    --num-frames 61 \
    --num-inference-steps 4 \
    --ulysses-degree 4 \
    --vae-patch-parallel-size 4 \
    --diffusion-kv-cache-dtype fp8 \
    --diffusion-kv-cache-skip-steps "0,1" \
    --diffusion-kv-cache-skip-layers "0-2"
```

Online serving:

```bash
vllm serve <your-model> --omni --diffusion-kv-cache-dtype fp8
```

Deploy config:

```yaml
stages:
  - stage_id: 0
    diffusion_kv_cache_dtype: "fp8"
    diffusion_kv_cache_skip_steps: "0,1"
    diffusion_kv_cache_skip_layers: "0-2"
```

The `model_stage` and diffusion execution type belong to the registered
`PipelineConfig`; the deploy YAML only carries runtime overrides.

The legacy keyword aliases `kv_cache_dtype`, `kv_cache_skip_steps`, and
`kv_cache_skip_layers` remain accepted when constructing
`OmniDiffusionConfig` directly. They are not deploy YAML fields; prefer the
`diffusion_*` names for new code.

## Parameters

| Parameter | Type | Default | Description |
| ----------- | ------ | --------- | ------------- |
| `diffusion_kv_cache_dtype` | str \| None | `None` | Dense diffusion attention compute precision selector (historical `kv_cache` name; it does not select persistent cache storage). CUDA SM90 and eligible ROCm dense FA support `fp8`. NPU dense FA supports `fp8`, `mxfp8`, and `mxfp4`; NPU BSA supports `fp8` and `mxfp4` |
| `diffusion_kv_cache_skip_steps` | str \| None | `None` | Denoising step selector to keep in native dtype, for example `"0,1,4-6"` |
| `diffusion_kv_cache_skip_layers` | str \| None | `None` | Transformer layer selector to keep in native dtype, for example `"0-2,10"` |

Selectors use comma-separated integers and inclusive ranges. Listed steps or
layers run floating-point attention through the selected Dense or BSA backend;
all other eligible forwards use the configured quantization precision.

### MindIE-SD quantization options

Use the existing `diffusion_attention_config` to select a precision and pass
MindIE-SD settings through the `FLASH_ATTN` backend's `quant` block.
Set `quant.precision` to `fp8`, `mxfp8`, or `mxfp4`; this enables quantized
attention without `diffusion_kv_cache_dtype`.

```yaml
stages:
  - stage_id: 0
    diffusion_attention_config:
      default:
        backend: FLASH_ATTN
        quant:
          precision: fp8
          fp8_fa_mode: C8V16_TILING512
          mxfp4_scale_alg: null
          mxfp4_dst_type_max: null
```

For CLI use:

```bash
vllm serve <your-model> --omni \
    --diffusion-attention-config '{"default":{"backend":"FLASH_ATTN","quant":{"precision":"fp8","fp8_fa_mode":"C8V16_TILING512"}}}'
```

The same `quant` block can be placed under a `per_role` backend selection or
an attention schedule profile. Each profile uses its own precision selection;
it does not inherit `quant.precision` from the baseline configuration.

The existing global `diffusion_kv_cache_dtype` option remains supported. When
using it, omit `quant.precision` and supply only execution options in `quant`.
Setting both an explicit `quant.precision` and a quantized global dtype is
rejected at config load. Execution options such as `fp8_fa_mode` require a
matching precision selected through one of these entry points; they do not
select a precision or enable quantization themselves.

Scheduler-managed paged KV layers reject explicit `quant.precision` at startup,
including precision selected by a role or schedule profile. Their `forward_paged`
path does not apply this attention quantization policy. Remove the explicit
precision for those layers or use `diffusion_kv_mode: dense_legacy`.

`fp8_fa_mode`, `mxfp4_scale_alg`, and `mxfp4_dst_type_max` require an NPU;
other platforms reject these options during backend initialization. For CUDA
FA3 or ROCm AITER FP8, use `quant.precision: fp8` without MindIE-SD execution options.

Non-null execution options must match the resolved precision at config load,
including in `per_role` selections and schedule profiles:

| Option | Precision | Behavior when omitted |
| --- | --- | --- |
| `fp8_fa_mode` | `fp8` | MindIE-SD's default `HIGH_PRECISION`; set `C8V16_TILING512` to select C8V16 with V512 tiling |
| `mxfp4_scale_alg` | `mxfp4` | Installed MX quantization operator's default scaling algorithm |
| `mxfp4_dst_type_max` | `mxfp4` | Installed MX quantization operator's default destination maximum |

For example, `precision: mxfp8` with `fp8_fa_mode: C8V16_TILING512` is rejected,
as are execution options without a selected precision. When changing the
precision to `mxfp4`, remove `fp8_fa_mode` and use the MXFP4 options instead.
Zero-valued options remain explicit settings and are validated and forwarded.
This validation uses the configured precision before skip-step and skip-layer
selectors or model opt-outs apply. Those policies continue to choose
floating-point attention without invalidating otherwise compatible options.

`C8V16_TILING512` requires batch size 1, Q/K/V head dimensions of 128, and a
compatible MindIE-SD build with the C8V16 custom operator. It selects Q/K/V
sequence blocks of 128/256/512, V column blocks of 64, quantization modes
7/7/12, and FIA `inner_precise=4`. MiniMax-H3's suffix-padding adapter also
applies to these options. Validate output quality and performance on the
target NPU for the intended workload.

### Qwen-Image-2.1 on Ascend

Qwen-Image-2.1 prefill uses block-causal spans or a mask, which the current
Omni NPU quantized attention path does not support. Keep that first denoising step
in BF16 explicitly and quantize the subsequent dense decode calls:

Save the following as `qwen21_mxfp8.yaml`:

```yaml
stages:
  - stage_id: 0
    diffusion_attention_config:
      default:
        backend: FLASH_ATTN
    diffusion_kv_cache_dtype: mxfp8
    diffusion_kv_cache_skip_steps: "0"
```

Pass this file through the offline script's supported `--deploy-config` option:

```bash
python examples/offline_inference/text_to_image/text_to_image.py \
    --model Qwen/Qwen-Image-2.1 \
    --prompt "A ceramic teapot on a wooden table" \
    --width 1024 --height 1024 --num-inference-steps 50 \
    --cfg-scale 1.0 --seed 42 --enforce-eager \
    --deploy-config qwen21_mxfp8.yaml \
    --output qwen21_mxfp8.png
```

This requires an Ascend installation with compatible MindIE-SD MXFP8
attention operators. It changes attention compute only; Linear weights and
the persistent prefix KV cache keep their existing precision.

The selector counts denoising forwards from zero in both whole-request and
step execution. With the configuration above, step 0 uses the model's native
precision and subsequent eligible dense decode steps use MXFP8.

Without the explicit step-0 exclusion, structural prefill still fails rather
than silently changing precision. Padded decode batches carrying a mask are
also unsupported by quantized NPU attention. Validate output quality against
BF16 for the intended workload; successful generation alone is not quality
acceptance.

## Validation and Notes

1. Compare generated images or videos against a BF16 baseline with the same
   seed, prompt, resolution, frame count, and denoising steps.
2. Use `diffusion_kv_cache_skip_steps` for denoising steps where quality is more
   sensitive.
3. Use `diffusion_kv_cache_skip_layers` for transformer layers that show visible quality
   regressions.
4. Report both latency and quality results when enabling this option for a new
   model. For image or video models, include visual comparison and quantitative
   metrics when available, such as PSNR or SSIM.

## Wan2.2 T2V quantized attention on Ascend

Wan2.2 T2V A14B supports quantized self-attention through MindIE-SD. Model
weights are unchanged, and model-level opt-out keeps cross-attention in its
native dtype.

| Attention path | self-attention `backend` | Supported `diffusion_kv_cache_dtype` |
| --- | --- | --- |
| Dense FA | `FLASH_ATTN` | `fp8`, `mxfp8`, `mxfp4` |
| BSA | `RAINFUSION_ATTN` | `fp8`, `mxfp4` |

Configure the method and fallback selectors once at the diffusion stage. The
per-role attention config only selects the self-attention backend:

```yaml
stages:
  - stage_id: 0
    diffusion_kv_cache_dtype: "mxfp8"
    diffusion_kv_cache_skip_layers: "0,39"
    diffusion_kv_cache_skip_steps: "0,1,38,39"
    diffusion_attention_config:
      per_role:
        self:
          backend: FLASH_ATTN  # Use RAINFUSION_ATTN with fp8 or mxfp4 for BSA.
```

For 40 denoising steps, `diffusion_kv_cache_skip_steps: "0,1,38,39"` and
`diffusion_kv_cache_skip_layers: "0,39"` are recommended starting points. Steps
are zero-based across the complete request and do not reset when Wan switches
transformers; layer indices are zero-based and local to each transformer.
Selectors accept comma-separated indices and inclusive ranges such as
`"0,3-5"`. A selected forward uses floating-point attention while preserving
the Dense or BSA path.

Unsupported precision/input combinations raise an error and must be corrected
in the configuration; operator errors are not retried with another precision.

For BSA, change the backend to `RAINFUSION_ATTN` and set
`diffusion_kv_cache_dtype` to `fp8` or `mxfp4`.
See [RainFusion attention](../diffusion/attention_backends/rainfusion.md) for
sparse-path configuration and behavior.

### Requirement and interface test

Until these APIs are available in a MindIE-SD release, use revision
[`8637b5333b0225381b215390fd09a8732e671cc4`](https://gitcode.com/zqxu/MindIE-SD/commit/8637b5333b0225381b215390fd09a8732e671cc4).
Build the Python package, PyTorch plugin, and custom operators from that same
checkout. With CANN sourced, run the NPU interface tests from the Omni checkout:

```bash
python -m pytest tests/platforms/npu/quant/test_kv_quant_npu.py \
    -k real_npu -vv -s -o addopts=''
```

A skipped NPU test is not a pass. Validate generated video quality against a
floating-point run with the same prompt, seed, resolution, and step count.

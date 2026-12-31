# W4A4 MXFP4 Quantization

Native `mxfp4_recipe=mxfp4_c7` uses BF16 H3 inputs. It rejects FP16 weight
declarations before allocating weights and FP16 activations before quantization.
FourOverSix also requires BF16. Default MXFP4 retains FP16 support.
The standalone C7 codec accepts FP32 for numerical
reference tests, without claiming FP32 native-GEMM support.

## Overview

W4A4 MXFP4 (Microscaling FP4) quantizes both weights and activations to FP4
(`float4_e2m1fn_x2`, packed 2 values per byte) using the OCP MX format: groups
of 32 K-dimension elements share a single `float8_e8m0fnu` exponent scale.

On Ascend, single-scale MXFP4 also supports Universal Optimal Scaling
(UOS, `Qmax=7.25`), described in the single-scale scaling section below.

vLLM-Omni provides three quantization methods with different scale structures:

| Method | Scale structure | Mode | Use case |
| -------- | ---------------- | ------ | ---------- |
| `mxfp4` | Single-scale (per-32 fine only) | Online + pre-quantized single-scale weights | Online baseline, or an existing single-scale checkpoint in the layout below |
| `mxfp4_fouroversix` | Single-scale, adaptive per 32 values | Online + Offline | W4A4 with per-block scale selection for weights, activations or both |
| `mxfp4_dualscale` | Dual-scale (fine per-32 + coarse per-512 + per-channel `mul_scale`) | Online + Offline | W4A4 with dual-level scales; offline mode loads calibrated Smooth tensors |

!!! tip "Existing W4A4-only DualScale deployments"
    For W4A4-only deployments, the existing `mxfp4_dualscale` offline mode uses a
    pre-quantized checkpoint produced by msModelSlim. Offline checkpoints load
    calibrated `mul_scale` tensors from disk. Quality depends on the model,
    calibration recipe and BF16 fallback policy; evaluate the checkpoint against
    your quality target before deployment.

    W4A8 layer/step fallback supports single-scale `mxfp4` in both modes
    and `mxfp4_fouroversix` in online mode.
    DualScale supports W4A4 and BF16 routing only.

!!! warning "Online single-scale ≠ Offline dual-scale"
    `mxfp4_dualscale` offline mode uses `NPUMxfp4DualScaleLinearMethod`:
    fine scale (per-32 K), coarse scale (per-512 K), and per-input-channel
    `mul_scale` from calibration — all loaded from the checkpoint.
    `mxfp4_dualscale` online mode uses `NPUMxfp4DualScaleOnlineLinearMethod`:
    dual-level scales computed on the fly from BF16 weights; no calibration
    `mul_scale` is available. Loading an offline checkpoint with the online
    method (or vice versa) will produce incorrect results or shape errors.

## Explicit fake-quantization reference

For a merged BF16 H3 transformer, `mxfp4_fake` offers explicit
`e2m1_rne` reference and `mxfp4_c7` recipes. It does not select a recipe from
`quant_scheme=mxfp4_c7` or `use_torch_fake_quant=true` alone.
It uses floating storage and GEMM and does not provide FP4 acceleration.

Scope it to the transformer, retaining the official text encoder and VAEs:

```bash
--diffusion-quantization-config '{"transformer":{"method":"mxfp4_fake","recipe":"e2m1_rne","ignored_layers":["token_refiner.blocks.0.attn.qkv_proj"]},"default":null}'
```

The `ignored_layers` list above is illustrative: use the delivered checkpoint's
exact exclusion policy. These are complete runtime layer names, not subtree
names or glob patterns. H3 rejects a differing declared checkpoint policy.
Only vLLM quantizable linear layers are affected; SLA `proj_l` remains floating.
SLA itself still requires the separate attention configuration.
SLA composition additionally requires the backend from
[PR #11089](https://github.com/vllm-project/vllm-omni/pull/11089); its implementation
is not part of this quantization change.

Merge adapters offline before enabling this mode, using the adapter's merge
convention and scaling. For example, with `W'=W+(alpha/r)*B@A`, rank 64 and
alpha 64 give a unit merge coefficient. Merge only the QAT adapter when the
selected base already includes the four-step adapter. Keep
the matching four-step `model_index.json` beside the transformer directory;
merging does not quantize weights or copy parent release metadata automatically.

The reference groups 32 elements along K, including local TP shards, and uses
power-of-two scales with exponent `clamp(floor(log2(amax))-2, -127, 127)`.
Values round to signed E2M1 with nearest-even ties and dequantize to the input
floating dtype. Weights are processed once after loading and activations on
each linear call. Partial groups and serialized low-bit inputs are rejected by
the initial H3 path. No scale/calibration files are needed.

For the supplied C7 QDQ formula, explicitly select `"recipe":"mxfp4_c7"`
in the transformer configuration above. It uses per-32 shared exponent
`clamp(ceil(log2(clamp(amax, min=1.17e-38)/7)), -127, 127)`, private exponent
`max(floor(log2(abs(normalized))), 0)` with the same epsilon clamp, and
`sign(scaled) * floor(abs(scaled)+0.5)` rounding. The latter rounds ties away
from zero, unlike the reference recipe. Elements clamp to `[-6, 6]` before
restoring the shared scale. The implementation preserves the supplied BF16
intermediate arithmetic; it does not promote BF16 inputs to FP32. C7 accepts
BF16/FP32, while FP16 is rejected because it cannot represent the supplied
epsilon. Unsupported C7 weight dtypes are rejected before weight allocation
and loading; the default `e2m1_rne` recipe still accepts FP16.
Row chunking bounds temporary storage without splitting groups.
The recipe uses exponent bounds -127/127 and applies to both weights and
activations. The checkpoint must also provide its exact layer exclusion
policy. Selecting this recipe does not validate the delivered QAT checkpoint
or trained SLA projection quality.

Validate numerical behavior without model weights in a project test environment:

```bash
python -m pytest -q tests/diffusion/quantization/test_mxfp4_fake.py
python -m pytest -q tests/diffusion/quantization/test_mxfp4_fake.py -m 'core_model and cpu' --run-level core_model
```

On Ascend A5 with compatible torch-npu and MindIE-SD, the H3 combination test
also covers both explicit fake-quant recipes followed by real SLA:

```bash
python -m pytest -q tests/diffusion/models/minimax_h3/test_minimax_h3_qat_npu.py -k "fake-reference or fake-c7" -m 'core_model and npu and A5 and cards_1' --run-level core_model
```

Implementing the C7 QDQ formula does not establish full training/runtime
equivalence, trained-weight quality or performance. It does not configure
attention precision. The `mxfp4` methods below provide native low-bit execution.

## Hardware Support

The following matrix describes these vLLM-Omni implementations, rather than
hardware support for the MXFP4 format in general.

| Device | Single-scale online OCP | Single-scale offline | UOS / W4A8 fallback | DualScale |
| -------- | -------- | -------- | -------- | -------- |
| Ascend NPU (Atlas 950 A5) | ✅ | ✅ | ✅ | ✅ |
| AMD ROCm (gfx950 / MI355X) | ✅ | ❌ | ❌ | ❌ |
| Other AMD architectures | ❌ | ❌ | ❌ | ❌ |
| NVIDIA GPU | ❌ | ❌ | ❌ | ❌ |
| Intel XPU | ✅ | ❌ | ❌ | ❌ |

Legend: `✅` supported by the implementation, `❌` unsupported.
ROCm uses the existing AITER online path and requires `mxfp4_scale_alg=0`.
XPU uses vLLM's own online MXFP4 method and requires `mxfp4_scale_alg=0`; on XPU,
pre-quantized checkpoints are served as AutoRound MXFP4 through the INC path
(`quant_method="auto-round"`, `data_type="mx_fp"`) rather than by `mxfp4` offline mode.

## Model Type Support

### Diffusion Model (Wan2.2)

| Model | Online | Offline | Notes |
| ------- | -------- | --------- | ------- |
| Wan2.2-T2V-A14B | `mxfp4` / `mxfp4_fouroversix` / `mxfp4_dualscale` | `mxfp4` / `mxfp4_fouroversix` / `mxfp4_dualscale` | Cascade experts resolve checkpoint metadata independently; explicit global runtime policy applies to both |
| Wan2.2-I2V-A14B | `mxfp4` / `mxfp4_dualscale` | `mxfp4` / `mxfp4_dualscale` | Per-expert configuration uses the same interface as T2V; validate I2V checkpoints separately |
| Wan2.2-TI2V-5B | Requires validation | Requires validation | This guide does not establish checkpoint compatibility or generation quality for TI2V-5B |

Both methods can be integrated with single-transformer and cascade models.
This alone does not establish support or quality for every model variant:

- `mxfp4`: single-scale; online and pre-quantized weights, with optional W4A8 fallback on NPU
- `mxfp4_fouroversix` uses adaptive scaling for both weights and activations on NPU.
- `mxfp4_dualscale`: dual-scale; online and offline, with BF16 fallback

The converter defaults to DualScale. Pass `--weight-recipe` for
single-scale msModelSlim exports. A DualScale checkpoint's coarse scales
are incompatible with single-scale MXFP4.

!!! note "Per-layer BF16 fallback in offline cascade models"
    An A14B offline DualScale checkpoint uses `quant_method: mxfp4_dualscale`. Most
    linear layers are stored as W4A4 MXFP4 DualScale; precision-sensitive layers
    retain their original BF16 weights and are listed in `ignored_layers` inside
    each transformer's `config.json`. The two transformers may have different
    `ignored_layers` sets — the pipeline reads each transformer's own `config.json`
    and resolves the storage format and BF16 layer policy independently.

## Configuration

### MiniMax-H3 native transformer checkpoints

Offline LoRA merging may produce BF16 weights. Those are not serialized FP4:
use the existing online method only after checking that its quantization
rules match the QAT recipe. A base that already contains the four-step adapter
must not merge that adapter again. Training-only scheme names and fake-quant
flags do not establish compatibility with OCP MX or UOS.

To use an independently delivered merged transformer with official H3
encoders and VAEs, select a single native partition and pass:

```bash
--additional-config '{"transformer_checkpoint":"/models/h3-qat/transformer"}'
```

The directory must include `config.json` and safetensors weights. The adjacent
parent `model_index.json` must declare the matching `_minimax_h3` partition,
tasks, `base_schedule` and video/audio `sigma_shift_scales`. The architecture
must match the official model. This override rejects runtime LoRA, combined
partitions, modular checkpoints and control adapters. Quantization metadata
comes from the delivered transformer rather than the official transformer.
Training-only `mxfp4_c7`/fake-quant metadata keeps a dense BF16 baseline
unquantized; an explicit quantization request fails until a matched runtime
contract is supplied.

The initial H3 serialized integration uses the existing single-scale or
DualScale methods with **native H3 tensor names** and grouped-by-head QKV
checkpoint rows. Include `quantization_config` in `transformer/config.json`.
The pipeline reconciles this storage metadata with its active transformer
configuration, including `ignored_layers`; a mismatched method fails.

Merge distilled and QAT LoRA weights before quantization export, and remove
runtime LoRA options when serving the serialized checkpoint. A merged BF16
transformer alone does not satisfy the offline MXFP4 storage contract. Packed
FP4 bytes and Diffusers-named serialized QAT checkpoints require a separate
export conversion; changing a configuration flag does not convert them.

Preserve the four-step artifact's `base_schedule` and `sigma_shift_scales` in
`model_index.json` under `_minimax_h3`. Other components can retain their
official files. An explicit component-scoped runtime configuration keeps
quantization overrides confined to the transformer:

```json
{"transformer": {"method": "mxfp4", "is_checkpoint_mxfp4_serialized": true}}
```

When using SLA, include every block's native `sla_module.proj_l.weight` and
`.bias` in the checkpoint and shard index. These ordinary linear parameters
remain floating. Only use `sla.zero_init=true` for synthetic projection tests.
For W4A4 with FP8 SLA, select the FP8 sparse branch separately through the
SLA backend's `sla.precision="fp8"` configuration. Its learned linear
correction remains BF16. This quantization PR does not include that backend;
see [PR #11089](https://github.com/vllm-project/vllm-omni/pull/11089).
The [H3 QAT/SLA design](../../design/feature/minimax_h3_qat_sla.md) describes
artifact composition and test scope. Real QAT export compatibility and
generation quality still require the delivered weights.

### W4A8 fallback at selected layers and denoising steps (Ascend NPU)

For single-scale `mxfp4` or online `mxfp4_fouroversix`, set
`w4a8_fallback_steps` to a list of zero-based
request denoising loop indices (not scheduler timestep values).
Set `w4a8_fallback_layers` to exact runtime Linear paths, for example
`["blocks.10.attn1.to_qkv", "blocks.12.ffn.net_2"]`. A selected layer uses W4A8
at every step; at a selected step, all other quantized layers also use W4A8.
The rules are combined with **OR**. W4A8 uses MXFP8 activations with MXFP4
weights. Omitting both lists or passing `[]` keeps the existing W4A4 behavior. Existing
`ignored_layers` take priority: **BF16 > (layer OR step) W4A8 > W4A4**.
DualScale's existing leading BF16 block rule is unchanged; it does not enable
W4A8.

```python
from vllm_omni import Omni

omni = Omni(
    model="<Wan2.2-T2V-A14B-Diffusers>",
    quantization_config={
        "method": "mxfp4",
        "w4a8_fallback_layers": ["blocks.10.attn1.to_qkv"],
        "w4a8_fallback_steps": [0, 1, 38, 39],
    },
)
```

Both policies also work with ordinary offline single-scale `mxfp4`. Any nonempty
W4A8 list with `mxfp4_dualscale`, online or offline, raises an explicit error
at configuration construction. Empty lists preserve its existing W4A4 path.
Each expert's checkpoint still determines its serialized
format and BF16 layer routing. A serialized checkpoint config is the complete
storage contract: `ignored_layers`, or its `modules_to_not_convert` alias,
selects the BF16 layers, and omitting both means no explicit BF16 layers. A
method-only checkpoint value such as `"mxfp4"` or
`{"quant_method": "mxfp4"}` carries no storage policy and leaves a caller's
online `ignored_layers` unchanged. An explicitly supplied quantization config
retains its W4A8 layer and step lists when the loader rebuilds either expert's
config from disk, including empty lists that disable checkpoint policies.
Within an explicit runtime config, an omitted W4A8 list defaults to `[]`;
individual omitted fields do not inherit saved policies. Without an explicit
runtime config, auto-detection uses the saved checkpoint policies.

Layer names are relative to each expert (`blocks.10...`, without a
`transformer.` or `transformer_2.` prefix). A global config applies the same
list to both experts; per-component `transformer`/`transformer_2` configs can
select different lists. Wan selects these expert names exactly: a `transformer`
entry does not match `transformer_2`; an omitted expert uses `default` if set.
A component mapped to `null` (or an unmatched component
without a default) stays unquantized and requires a BF16 checkpoint; loading a
quantized checkpoint for that disabled component raises an error. A top-level
`quantization_config=None` retains checkpoint auto-detection.
Names are exact, with no regex, wildcard, block expansion,
or checkpoint-name remapping. Wan validates them against its runtime Linear
modules and logs the selected paths/count and BF16 overrides per PP rank.
Use `attn1.to_qkv` for fused self-attention; `attn1.to_q`, `to_k`, or `to_v`
checkpoint names raise an error. Cross-attention `attn2.to_q/to_k/to_v` remains
separate. Layer-only fallback does not require a denoise ForwardContext.

The text-to-video example accepts the JSON directly:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
python examples/offline_inference/text_to_video/text_to_video.py \
    --model /path/to/Wan2.2-T2V-A14B-Diffusers \
    --quantization-config '{"method":"mxfp4","w4a8_fallback_steps":[0,2]}' \
    --tensor-parallel-size 1 --ulysses-degree 2 --cfg-parallel-size 2 \
    --enforce-eager --height 480 --width 832 --num-frames 81 \
    --num-inference-steps 40 --seed 42 --output wan22-w4a8.mp4
```

Use either `--quantization` or `--quantization-config` in this example.
Serving accepts the same JSON through `--diffusion-quantization-config`.

The list uses one request's loop index across both high- and low-noise experts,
and both CFG branches see the same index. A new request starts at step zero.
Indices outside the request's step range are never selected. A pipeline must
publish `ForwardContext.denoise_step_idx`; requesting step fallback without
that context raises an error instead of silently ignoring the list.

Single-scale W4A4 and W4A8 reuse the same prepared `weight` and `weight_scale`.
Online loading quantizes the original BF16/FP16 weight once; offline loading
packs numeric FP4 values or reuses packed bytes and reshapes the saved E8M0 scale without
requantizing the weight. Only activation precision changes during forward.
There is no DualScale decoding, second W4 representation or `w4a8_weight` /
`w4a8_weight_scale` cache. No weight quantization runs inside the denoising loop.

The mixed FP8/FP4 GEMM uses BF16 output and a matching BF16 row bias for
compatibility with the target A5 runtime. An FP16 caller receives that result
converted back to FP16; its output shape and dtype are preserved.

The single-scale fallback validation target is eager Wan2.2 T2V A14B on A5.
Quality scores, optimal fallback lists, real UOS exports and additional
compile/offload combinations require separate evaluation. Existing W4A4-only
DualScale still needs complete 512-channel input groups; use TP=1 with
sequence/CFG parallelism for its initial multi-card run.

### `mxfp4` — Pre-Quantized Single-Scale Weights (Ascend NPU)

Set the following fields in each transformer's `config.json` when a
single-scale checkpoint uses calibrated Smooth scaling:

```json
{
  "quantization_config": {
    "quant_method": "mxfp4",
    "is_checkpoint_mxfp4_serialized": true,
    "require_smooth_scale": true,
    "ignored_layers": []
  }
}
```

Each quantized Linear must provide tensors under its model parameter name:

| Tensor | Checkpoint layout | Meaning |
| -------- | ------------------- | --------- |
| `weight` | `(N, K)` numeric FP4 values | Packed to FP4 after loading |
| `weight` with `mxfp4_packed=true` | `(N, K / 2)`, `uint8` | Two E2M1 values per byte, local K divisible by 32 |
| `weight_scale` | `(N, ceil(K / 32))`, `uint8` | Raw E8M0 exponent bytes, required |
| `mul_scale` | `(K,)`, FP32 | Smooth pre-scale, required when declared above |

Both W4A4 and W4A8 quantize `x * mul_scale`. The Smooth tensor is converted
to the layer's activation dtype after loading. Row-parallel layers load the
corresponding input-channel shard. Pre-fused QKV weights must use one shared
Smooth tensor for the fused projection.

For backward compatibility, `require_smooth_scale` defaults to `false`:
an absent tensor uses identity scaling, while a present tensor is still loaded.
Without a declaration, an absent Smooth tensor cannot be distinguished from a
legacy unsmoothed checkpoint. Calibrated checkpoints should declare
`require_smooth_scale: true` so missing or misnamed Smooth tensors fail loading;
incorrect tensor shapes, non-floating tensors, NaN/Inf and nonpositive values
also fail. Values that overflow or underflow to zero in the activation dtype
are rejected during weight processing. The flag requires serialized single-scale
weights and is rejected for online quantization. It does not make DualScale
scales optional or change missing-parameter policies for other backends.
Either the checkpoint or an explicit caller can require Smooth: a `true`
declaration is retained when per-expert metadata rebuilds the configuration,
including when the other source omits the flag or sets it to `false`.

Prepare the canonical numeric FP4 checkpoint before inference using external
tooling. Runtime loading does not parse producer-specific export formats.
Retain the producer recipe to identify the weight-generation algorithm and
Smooth calibration; tensor storage alone does not establish UOS provenance.

### `mxfp4` — Single-Scale Block Scaling (OCP / UOS)

`mxfp4_scale_alg` selects the MXFP4 block-scaling method on NPU.
UOS is a scaling rule, not a separate activation dtype or an activation-only
algorithm. Both choices use FP4 E2M1 values with shared E8M0 scales.

| Mode | Weight preparation | A4 activation quantization | W4A8 fallback |
| --- | --- | --- | --- |
| Online | Selected scaling method, once at loading | Selected scaling method | Same W4; OCP MXFP8 A8 |
| Offline | Load existing W4 and scales unchanged | Selected scaling method | Same W4; OCP MXFP8 A8 |

The available settings are:

| Setting | MXFP4 scaling method | NPU parameters |
| --- | --- | --- |
| `0` (default) | OCP MX | `scale_alg=0` |
| `2` | UOS (`Qmax=7.25`) | `scale_alg=2, dst_type_max=7.25` |

Universal Optimal Scaling (UOS, `Qmax=7.25`) is derived in
[MXAttention: Data-Free Optimal Scaling and Pre-Normalization Quantization for MXFP4 Attention](https://arxiv.org/abs/2607.24377),
Section 4.1. The value `7.25` is the boundary used to select the shared
power-of-two scale; the maximum finite E2M1 value remains `6`.
This option applies UOS to Linear quantization. It does not implement the
paper's full MXAttention pipeline or Pre-Normalization Quantization (PNQ).

Both use FP4 E2M1 with E8M0 scales, `axis=-1`, `block_size=32`,
`round_mode="rint"`. W4A8 always quantizes the activation to
`float8_e4m3fn` with `scale_alg=0` and the same grouping/rounding, without
UOS parameters. A4 and A8 share the prepared W4 and scale. UOS is currently
NPU-only; ROCm retains its existing AITER online algorithm.

An explicit UOS online configuration is
`{"method": "mxfp4", "mxfp4_scale_alg": 2}`. For offline checkpoints the
setting affects **only A4 activations**. Existing weights are never requantized:
a UOS checkpoint can run UOS W4 + UOS A4 or UOS W4 + OCP A4, and both fall back to
UOS W4 + OCP A8. Record the weight-generation algorithm separately from the
runtime activation setting. Smooth remains active with either setting. The
UOS configuration explicitly selects `2`; attention computation is unchanged.

### `mxfp4` — Single-Scale Online Mode

Online mode quantizes BF16/FP16 weights once at loading and computes activation
scales during forward. Each block of 32 K elements shares one E8M0 scale;
no calibrated `mul_scale` is available. An explicit global quantization config
applies to both cascade experts. Per-component configs can select different
policies; checkpoint auto-detection resolves each expert independently.

```python
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

omni = Omni(model="<your-model>", quantization="mxfp4")
outputs = omni.generate(
    "A cat sitting on a windowsill",
    OmniDiffusionSamplingParams(num_inference_steps=50),
)
```

```bash
# Single-transformer or cascade model — same command
python examples/offline_inference/text_to_video/text_to_video.py --model <your-model> --quantization mxfp4

# Online serving
vllm serve <your-model> --omni --quantization mxfp4
```

### `mxfp4_dualscale` — DualScale Online Mode

Online DualScale mode computes both fine and coarse scales on the fly from BF16
weights using `npu_dynamic_dual_level_mx_quant`. Applies equally to
single-transformer and cascade (A14B) models with compatible Linear layers.
Compare quality and performance using the intended model and workload.

The default configuration keeps the leading 5 transformer blocks in BF16
(`num_bf16_fallback_layers=5`). This is an implementation default; select and
validate the BF16 policy against your own quality target.

```python
omni = Omni(model="<your-model>", quantization="mxfp4_dualscale")
```

```bash
python examples/offline_inference/text_to_video/text_to_video.py --model <your-model> --quantization mxfp4_dualscale
```

If accuracy debugging identifies additional precision-sensitive layers, they
can be pinned to BF16 via the Python API:

```python
omni = Omni(
    model="<your-model>",
    quantization_config={
        "method": "mxfp4_dualscale",
        "ignored_layers": ["blocks.10.attn1.to_qkv"],   # explicit per-layer override
    },
)
```

BF16 fallback routing in online mode applies two rules in priority order:

1. **`ignored_layers`** (explicit per-layer override): a listed runtime Linear
   module is kept in BF16 regardless of block index. Use exact module paths,
   not arbitrary block prefixes or names ending in `.weight`.
2. **`num_bf16_fallback_layers`** (coarse leading-block rule): the first N
   transformer blocks (`blocks.0` … `blocks.N-1`) fall back to BF16. Defaults
   to `5`. Layers outside `blocks.N.*` are quantized unless explicitly listed
   in `ignored_layers`.

### `mxfp4_dualscale` — DualScale Offline Mode

Offline mode loads a pre-quantized DualScale checkpoint from msModelSlim. A
preprocessing step converts the raw quantized output to the diffusers format
expected by vLLM-Omni and injects the quantization config into each
`transformer/config.json` so that vLLM-Omni auto-detects the offline path
without a `--quantization` flag.

BF16 fallback layers may be interleaved anywhere in the transformer — they are
not restricted to leading blocks. The merge script detects them from
`quant_model_description.json` and writes their prefixes into `ignored_layers`
inside `config.json`. At runtime, each layer's prefix is matched against
`ignored_layers` to decide BF16 vs. MXFP4 DualScale.

#### Checkpoint tensor layout

Each quantized linear layer stores four tensors:

| Tensor | Shape | dtype | Description |
| -------- | ------- | ------- | ------------- |
| `weight` | `(N, K)` | float8_e4m3fn | Numeric FP4 values; packed into two values per byte after loading |
| `weight_scale` | `(N, K//32)` | uint8 | Fine block scale (`float8_e8m0fnu` bit pattern) |
| `weight_dual_scale` | `(N, K//512, 1)` | float32 | Coarse block scale |
| `mul_scale` | `(K,)` | float32 | Per-input-channel smooth pre-scale (from calibration) |

BF16 fallback layers have no quantization tensors; only the original `weight`
(and optional `bias`) are present, loaded directly from the base checkpoint.

#### Step 1 — Quantize with msModelSlim

```bash
msmodelslim quant \
  --model_path /path/to/Wan2.2-T2V-A14B-Diffusers \
  --save_path  /path/to/wan2_2_t2v_quantized_raw \
  --device npu \
  --model_type Wan2_2 \
  --config_path /path/to/wan2_2_w4a4_mxfp4_dualscale.yaml \
  --trust_remote_code True
```

After this step, `--save_path` contains raw quantized safetensors files,
scale files, and a metadata JSON (`quant_model_description*.json`).

For cascade MoE models (T2V-A14B, I2V-A14B), msModelSlim outputs two
subdirectories: `high_noise_model/` (transformer) and `low_noise_model/`
(transformer_2).

#### Step 2 — Preprocess with merge_mxfp4_dualscale_checkpoint.py

The script (`vllm_omni/quantization/tools/merge_mxfp4_dualscale_checkpoint.py`):

1. Copies the original diffusers model to `--output-path` (VAE, text encoder,
   scheduler, etc. are preserved).
2. Remaps tensor names from msModelSlim convention to diffusers convention and
   strips `.linear.` / `.div.` wrappers added by the quantization tool.
3. Overlays MXFP4 tensors (weight, fine/coarse scales, `mul_scale`) onto the
   BF16 base checkpoint. Non-quantized layers keep their original BF16 weights.
4. Detects all linear layers that remain in BF16 and writes their prefixes into
   `ignored_layers` in `config.json`.
5. Injects `quantization_config` so vLLM-Omni auto-detects offline MXFP4
   DualScale.

For cascade MoE models, steps 2–5 run separately for each transformer.

```bash
python vllm_omni/quantization/tools/merge_mxfp4_dualscale_checkpoint.py \
  --model-type     Wan2.2-T2V-A14B \
  --original-model /path/to/Wan2.2-T2V-A14B-Diffusers \
  --quant-path     /path/to/wan2_2_t2v_quantized_raw \
  --output-path    /path/to/Wan2.2-T2V-A14B-MXFP4-DualScale
```

| Argument | Description |
| ---------- | ------------- |
| `--model-type` | Model variant: `Wan2.2-T2V-A14B` or `Wan2.2-I2V-A14B` |
| `--original-model` | Root directory of the original BF16 diffusers model |
| `--quant-path` | Root directory of the msModelSlim quantized output |
| `--output-path` | Output directory for the merged model (created by the script) |

The script outputs a complete diffusers model directory at `--output-path`,
with each transformer subfolder containing:

- `diffusion_pytorch_model.safetensors` — MXFP4 weights + scale tensors, with BF16 fallback layers from the base checkpoint
- `config.json` — original transformer config with `quantization_config` injected
- `quant_model_description.json` — quantization metadata (reference only)

The `quantization_config` injected into `config.json` for each transformer:

```json
{
  "quant_method": "mxfp4_dualscale",
  "is_checkpoint_serialized": true,
  "ignored_layers": [
    "blocks.0.attn1.to_qkv",
    "blocks.0.attn1.to_out",
    "proj_out"
  ]
}
```

`ignored_layers` lists every linear layer that retains its original BF16 weight,
using vllm-omni runtime module paths (QKV-fused, FFN underscored, `to_out`
unindexed). The exact entries are determined by the quantization tool (msModelSlim)
and may differ between `transformer` and `transformer_2` in a cascade model.

#### Step 3 — Serve

```bash
python examples/offline_inference/text_to_video/text_to_video.py --model /path/to/Wan2.2-T2V-A14B-MXFP4-DualScale

# Online serving
vllm serve /path/to/Wan2.2-T2V-A14B-MXFP4-DualScale --omni
```

```python
omni = Omni(model="/path/to/Wan2.2-T2V-A14B-MXFP4-DualScale")
```

!!! note
    No `--quantization` flag is needed for offline mode. The preprocessing
    script injects `quantization_config` into each `transformer/config.json`,
    which vLLM-Omni reads automatically to activate the correct offline path.

### `mxfp4_fouroversix` — FourOverSix Online Mode

FourOverSix chooses the lower-error scale from two candidates for each
group of 32 values. Online mode quantizes BF16 weights once at load time
and activations on each forward pass. Both operands use FourOverSix by
default. FP4 weight ties round away from zero to match msModelSlim.
Activation ties round to even.

Use an Ascend A5 NPU, BF16 inputs and MindIE SD with
`quant_four_over_six_a5`. Each Linear layer's local K must be divisible by
32 after tensor parallel partitioning. Start in a fresh process.

```python
from vllm_omni import Omni

omni = Omni(model="/path/to/bf16-diffusers", quantization="mxfp4_fouroversix")
```

```bash
# Offline inference with online weight quantization
python examples/offline_inference/text_to_video/text_to_video.py \
    --model /path/to/bf16-diffusers --quantization mxfp4_fouroversix

# Online serving
vllm serve /path/to/bf16-diffusers --omni --dtype bfloat16 --quantization mxfp4_fouroversix
```

To select the weight and activation recipes independently, use
`--diffusion-quantization-config` for serving or `--quantization-config`
for the text-to-video example.

| Weight | Activation | Serving option |
| --- | --- | --- |
| FourOverSix | FourOverSix | `--quantization mxfp4_fouroversix` |
| FourOverSix | Ordinary MXFP4 | `--diffusion-quantization-config '{"method":"mxfp4_fouroversix","mxfp4_activation_recipe":"default"}'` |
| Ordinary MXFP4 | FourOverSix | `--diffusion-quantization-config '{"method":"mxfp4","mxfp4_activation_recipe":"fouroversix"}'` |

For [W4A8 fallback](#w4a8-fallback-at-selected-layers-and-denoising-steps-ascend-npu),
set `method` to `mxfp4_fouroversix` in the fallback example. Selected
layers or steps use MXFP8 activations and reuse the prepared W4 weights
and scales.

### `mxfp4_fouroversix` — FourOverSix Offline Mode

Offline mode loads pre-quantized FP4 weights and their E8M0 scales.
Activations are still quantized at runtime. The same NPU, BF16 and local
K requirements apply. FourOverSix checkpoints do not support W4A8 fallback.

#### Step 1 — Export single-scale weights

Use the [msModelSlim FourOverSix weight recipe](https://github.com/Ascend/msmodelslim/blob/4920c839a0c87419201986c57eea99e16500d9a6/docs/zh/knowledge_base/quantization_algorithm/fouroversix/usage_fouroversix.md)
for the transformer block Linear layers. Set `linear_quant.qconfig.weight`
as shown below, use MXFP4 activations and save with `mindie_format_saver`.

```yaml
weight:
  scope: per_block
  dtype: mxfp4
  symmetric: true
  method: fouroversix
```

For a two-expert export, both `high_noise_model/` and `low_noise_model/`
must contain `quant_model_description*.json` and `quant_model_weight*.safetensors`.
Each packed W4 matrix has shape `(N, K / 2)` with one E8M0 scale per 32 values.
All self-attention Q/K/V projections in a fused layer must share a precision.

#### Step 2 — Convert the checkpoint

Set `MODEL_TYPE` to the matching variant listed by the converter's `--help`.
The converter merges the export with the original BF16 model, preserves
excluded layers and writes `quantization_config` to each transformer's
`config.json`.

```bash
python vllm_omni/quantization/tools/merge_mxfp4_dualscale_checkpoint.py \
    --model-type "$MODEL_TYPE" --original-model /path/to/bf16-diffusers \
    --quant-path /path/to/export --output-path /path/to/converted-model \
    --weight-recipe fouroversix
```

The generic `W4A4_MXFP4` tag can describe either weight algorithm. Set
`--weight-recipe` to match the export. Explicit `W4A4_MXFP4_FOUROVERSIX`
tensor tags require the same `model_quant_type`. The converter detects
that recipe and rejects a conflicting weight option.

For floating weights, an omitted recipe preserves the requested weight
algorithm. A serialized `mxfp4` checkpoint without `mxfp4_recipe` declares
ordinary MXFP4 weights. Requesting FourOverSix weights in that case fails
before loading. The activation recipe can still be selected independently.
A saved FourOverSix activation policy must use `mxfp4_scale_alg=0` and
no W4A8 fallback, even if a runtime option overrides the activation recipe.

`--activation-recipe` defaults to the weight recipe. Add
`--activation-recipe default` for ordinary MXFP4 activations. Linear
activation settings leave attention quantization unchanged.

#### Step 3 — Load the converted model

Pass the converted directory as the model path. vLLM-Omni reads the
recipe from each transformer's metadata, so omit `--quantization`.
A runtime activation override must preserve the checkpoint's weight recipe.

```bash
python examples/offline_inference/text_to_video/text_to_video.py --model /path/to/converted-model

vllm serve /path/to/converted-model --omni --dtype bfloat16 --enforce-eager
```

If CANN reports `EZ1008` for `EagleFusedInferAttentionScore`, prepare the
MindIE SD operator path in the launching shell and restart the process.

```bash
opp_path="$(python -c 'import os, mindiesd; print(os.environ["ASCEND_CUSTOM_OPP_PATH"])' | tail -n 1)"
test -n "$opp_path" && export ASCEND_CUSTOM_OPP_PATH="$opp_path"
```

## Parameters

### `mxfp4` (single-scale, online + offline)

| Parameter | Type | Default | Description |
| ----------- | ------ | --------- | ------------- |
| `method` | str | — | `"mxfp4"` or `"mxfp4_fouroversix"` |
| `mxfp4_recipe` | str | `"default"` | `"default"` for OCP/UOS, `"fouroversix"` for adaptive scaling on A5, or `"mxfp4_c7"` for [native C7](#native-c7-on-ascend) with floating merged weights |
| `mxfp4_activation_recipe` | str | Inherit `mxfp4_recipe` | For ordinary MXFP4 or FourOverSix weights, select `"default"` or `"fouroversix"` independently. |
| `mxfp4_scale_alg` | int | `0` | Default recipe: `0` OCP MX, `2` UOS (`Qmax=7.25`, NPU only). Online: W4 and A4; offline: A4 only. C7 requires `0`; A8 remains OCP MXFP8 |
| `is_checkpoint_mxfp4_serialized` | bool | `false` | Load pre-quantized single-scale weights and scales; declared in checkpoint `config.json` |
| `mxfp4_packed` | bool | `false` | Load packed E2M1 bytes from a serialized checkpoint |
| `require_smooth_scale` | bool | `false` | Require calibrated Smooth tensors for offline single-scale weights |
| `ignored_layers` | list[str] | `[]` | Exact runtime Linear paths to keep in BF16. Offline mode reads them from each checkpoint. |
| `w4a8_fallback_layers` | list[str] | `[]` | Exact runtime Linear paths that always use A8; NPU only |
| `w4a8_fallback_steps` | list[int] | `[]` | Zero-based denoise steps that use A8; NPU only |
| `mxfp8_layers` | list[str] | `[]` | Packed checkpoints only. Exported `W8A8_MXFP8` layers require complete scales. |
| `attention_quant_types` | dict | `{}` | Packed checkpoints only. Maps self-attention layers to `fp8`, `mxfp4` or `mxfp4_fouroversix`. |

The `mxfp4_fouroversix` shortcut sets `mxfp4_recipe="fouroversix"` and rejects
a different weight recipe. Converted checkpoints record `quant_method="mxfp4"`
with the weight recipe and set both `is_checkpoint_mxfp4_serialized` and
`mxfp4_packed` to `true`. When either operand uses FourOverSix,
`mxfp4_scale_alg` must be `0` and W4A8 layer and step fallbacks are online only.

For each exported `blocks.N.self_attn.quant_type`, provide BF16 `q_rot`
and `k_rot` matrices. The converter accepts `FP8_DYNAMIC`, `MXFP4_DYNAMIC`
and `MXFP4_FOUROVERSIX_DYNAMIC`. The last type requires A5 even when
the Linear layers use ordinary MXFP4. It applies FourOverSix to Q/K
and ordinary sequence-axis MXFP4 to V. The converter writes runtime
paths such as `blocks.0.attn1` to `attention_quant_types`. Wan rejects
export names such as `blocks.0.self_attn` and out-of-range indices there.
If you schedule attention profiles, each profile must preserve the exported
self-attention backend and precision. For FourOverSix Q/K, use
`FLASH_ATTN` with `mxfp4` precision. Wan reads the Q/K recipe from the checkpoint.

### `mxfp4_dualscale` (dual-scale, online + offline)

| Parameter | Type | Default | Description |
| ----------- | ------ | --------- | ------------- |
| `method` | str | — | `"mxfp4_dualscale"` |
| `is_checkpoint_serialized` | bool | `False` | `True` for offline DualScale checkpoints; auto-set from `config.json` when using the preprocessing script |
| `ignored_layers` | list[str] | `[]` | Exact runtime Linear module paths to keep in BF16. **Works in both modes**: offline — populated by the merge script for interleaved sensitive layers; online — user-supplied for explicit per-layer precision override |
| `num_bf16_fallback_layers` | int | `5` | **Online mode only**: leading N transformer blocks (`blocks.0` … `blocks.N-1`) kept in BF16. Applied after `ignored_layers`; ignored in offline mode. Validate the default of `5` against the intended model and quality target |
| `w4a8_fallback_layers` | list[str] | `[]` | Must remain empty; DualScale does not support W4A8 fallback |
| `w4a8_fallback_steps` | list[int] | `[]` | Must remain empty; DualScale does not support W4A8 fallback |

#### BF16 fallback priority (online mode)

```text
for each linear layer:
    if prefix in ignored_layers               → BF16  (explicit override, highest priority)
    elif block_idx < num_bf16_fallback_layers → BF16  (coarse leading-block rule)
    else                                      → MXFP4 DualScale online
```

Layers outside `blocks.N.*` (e.g. `condition_embedder.*`) are always quantized
unless they appear in `ignored_layers`.

## Validation and Notes

1. **Default-recipe online single-scale (`mxfp4`)** quantizes BF16 weights at
   load time using `npu_dynamic_mx_quant`. No calibration `mul_scale` is
   available — all output partitions receive an identity pre-scale. Native
   C7 uses its own encoder, described [below](#native-c7-on-ascend). Offline
   single-scale checkpoints use either of the FP4 layouts above.

2. **Online dual-scale (`mxfp4_dualscale`, `is_checkpoint_serialized=False`)**
   quantizes BF16 weights using `npu_dynamic_dual_level_mx_quant` (fine + coarse
   scales computed on the fly). No calibration `mul_scale`; leading blocks or
   explicit `ignored_layers` stay in BF16 for accuracy.

3. **Offline dual-scale (`mxfp4_dualscale`, `is_checkpoint_serialized=True`)** —
   loads four tensors per quantized layer: FP4
   weight, fine scale (`uint8` reinterpreted as `float8_e8m0fnu`), coarse scale
   (`float32`), and per-input-channel `mul_scale` (`float32`). BF16 fallback
   layers have no quantization tensors and are routed via `ignored_layers`.

4. **Scale dtype**: fine scales are stored as `uint8` in safetensors (same bit
   layout as `float8_e8m0fnu`) and reinterpreted at load time without a lossy
   float32 round-trip.

5. **Cascade model configuration**: checkpoint auto-detection resolves each
   expert's own `config.json` independently; the first expert's detected config
   is not reused as the second expert's policy. An explicit global runtime
   config applies to both experts, while per-component configs select policies
   by the exact `transformer` / `transformer_2` names. Serialized checkpoint
   metadata still determines each expert's storage format and BF16 layers.

6. **Self-attention QKV fusion**: Q, K, V projection weights are fused into a
   single `QKVParallelLinear` layer at runtime. `ignored_layers` entries use the
   fused name (`attn1.to_qkv`), written automatically by the merge script.

7. FP4 has fewer representable values than FP8, so evaluate quantization
   error and generation quality for the chosen recipe. Offline Smooth scaling
   and BF16 fallback can help with sensitive layers.
   `num_bf16_fallback_layers` applies only to online DualScale.

## Adapting MXFP4 for a New Model

This section is aimed at developers who want to add MXFP4 support to a model
other than Wan2.2. The three integration points are: (1) discovering the correct
runtime layer names, (2) wiring `ignored_layers` into the model, and (3) writing
a merge script for offline checkpoints.

### Step 1 — Discover runtime layer names

`ignored_layers` entries use exact **runtime Linear module paths**, without
`.weight`. Inspect the actual transformer instance in model initialization or
a developer harness; `Omni` does not expose an `omni.pipeline.transformer` API.
For a transformer instance named `transformer`:

```python
from vllm.model_executor.layers.linear import LinearBase

for name, module in transformer.named_modules():
    if isinstance(module, LinearBase):
        print(name)
```

Compare these module paths against the corresponding diffusers checkpoint keys
(`safetensors.safe_open` or `torch.load`) to identify any renames your model
applies. Common patterns that differ in Wan2.2 (and may appear in other
models):

| Diffusers checkpoint name | vllm-omni runtime name | Reason |
| --------------------------- | ------------------------ | -------- |
| `attn1.to_q`, `attn1.to_k`, `attn1.to_v` | `attn1.to_qkv` | Self-attention Q/K/V fused into `QKVParallelLinear` |
| `ffn.net.0.proj` | `ffn.net_0.proj` | Dots in sub-module names replaced with underscores |
| `ffn.net.2` | `ffn.net_2` | Same underscore rule |
| `to_out.0` | `to_out` | Sequential index stripped |

If your model has different fusion patterns, inspect `packed_modules_mapping`
on the model class — this dict records how checkpoint keys are mapped to
fused runtime parameters.

!!! warning "Partial QKV fallback is not allowed"
    If your model fuses Q, K, V into a single layer, `ignored_layers` must
    name the fused runtime module (for Wan, `attn1.to_qkv`). The source
    checkpoint must keep **all three or none** in BF16. A partial fallback
    (e.g. `to_q` in BF16 but `to_k`, `to_v` quantized) cannot be expressed at runtime because they share
    one `QKVParallelLinear`. The merge script enforces this and raises an error
    if only some of the trio appear as non-quantized.

### Step 2 — Add ignored_layers to the model

#### Online mode

Pass `ignored_layers` directly in the quantization config using the **runtime
names** discovered in Step 1. This assumes the model already passes its
quantization config and module prefixes to compatible vLLM Linear layers.

```python
omni = Omni(
    model="/path/to/your-model",
    quantization_config={
        "method": "mxfp4_dualscale",
        "ignored_layers": [
            "blocks.0.attn1.to_qkv",   # runtime name, not diffusers name
            "blocks.0.attn1.to_out",
            "blocks.0.ffn.net_0.proj",
        ],
    },
)
```

```bash
# The text-to-video example accepts list-valued fields through JSON.
python examples/offline_inference/text_to_video/text_to_video.py \
    --model /path/to/your-model \
    --quantization-config '{"method":"mxfp4_dualscale","ignored_layers":["blocks.0.attn1.to_qkv"]}'

# Serving accepts the same configuration.
vllm serve /path/to/your-model --omni \
    --diffusion-quantization-config '{"method":"mxfp4_dualscale","ignored_layers":["blocks.0.attn1.to_qkv"]}'
```

The `num_bf16_fallback_layers` coarse rule is an alternative to listing layers
individually: set it to N to keep all linear layers in blocks 0 … N-1 in BF16.
The right value depends on the model's sensitivity; evaluate on a validation
set and pick the smallest N that meets your accuracy target.

#### Offline mode

For offline checkpoints, `ignored_layers` is written into each transformer's
`config.json` by the merge script (see Step 3). No manual editing is needed if
the merge script is correct. The injected block:

```json
{
  "quant_method": "mxfp4_dualscale",
  "is_checkpoint_serialized": true,
  "ignored_layers": [
    "blocks.0.attn1.to_qkv",
    "blocks.0.attn1.to_out"
  ]
}
```

Adding an offline BF16 fallback layer requires both the original BF16 weight
from the base model and a matching `ignored_layers` entry. Regenerate the
checkpoint with the revised storage policy, restoring the original weight
(and bias, if present) and removing that layer's quantization tensors.
Editing `config.json` alone does not reconstruct BF16 weights from stored FP4
values. For fused QKV, restore all three projections together. Use runtime
module paths in `ignored_layers`.

### Step 3 — Write a merge script for offline mode

The merge script for a new model mirrors
`vllm_omni/quantization/tools/merge_mxfp4_dualscale_checkpoint.py`. The four
things it must do:

1. **Remap tensor names** from the quantization tool convention to diffusers
   convention (strip wrappers like `.linear.`, `.div.`; fix any prefix
   differences).

2. **Collect ignored_layers**: after loading, enumerate all `*.weight` keys that
   have no corresponding `*.weight_scale` (i.e. layers the tool left in BF16).
   Convert diffusers names to vllm-omni runtime names (fuse QKV, rename FFN
   sub-modules, etc.). Write the result to `config.json`.

3. **Inject `quantization_config`** into `config.json`:
   ```python
   config["quantization_config"] = {
       "quant_method":              "mxfp4_dualscale",
       "is_checkpoint_serialized":  True,
       "ignored_layers":            ignored_layers,   # runtime names
   }
   ```

4. **Save** the merged safetensors and the updated `config.json`.

The key helper to implement is the diffusers-to-runtime name translator
(equivalent to `_diffusers_to_vllm_ignored` in the Wan2.2 merge script).
For each non-quantized diffusers weight key, apply your model's specific
renaming rules and collect the results.

!!! tip "Validate before serving"
    After producing the offline checkpoint, load it without a `--quantization`
    flag and verify that vLLM-Omni auto-detects the correct method. Check that
    each intended runtime Linear module resolves to the expected quantized or
    BF16 method and that every BF16 entry has original BF16 weights. Account
    for fused modules and, in online DualScale, the leading-block fallback rule;
    the raw length of `ignored_layers` alone is not a reliable layer count.

## Native C7 on Ascend

For a floating H3 transformer with all adapters already merged, select:

```json
{"transformer": {"quant_method": "mxfp4", "mxfp4_recipe": "mxfp4_c7"}}
```

Set the final `ignored_layers` policy to match the QAT release. Every quantized
local K shard must be a multiple of 64. Use BF16 for H3 native execution;
FP16 weights and activations are rejected. The standalone codec also accepts
FP32 for numerical reference tests, without establishing FP32 native-GEMM
support. C7 retains input-dtype intermediate arithmetic. The weights are
encoded once; activations are encoded per linear call. FP4 data and E8M0
scales feed the native NPU quantized matmul. This is distinct from `mxfp4_fake` floating GEMM.
The first implementation uses unfused C7 encoding; benchmark complete requests
before claiming latency improvements.

Keep `mxfp4_scale_alg=0` and both W4A8 fallback lists empty for C7; conflicting
settings and serialized MX weights are rejected. H3 rejects this recipe with
transformer layerwise, distributed layerwise or submodule offload, including
when C7 is selected from checkpoint metadata. These block-streaming backends
can give packed-byte weights nonzero storage offsets and require a separate
compatibility change. Text-encoder-only offload remains available.
SLA is optional and is provided separately by the SLA backend; this recipe
does not select or implement an attention backend.

### Checkpoint resolution and adapter loading

Merge every required adapter before loading H3 with native C7, fake MXFP4
or serialized MXFP4. The restriction applies both at startup and to later
file-backed or in-memory adapter loads. In combined mode, either DiT can
reject the load. Rejection occurs before parsing the adapter, evicting a
cached adapter or changing weights. Ordinary dense H3 LoRA remains supported.

The shared checkpoint resolver preserves an active MXFP4 recipe when it
rebuilds the configuration, including Wan's expert-loading path. Omitted disk
recipe metadata inherits the active recipe; an explicitly different disk
recipe raises an error. With no active config, the resolver can construct the
recipe from disk metadata. C7 still rejects serialized MX weights after a
rebuild, rather than silently switching to the default recipe.

H3 also validates the disk recipe when explicit native C7 uses floating
training weights. A declared different `mxfp4_recipe` raises an error; omitting
the field retains the selected C7 recipe. Without an explicit compatible runtime
config, training markers combined with `mxfp4_recipe` or a true serialized
storage flag are rejected instead of silently loading as dense weights.
Training-only metadata with false serialized flags remains a floating baseline.

For explicit H3 native C7 and fake-quant reference modes, checkpoint
`ignored_layers` or its `modules_to_not_convert` alias must match the active
exclusion list. A nonempty `ignored_layers` takes precedence; otherwise the
alias is used. If either field is present but both are empty or null, the
checkpoint declares no excluded layers. Omitting both fields preserves the
runtime exclusion list. Mismatches fail before loading weights.

For H3, a component map such as the following disables transformer
quantization for both FL2VA and Ref2VA DiTs:

```json
{"transformer": null, "default": null}
```

With that map, a checkpoint-declared MXFP4 policy on either DiT raises an
error before either model is constructed. Use checkpoints without a conflicting
runtime quantization policy, or enable their matching quantization method. An omitted runtime config
continues to allow checkpoint auto-detection; it is different from an explicit
component disable. Training-only `quant_scheme=mxfp4_c7` or
`use_torch_fake_quant=true` metadata does not by itself select native C7 or
change a floating BF16 baseline into a quantized model.

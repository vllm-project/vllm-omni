# Diffusion Attention Backends

Use this page to select and configure a diffusion attention backend. Backend-
specific installation, tuning, and compatibility details live in separate
guides so that the selection contract stays easy to scan.

Diffusion attention backend selection applies to DiT attention in image and
video generation models. It does **not** change autoregressive LLM attention,
which uses vLLM's attention selector.

For the internal selector, registry, and platform contract, see
[Attention Backend Selection](../../design/feature/attention_backend_selection.md).

## Choose a guide

| Need | Guide |
| --- | --- |
| Select a conservative or platform-native dense kernel | [Dense Backends](attention_backends/dense_backends.md) |
| Use FlashInfer trtllm-gen FMHA, Skip-Softmax, or TRTLLM SAGE quantization | [TRTLLM Attention](attention_backends/trtllm.md) |
| Install and use SageAttention 2.2 or SageAttention3 | [SageAttention](attention_backends/sage.md) |
| Use INT8 SPARGE top-k sparse attention on Intel XPU | [SPARGE Attention](attention_backends/sparge.md) |
| Match training or rollout kernels loaded from Hugging Face | [Hugging Face Hub Backends](attention_backends/huggingface_hub.md) |
| Use RainFusion block-sparse video attention on Ascend NPU | [RainFusion](attention_backends/rainfusion.md) |
| Run MiniMax-H3 BF16 or FP8 sparse-linear attention on Ascend NPU | [MiniMax-H3 SLA](attention_backends/sla_attn.md) |
| Use FastVideo VSA with FastWan2.2-TI2V-5B or FastH3 MiniMax-H3 on CUDA | [FastVideo VSA](attention_backends/fastvideo_vsa.md) |
| Configure VSA for FastH3 V2 or Omni on Ascend NPU | [FastH3 on Ascend](attention_backends/fastvideo_vsa.md#fasth3-on-ascend) |
| Run VDN-H3 (Video DeltaNet MiniMax-H3) hybrid-attention checkpoints on CUDA or Ascend NPU | [VDN-H3 Hybrid Attention](attention_backends/vdnh3_attn.md) |
| Switch attention at fixed denoising steps or noise levels | [Attention Schedules](attention_backends/schedules.md) |

## Backend options

| Value | Family | Primary use | Detail |
| --- | --- | --- | --- |
| `TORCH_SDPA` | Dense | Conservative reference; always available | [Dense Backends](attention_backends/dense_backends.md#torch_sdpa) |
| `FLASH_ATTN` | Dense | FlashAttention 4/3/2 depending on the installed package and GPU | [Dense Backends](attention_backends/dense_backends.md#flash_attn) |
| `CUDNN_ATTN` | Dense | Mask-heavy DiTs on Blackwell with cuDNN 9.5 or newer | [Dense Backends](attention_backends/dense_backends.md#cudnn_attn) |
| `FLASHINFER_ATTN` | Dense or quantized | FlashInfer batch prefill; optional mixed Q/K and V dtypes | [Dense Backends](attention_backends/dense_backends.md#flashinfer_attn) |
| `TRTLLM_ATTN` | Dense, sparse, or quantized | Datacenter Blackwell with `head_dim=128` and compatible packed paths | [TRTLLM Attention](attention_backends/trtllm.md) |
| `SAGE_ATTN` | Quantized | SageAttention 2.2 INT8 attention | [SageAttention](attention_backends/sage.md#sage_attn) |
| `SAGE_ATTN_3` | Quantized | SageAttention3 on Blackwell | [SageAttention](attention_backends/sage.md#sage_attn_3) |
| `SPARGE_ATTN` | Block sparse + quantized | INT8 Q/K SPARGE top-k attention on Intel XPU | [SPARGE Attention](attention_backends/sparge.md) |
| `FLASH_ATTN_HUB` | Hub kernel | FlashAttention 2 from Hugging Face `kernels` | [Hugging Face Hub Backends](attention_backends/huggingface_hub.md) |
| `FLASH_ATTN_3_HUB` | Hub kernel | FlashAttention 3 from Hugging Face `kernels` on Hopper or newer | [Hugging Face Hub Backends](attention_backends/huggingface_hub.md) |
| `RAINFUSION_ATTN` | Block sparse | MindIE-SD RainFusion video attention on Ascend NPU | [RainFusion](attention_backends/rainfusion.md) |
| `FASTVIDEO_VSA` | Block sparse | Variable sparse attention for FastWan2.2-TI2V-5B and FastH3 on CUDA, and for FastH3 V2 and Omni on Ascend NPU | [FastVideo VSA](attention_backends/fastvideo_vsa.md), [FastH3 on Ascend](attention_backends/fastvideo_vsa.md#fasth3-on-ascend) |
| `VDNH3_ATTN` | Hybrid window | Frame-window softmax of VDN-H3 hybrid attention; the model adds the linear branch. CUDA uses FlashAttention; Ascend NPU uses `npu_fusion_attention` | [VDN-H3 Hybrid Attention](attention_backends/vdnh3_attn.md) |
| `SLA_ATTN` | Sparse + linear | MindIE-SD BF16/FP8 sparse branch and a learned linear correction on MiniMax-H3, Ascend NPU | [MiniMax-H3 SLA](attention_backends/sla_attn.md) |
| `HIF8_ATTN` | Quantized | HiFloat8 Q/K/V attention through CANN `quant_flash_attn` for MiniMax-H3, Ascend NPU | [HiF8 Attention](#hif8_attn) |

### HIF8_ATTN

`HIF8_ATTN` encodes Q, K and V as HiFloat8 (per-tensor dynamic scale, anchor 15)
and runs attention in CANN's `quant_flash_attn`. It implements dense,
non-causal, multi-head attention over one packed document, which is what
MiniMax-H3 produces outside ring sequence parallelism. On a non-NPU platform, or
on an NPU device other than Ascend 950PR/950DT (Atlas A5), the backend is
rejected when it is resolved: `npu_dynamic_quant` supports HiFloat8 per-tensor
quantization on those two devices only. On a supported NPU, any other layout, an explicit
mask or a head size the operator rejects falls back to the parent `FLASH_ATTN`
bf16 path with one warning per reason; set `HIF8_ATTN_STRICT=1` to turn every
fallback into an error while validating.

The path is lossy. One operator call matches a bf16 reference at cosine
similarity 0.9985, but a generated MiniMax-H3 clip differs from its BF16
counterpart at the same seed by 16.9 dB PSNR over the RGB frames, below the
20 dB heuristic minimum in
`vllm_omni.quantization.tools.compare_diffusion_trajectory_similarity`.
Validate against bf16 for your workload.

The operator must be warmed once per process before MindIE-SD loads, because
MindIE-SD's vendor library exports the same aclnn entry points with a different
ABI. Spawned workers call
`vllm_omni.platforms.npu.attention.hif8_quant_fa.warm_up()` from a
`sitecustomize`; without it the backend is rejected with a clear error while the
model is being built, instead of crashing on the first attention call.

```python
# sitecustomize.py, on PYTHONPATH for the serve process
import ctypes
import os
import sys


def _is_spawn_child():
    argv = " ".join(sys.argv)
    return "spawn_main" in argv or "--multiprocessing-fork" in argv


if _is_spawn_child():
    saved = os.environ.pop("ASCEND_CUSTOM_OPP_PATH", None)
    try:
        import torch
        import torch_npu  # noqa: F401

        torch.npu.set_device(0)
        from vllm_omni.platforms.npu.attention.hif8_quant_fa import warm_up

        warm_up()
        torch.npu.synchronize()
    finally:
        if saved is not None:
            os.environ["ASCEND_CUSTOM_OPP_PATH"] = saved
        ctypes.CDLL("libascendcl.so").aclrtResetDevice(ctypes.c_int(0))
```

## Configuration

Backend selection is resolved in this order:

1. `--diffusion-attention-config` per-role configuration.
2. `--diffusion-attention-backend` or `DIFFUSION_ATTENTION_BACKEND` as a
   global default.
3. The current platform's default.

`--diffusion-attention-backend` is shorthand for
`--diffusion-attention-config.default.backend`. Do not pass it together with an
explicit `default.backend` in the structured configuration.

### Global default

```bash
vllm-omni serve <model> --diffusion-attention-backend FLASH_ATTN

# Backwards-compatible environment variable
export DIFFUSION_ATTENTION_BACKEND=FLASH_ATTN
```

### Per-role configuration

Roles are declared by each diffusion model. Common categories are `self` and
`cross`; a model may also use a more specific role such as
`ltx2.audio_to_video`. Resolution order is:

1. Exact `per_role[role]` match.
2. Category `per_role[role_category]` match.
3. `default`.
4. Platform default.

```bash
# Dotted flags
vllm-omni serve <model> \
  --diffusion-attention-config.default.backend FLASH_ATTN \
  --diffusion-attention-config.per_role.cross.backend TORCH_SDPA

# Equivalent JSON
vllm-omni serve <model> \
  --diffusion-attention-config \
  '{"default":{"backend":"FLASH_ATTN"},"per_role":{"cross":{"backend":"TORCH_SDPA"}}}'
```

### Python API

```python
from vllm_omni.diffusion.data import (
    AttentionConfig,
    AttentionSpec,
    OmniDiffusionConfig,
)

config = OmniDiffusionConfig(
    diffusion_attention_config=AttentionConfig(
        default=AttentionSpec(backend="FLASH_ATTN"),
        per_role={"cross": AttentionSpec(backend="TORCH_SDPA")},
    ),
    ...,
)
```

Backend-specific typed blocks are documented with their consumers:

- `quant`: [FlashInfer](attention_backends/dense_backends.md#flashinfer-quantized-attention)
  and [TRTLLM SAGE](attention_backends/trtllm.md#sage-quantization), plus
  [MindIE-SD execution options](../quantization/quantized_kvcache.md#mindie-sd-quantization-options)
  for `FLASH_ATTN` on Ascend.
- `skip_softmax`: [TRTLLM Skip-Softmax](attention_backends/trtllm.md#skip-softmax).
- `sparge`: [SPARGE Attention](attention_backends/sparge.md#configuration).
- `block_sparse` configures [RainFusion](attention_backends/rainfusion.md#configuration)
  and [FastH3 VSA on Ascend](attention_backends/fastvideo_vsa.md#fasth3-on-ascend).
- `fastvideo_vsa_topk`: [FastVideo VSA](attention_backends/fastvideo_vsa.md#choose-top-k).

## Platform defaults

### Blackwell (sm_100 / sm_103 / sm_120 / sm_121)

The CUDA auto-route preference is:

1. `TRTLLM_ATTN` on datacenter Blackwell (sm_100/sm_103) when FlashInfer is
   available, `head_dim=128`, and the model declares a compatible packed or
   mask-free path.
2. `CUDNN_ATTN` when cuDNN 9.5 or newer is available.
3. `FLASHINFER_ATTN` when FlashInfer is available but cuDNN is too old.
4. `FLASH_ATTN` when a compatible package is installed.
5. `TORCH_SDPA`.

`TRTLLM_ATTN` is not auto-selected on workstation Blackwell
(sm_120/sm_121), for other head dimensions, or for paths that require an
unsupported mask.

### Hopper, Ada, and Ampere

The CUDA auto-route uses `FLASH_ATTN` when available and otherwise falls back
to `TORCH_SDPA`. `CUDNN_ATTN` and `FLASHINFER_ATTN` remain explicit options.

Other platforms validate an explicit backend and choose their own default
through the platform implementation. Check the startup log to confirm the
resolved backend.

## Choosing a backend manually

Override the platform default when you need:

- a correctness reference (`TORCH_SDPA`);
- a backend-specific workaround;
- training/rollout kernel alignment (Hub backends); or
- an explicitly validated sparse or quantized speedup.

The startup log prints the resolved backend and whether it came from explicit
configuration or platform defaulting. If no resolution message appears, check
earlier logs for diffusion-stage initialization failures.

## Reference benchmark

The following BF16 results were measured on an sm_120 RTX Pro 6000 Blackwell
with the same prompt and seed across runs. Treat them as reference results, not
portable guarantees.

| Model | Shape | `TORCH_SDPA` | `CUDNN_ATTN` | `FLASHINFER_ATTN` |
| --- | --- | ---: | ---: | ---: |
| HunyuanVideo-1.5 (T2V) | 480p / 33f / 50 steps | 147.05 s | **73.02 s** | 127.84 s |
| Wan 2.2 14B (T2V) | 480p / 33f / 40 steps | 117.75 s | 117.17 s | **115.07 s** |
| Qwen-Image (T2I) | 1024² / 50 steps | 17.41 s | **15.14 s** | 16.02 s |
| FLUX.2-dev (T2I) | 1024² / 50 steps, TP=2 | 53.62 s | **53.30 s** | 54.94 s |

Mask-heavy DiTs favored `CUDNN_ATTN`; lighter-mask or TP-saturated workloads
were close enough that users should benchmark their exact model and shape.

## Unified attention quantization (`diffusion_kv_cache_dtype`)

`diffusion_kv_cache_dtype` is a historically named Omni option. It requests
quantized attention **compute** for every eligible DiT attention layer; it does
not select the dtype of a persistent KV cache. It is independent of the
upstream vLLM `--kv-cache-dtype` option, which belongs to autoregressive KV
storage:

```bash
vllm-omni serve <model> --diffusion-kv-cache-dtype fp8
```

- Leaving the option unset or using `auto` keeps native dtype execution.
- `fp8` quantizes Q/K/V for the current attention call and dequantizes inside
  the attention kernel. Persistent model-owned KV storage is unaffected.
- CUDA FP8 attention uses FA3. Before quantization, vLLM's normalized Hadamard
  transform rotates Q/K within each head to reduce outlier-induced rounding
  error; V is unchanged. Non-power-of-two head dimensions use equal
  power-of-two blocks within the head.
- Ascend NPU passes BF16/FP16 Q/K/V and the selected precision to MindIE-SD's
  `quant_attention`, which performs the vendor-side quantization and attention.
- `diffusion_kv_cache_skip_steps` / `diffusion_kv_cache_skip_layers` exempt
  individual denoise steps or transformer blocks (format: `"0-9,20,25-30"`).
  Qwen-Image-2.1 on Ascend requires an explicit step-0 exclusion for its
  structural prefill; see the [Qwen-Image-2.1 configuration](../quantization/quantized_kvcache.md#qwen-image-21-on-ascend).

Backend support for `fp8`:

| Backend | Platform | Notes |
| --- | --- | --- |
| `FLASH_ATTN` | CUDA (SM90 Hopper) | FA3 FP8 |
| `FLASH_ATTN` | ROCm | D96, D128 and D256 on gfx942 and gfx950. D192 is experimental. The initial tests covered gfx950 only. Check AMD READY for gfx942 results. |
| `FLASH_ATTN` | Ascend NPU | MindIE-SD `quant_attention` with Hadamard Q/K rotation; also `mxfp8`, `mxfp4` |
| `RAINFUSION_ATTN` | Ascend NPU | Block-sparse fp8/mxfp4 |

Backends not listed here reject the knob at startup with the list of compatible
options. Quantization is lossy; validate image/video quality against the
unquantized baseline before enabling it in production.

CUDA FP8 attention returns the input dtype (BF16 or FP16), casting FA3's BF16
output when needed. This path currently accepts dense inputs without caller
masks, packed-sequence metadata, or piecewise spans; incompatible requests fail explicitly.
FP8 attention requires FA3 on SM90 and a head dimension divisible by 16 and at
most 256; unsupported FA implementations are rejected.

On ROCm, set `VLLM_ROCM_USE_AITER=1` and explicitly select `FLASH_ATTN` and
`--diffusion-kv-cache-dtype fp8`. All widths require AITER `quantize_fp8`.
D128 also requires `flash_attn_fp8_pertensor_func` and `rotate_activation_hd128`.
Q/K/V must have matching BF16 or FP16 dtypes, with one, two, or four query heads
per KV head. Q and K are rotated before quantization. The output keeps the
input dtype. Causal attention is bottom-right aligned and requires at least as many keys as queries.
Masks, packed sequences, piecewise spans, paged KV and deterministic mode
are not supported. Leave the precision unset to keep native attention.

D128 uses the AITER per-tensor entry point. Other supported widths use
`aiter.ops.triton.attention.mha_v3.flash_attn_func` with the original head
dimension and softmax scale. Each per-tensor descale is copied
to a contiguous batch-by-KV-head tensor. The installed AITER build must provide this
Triton API. D256 uses one normalized rotation across each full head.
D96 rotates three 32-wide blocks within each head.
D192 rotates three 64-wide blocks within each head.
Validate each width on the target GPU before deployment.

Dynamic quantization adds Q/K rotation, reductions, FP8 conversion, and kernel launches.
FP8 attention can therefore be slower than BF16, especially for short
sequences. This option does not promise lower peak memory use or faster
end-to-end generation.

An explicit `diffusion_attention_config.*.quant` spec that sets `dtype_qk`,
`dtype_vo`, or `precision` conflicts with the knob and is rejected at config
load; drop one of the precision selections. `FLASH_ATTN` can select its
precision through `quant.precision` without the global knob. A
`flashinfer_backend` variant pin or MindIE-SD execution options without a
precision selection can be combined with the knob.

## Compatibility anchors

The following headings preserve links to sections that moved into dedicated
guides.

## TRTLLM_ATTN Backend and Skip-Softmax

See [TRTLLM Attention](attention_backends/trtllm.md#skip-softmax).

## TRTLLM_ATTN SAGE Quantization

See [TRTLLM Attention](attention_backends/trtllm.md#sage-quantization).

## RAINFUSION_ATTN Backend and Block-Sparse Video Attention

See [RainFusion](attention_backends/rainfusion.md).

## SageAttention Installation

See [SageAttention](attention_backends/sage.md#installation).

## SageAttention3 Installation

See [SageAttention](attention_backends/sage.md#sageattention3-installation).

## HuggingFace Kernels Hub Backends

See [Hugging Face Hub Backends](attention_backends/huggingface_hub.md).

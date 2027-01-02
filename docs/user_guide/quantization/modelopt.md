# ModelOpt Quantization

## Overview

ModelOpt quantization loads checkpoints produced by NVIDIA ModelOpt. The
quantized weights and scale tensors are generated before serving, so inference
does not run online calibration or convert a BF16 checkpoint at startup.

vLLM-Omni validates ModelOpt FP8, ModelOpt NVFP4, and ModelOpt mixed
FP8/NVFP4 checkpoint loading for diffusion transformer stages. The loader
auto-detects supported ModelOpt checkpoint configs and keeps non-transformer
components, such as the tokenizer, scheduler, text encoder, vision/audio
encoder, and VAE, on the base checkpoint unless a model-specific guide says
otherwise.

!!! note
    ModelOpt checkpoints are pre-quantized checkpoints. Do not pass
    `--quantization fp8` for these checkpoints. The checkpoint
    `quantization_config` selects the ModelOpt path.

!!! note
    `--force-cutlass-fp8`, `--linear-backend cutlass`, and
    `--moe-backend cutlass` are runtime backend selections for checkpoints that
    already carry supported ModelOpt quantized weights and scales. They do not
    quantize BF16 checkpoints at startup.

Some transformer modules, such as modulation linears, intentionally remain in
full precision. For `modelopt_fp4` checkpoints, the adapter dequantizes packed
`uint8` weights of shape `[N, K/2]` when the target is a full-precision
parameter of shape `[N, K]`, or a column-parallel shard of shape `[N/tp, K]`.
Column-parallel targets are dequantized from the global packed tensor; the
existing weight loader then shards the rows. This requires both the
per-16-element `weight_scale` and scalar `weight_scale_2`. Block scales must be
`float8_e4m3fn` values or their raw `uint8` byte representation; other dtypes
are rejected. The module continues to execute in full precision; other
quantized layers keep their packed weights and scales. This conversion does
not cover `modelopt_mixed` checkpoints, row-parallel shards, or fused
full-precision targets whose checkpoint tensors do not match one parameter.

## Supported ModelOpt Checkpoint Formats

vLLM-Omni treats ModelOpt checkpoints as pre-quantized checkpoints. The
checkpoint config must identify ModelOpt as the quantization method or producer,
and the quantization algorithm must be one of the validated algorithms below.

| Checkpoint field | Supported value |
| ------------------ | ----------------- |
| `method` / `quant_method` | `modelopt`, `modelopt_fp4`, `modelopt_mixed` |
| `producer.name` | `modelopt` |
| `quant_algo` | `FP8`, `FP8_PER_CHANNEL_PER_TOKEN`, `NVFP4`, `MIXED_PRECISION` |

| `quant_algo` | Runtime method | Typical use |
| -------------- | ---------------- | ------------- |
| `FP8`, `FP8_PER_CHANNEL_PER_TOKEN` | `modelopt` | FP8 diffusion transformer checkpoints |
| `NVFP4` | `modelopt_fp4` | NVFP4 diffusion transformer checkpoints |
| `MIXED_PRECISION` | `modelopt_mixed` | Mixed FP8/NVFP4 checkpoints with a ModelOpt per-layer policy |

For multi-component diffusion or omni models, only the checkpoint component
that contains ModelOpt quantized weights should use the ModelOpt quantization
method. Encoders, decoders, tokenizers, schedulers, and other BF16 components
stay unquantized unless the model-specific recipe validates otherwise.

## Hardware Support

| Device | Support |
| -------- | --------- |
| NVIDIA Blackwell GPU (SM 100+) | ✅ |
| NVIDIA Ada/Hopper GPU (SM 89+) | ✅ |
| NVIDIA Ampere GPU (SM 80+) | ⭕ |
| AMD ROCm | ⭕ |
| Intel XPU | ⭕ |
| Ascend NPU | ❌ |

Legend: `✅` supported, `❌` unsupported, `⭕` not verified in this guide.
The optional CUTLASS FP8 runtime override requires CUDA SM89+. ModelOpt NVFP4
and mixed FP8/NVFP4 diffusion checkpoints are currently validated on Blackwell
CUDA systems in the recipes below; other CUDA generations require separate
backend and quality validation.

## Model Type Support

### Diffusion Model

| Model | HF checkpoint | Scope | Status |
| ------- | --------------- | ------- | -------- |
| Qwen-Image 2512 | `feizhai123/qwen-image-2512-modelopt-fp8-dynamic-all` | Diffusion transformer | Validated for ModelOpt FP8 checkpoints |
| Qwen-Image 2512 | `feizhai123/qwen-image-2512-modelopt-mixed-fp8-sensitive-nvfp4-heavy` | Diffusion transformer | Validated for ModelOpt mixed FP8/NVFP4 checkpoints |
| Z-Image | `feizhai123/z-image-modelopt-fp8-conservative` | Diffusion transformer | Validated for ModelOpt FP8 checkpoints |
| FLUX.2-dev | `feizhai123/flux2-dev-modelopt-fp8` | Diffusion transformer | Validated for ModelOpt FP8 checkpoints |
| FLUX.2-klein 4B | `feizhai123/flux2-klein-4b-modelopt-fp8` | Diffusion transformer | Validated for ModelOpt FP8 checkpoints |
| HunyuanImage-3.0 | `feizhai123/hunyuan-image3-modelopt-fp8` | MoE diffusion transformer | Validated for ModelOpt FP8 checkpoints |
| HunyuanImage-3.0 | `feizhai123/hunyuan-image3-modelopt-mixed-experts-nvfp4-dense-fp8` | MoE diffusion transformer | Validated for ModelOpt mixed FP8/NVFP4 checkpoints |
| Wan2.2 | Not available | Diffusion transformer | Not validated |

For full serving commands and benchmark context, see
[`recipes/Qwen/Qwen-Image.md`](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Qwen/Qwen-Image.md)
and
[`recipes/Tencent/HunyuanImage-3.0-Instruct.md`](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Tencent/HunyuanImage-3.0-Instruct.md).

### Multi-Stage Omni/TTS Model

| Model | Scope | Status |
| ------- | ------- | -------- |
| Qwen3-Omni | Thinker language-model stage | ModelOpt FP8 checkpoint path |
| Qwen3-Omni | Thinker language-model stage (W4A4 NVFP4) | Validated; see [Qwen3-Omni NVFP4 W4A4](#qwen3-omni-nvfp4-w4a4-thinker) below |
| Qwen3-TTS | TTS language-model stage | Not validated |

Audio encoder, vision encoder, talker, and code2wav stages stay in BF16 unless
a model-specific guide documents otherwise.

#### Qwen3-Omni NVFP4 W4A4 (thinker)

vLLM-Omni serves ModelOpt NVFP4 W4A4 quantizations of the
Qwen3-Omni-30B-A3B-Instruct thinker language model. The thinker text body
(attention + MoE experts) is quantized to NVFP4 with FP8 per-tensor input
scales; the audio encoder, vision encoder, talker, and code2wav stay in BF16.

| Variant | HF checkpoint | Hardware |
| --------- | --------------- | ---------- |
| W4A4 NVFP4 (full thinker) | `YihongJin/Qwen3-Omni-30B-A3B-Instruct-NVFP4-W4A4-full-thinker-awqclip` | sm_100+ (Blackwell, FlashInfer FP4 GEMM) |

Calibration uses ModelOpt `mtq.NVFP4_DEFAULT_CFG` with the `awq_clip` algorithm
on 1024 ultrachat samples chat-templated through the Qwen3-Omni tokenizer.
Excluded modules: `*audio_tower*`, `*visual*`, `*talker*`, `*code2wav*`,
`*lm_head*`, `*mlp.gate*`. See `scripts/nvfp4/calibrate.py` for the reference
recipe.

!!! note "ModelOpt 0.44 NaN regression workaround"
    ModelOpt 0.44's float32 -> FP8 E4M3 cast of per-block weight scales
    occasionally emits literal NaN bytes (E4M3 encoding 0x7F / 0xFF) for
    blocks whose pre-cast scale rounds above the FP8 max of 448 after the
    global-scale division. A single NaN byte in any `weight_scale`
    propagates through the FP4 GEMM and collapses the served model output
    to `!!!!`. vLLM-Omni's `vllm_omni.patch` installs a defensive override
    of `ModelOptNvFp4LinearMethod.process_weights_after_loading` that
    clamps these bytes to the FP8 E4M3 max at load time. The override
    self-extinguishes once vllm-omni's vllm pin moves to a release
    containing the upstream fix. Set `VLLM_OMNI_SKIP_NVFP4_NAN_CLAMP=1`
    to disable the override for diagnostics.

Serving:

```bash
vllm serve YihongJin/Qwen3-Omni-30B-A3B-Instruct-NVFP4-W4A4-full-thinker-awqclip \
    --omni --port 8000
```

> Do **not** pass `--enforce-eager` for production / benchmarks. CUDA graphs
> amortize launch overhead and unlock the FP4 throughput wins; with
> `--enforce-eager` set, W4A4 TPOT degrades ~10x relative to the CUDA-graph
> configuration.

### Multi-Stage Diffusion Model

ModelOpt checkpoints must be routed to the stage whose checkpoint contains the
ModelOpt `quantization_config`. BAGEL and GLM-Image are not listed as validated
ModelOpt targets yet.

## Configuration

For pre-quantized ModelOpt checkpoints, no `--quantization fp8` flag is needed.
The checkpoint config selects the ModelOpt path.

Online serving:

```bash
vllm serve <modelopt-checkpoint> \
  --omni \
  --tensor-parallel-size <N> \
  --linear-backend cutlass \
  --force-cutlass-fp8
```

For mixed FP8/NVFP4 MoE checkpoints, also select the validated MoE backend:

```bash
vllm serve <modelopt-mixed-moe-checkpoint> \
  --omni \
  --tensor-parallel-size <N> \
  --enable-expert-parallel \
  --linear-backend cutlass \
  --moe-backend cutlass \
  --force-cutlass-fp8
```

Offline inference:

```bash
python examples/offline_inference/text_to_image/text_to_image.py \
  --model <modelopt-checkpoint> \
  --tensor-parallel-size <N> \
  --prompt "a red ceramic teapot on a wooden table" \
  --height 1024 \
  --width 1024 \
  --num-inference-steps 20 \
  --seed 42 \
  --output outputs/modelopt.png
```

Python API:

```python
from vllm_omni import Omni

omni = Omni(
    model="<modelopt-checkpoint>",
    tensor_parallel_size=2,
    force_cutlass_fp8=True,
)
```

## Parameters

| Parameter | Type | Default | Description |
| ----------- | ------ | --------- | ------------- |
| `force_cutlass_fp8` / `--force-cutlass-fp8` | bool | `False` | Force CUTLASS FP8 linear kernels for supported ModelOpt FP8 diffusion stages on CUDA SM89+ |
| `--linear-backend cutlass` | str | auto | Select the validated CUTLASS linear backend for supported ModelOpt NVFP4 or mixed FP8/NVFP4 diffusion stages |
| `--moe-backend cutlass` | str | auto | Select the validated CUTLASS MoE backend for supported ModelOpt mixed MoE checkpoints |

## Cosmos3 QKV fusion

Cosmos3 Nano and Super accept `cosmos3_qkv_fusion` in `--additional-config`.
Cosmos3 keeps Q, K and V separate by default (`off`). To fuse eligible BF16
projections and quantized projections with identical input and global weight
scales, pass `--additional-config '{"cosmos3_qkv_fusion":"auto"}'`.
Precision is resolved per attention layer,
so a BF16 reasoner and a quantized generator can use the same packed projection
path. Layers with different Q/K/V recipes or exclusions keep separate projections.
Even for BF16, changing the GEMM shape can change rounding and the final video.

To allow weight-side rounding when input scales match, pass
`--additional-config '{"cosmos3_qkv_fusion":"requantize"}'`.
For tensorwise ModelOpt FP8 this can requantize the projection weights once
at load time. For NVFP4 it can round the per-block scales to use a common
global weight scale while preserving the packed FP4 weights. Triplets with
different input scales continue to use separate projections in both modes.
If rebasing would round a nonzero NVFP4 block scale to zero, loading fails.
Use `auto` or `off` to avoid requantization.

### Ascend online quantization and Eagle

For Cosmos3 Nano on Ascend, use `--additional-config '{"cosmos3_qkv_fusion":"auto"}'`
to enable eligible packed QKV projections. With BF16 activations, the NPU path
supports dense weights and the following **online** transformer quantization
options, starting from floating-point weights:

| Method | `--diffusion-quantization-config` | Device gate |
| --- | --- | --- |
| Dynamic INT8 | `'{"transformer":{"method":"int8","activation_scheme":"dynamic"}}'` | A2, A3, A5 |
| MXFP8 | `'{"transformer":{"method":"mxfp8"}}'` | A5 |

Both `auto` and `requantize` use the same online path. The ModelOpt scale rules
above apply to checkpoint scales, not scales created during online loading.
If only some Q/K/V projections are ignored, or a rule matches only the packed
name, they stay separate. Ignoring all three keeps the packed projection dense.

For the standard transformer (4096 hidden units, 32 query heads, 8 KV heads,
head size 128), a compatible MindIE-SD Eagle wrapper can also fuse the QKV
split, Q/K RMSNorm and full-width RoPE for batch size 1. Without a compatible
wrapper or input layout, the model reuses the projection result and runs the
ordinary Q/K preprocessing. Use `off` to disable packing and Eagle.

This NPU optimization requires TP=1, no pipeline parallelism, and no LoRA,
mixed-precision schedule or streaming weight loader. Only A5 was validated.

## Cosmos3 Mixed-Precision Schedule

The experimental Cosmos3 schedule can use the checkpoint-native quantized GEMM for middle denoising
steps and dense 16-bit activation execution for selected first and last steps.
The schedule supports serialized ModelOpt FP8 and NVFP4 checkpoints:

| Detected weight format | Native middle steps | A16 boundary steps |
| ------------------------ | --------------------- | -------------------- |
| FP8 | W8A8 | W8A16 |
| NVFP4 | W4A4 | W4A16 |

The native and A16 paths share one quantized weight representation. The A16
path dequantizes the live backend weight and calls `F.linear`; it does not keep
a second checkpoint-weight snapshot. Scheduled FP8 currently requires
serialized tensorwise scales and a backend that retains canonical FP8 weights.
Scheduled NVFP4 requires canonical packed weights with a CUTLASS, FlashInfer
CUTLASS, or FlashInfer CuTe-DSL kernel, or with the emulation kernel. On GPUs
without native FP4, set `linear_backend: emulation`
(`--linear-backend emulation`) to run emulated W4A4; it is slower than native
FP4. SmoothQuant, Marlin-repacked FP8 or NVFP4, and per-channel/per-token FP8
schedules fail closed.

The reasoner uses dense A16 execution by default when its weights are FP8 or
NVFP4. Set the nested `reasoner` field to `native` to retain the checkpoint-native
W8A8/W4A4 path. A BF16 reasoner remains BF16 in either mode. The schedule
requires one active request per worker and does not support block-scaled FP8.

The schedule supports tensor parallelism and HSDP. Regression tests cover FP8
and native or emulated NVFP4 with TP 2 and 4, Ulysses SP 2 and 4, CFG 2, and
the pairwise TP/SP/CFG combinations, and with HSDP alone, with Ulysses SP or
CFG, and with `hsdp_replicate_size=2`. HSDP cannot be combined with CPU offload.
Block-local `pre_sharded` HSDP can shard packed NVFP4 parameters on models
that opt in. Scalar global scales and model-specific exceptions remain
replicated. The `full` strategy keeps NVFP4 packed weights replicated.

ModelOpt FP8 routed experts (`FusedMoE` layers) follow the same schedule. On
A16 steps, the experts are dequantized from the live FP8 weights and run with
BF16 activations; middle steps use vLLM's native FP8 MoE kernel. Scheduled
routed experts require the Triton or FlashInfer CUTLASS MoE backend and no
expert, tensor, or data parallelism for the expert layers. Monolithic MoE
kernels and NVFP4 experts fail closed, and LoRA and Cache-DiT are rejected at
load time when routed experts are scheduled. Shared experts are supported when
the MoE runner executes them outside the expert kernel.

Without HSDP, the live-weight design is compatible with model-level and
standard layer-wise offload, but those paths still require GPU end-to-end
validation. Distributed layer-wise offload is rejected because its direct
loader bypasses ModelOpt post-load transformations.

A checkpoint can opt in by adding a versioned policy to its authoritative
`transformer/config.json`. The same policy schema is used for FP8 and NVFP4:

```json
{
  "quantization_config": {
    "quant_method": "modelopt",
    "quant_algo": "FP8",
    "runtime": {
      "diffusion_step_policy": {
        "schema_version": 1,
        "type": "first_last_n",
        "index_space": "denoising_loop_iteration",
        "scope": ["transformer"],
        "default_mode": "native",
        "first_steps": {"count": 3, "mode": "a16"},
        "last_steps": {"count": 3, "mode": "a16"},
        "overlap": "a16",
        "reasoner": "a16"
      }
    }
  }
}
```

The example preserves the checkpoint's existing `quant_method` and
`quant_algo`; only `runtime` is added.

When present and valid, the checkpoint policy is the default. An explicit
runtime object overrides it. To retain ordinary checkpoint-native execution
for every step, disable only the schedule:

```bash
vllm serve /path/to/Cosmos3-Nano-modelopt \
  --omni \
  --additional-config '{"cosmos3_mixed_precision":{"enabled":false}}'
```

This does not disable checkpoint quantization; it prevents installation of the
mixed-step runtime.

```bash
vllm serve /path/to/Cosmos3-Nano-modelopt \
  --omni \
  --additional-config \
  '{"cosmos3_mixed_precision":{"first_steps":3,"last_steps":3,"reasoner":"a16"}}'
```

The presence of `cosmos3_mixed_precision` supplies an explicit runtime
override; an empty object uses the defaults shown above.
The schedule uses vLLM's selected native backend and fails during loading if
its live weight layout cannot support A16 dequantization.
The runtime selects FP8 or NVFP4 from the checkpoint's ModelOpt configuration.
BF16 linears are untouched. A `modelopt_mixed` checkpoint can contain FP8,
NVFP4, or both, provided each selected format has serialized weights and scales.
Hybrid support is experimental policy compatibility pending publication of a
validated checkpoint recipe. No public hybrid checkpoint or end-to-end
Blackwell validation is provided here. Layer assignment is independent of the
diffusion-step schedule: A16 steps retain the checkpoint's stored weights.
The `reasoner` setting is also independent: `"native"` preserves its checkpoint
precision (for example, FP8 W8A8 or BF16 W16A16), while `"a16"` uses 16-bit
activations for its quantized linears.

`linear_backend` applies to every quantized linear. With
`--linear-backend emulation`, vLLM versions without an FP8 emulation kernel
warn and fall back to normal FP8 kernel selection; that warning alone does not
mean the hybrid load failed.

For `modelopt_mixed`, keep modules that load in BF16 serialized in BF16: the
mixed-checkpoint adapter does not support dequantizing packed NVFP4 weights
for those modules. Support for `modelopt_fp4` does not remove this limitation.

## Validation and Notes

1. Compare the ModelOpt checkpoint against the BF16 baseline with the same
   prompt, resolution, seed, and inference steps.
2. Use `tests/diffusion/quantization/test_quantization_quality.py` with
   `VLLM_OMNI_QUALITY_CONFIGS` to validate local baseline and quantized model
   paths.
3. HunyuanImage-3.0 CI now uses the performance and accuracy matrix in the
   [HunyuanImage recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Tencent/HunyuanImage-3.0-Instruct.md#ci-performance-and-accuracy-matrix).
   The former model-specific opt-in BF16 versus FP8/NVFP4 accuracy tests
   have been removed. Use the generic quantization quality check above
   for additional local checkpoint comparisons.

4. Report CLIP score deltas, SSIM, PSNR, throughput, latency, and peak memory
   when adding a new validated ModelOpt diffusion checkpoint.
5. Keep `--quantization fp8` for online FP8 from BF16 checkpoints; use this
   ModelOpt path only when the checkpoint already contains ModelOpt quantized
   weights and scales.

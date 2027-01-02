# Int8 Quantization

## Overview

Int8 quantization provides W8A8 diffusion transformer paths for CUDA, ROCm,
Intel XPU and Ascend NPU. It can quantize BF16/FP16 weights at load time, or
load serialized Int8 checkpoints that already contain quantized weights and
scales.

Only online activation scaling is currently supported.

## Hardware Support

| Device                         | Support                                           |
| ------------------------------ | ------------------------------------------------- |
| NVIDIA Blackwell GPU (SM 100+) | ✅                                                |
| NVIDIA Ada/Hopper GPU (SM 89+) | ✅                                                |
| NVIDIA Ampere GPU (SM 80+)     | ✅                                                |
| AMD ROCm                       | Kernel dispatch enabled; model validation pending |
| Intel XPU                      | Online W8A8 enabled; slow on vLLM 0.35, see below |
| Ascend NPU                     | ✅                                                |

Legend: `✅` supported, `❌` unsupported, `⭕` not verified in this
guide.

ROCm uses vLLM's INT8 kernel selection for both online and serialized weights.
The common linear wrapper flattens batched inputs for the upstream matrix
kernels and restores the leading dimensions afterward. Triton/AITER kernel
availability remains controlled by the installed vLLM runtime.

Use tensor parallel size 1 while validating ROCm INT8. The separate
[row-parallel weight-scale follow-up](https://github.com/vllm-project/vllm-omni/pull/6585)
is not addressed by enabling the backend; TP1/TP2 equivalence and model output
quality still require their own validation.

Intel XPU also uses vLLM's INT8 kernel selection, which picks the Triton INT8
kernel. Online quantization is validated on Arc Pro B70; serialized Int8
checkpoints take the same kernel but are not yet validated on XPU. On vLLM 0.35
that kernel is slow on Intel GPUs: Z-Image-Turbo (1024x1024, 9 steps) takes
77.6 s per image with INT8 versus 8.6 s with BF16, while the device memory peak
drops from 24.5 GiB to 15.9 GiB. The speed-up is tracked in
[vllm-project/vllm#64244](https://github.com/vllm-project/vllm/pull/64244).
Use tensor parallel size 1.

## Model Type Support

### Diffusion Model (Qwen-Image, Wan2.2)

| Model      | HF models                                 | CUDA          | Ascend NPU    | Mode        | Recommendation                   |
| ---------- | ----------------------------------------- | :-----------: | :-----------: | ----------- | -------------------------------- |
| Qwen-Image | `Qwen/Qwen-Image`, `Qwen/Qwen-Image-2512` | Yes           | Yes           | Online W8A8 | All layers                       |
| Wan2.2     | Wan2.2 diffusion pipelines                | Not validated | Not validated | Online W8A8 | Validate before enabling in docs |
| Z-Image    | `Tongyi-MAI/Z-Image-Turbo`                | Yes           | Yes           | Online W8A8 | All layers                       |

Other diffusion models may work if their transformer uses supported linear
layers, but they are not validated in this guide.

### Multi-Stage Omni/TTS Model (Qwen3-Omni, Qwen3-TTS)

| Model      | Scope                        | Status        | Notes                                                       |
| ---------- | ---------------------------- | ------------- | ----------------------------------------------------------- |
| Qwen3-Omni | Thinker language-model stage | Not validated | Prefer checkpoint-supported ModelOpt FP8 or AutoRound paths |
| Qwen3-TTS  | TTS language-model stage     | Not validated | No Int8 TTS stage support is documented                     |

### Multi-Stage Diffusion Model (BAGEL, GLM-Image)

| Model     | Scope                                    | Status        | Notes                                 |
| --------- | ---------------------------------------- | ------------- | ------------------------------------- |
| BAGEL     | Stage-specific transformer or DiT module | Not validated | Requires explicit stage routing       |
| GLM-Image | Stage-specific transformer or DiT module | Not validated | Requires quality comparison with BF16 |

## Configuration

Python API:

```python
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

omni = Omni(model="<your-model>", quantization="int8")

omni_with_skips = Omni(
    model="<your-model>",
    quantization_config={
        "method": "int8",
        "ignored_layers": ["<layer-name>"],
    },
)

outputs = omni.generate(
    "A cat sitting on a windowsill",
    OmniDiffusionSamplingParams(num_inference_steps=50),
)
```

CLI:

```bash
python text_to_image.py --model <your-model> --quantization int8
python text_to_image.py --model <your-model> --quantization int8 --ignored-layers "img_mlp"
vllm serve <your-model> --omni --quantization int8
```

## Parameters

| Parameter                       | Type      | Default     | Description                                                            |
| ------------------------------- | --------- | ----------- | ---------------------------------------------------------------------- |
| `method`                        | str       | Required    | Quantization method (`"int8"`)                                         |
| `activation_scheme`             | str       | `"dynamic"` | `"dynamic"` selects online activation scaling; static is not supported |
| `ignored_layers`                | list[str] | `[]`        | Layer name patterns to keep in BF16/FP16                               |
| `is_checkpoint_int8_serialized` | bool      | `False`     | Set by checkpoint config when loading serialized Int8 weights          |

## Validation and Notes

Int8 quantization can be combined with cache acceleration:

```python
omni = Omni(
    model="<your-model>",
    quantization="int8",
    cache_backend="tea_cache",
    cache_config={"rel_l1_thresh": 0.2},
)
```

Only add a new model to the supported table after comparing the Int8 output
against a BF16 baseline and documenting any required `ignored_layers`.

## MiniMax H3 offline INT4/INT8 checkpoints

On Ascend A3 (`Ascend910C*`, `Ascend910_93*`), MiniMax H3 accepts ModelSlim `W8A8_DYNAMIC` / `W4A4_DYNAMIC` component checkpoints via `additional_config.offline_quantization` while keeping `model` at the original partition (`Omni(model="/path/to/FL2VA", trust_remote_code=True, quantization_config=None, additional_config={"offline_quantization": {"components": {"transformer": "/path/to/int/transformer", "video_vae": "/path/to/int/video_vae"}, "execution_mode": "native_int"}})`):

- **Formats & guards**: `W8A8_DYNAMIC` (`int8` `[N, K]`) and `W4A4_DYNAMIC` (`int8` `[N, K]` or packed `int32`) with positive finite FP32 `weight_scale` (`[N]` or `[N, 1]`). Optional `weight_offset` must be zero; static correction tensors (`quant_bias`, `input_scale`, `input_offset`, `deq_scale`) are rejected. Keep `quantization_config=None`; `native_auto` resolves to `native_int` on A3 and `native_mx` on A5 (unvalidated generations such as A2 are rejected).
- **Execution & limits**: Serialized codes and FP32 scales are preserved without requantization and dispatched via `vllm_omni/quantization/npu_int.py` and `vllm_omni/platforms/npu/quant/minimax_h3_int.py` (`native_int_linear` casts FP16/BF16/FP32 activations to BF16 before `npu_dynamic_quant`, and the INT8 QMM outputs BF16 cast back to the caller dtype, including FP32 audio VAE linears); VAE layers install on CPU before transfer/staging using `packed_weight` and instance-local audio QKV adapters; LoRA, HSDP, HWR, and split `vae_decode` are rejected. See [MXFP8 guide](./mxfp8.md#minimax-h3-offline-mx-checkpoints) for A5.
- **Support status (experimental)**: Not yet qualified for production support under the [quantization design policy](../../design/feature/quantization.md#validation) because a same-seed BF16-versus-INT video and audio numerical comparison is pending. Current Ascend A3 (`Ascend910_93*`, vLLM 0.35.0) smoke verification covers hardware kernel/wrapper tests (`tests/platforms/npu/quant/test_h3_native_int.py`), 6-component dry-load, and 8-die Ref2VA serving/decode (mixed `W4A4_DYNAMIC`/`W8A8_DYNAMIC` DiT + `W8A8_DYNAMIC` Video/Audio VAE); 8-die FL2VA serving is prior-revision vLLM 0.34.0 evidence.

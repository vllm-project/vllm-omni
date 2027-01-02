# W8A8 MXFP8 Quantization

## Overview

W8A8 MXFP8 (Microscaling FP8) quantizes both weights and activations to FP8
using the OCP MX format: groups of 32 K-dimension elements share a single
`float8_e8m0fnu` exponent scale. The finer scaling can reduce quantization error
relative to coarser FP8 scaling; validate accuracy on the intended workload.
Weights use eight bits per element plus block-scale storage.

This method supports three modes:

| Mode | Description |
| ------ | ------------- |
| **Online** | BF16 weights are quantized to MXFP8 at load time — no pre-processing needed |
| **Offline (Native)** | msModelSlim-exported MXFP8 weights converted to diffusers format via `merge_mxfp8_checkpoint.py` — weights and scales are loaded directly from the preprocessed checkpoint |
| **Offline (AutoRound)** | AutoRound MXFP8 checkpoints with `data_type="mx_fp"` — auto-detected from `config.json` |

## Hardware Support

| Device | Online | Offline (Native) | Offline (AutoRound) |
| -------- | -------- | ------------------ | --------------------- |
| NVIDIA Blackwell/Rubin GPU (SM 100, 103, 107, 120) | ✅ | ❌ | ⭕ |
| NVIDIA Blackwell GPU (SM 121) | ⭕ | ❌ | ⭕ |
| NVIDIA Ada/Hopper GPU (SM 89/90) | ❌ | ❌ | ⭕ |
| NVIDIA Ampere GPU (SM 80/86) | ❌ | ❌ | ⭕ |
| AMD ROCm | ⭕ | ⭕ | ⭕ |
| Intel XPU | ✅ | ❌ | ✅ |
| Ascend NPU (Atlas 950 A5) | ✅ | ✅ | ⭕ |

Legend: `✅` supported, `❌` unsupported, `⭕` not verified in this guide.

**Note**: Intel XPU only supports AutoRound MXFP8 for offline mode. Use AutoRound quantized checkpoints or online mode for XPU.

On Intel XPU, MAGI-2 loads the BF16 weights from [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2)
and applies online MXFP8 to the routed experts only. See the
[Intel® GPU D-series recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-XPU.md).

CUDA online mode reuses vLLM's MXFP8 online linear method and kernel selection.
It requires a vLLM build with CUDA MXFP8 support and the relevant FlashInfer
dependencies. SM12x uses the FlashInfer CUTLASS kernel. Other CUDA compute capabilities are rejected explicitly. This
path handles diffusion linear layers; it does not add CUDA MXFP8 MoE support.
Native serialized MXFP8 checkpoints are not supported on CUDA.

CUDA validation covers SM107 on Vera Rubin: BF16/FP16 input, 2D/3D and strided
activations, bias, fused QKV/MLP loading, row-parallel weight loading, and an
H3-Image SP4 serving run. SM100/SM103 are enabled through the upstream kernel
path but were not included in that MXFP8 hardware validation.

On an RTX 5090 (SM120), online MXFP8 was exercised with FLUX.3 Image Klein
text-to-image generation at 512×512 and 16 steps. This is a functional
validation, not a quality guarantee; validate output quality for your workload.
Other diffusion models and SM121 have not been validated on SM12x.

Online MXFP8 is not always faster. In the same FLUX.3 Image Klein eager
workload, MXFP8 had lower latency than BF16 on RTX 5090 and RTX 6000D but
higher latency on B100, B300A and GB200. In a separate matched B100 test,
MXFP8 with CUDA graph replay was faster than BF16 for the tested workload
(see [graph replay PR](https://github.com/vllm-project/vllm-omni/pull/12209)).
Graph results for B300A and GB200 have not been established. Measure latency
on your GPU before enabling it.

## Model Type Support

### Image Model (MiniMax-H3-Image)

Online MXFP8 was validated on four Rubin GPUs with DiT TP1, Ulysses SP4, encoder
TP4 and the released six-step schedule: six generation/editing workloads and
160 diverse 4096×4096 requests. The image pipeline applies the global
quantization setting to the DiT; the encoder and VAE retain native precision.
These checks establish serving functionality, not a universal quality bound.

```bash
vllm serve MiniMaxAI/MiniMax-H3-Image --omni \
  --num-gpus 4 --usp 4 --tensor-parallel-size 1 \
  --text-encoder-tp-size 4 --quantization mxfp8
```

### Diffusion Model (Wan2.2)

| Model | Mode | Notes |
| ------- | ------ | ------- |
| Wan2.2-T2V-A14B | Online + Offline | MoE cascade; quantizes two transformers (`transformer` + `transformer_2`) |
| Wan2.2-I2V-A14B | Online + Offline | MoE cascade; quantizes two transformers (`transformer` + `transformer_2`) |
| Wan2.2-TI2V-5B | Online + Offline | Single transformer |

### Multi-Stage Omni/TTS Model (Qwen3-Omni, Qwen3-TTS)

| Model | Status | Notes |
| ------- | -------- | ------- |
| Qwen3-Omni | Not validated | — |
| Qwen3-TTS | Not validated | — |

### Multi-Stage Diffusion Model (BAGEL, GLM-Image)

| Model | Status | Notes |
| ------- | -------- | ------- |
| BAGEL | Not validated | — |
| GLM-Image | Not validated | — |

## Configuration

### Online Mode

Online mode requires no pre-processing. vLLM-Omni quantizes BF16 weights to
MXFP8 at load time.

Python API:

```python
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

omni = Omni(model="<your-model>", quantization="mxfp8")

outputs = omni.generate(
    "A cat sitting on a windowsill",
    OmniDiffusionSamplingParams(num_inference_steps=50),
)
```

CLI:

```bash
python text_to_video.py --model <your-model> --quantization mxfp8

# Online serving
vllm serve <your-model> --omni --quantization mxfp8
```

### MiniMax H3 video VAE on Ascend A5

On Ascend A5, select the native MiniMax H3 video decoder explicitly to enable
online MXFP8 with a floating-point checkpoint:

```bash
vllm serve /path/to/MiniMax-H3 --omni --trust-remote-code --task-type fl2va \
  --diffusion-quantization-config '{"video_vae":{"method":"mxfp8"}}'
```

The component setting enables MXFP8 for the decoder Transformer block
projections (`attn.to_qkv`, `attn.to_out`, `ff.w1`, and `ff.w2`) and for
eligible dense, unmasked attention calls through MindIE-SD MXFP8 FIA.
Initialization checks that the installed MindIE-SD build provides
`mindiesd.quant_attention`. To disable Video VAE MXFP8, omit `video_vae` or
set it to `null`. Masked or packed attention uses the checkpoint's
implementation.

With Video VAE MXFP8 enabled, `--additional-config '{"video_vae_fused_ops": true}'`
also lets eligible resident decoder blocks fuse the gate/up projection,
SwiGLU, and activation requantization on Ascend A5. For disaggregated decoding,
set `video_vae_fused_ops: true` in the decoder stage's `additional_config`.
If CANN does not provide `cann_ops_nn.quant_matmul_activation_quant` or its
interface is incompatible, the block runs the MXFP8 gate/up QuantMM, standalone
SwiGLU, and the MXFP8 down projection in sequence. CPU-staged weights and
unsupported activations also use this path. With the switch off, the checkpoint
feed-forward implementation uses the MXFP8 projections.

The video encoder, audio VAE, and decoder boundary projections retain their
original precision. Global MXFP8 and the component map's default do not
select the Video VAE. An explicit `video_vae` method other than `mxfp8` is
rejected. Non-null `video_vae.*` child entries raise a configuration error.
With Video VAE MXFP8 enabled, `null` child entries are also rejected.
Serialized VAE weights, layer exclusions, and replacement decoders are
unsupported for this path. Explicit Video VAE MXFP8 selection on other
devices fails during construction.

The legacy layer-wise offload path stages quantized decoder weights from CPU
in ND format. NPU-resident decoder weights can use FRACTAL_NZ when enabled by
the Ascend runtime.

### Offline Mode (Native)

Native offline mode loads a pre-quantized checkpoint from msModelSlim. A preprocessing
step converts the raw quantized output to the diffusers format expected by
vLLM-Omni and injects the quantization config into `transformer/config.json` so
that vLLM-Omni auto-detects the offline path without a `--quantization` flag.

#### Step 1 — Quantize with msModelSlim

```bash
msmodelslim quant \
  --model_path /path/to/Wan2.2-TI2V-5B-Diffusers \
  --save_path  /path/to/wan2_2_ti2v_quantized_raw \
  --device npu \
  --model_type Wan2_2 \
  --config_path /path/to/wan2_2_w8a8f8_mxfp.yaml \
  --trust_remote_code True
```

After this step, `--save_path` contains the raw quantized safetensors files and
a metadata JSON (`quant_model_description*.json`).

For cascade MoE models (T2V-A14B, I2V-A14B), msModelSlim outputs two
subdirectories: `high_noise_model/` and `low_noise_model/`.

#### Step 2 — Preprocess with merge_mxfp8_checkpoint.py

The script (`vllm_omni/quantization/tools/merge_mxfp8_checkpoint.py`):

1. Copies the original diffusers model to `--output-path` (VAE, text encoder,
   scheduler, etc. are preserved).
2. Remaps tensor names from msModelSlim convention to diffusers convention.
3. Saves the converted weights as `diffusion_pytorch_model.safetensors`.
4. Copies the original `transformer/config.json` and injects
   `quantization_config` so that vLLM-Omni auto-detects offline MXFP8.

For cascade MoE models, steps 2–4 run separately for `high_noise_model/` →
`transformer/` and `low_noise_model/` → `transformer_2/`.

```bash
python vllm_omni/quantization/tools/merge_mxfp8_checkpoint.py \
  --model-type     Wan2.2-TI2V-5B \
  --original-model /path/to/Wan2.2-TI2V-5B-Diffusers \
  --quant-path     /path/to/wan2_2_ti2v_quantized_raw \
  --output-path    /path/to/Wan2.2-TI2V-5B-MXFP8
```

| Argument | Description |
| ---------- | ------------- |
| `--model-type` | Model variant: `Wan2.2-T2V-A14B`, `Wan2.2-I2V-A14B`, or `Wan2.2-TI2V-5B` |
| `--original-model` | Root directory of the original BF16 diffusers model |
| `--quant-path` | Root directory of the msModelSlim quantized output |
| `--output-path` | Output directory for the merged model (created by the script) |

The script outputs a complete diffusers model directory at `--output-path`,
with each transformer subfolder containing:

- `diffusion_pytorch_model.safetensors` — converted FP8 weights
- `config.json` — original transformer config with `quantization_config` injected
- `quant_model_description.json` — renamed quantization metadata (reference only)

#### Step 3 — Serve

```bash
python text_to_video.py --model /path/to/Wan2.2-TI2V-5B-MXFP8

# Online serving
vllm serve /path/to/Wan2.2-TI2V-5B-MXFP8 --omni
```

Python API:

```python
omni = Omni(model="/path/to/Wan2.2-TI2V-5B-MXFP8")
```

!!! note
    No `--quantization` flag is needed for native offline mode. The preprocessing
    script injects `quantization_config` into each `transformer/config.json`,
    which vLLM-Omni reads automatically to activate the offline MXFP8 method.

### Offline Mode (AutoRound)

AutoRound MXFP8 checkpoints declare `quant_method="auto-round"` with `data_type="mx_fp"` in their `config.json`. These are automatically detected and served by vLLM's INC MXFP8 scheme through `OmniINCConfig` (`vllm_omni/quantization/inc_config.py`).

To use an AutoRound MXFP8 checkpoint:

```bash
python text_to_video.py --model <autoround-mxfp8-model>

# Online serving
vllm serve <autoround-mxfp8-model> --omni
```

Python API:

```python
omni = Omni(model="<autoround-mxfp8-model>")
```

!!! note
    AutoRound MXFP8 checkpoints are auto-detected from `config.json` and do not require a `--quantization` flag. The config must include:
    ```json
    {
      "quantization_config": {
        "quant_method": "auto-round",
        "data_type": "mx_fp",
        ...
      }
    }
    ```

## Parameters

| Parameter | Type | Default | Description |
| ----------- | ------ | --------- | ------------- |
| `method` | str | — | Must be `"mxfp8"` |
| `is_checkpoint_mxfp8_serialized` | bool | `False` | `True` for offline pre-quantized checkpoints; auto-set from `config.json` when using the preprocessing script |
| `ignored_layers` | list[str] | `[]` | Layer name substrings to keep in BF16 (e.g. `"to_out"` matches `blocks.0.attn1.to_out.0`) |

## Validation and Notes

1. Online mode quantizes BF16/FP16 weights at load time using the selected
   platform's implementation (`npu_dynamic_mx_quant` on NPU, vLLM's online
   MXFP8 path on CUDA/XPU). This adds a one-time loading overhead but requires
   no checkpoint preparation.
2. Offline mode loads FP8 weights directly from the checkpoint. Scales are
   stored as `uint8` bytes in safetensors (same bit layout as
   `float8_e8m0fnu`) and are reinterpreted at load time without a dtype
   conversion.
3. If the offline checkpoint was produced with the old `merge_mxfp8_checkpoint.py`
   interface (arguments `--quant-dir`, `--orig-dir`, `--meta-json`,
   `--output-dir`), regenerate it with the current script. The old script
   wrote a separate `quantization_config.json` that is not read by vLLM-Omni;
   the current script injects the config directly into `transformer/config.json`.

## MiniMax H3 offline MX checkpoints

On Ascend A5 (`Ascend950*`), MiniMax H3 can override `transformer`, `video_vae`, and `audio_vae` weights with ModelSlim `W8A8_MXFP8` and `W4A4_MXFP4` / `W4A4_MXFP4_DUALSCALE` deliveries while keeping `model` at the original partition:

```python
omni = Omni(
    model="/path/to/original/FL2VA", trust_remote_code=True, quantization_config=None,
    additional_config={"offline_quantization": {"components": {"transformer": "/path/to/mx/transformer", "video_vae": "/path/to/mx/video_vae", "audio_vae": "/path/to/mx/audio_vae"}, "execution_mode": "native_mx"}},
)
```

- Pass `path` (transformer only) or `components` for any subset of `transformer`, `video_vae`, `audio_vae`. Overriding `transformer` requires transformer `quantization_config=None`; offline `video_vae` excludes online `video_vae` MXFP8 and replacement decoders. `execution_mode` defaults to `native_auto` (`native_mx` on A5 via `vllm_omni/quantization/npu_mx.py`, `native_int` on A3; MX deliveries on A3 require explicit `execution_mode="dequantize"` because `native_auto` never converts MX weights to INT); set `execution_mode="dequantize"` explicitly on CPU without `torch_npu`.
- Per-layer precision follows `quant_model_description.json`; fused QKV projections must share one scheme in `native_mx`. Identical `*.safetensors.index.json` aliases coexist; conflicting maps fail.
- Dual-scale FP4 reconstructs with both scales (omitted `weight_dual_scale` warns and falls back to single-scale); unlike preprocessed FP8 checkpoints above, `native_mx` stages in BF16 and encodes once into MX groups of 32 at load time.
- Offline VAEs build from original modeling code on CPU before native replacement and resident transfer/staging, require both encoder and decoder enabled, and are rejected by split `vae_decode`.
- Validation scope on Ascend A5: E2E runs cover mixed `W4A4_MXFP4` + `W8A8_MXFP8` `transformer` and `video_vae` deliveries plus `W4A4_MXFP4` `audio_vae` deliveries; `audio_vae` `W8A8_MXFP8` and `W4A4_MXFP4_DUALSCALE` are covered by unit/kernel tests and not yet E2E validated on an A5 delivery.
- Requires a standalone H3 partition without HSDP, HWR, file-backed offload, ControlNet, LoRA/fused adapters, or combined FL2VA/Ref2VA.
- Manual A5 test: `pytest -s -v tests/platforms/npu/quant/test_h3_native_mx.py -m 'advanced_model and npu and A5' --run-level advanced_model`. Ascend A5 evidence is validated on `quay.io/ascend/vllm-omni:v0.35.0rc1-a5` (vLLM `0.35.0`, `torch_npu 2.13.0.post1`) and `quay.io/ascend/vllm-omni:v0.34.0-a5` (vLLM `0.34.0`, `torch_npu 2.10.0.post7`).

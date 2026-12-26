# ConvRot

ConvRot ([arXiv:2512.03673](https://arxiv.org/abs/2512.03673)) is a
training-free, rotation-based quantization method for diffusion transformers.
vLLM-Omni implements it as four online methods that quantize a BF16/FP16
checkpoint while loading (`convrot_mxfp4` and `convrot_mxfp8` require BF16):

| Method | Weights | Activations | GEMM |
| --- | --- | --- | --- |
| `convrot_int8` | INT8, per output channel | INT8, dynamic per token | vLLM INT8 kernels |
| `convrot_int4` | INT4, per output channel, packed two per byte | INT4, dynamic per token | INT8 tensor cores on the INT4 values |
| `convrot_mxfp4` | MXFP4 (E2M1), block-32 E8M0 scales | MXFP4 on native kernels (Blackwell, Intel XPU); BF16 on weight-only kernels such as Marlin | vLLM-selected MXFP4 kernel |
| `convrot_mxfp8` | MXFP8 (E4M3), block-32 E8M0 scales | MXFP8 on native kernels (Blackwell, Intel XPU); BF16 on weight-only kernels such as Marlin | vLLM-selected MXFP8 kernel |

Before quantization, the input dimension of every linear layer is split into
groups of `rotation_group_size` channels, and each group of both the
activation and the weight is multiplied by the same normalized regular Hadamard
matrix (Kronecker powers of the paper's 4x4 regular Hadamard). The matrix is
orthogonal, so the layer output is unchanged, while channel outliers -- which
DiT activations have in large numbers -- are spread across their group before
the per-token and per-channel scales are taken. Weights are rotated once at
load time; activations are rotated with one small reshape-matmul per forward.

`convrot_int4` stores INT4 weights (a quarter of BF16 storage) and computes the
W4A4 product exactly on INT8 tensor cores, which also run on GPUs without INT4
matrix instructions such as Hopper. Its `int8_layers` option runs selected
layers on rotated INT8 instead, the paper's mixed W4A4 + INT8 setting for
sensitive layers.

`convrot_mxfp4` and `convrot_mxfp8` delegate kernel selection to vLLM's
`init_mxfp4_linear_kernel` and `init_mxfp8_linear_kernel` factories. This
selects the best available backend for the current device and weight shape.
Native W4A4/W8A8 kernels are used where available, including the XPU kernels
on Intel Arc GPUs; other CUDA devices may select weight-only Marlin or
emulation fallbacks. `convrot_mxfp4` accepts `mxfp8_layers` to keep selected
sensitive layers on rotated MXFP8 while the remaining layers use MXFP4.

## Usage

```bash
vllm serve <model> --omni --quantization convrot_int8
vllm serve <model> --omni --quantization convrot_int4
vllm serve <model> --omni --quantization convrot_mxfp4
vllm serve <model> --omni --quantization convrot_mxfp8
```

```python
from vllm_omni import Omni

omni = Omni(model="<model>", quantization="convrot_int8")
omni = Omni(
    model="<model>",
    quantization_config={
        "method": "convrot_int4",
        "rotation_group_size": 256,
        "int8_layers": ["attn.to_out"],
        "ignored_layers": ["proj_out"],
    },
)
omni = Omni(
    model="<model>",
    quantization_config={
        "method": "convrot_mxfp4",
        "mxfp8_layers": ["attn.out_proj", "mlp.fc2"],
        "ignored_layers": ["proj_out"],
    },
)
```

| Option | Default | Meaning |
| --- | --- | --- |
| `rotation_group_size` | `256` | Power of four. A layer whose input it does not tile uses the largest smaller power of four that does, or no rotation. The paper uses 1024 for layers with larger outliers. |
| `ignored_layers` | `[]` | Layers kept in BF16/FP16. A name matches every module path containing it as whole components: `attn.to_out` selects it in every block, `token_refiner` every layer below it. |
| `int8_layers` | `[]` | `convrot_int4` only: layers run on rotated INT8, matched like `ignored_layers`. |
| `mxfp8_layers` | `[]` | `convrot_mxfp4` only: layers run on rotated MXFP8 while the rest use MXFP4, matched like `ignored_layers`. |

## Validation

MiniMax-H3 Ref2VA, 1344x768, 124 frames, 50 steps, seed 42, two H200 GPUs
(Ulysses SP 2, text encoder offloaded), compared with BF16 on the same request.
PSNR and spectral distance are measured against the BF16 output; H3 sampling is
chaotic, so a clean output whose motion diverges also scores a low PSNR.

| Method | Inference | Peak memory per GPU | Video PSNR (mean / last frame) | Audio spectral distance | Result |
| --- | --- | --- | --- | --- | --- |
| BF16 | 167-178 s | 75.5 GiB | -- | -- | Reference |
| `int8` (no rotation) | 149 s | 43.9 GiB | 12.6 / 22.3 dB | 0.134 | Clean |
| `convrot_int8` | 152 s | 44.1 GiB | 16.6 / 30.8 dB | 0.055 | Clean, closest to BF16 |
| `convrot_int4`, every layer W4A4 | 177 s | 32.8 GiB | 12.7 / 12.8 dB | 2.227 | Smeared video, clipped noise audio |
| `convrot_int4`, mixed (below) | 160 s | 38.8 GiB | 11.9 / 11.5 dB | 0.170 | Clean |

On synthetic layers with DiT-like outlier channels, rotation cuts the INT8
output error from 10.2% to 1.25% and the W4A4 error from 77% to 22%.

For MiniMax-H3, quantize only the attention QKV and first MLP projections to
W4A4, keep the modulation, attention output and second MLP projections on
rotated INT8, and keep the entry and exit projections in BF16:

```bash
vllm serve MiniMaxAI/MiniMax-H3 --omni --diffusion-quantization-config '{
  "method": "convrot_int4",
  "int8_layers": ["adaln_proj", "attn.out_proj", "mlp.fc2"],
  "ignored_layers": ["video_patch_proj", "audio_patch_proj", "condition_proj",
                     "time_embedder", "token_refiner", "final_layer"]}'
```

Hopper has no INT4 matrix instructions, so W4A4 runs on INT8 tensor cores
after unpacking; it saves memory but is not faster than `convrot_int8` there.

### MXFP smoke run

The mixed `convrot_mxfp4` + `mxfp8_layers` configuration below was smoke-tested
on MiniMax-H3 FL2VA with the model-card text-to-video+audio request (1344x768,
243 frames at 24 fps, 50 steps, `flow_shift` 12, seed 0) on four B200 GPUs
(TP 4, `--enforce-eager`, Cache-DiT, vLLM 0.34.0). Both runs produced a clean
10.1 s video with stereo audio. This checks function, not accuracy against BF16.

| Kernels | Inference | Peak memory per GPU |
| --- | --- | --- |
| vLLM default: FlashInfer MXFP4 + FlashInfer CuTe-DSL MXFP8 (W4A4/W8A8) | 54 s | 43.3 GiB |
| Marlin MXFP4 + MXFP8 (weight-only, forced with `VLLM_DISABLED_KERNELS`) | 111 s | 49.0 GiB |

```bash
vllm serve MiniMaxAI/MiniMax-H3 --omni --diffusion-quantization-config '{
  "method": "convrot_mxfp4",
  "mxfp8_layers": ["adaln_proj", "attn.out_proj", "mlp.fc2"],
  "ignored_layers": ["video_patch_proj", "audio_patch_proj", "condition_proj",
                     "time_embedder", "token_refiner", "final_layer"]}'
```

## Limitations

- `convrot_int8` and `convrot_int4` require CUDA compute capability 8.0+ and do
  not run on SM100 (Blackwell), where vLLM's CUTLASS INT8 GEMM is unavailable.
  MXFP device support is
  determined by vLLM's selected linear kernel; native W4A4/W8A8 support is
  currently available on Blackwell and Intel XPU, while other backends may use
  weight-only or emulated kernels. Weights are quantized online; ConvRot
  checkpoints are not serialized.
- `convrot_mxfp4` and `convrot_mxfp8` require BF16 activations and an input
  size divisible by 32; `convrot_int8` and `convrot_int4` also accept FP16.
- `convrot_int4`, `convrot_mxfp4` and `convrot_mxfp8` are rejected at load by
  distributed layerwise offload with the default `dlo_use_allgather: true`
  when the data-parallel or sequence-parallel size is greater than 1. Use one
  GPU, tensor parallelism only, or `dlo_use_allgather: false`.
- Rotation, activation quantization and, for `convrot_int4`, weight unpacking
  run as separate operations around the GEMM; they are not fused.
- INT4 activations have a coarse per-token resolution. Compare against BF16 on
  your prompts, and move layers that degrade quality to `int8_layers` or
  `ignored_layers`.

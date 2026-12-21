# MiniMax-H3 Video VAE Encoder Fast Path

MiniMax-H3 Ref2VA and I2VA encode their image and video references with the
checkpoint's video VAE encoder (`EncoderFCN3D`, remote code). That encoder runs
FP32 in channels-first layout, and every norm -> SiLU -> conv block makes several
full copies of the activation (permutes, reflect pad, causal pad). Image
references are encoded as single-frame tiles, one tile per call, and two of the
three temporal taps of every causal conv only multiply zero frames.

On CUDA, ROCm and XPU, vLLM-Omni replaces the encoder forward with a fast path:

- channels-last conv inputs and weights, one padded buffer per conv (reflect and
  causal padding built once), in-place SiLU and residual adds;
- a fused Triton GroupNorm + SiLU kernel that writes straight into the padded
  conv buffer;
- single-frame tiles run only the live temporal tap (exact in real arithmetic);
- up to 39 same-shape single-frame tiles go through one encoder call.

The decoder, the audio VAE and the DiT are not changed.

## Precision modes

| Mode | How to select | Output vs. checkpoint encoder |
| --- | --- | --- |
| FP32 fast path | default on CUDA / ROCm / XPU | FP32 rounding only (latent cosine 1.0, max abs ~2-3e-3) |
| bf16 fast path | `VLLM_OMNI_H3_VAE_ENCODE_BF16=1` | lossy (latent cosine 0.9995-0.9999, ~50 dB PSNR after decode) |
| checkpoint encoder | NPU / CPU, or any call outside the supported scope | reference |

The FP32 fast path is not bitwise equal to the checkpoint encoder: the
channels-last convolution sums in a different order and the fused GroupNorm
computes the variance in one pass (`E[x^2] - E[x]^2` in FP32). It is bitwise
run-to-run repeatable.

The bf16 mode runs the encode under bf16 autocast, with the conv weights cast
once per encode call. It is opt-in because it changes the latents; validate it
on your own references before enabling it in production.

```bash
# Default: FP32 fast path
vllm serve <MiniMax-H3 checkpoint> --omni --trust-remote-code ...

# Opt-in bf16 encode (lossy, much faster)
VLLM_OMNI_H3_VAE_ENCODE_BF16=1 vllm serve <MiniMax-H3 checkpoint> --omni --trust-remote-code ...
```

See the [MiniMax-H3 recipe](gh-file:recipes/MiniMaxAI/MiniMax-H3.md) for the
full serving command. The variable is read when the VAE is built, so restart the
server to change it.

## Supported scope

The installer checks the encoder's module structure once at load. On any
mismatch it installs nothing and the checkpoint encoder is used. Per call,
anything outside the supported envelope runs the original forward: spatial
parallel convs, conditioned norms (`zq`), `MINIMAX_H3_USE_FUSED_NORM=1` and
gradient checkpointing.

Weights derived by the fast path (the single-tap FP32 weights and the bf16 weight
copies) live only for one `encode_image` / `encode_video` call and are released
when it returns, so they do not stay on the device after the encoder is offloaded.

## Measured performance

Encode-only probe: `MiniMaxH3VideoVAE(encode_only=True)` with the Ref2VA
`video_vae` weights, calling `encode_image` / `encode_video`. One card, median
of 3 runs after 1 warm-up, run-to-run spread under 1%. Peak allocated memory in
brackets. The input is `tests/assets/hunyuan/hunyuan_image_ref.png` resized to
2112x2624 (154 single-frame tiles); the videos are a 124-frame slow pan over it.

**Intel Arc Pro B70** (vLLM 0.34.0 XPU image)

| Workload | Checkpoint encoder | FP32 fast path (default) | bf16 fast path |
| --- | --- | --- | --- |
| image 2112x2624 | 7.05 s (1.04 GiB) | 2.46 s, **2.9x** (4.68 GiB) | 0.59 s, **11.9x** (2.73 GiB) |
| video 124f 864x480 | 77.4 s (4.15 GiB) | 66.2 s, **1.17x** (3.24 GiB) | 14.6 s, **5.3x** (2.63 GiB) |
| video 124f 1248x768 | 144.5 s (5.02 GiB) | 123.6 s, **1.17x** (4.11 GiB) | 27.2 s, **5.3x** (3.49 GiB) |

**NVIDIA B200** (`vllm/vllm-openai:v0.34.0`, torch 2.14.0+cu130, PyTorch default TF32 settings)

| Workload | Checkpoint encoder | FP32 fast path (default) | bf16 fast path |
| --- | --- | --- | --- |
| image 2112x2624 | 1.04 s (1.07 GiB) | 0.22 s, **4.6x** (4.68 GiB) | 0.15 s, **6.9x** (2.73 GiB) |
| video 124f 864x480 | 5.84 s (4.68 GiB) | 2.50 s, **2.3x** (3.24 GiB) | 1.57 s, **3.7x** (2.63 GiB) |
| video 124f 1248x768 | 10.93 s (5.55 GiB) | 4.64 s, **2.4x** (4.11 GiB) | 2.94 s, **3.7x** (3.49 GiB) |

- Image encode peak memory rises (about 1 GiB -> 4.7 GiB in FP32) because up to
  39 single-frame tiles share one encoder call. Video encode peak memory is
  lower than with the checkpoint encoder.
- On XPU the FP32 video encode is convolution-bound, so its gain is smaller than
  the image gain; most of the bf16 gain comes from bf16 convolutions.
- These are encode-only times. The end-to-end request gain depends on how much
  of the request the reference encode takes.

### TF32 on CUDA

The checkpoint encoder and the FP32 fast path both follow PyTorch's TF32
settings. With TF32 disabled the FP32 video speedup mostly disappears:

| Device | Workload | Checkpoint encoder | FP32 fast path |
| --- | --- | --- | --- |
| B200, `NVIDIA_TF32_OVERRIDE=0` | image 2112x2624 | 13.05 s | 1.56 s (8.4x) |
| B200, `NVIDIA_TF32_OVERRIDE=0` | video 124f 864x480 | 59.4 s | 73.5 s (0.81x) |
| SM90 (L20X), TF32 off | video 124f 864x480 | 30.9 s | 28.8 s (1.07x) |

If a CUDA deployment disables TF32 for accuracy, expect the image gain to remain
and the FP32 video encode to be roughly unchanged (or slower on B200).

## Output quality

**Latents** (fast path vs. checkpoint encoder, same input):

| Device | FP32 fast path | bf16 fast path |
| --- | --- | --- |
| B70 | cosine 1.0, max abs 2.1e-3 - 2.8e-3 | cosine 0.99957 (image) / 0.99988 / 0.99982 (videos) |
| B200, TF32 on | cosine 1.0, max abs 5.2e-2 - 1.4e-1 | cosine 0.99955 (image) / 0.99986 / 0.99980 (videos) |
| B200, TF32 off | max abs 2.2e-3 (image) / 3.1e-3 (video) | - |

On B200 the FP32 max abs with TF32 on is TF32 noise, not the fast path: the
checkpoint encoder itself differs by 0.54 / 0.69 max abs between TF32 on and
off. bf16 accuracy depends on the input; latent max abs reaches about 1.0.

**Decoded output** (VAE round trip): each mode encodes the reference, then the
same checkpoint decoder (fp16 autocast, as in the pipeline) decodes the latents.
Pixel metrics are on uint8 output; the video covers all 124 frames at 864x480.

| | B70 image | B70 video | B200 image | B200 video |
| --- | --- | --- | --- | --- |
| FP32 vs. checkpoint: PSNR / max abs / pixels with diff > 2 | 69.3 dB / 1 / 0% | 68.9 dB / 1 / 0% | 63.4 dB / 13 / 0.002% | 61.2 dB / 26 / 0.002% |
| bf16 vs. checkpoint: PSNR / max abs / pixels with diff > 2 | 52.0 dB / 31 / 0.95% | 50.4 dB / 41 / 1.11% | 51.2 dB / 30 / 1.17% | 49.5 dB / 52 / 1.72% |
| video PSNR vs. input: checkpoint / FP32 / bf16 | | 30.48 / 30.48 / 30.46 dB | | 30.48 / 30.48 / 30.47 dB |

- FP32: on XPU the decoded output matches the checkpoint encoder to within
  1/255. The B200 outliers come from TF32.
- bf16: about 1-1.7% of pixels differ by more than 2/255 (about 50 dB PSNR vs.
  the checkpoint encoder), concentrated on edges and highlights. Reconstruction
  quality against the input is unchanged (30.46-30.48 dB vs. 30.48 dB).
- The I2VA / Ref2VA generation similarity test
  (`tests/e2e/accuracy/minimax_h3/test_minimax_h3_i2va_ref2va_similarity.py`)
  has not been run with the bf16 mode.

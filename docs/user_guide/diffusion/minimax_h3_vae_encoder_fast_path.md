# MiniMax-H3 Video VAE Encoder Fast Path

MiniMax-H3 Ref2VA and I2VA encode their image and video references with the
checkpoint's video VAE encoder (`EncoderFCN3D`, remote code). That encoder runs
FP32 in channels-first layout, and every norm -> SiLU -> conv block makes several
full copies of the activation (permutes, reflect pad, causal pad). Image
references are encoded as single-frame tiles, one tile per call, and two of the
three temporal taps of every causal conv only multiply zero frames.

vLLM-Omni has two encoder optimizations for this. They do not stack: one of
them owns the encoder.

**Exact encoder fusion** (default on, `VLLM_OMNI_H3_VAE_ENCODER_FUSION=0` turns
it off). One Triton kernel builds each padded conv input (reflect pad, causal
zero frames and, on CUDA, SiLU) straight from the GroupNorm output. GroupNorm,
the convolutions and the residual adds stay the checkpoint's own calls, so the
encoder output is **bitwise equal** to the checkpoint encoder. On XPU the SiLU
stays `F.silu`, because the kernel's SiLU is not bitwise equal to the eager one
there.

**Encoder fast path** (opt-in, `VLLM_OMNI_H3_VAE_ENCODER_FASTPATH=1`). This
replaces the whole encoder forward and does everything the fusion does, plus:

- a fused Triton GroupNorm + SiLU kernel that writes straight into the padded
  conv buffer;
- channels-last conv inputs and weights (no layout reorders), in-place SiLU and
  residual adds;
- for single-frame tiles (image references), only the live temporal tap of each
  causal conv (exact in real arithmetic, a third of the conv work);
- same-shape single-frame tiles stacked into one encoder call, up to 39 tiles
  and as many as fit in half of the free device memory;
- optionally, a bf16 encode (`VLLM_OMNI_H3_VAE_ENCODE_BF16=1`).

Its output is not bitwise equal to the checkpoint encoder (see
[Output quality](#output-quality)), which is why it is opt-in.

The decoder, the audio VAE and the DiT are not changed.

## Devices

| Device | Default | With `VLLM_OMNI_H3_VAE_ENCODER_FASTPATH=1` |
| --- | --- | --- |
| Intel XPU | exact fusion | fast path |
| CUDA SM90 | exact fusion | fast path |
| other CUDA | checkpoint encoder | fast path |
| Ascend 910B and 950 | FP32 GroupNorm + SiLU fusion for eligible references | same as default |
| ROCm, other NPUs, CPU | checkpoint encoder | checkpoint encoder |

On Ascend, `VLLM_OMNI_H3_VAE_ENCODER_FUSION=0` restores the checkpoint encoder.

On CUDA the fast path follows PyTorch's TF32 settings. With TF32 enabled (the
PyTorch default for cuDNN convolutions) its channels-last convolutions pick
different TF32 algorithms than the checkpoint encoder, so its FP32 output moves
further from the checkpoint than on XPU (B200 latent max abs up to 0.14). With
TF32 disabled the multi-frame (video) encode is not faster than the checkpoint
(B200 0.81x, SM90 1.07x); the image encode still is.

## Precision modes of the fast path

| Mode | How to select | Output vs. checkpoint encoder |
| --- | --- | --- |
| FP32 | `VLLM_OMNI_H3_VAE_ENCODER_FASTPATH=1` | FP32 rounding only on XPU (latent cosine 1.0, max abs ~2-3e-3) |
| bf16 | `VLLM_OMNI_H3_VAE_ENCODER_FASTPATH=1 VLLM_OMNI_H3_VAE_ENCODE_BF16=1` | lossy (latent cosine 0.9996-0.9999, ~50 dB PSNR after decode) |

The FP32 fast path differs from the checkpoint encoder because the
channels-last convolutions sum in a different order, and the fused GroupNorm
accumulates its statistics in another order (in FP32, around each group's
first value). It is bitwise repeatable run to run.

The bf16 mode runs the encode under bf16 autocast, with the conv weights cast
once per encode call. It changes the latents; validate it on your own references
before enabling it in production. Without the fast path it is ignored, with a
warning.

```bash
# Default: exact encoder fusion
vllm serve <MiniMax-H3 checkpoint> --omni --trust-remote-code ...

# Fast path, FP32
VLLM_OMNI_H3_VAE_ENCODER_FASTPATH=1 vllm serve <MiniMax-H3 checkpoint> --omni --trust-remote-code ...

# Fast path, bf16 (lossy, fastest)
VLLM_OMNI_H3_VAE_ENCODER_FASTPATH=1 VLLM_OMNI_H3_VAE_ENCODE_BF16=1 \
    vllm serve <MiniMax-H3 checkpoint> --omni --trust-remote-code ...
```

See the [MiniMax-H3 recipe](gh-file:recipes/MiniMaxAI/MiniMax-H3.md) for the
full serving command. Both fast-path variables take `1`/`true`/`on` to enable;
unset, `0`, `false` or `off` disable. `VLLM_OMNI_H3_VAE_ENCODER_FASTPATH` raises
on any other value. They are read when the VAE is built, so restart the server
to change them.

## Supported scope

Both installers check the encoder's module structure once at load. On any
mismatch the fast path falls back to the exact fusion, and the fusion to the
checkpoint encoder. Per call,
anything outside the supported envelope runs the original forward: spatial
parallel convs, conditioned norms (`zq`), `MINIMAX_H3_USE_FUSED_NORM=1` and
gradient checkpointing.

A Pika H3 Flex six-step server (`--lora-path` naming a
[Pika-Labs/Pika-H3-Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex) adapter
directory) refuses `VLLM_OMNI_H3_VAE_ENCODER_FASTPATH=1` at startup.

Weights derived by the fast path (the single-tap FP32 weights and the bf16 weight
copies) live only for one `encode_image` / `encode_video` call and are released
when it returns, so they do not stay on the device after the encoder is offloaded.

## Measured performance

Encode-only probe on one Intel Arc Pro B70 (vLLM 0.35.0 XPU image, vLLM-Omni
main `0fd1bbc2c` with these changes): `MiniMaxH3VideoVAE(encode_only=True)` with the Ref2VA `video_vae`
weights, calling `encode_image` / `encode_video`. Median of 3 runs after 1
warm-up. Peak allocated memory in brackets. The input is
`tests/assets/hunyuan/hunyuan_image_ref.png` resized to 2112x2624 (154
single-frame 256x256 tiles); the videos are a 124-frame slow pan over it.

| Workload | Checkpoint encoder | Exact fusion (default) | Fast path, FP32 | Fast path, bf16 |
| --- | --- | --- | --- | --- |
| image 2112x2624 | 7.09 s (1.04 GiB) | 6.52 s, **1.09x** (1.04 GiB) | 2.45 s, **2.9x** (4.68 GiB) | 0.61 s, **11.7x** (2.73 GiB) |
| video 124f 864x480 | 77.46 s (4.15 GiB) | 70.15 s, **1.10x** (4.15 GiB) | 66.28 s, **1.17x** (3.02 GiB) | 14.54 s, **5.3x** (2.51 GiB) |
| video 124f 1248x768 | 144.62 s (5.02 GiB) | 130.93 s, **1.10x** (5.02 GiB) | 123.82 s, **1.17x** (3.89 GiB) | 27.26 s, **5.3x** (3.38 GiB) |

The exact fusion's latents are bitwise equal to the checkpoint encoder's for all
three workloads.
Run-to-run spread is under 0.5%.

- Image encode peak memory rises because up to 39 single-frame tiles share one
  encoder call (about 0.1 GiB per extra 256x256 tile in FP32). The stack shrinks
  when less device memory is free, down to one tile per call. Video encode peak
  memory is lower than with the checkpoint encoder.
- The FP32 video encode is convolution-bound on B70, so its gain is smaller than
  the image gain; most of the bf16 gain comes from bf16 convolutions.
- These are encode-only times. The end-to-end request gain depends on how much
  of the request the reference encode takes.

## Output quality

**Latents** (fast path vs. checkpoint encoder, same input):

| Workload | FP32 fast path | bf16 fast path |
| --- | --- | --- |
| image 2112x2624 | cosine 1.000000, max abs 2.7e-3 | cosine 0.99958, max abs 0.92 |
| video 124f 864x480 | cosine 1.000000, max abs 2.1e-3 | cosine 0.99988, max abs 0.85 |
| video 124f 1248x768 | cosine 1.000000, max abs 2.8e-3 | cosine 0.99982, max abs 1.00 |

bf16 accuracy depends on the input.

**Decoded output** (VAE round trip, same B70 run): each mode encodes the
reference, then the same checkpoint decoder (fp16 autocast, as in the pipeline)
decodes the latents. Pixel metrics are on uint8 output; the
video covers all 124 frames at 864x480.

| | Image 2112x2624 | Video 124f 864x480 |
| --- | --- | --- |
| FP32 vs. checkpoint: PSNR / max abs / pixels with diff > 2 | 69.3 dB / 1 / 0% | 68.9 dB / 1 / 0% |
| bf16 vs. checkpoint: PSNR / max abs / pixels with diff > 2 | 52.0 dB / 31 / 0.95% | 50.4 dB / 38 / 1.13% |
| video PSNR vs. input: checkpoint / FP32 / bf16 | | 30.48 / 30.48 / 30.46 dB |

- FP32: the decoded output matches the checkpoint encoder to within 1/255.
- bf16: about 1% of pixels differ by more than 2/255 (about 50 dB PSNR vs. the
  checkpoint encoder), concentrated on edges and highlights. Reconstruction
  quality against the input is unchanged (30.46 dB vs. 30.48 dB).
- The I2VA / Ref2VA generation similarity test
  (`tests/e2e/accuracy/minimax_h3/test_minimax_h3_i2va_ref2va_similarity.py`)
  has not been run with the bf16 mode.

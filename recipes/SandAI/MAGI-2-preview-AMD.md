# MAGI-2 Preview on AMD Instinct

## Summary

This recipe runs [`sand-ai/MAGI-2-preview`](https://huggingface.co/sand-ai/MAGI-2-preview)
text-to-video-and-audio (T2VA) on one AMD Instinct MI325X (`gfx942`, 256 GiB)
with ordinary layerwise offload, the one-device profile of the
[L20X recipe](./MAGI-2-preview-L20X.md#one-device-layerwise-offload). The model
contract, checkpoint layout and request fields are the same as there.

On ROCm, MAGI-2 runs the Triton MoE and, on `gfx942` with AITER installed, AITER
varlen attention. No ROCm-specific setting is required. Without AITER, or on
another ROCm architecture, attention falls back to the reference
implementation; that path works but is slower.

With `MAGI2_COMPILER_BACKEND=magi`, `MAGI2_MAGI_CUDAGRAPH=FULL` captures on
`gfx942` with AITER. The reference attention fallback copies sequence bounds to
the host and cannot be captured; use `PIECEWISE` or `NONE` there. FULL uses
MagiCompiler whole-block compilation, which cannot be combined with the
layerwise offload in the command below, so this recipe runs the default
`torch` backend. FULL on ROCm was validated with the transformer step
benchmark and the MagiCompiler tests, not with an end-to-end checkpoint run.

The four-GPU 540p profiles of the L20X recipe were not run on ROCm.

## Environment

| Component | Version |
| --- | --- |
| Image | `rocm/vllm-omni:cd8e04ebe5da7bce9113536ccd406e62798ef27a` |
| vLLM | `0.35.0` |
| PyTorch | `2.13.0+rocm10.0.0` (HIP 7.15) |
| Triton | `3.8.0` |
| AITER | `0.1.28.post1` |
| Host memory | 1.2 TiB; one run uses about 370 GiB of pinned host memory |

Download the checkpoint as described in
[Prepare the checkpoint](./MAGI-2-preview-L20X.md#prepare-the-checkpoint).

## Offline generation

```bash
export HIP_VISIBLE_DEVICES=0

python examples/offline_inference/text_to_video/text_to_video.py \
  --model "$MAGI2_CKPT_ROOT" \
  --model-class-name Magi2Pipeline \
  --prompt "A red fox walks through fresh snow while wind moves the pine branches." \
  --height 256 --width 448 --num-frames 125 \
  --num-inference-steps 100 --fps 12.5 --seed 42 \
  --enable-cpu-offload --enable-layerwise-offload \
  --extra-body '{"seconds":10,"resolution":"272p"}' \
  --output magi2_272p_t2va.mp4
```

## Verify the output

```bash
ffprobe -v error \
  -show_entries stream=codec_type,width,height,avg_frame_rate,nb_frames,sample_rate,channels,duration \
  -of json magi2_272p_t2va.mp4
```

A 272p result contains 125 448x256 frames at 12.5 fps, 10.0 s, and a stereo
44.1 kHz audio track of the same duration.

## Validated output

All runs used the command above on one MI325X with checkpoint revision
`2dea51b64db47ee5b4402d36fd90829a0c58913b`, seed 42 and the default
`MAGI2_DETERMINISTIC=0`.

| Steps | Runs | End-to-end time | Peak reserved memory | Output |
| ---: | ---: | --- | --- | --- |
| 4 | 3 | 62.0–62.2 s | 49.5 GiB | 125 frames, 448x256, 12.5 fps, 10.0 s; stereo 44.1 kHz audio, 10.0 s |
| 100 | 2 | 473.7–473.9 s | 49.5 GiB | Same contract; the two runs decode to identical video |

End-to-end time includes text encoding and decoding and excludes model
loading. The 100-step output shows the prompted fox walking through snow in
front of pine branches. With the reference ROCm layers the same 4-step and
100-step runs take 146–152 s and 2705 s.

Not run on ROCm: I2VA, the four-GPU 540p profiles, online serving, Cache-DiT,
and distributed layerwise offload.

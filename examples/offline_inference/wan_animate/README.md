# Wan-Animate-2

Animate a reference image with the motion of a driving video using `Wan-AI/Wan2.2-Animate-2-14B-Diffusers`.

The pipeline prefills the driving video's KV cache once per request, then reuses it at every denoising step.

## Local CLI Usage

On a single 24 GB GPU, enable layerwise offload:

```bash
python wan_animate.py \
  --model Wan-AI/Wan2.2-Animate-2-14B-Diffusers \
  --image reference.png \
  --video driving.mp4 \
  --prompt "A person dancing" \
  --height 480 --width 832 \
  --num-frames 17 \
  --num-inference-steps 20 \
  --guidance-scale 3.0 \
  --enable-layerwise-offload \
  --output wan_animate_480p.mp4
```

Measured on one RTX 4090 using the same parameters via a single-clip `DiffusionRequestBatch` (rather than the `wan_animate.py` CLI directly): 17.10 GB peak VRAM, 184 s end to end.

## Key Arguments

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model` | *(required)* | Local path or HuggingFace ID of the Diffusers checkpoint |
| `--image` | *(required)* | Reference image whose subject is animated |
| `--video` | *(required)* | Driving video that supplies the motion |
| `--prompt` | `""` | Text prompt describing the scene |
| `--negative-prompt` | `""` | Negative prompt, used when `--guidance-scale` > 1 |
| `--height` / `--width` | `480` / `832` | Output resolution |
| `--num-frames` | `17` | Driving frames to use; should be 4k+1 |
| `--num-inference-steps` | `20` | Denoising steps |
| `--guidance-scale` | `3.0` | CFG scale; use `1.0` for the distilled checkpoint |
| `--flow-shift` | `5.0` | Scheduler flow shift |
| `--seed` | `42` | Random seed |
| `--fps` | `16` | Frames per second of the saved MP4 |
| `--enable-layerwise-offload` | `False` | Offload DiT blocks to CPU layer by layer |
| `--output` | `wan_animate_output.mp4` | Output video path |

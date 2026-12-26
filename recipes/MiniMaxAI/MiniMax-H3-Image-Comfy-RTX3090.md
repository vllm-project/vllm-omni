# MiniMax-H3-Image with ComfyUI weights on one RTX 3090

Use the 38.1 GiB [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) checkpoint for six-step generation and single-reference editing on a 24 GiB GPU. The worker memory-maps the packed weights on the CPU and transfers projections as needed. For the native BF16 checkpoint, see the [two-GPU recipe](./MiniMax-H3-Image-RTX3090.md).

## Deployment

Follow [Prepare the ComfyUI weights](./MiniMax-H3-Image-A100.md#prepare-the-comfyui-weights) to link the pruned W4A8 DiT, INT8 ConvRot encoder and FP16 VAE into `h3-comfy`. Start one worker with the default quantization and offload settings.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 vllm serve "$PWD/h3-comfy" \
  --omni --host 127.0.0.1 --port 18469 --enforce-eager
```

## Verification

Run the [generation and editing requests](./MiniMax-H3-Image-A100.md#generate-and-edit). Each edit uses the same-size generated image. The pipeline caps the reference short edge at 2048 pixels for the VAE and returns the requested output resolution.

One NVIDIA GeForce RTX 3090, 62 GiB host RAM, Ubuntu 24.04.4, NVIDIA driver 610.43.02, Python 3.12.3, PyTorch 2.14.0 and vLLM 0.35.0. The measurements used the ComfyUI adapter on vLLM-Omni base `1c0a2708e`. Each cell is one request after server warmup, including image transfer. The host RAM figure describes the test machine.

| Output | Generate | Edit |
| --- | ---: | ---: |
| 2048×2048 | 69.55 s | 95.93 s |
| 4096×4096 | 134.58 s | 169.75 s |

Both edits changed the teapot to blue. Background speckling was visible, and the 4096×4096 edit changed some details of the teapot and table.

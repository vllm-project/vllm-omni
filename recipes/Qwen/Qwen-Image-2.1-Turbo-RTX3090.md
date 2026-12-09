# Qwen-Image-2.1-Turbo on two RTX 3090 GPUs

## Summary

- Model: [`Qwen/Qwen-Image-2.1-Turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo)
- Task: Offline text-to-image generation with the checkpoint's eight-step schedule
- Hardware: Two NVIDIA GeForce RTX 3090 GPUs, 24 GiB each, connected by NVLink
- Tested workload: One 1024×1024 image in BF16 with model-level CPU offload

## Software environment

- Ubuntu 22.04.5 LTS, Python 3.12.15
- NVIDIA driver 580.65.06, PyTorch 2.14.0+cu130, CUDA 13.0
- vLLM 0.34.0, Diffusers 0.42.0, Transformers 5.22.0
- vLLM-Omni commit `c67a44d8c354a33f5cf2688bf36cb2494b426610`
- The test host had 376 GiB of system RAM for the model and offloaded weights.

1. Set up the Python environment and install the `vllm==0.34.0` CUDA 13.0 wheel.
   Follow the NVIDIA CUDA instructions under [Build wheel from source](https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/installation/gpu/#build-wheel-from-source).
2. In the cloned vLLM-Omni repository, check out the recorded commit and
   install vLLM-Omni from that checkout.

   ```bash
   git checkout --detach c67a44d8c354a33f5cf2688bf36cb2494b426610
   uv pip install -e .
   ```

Download the Turbo checkpoint to a local directory before running the example.

## Generate an image

Run the [shared text-to-image example](../../examples/offline_inference/text_to_image/text_to_image.py)
from the vLLM-Omni checkout. Set `MODEL` to the checkpoint directory and select
your two RTX 3090 GPUs in `CUDA_VISIBLE_DEVICES`.

```bash
MODEL=/path/to/Qwen-Image-2.1-Turbo
CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 \
  python examples/offline_inference/text_to_image/text_to_image.py \
    --model "$MODEL" \
    --prompt "A ceramic teapot on a wooden table" \
    --height 1024 --width 1024 --seed 42 \
    --cfg-scale 1.0 --guidance-scale 1.0 \
    --enforce-eager --enable-cpu-offload \
    --tensor-parallel-size 1 --ulysses-degree 2 \
    --output qwen_image_21_turbo_3090.png
```

Ulysses splits the denoising sequence across the two GPUs. Model-level CPU
offload alternates the text encoder and the diffusion transformer in GPU memory.
See the [sequence parallelism guide](../../docs/user_guide/diffusion/parallelism/sequence_parallel.md)
and [model-level offload guide](../../docs/user_guide/diffusion/offloader/module_offload.md).

The checkpoint supplies the eight-step schedule. The denoising progress bar
reaches `8/8`. For Turbo sampling settings, see the [shared model recipe](./Qwen-Image-2.1.md#qwen-image-21-turbo-8-step-distilled).

## Verify the output

The command writes `qwen_image_21_turbo_3090.png`. Verify that Pillow can read
the file as a 1024×1024 RGBA PNG.

```bash
python - <<'PY'
from PIL import Image

with Image.open("qwen_image_21_turbo_3090.png") as image:
    assert (image.format, image.mode, image.size) == ("PNG", "RGBA", (1024, 1024))
    image.verify()

print("Verified 1024x1024 RGBA PNG")
PY
```

## Measured latency and memory

Three launches each used a fresh Python process and the command above with seed
42. All three produced the same PNG bytes.

| Metric | Result |
| --- | ---: |
| One 1024×1024 generation after warmup, median (range) | 24.99 s (24.98–25.25 s) |
| Full command including startup, warmup, and shutdown, median (range) | 134.0 s (133.6–136.9 s) |
| Peak sampled GPU memory | 21.09 GiB on each GPU |
| Peak sampled host memory across the inference process tree | 84.05 GiB PSS |

Generation time is the example's `Total generation time`. The memory peaks
cover the full command. GPU memory is device usage from NVML. Proportional set
size (PSS) accounts for each process's share of shared host memory.

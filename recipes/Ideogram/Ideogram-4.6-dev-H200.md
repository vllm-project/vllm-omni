# Ideogram 4.6-dev on NVIDIA H200

This recipe uses the [BF16 checkpoint](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)
for text-to-image generation on one NVIDIA GPU. It requires Transformers 5.18.0
or later. Request Hugging Face access
and authenticate with `hf auth login` before serving. See the model card for
the weight license and usage terms.

## Hardware and runtime

Validated on one NVIDIA H200 NVL (141 GiB reported, 500 W power limit), driver
620.70.10, Python 3.12, PyTorch 2.14.0+cu132, vLLM 0.36.0, and Transformers
5.22.0. Use the [CUDA installation guide](../../docs/getting_started/installation/gpu/cuda.inc.md)
to set up the pinned runtime for this checkout. The [checkpoint revision](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/tree/3293483fef40536b15b2edbb9696ecb870432493)
was tested in BF16 with one GPU and no offloading.

## Offline generation

From the vLLM-Omni repository root:

```bash
python examples/offline_inference/text_to_image/text_to_image.py \
  --model ideogram-ai/Ideogram-4.6-dev \
  --enforce-eager \
  --prompt 'A small red ceramic teapot on a pale wooden table' \
  --height 512 --width 512 --num-inference-steps 12 \
  --guidance-scale 1 --seed 42 --output ideogram.png
```

## Serve locally

```bash
vllm serve ideogram-ai/Ideogram-4.6-dev --omni --dtype bfloat16 --enforce-eager --port 8091
```

```bash
curl --fail-with-body -sS http://127.0.0.1:8091/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "ideogram-ai/Ideogram-4.6-dev",
    "prompt": "A small red ceramic teapot on a pale wooden table",
    "size": "512x512",
    "num_inference_steps": 12,
    "guidance_scale": 1,
    "seed": 42,
    "response_format": "b64_json"
  }'
```

The default sampler uses 12 steps and one conditional transformer pass per
step. Explicit image dimensions must be divisible by 16. The initial pipeline
supports the BF16 text-to-image checkpoint with a guidance scale of 1.0.

## Verification

The HTTP smoke test loaded the local snapshot, rejected invalid guidance, canvas
size, and custom sigmas with HTTP 400, then returned a 512×256 RGB image with
HTTP 200. Run it against a provisioned local snapshot:

```bash
IDEOGRAM46_TEST_MODEL=/path/to/ideogram-snapshot \
  python -m pytest -o addopts= -q tests/e2e/online_serving/test_ideogram46_expansion.py
```

Offline eager generation used one image per request, Torch SDPA, seed 42, and
12 steps. Times are medians of three sequential requests after one warmup.

| Canvas | Omni latency | Omni peak reserved | Diffusers latency | Diffusers peak reserved | Mean absolute RGB error (0–255) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512×512 | 0.753 s | 33.99 GiB | 0.741 s | 34.22 GiB | 0.794 |
| 1024×1024 | 3.176 s | 37.47 GiB | 2.940 s | 37.65 GiB | 3.278 |

The reference was [Diffusers at `0fe91f0`](https://github.com/huggingface/diffusers/tree/0fe91f0368fa636e43701120873fd4270a2e0915)
on the same H200 with matching inputs. The maximum per-channel differences were
102 and 227 respectively.

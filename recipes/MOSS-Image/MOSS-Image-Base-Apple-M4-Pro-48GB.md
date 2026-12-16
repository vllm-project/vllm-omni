# MOSS-Image-Base on Apple M4 Pro (48 GB)

## Summary

- Vendor: OpenMOSS
- Model: [`OpenMOSS-Team/MOSS-Image-Base`](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)
- Task: Text-to-image
- Mode: OpenAI-compatible Images API serving (`/v1/images/generations`)
- Hardware: MacBook Pro (`Mac16,7`), Apple M4 Pro, 14 CPU cores, 20 GPU cores, 48 GB unified memory
- Configuration: One MPS device, BF16 weights, eager execution, one active request

## Software environment

The measurements below used the following environment.

| Component | Recorded version |
| --- | --- |
| OS | macOS 27.0.1, arm64 |
| Python | 3.12.13 |
| vLLM | `0.34.0+cpu`, macOS arm64 wheel |
| vLLM-Metal | `0.34.0` |
| vLLM-Omni | `0.34.0rc1+cpu`, source installation |
| PyTorch | `2.16.0.dev20261013` |
| Torchvision / Torchaudio | `0.30.0.dev20261013` / `2.11.0.dev20261013` |
| Transformers / Diffusers | `5.22.2` / `0.42.0` |

Set up vLLM-Metal and its matching PyTorch/vLLM runtime using the [Metal installation guide](https://github.com/vllm-project/vllm-metal/blob/main/docs/installation.md) and [Omni setup](https://github.com/vllm-project/vllm-metal/blob/main/docs/omni.md#setup). Install vLLM-Omni from the repository root:

```bash
VLLM_OMNI_TARGET_DEVICE=cpu uv pip install -e .
```

The `cpu` installation target selects non-CUDA dependencies. The serving backend is selected separately with `VLLM_METAL_BACKEND=mps`.

## Deployment

Activate the environment containing vLLM-Metal and vLLM-Omni, then start the server:

```bash
VLLM_METAL_BACKEND=mps \
PYTORCH_ENABLE_MPS_FALLBACK=0 \
VLLM_USE_HW_AGNOSTIC=1 \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
vllm serve OpenMOSS-Team/MOSS-Image-Base \
  --omni --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --host 127.0.0.1 --port 18092
```

The Metal platform selects PyTorch SDPA for diffusion attention. The DiT and text encoder use BF16; noise, CFG, Euler updates and VAE decoding use FP32. Keep `--enforce-eager` for this profile.

Wait for `Application startup complete`, then check the server:

```bash
curl --fail --show-error --noproxy '*' http://127.0.0.1:18092/health
```

## Request examples

Start with one 512x512 image and 10 steps. The request uses CFG 3, shift 5 and seed 0, without SLG overrides:

```bash
curl --fail --silent --show-error --noproxy '*' \
  --connect-timeout 5 --max-time 1800 \
  http://127.0.0.1:18092/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "OpenMOSS-Team/MOSS-Image-Base",
    "prompt": "A vintage travel poster for an imaginary night train. The only text is the large cream title \"MOON EXPRESS\" at the top. A red locomotive crosses a snowy viaduct under a crescent moon. Deep navy sky, bold screen-printed shapes, clear silhouettes.",
    "size": "512x512",
    "n": 1,
    "num_inference_steps": 10,
    "guidance_scale": 3.0,
    "flow_shift": 5.0,
    "seed": 0,
    "response_format": "file"
  }' \
  --output moss-image.png \
  --write-out 'HTTP %{http_code}, client E2E %{time_total}s\n'
```

Expect HTTP 200 and a 512x512 PNG. Open `moss-image.png` to inspect the result. The [model card](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) recommends 50 steps; change `num_inference_steps` to `50` for a normal run and `size` to `1024x1024` for the larger tested shape. Image dimensions must be positive multiples of 16.

## Measured latency

Measured on 2026-12-04 with the environment and exact prompt above, using `response_format="b64_json"` and `return_stage_metrics=true`. Requests ran sequentially in the listed order after startup warmup, with the pipeline profiler disabled. Each row is one run. Client E2E includes HTTP, generation and the Base64 JSON response; model loading is excluded.

| Size | Steps | Client E2E | Peak process footprint |
| --- | ---: | ---: | ---: |
| 512x512 | 10 | 44.86 s | 28.06 GiB |
| 512x512 | 50 | 214.28 s | 29.08 GiB |
| 1024x1024 | 50 | 888.14 s | 31.07 GiB |

All three requests returned HTTP 200. Their PNG images decoded at the requested dimensions and were visually inspected for the poster title, red train and crescent moon.

Peak process footprint comes from `metrics.peak_memory_mb` in the JSON response, converted from MiB to GiB. In the tested Metal environment, this is the worker process's kernel-tracked peak physical footprint, including CPU-side memory and MPS allocations. It is not a dedicated GPU VRAM measurement. The interval peak is used when the OS supports footprint reset; otherwise the value covers the process lifetime.

The host was shared with other applications. A sample during the 1024x1024 request reported 42,550.25 MiB of system swap in use; no pre-run baseline was captured, so this cannot be attributed to the request. Treat the latency values as single-run observations, not evidence of swap-free operation.

## Notes

- CPU and GPU share the same 48 GB memory pool. CPU offload does not provide a separate physical RAM pool. The tested machine has 48 GB; the minimum memory requirement was not measured.
- This profile covers single-request BF16 eager serving. Batching, SLG, quantization, offload and offline inference were not tested here. Distributed serving is unsupported by the recorded Metal Omni integration.

## References

- [MOSS-Image-Base model card](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)
- [MOSS-Image model recipe](MOSS-Image-Base.md)
- [vLLM-Metal installation](https://github.com/vllm-project/vllm-metal/blob/main/docs/installation.md)
- [Omni on Apple Silicon](https://github.com/vllm-project/vllm-metal/blob/main/docs/omni.md)
- [Image generation API](../../docs/serving/image_generation_api.md)

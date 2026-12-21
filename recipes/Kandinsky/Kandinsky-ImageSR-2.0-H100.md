# Kandinsky ImageSR 2.0 — H100

> Single-image enhancement at the original resolution and ×2 / ×4 super-resolution

## Summary

- Vendor: Kandinsky Lab ([`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0))
- Model: Kandinsky ImageSR 2.0 (`KandinskyImageSRPipeline`)
- Task: image enhancement (×1) and super-resolution (×2, ×4)
- Mode: offline (`Omni.generate`) and online serving with `/v1/images/edits` and `/v1/chat/completions`
- Hardware: 1x NVIDIA H100 80GB HBM3
- Maintainer: Community

## When to use this recipe

Use this recipe to enhance or upscale single images with the published BF16 checkpoint. A text-free
Kandinsky 5 transformer makes one flow step per 1024×1024 output tile; creativity levels 0–8 select calibrated
timesteps. The pipeline is native to vLLM-Omni, so the `kandinsky_image_sr` package is not needed.

## Supported model contract

| Task | Entrypoint | Input | Output |
| --- | --- | --- | --- |
| Enhancement and super-resolution | `Omni(model=...)`, `vllm serve <model> --omni` | one image | one image at ×1, ×2 or ×4 per side |

| Parameter | Where | Values | Default |
| --- | --- | --- | --- |
| `upscale_factor` | `extra_args` offline, request body in chat | 1, 2, 4 | 4 |
| `size` | form field of `/v1/images/edits` | `auto` (×4) or the exact ×1, ×2 or ×4 size | `auto` |
| `height`, `width` | offline and chat, both together | the exact ×1, ×2 or ×4 size of the input | — |
| `creativity` | `extra_args` offline, request body in chat | integer 0–8 | 4 |
| `one_step_t` | `extra_args` offline, request body in chat | one of the 26 baked timesteps | level 4 of the scale |
| `strength` | sampling parameter offline, form field of `/v1/images/edits` | one of the 26 baked timesteps | level 4 of the scale |
| `overlap` | `extra_args` / request body in chat | (0, 0.5] | 0.25 |
| `n` | request field | 1 | 1 |

Creativity levels map to these timesteps:

| Scale | Levels 0–8 |
| --- | --- |
| ×1 | 0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118 |
| ×2 | 0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30 |
| ×4 | 0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38 |

- The output is deterministic. The prompt, seed, steps and guidance are ignored; `/v1/images/edits` still requires a
  `prompt` field.
- Set `VLLM_OMNI_KANDINSKY_IMAGE_SR_MAX_OUTPUT_PIXELS` before startup to a positive integer pixel count
  (default `67108864`, or 8192×8192). The request validator and the pipeline each read it once at construction.
  The limit applies to the output area and the padded tile grid. The grid can always fit one 1024×1024 tile,
  even when the output limit is smaller.
  `/v1/images/edits` applies the lower of this limit and the server's `--max-generated-image-size` (7680×4320 by
  default). Chat completions apply only this model limit: vLLM-Omni does not apply `--max-generated-image-size` to
  chat requests. Requests above the limit, with `n` other than 1 or with unknown parameter values get HTTP 400.

Deployment profiles on this hardware:

| Profile | Flags | Behavior |
| --- | --- | --- |
| Default | none | regional `torch.compile` of the transformer blocks, platform attention backend (`FLASH_ATTN` on H100) |
| Exact | `--enforce-eager --diffusion-attention-config.default.backend TORCH_SDPA` | the same output as the official package run with cuDNN SDPA disabled, as vLLM does: identical 8-bit images, and identical float32 tensors up to 2048×2048 |

## References

- Model card: [`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)
- Official implementation: [`kandinskylab/kandinsky-image-sr`](https://github.com/kandinskylab/kandinsky-image-sr)
- Accuracy tests: [`tests/e2e/accuracy/kandinsky_image_sr/`](../../tests/e2e/accuracy/kandinsky_image_sr/)

## Hardware

- Accelerator model and per-device memory: NVIDIA H100 80GB HBM3
- Number of devices: 1
- Device interconnect: N/A (single device)
- Host memory: not relevant, no offload
- Qualification scope: BF16 on one GPU, offline and `vllm serve`, both profiles above

## Software environment

- OS: Ubuntu 22.04.5 LTS
- Python: 3.12.12
- Driver / runtime: driver 570.133.20 with CUDA 13.0 forward compatibility (torch 2.14.0+cu130)
- vLLM version: 0.34.0
- vLLM-Omni benchmark revision: `b5052af21` on `ec4b3cb50` (before the rebase)
- diffusers 0.42.1, transformers 5.22.2

## Weights

The pipeline reads `model_index.json`, `transformer/` and `vae/`. Download only these files:

```bash
hf download kandinskylab/Kandinsky-ImageSR-2.0 --include model_index.json --include "transformer/*" \
  --include "vae/*" --local-dir Kandinsky-ImageSR-2.0
```

## Command

```bash
vllm serve ./Kandinsky-ImageSR-2.0 --omni --host 127.0.0.1 --port 8000 --served-model-name kandinsky-imagesr
```

Add `--enforce-eager --diffusion-attention-config.default.backend TORCH_SDPA` for the exact profile.

Offline:

```python
from PIL import Image
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

omni = Omni(model="./Kandinsky-ImageSR-2.0")
try:
    outputs = omni.generate(
        {"prompt": "", "multi_modal_data": {"image": Image.open("small_300x200.png")}},
        OmniDiffusionSamplingParams(extra_args={"upscale_factor": 4, "creativity": 4}),
    )
    image = outputs[0].images[0]
    image.save("small_300x200_x4.png")
    print(image.size)  # (1200, 800)
finally:
    omni.close()
```

## Verification

With the server above running, upscale a 300×200 image ×4 and ×2 through `/v1/images/edits`:

```bash
curl -s http://127.0.0.1:8000/v1/images/edits -F model=kandinsky-imagesr -F prompt=upscale \
  -F image=@small_300x200.png -F size=auto \
  | python3 -c "import base64, io, json, sys; from PIL import Image; d = json.load(sys.stdin)['data'][0]['b64_json']; print(Image.open(io.BytesIO(base64.b64decode(d))).size)"
# (1200, 800)
curl -s http://127.0.0.1:8000/v1/images/edits -F model=kandinsky-imagesr -F prompt=upscale \
  -F image=@small_300x200.png -F size=600x400 \
  | python3 -c "import base64, io, json, sys; from PIL import Image; d = json.load(sys.stdin)['data'][0]['b64_json']; print(Image.open(io.BytesIO(base64.b64decode(d))).size)"
# (600, 400)
```

Chat completions take the scale and creativity in the request body:

```python
import base64
import io

import requests
from PIL import Image

with open("small_300x200.png", "rb") as handle:
    url = "data:image/png;base64," + base64.b64encode(handle.read()).decode()
response = requests.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    json={
        "model": "kandinsky-imagesr",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "upscale"}, {"type": "image_url", "image_url": {"url": url}}],
            }
        ],
        "upscale_factor": 2,
        "creativity": 4,
    },
    timeout=600,
)
content = response.json()["choices"][0]["message"]["content"]
image_url = next(part["image_url"]["url"] for part in content if part["type"] == "image_url")
print(Image.open(io.BytesIO(base64.b64decode(image_url.split(",", 1)[1]))).size)  # (600, 400)
```

An output above the server limit is rejected before inference:

```bash
curl -s -w '\nHTTP %{http_code}\n' http://127.0.0.1:8000/v1/images/edits -F model=kandinsky-imagesr \
  -F prompt=upscale -F image=@large_2048x1536.png -F size=auto
# 8192x6144 exceeds the default --max-generated-image-size of 7680x4320: HTTP 400
```

## Notes

- On one H100, the measured NVML peak above idle was 13,523 MiB for both 1024×1024 and 7680×4320 outputs in both
  profiles. The 7680×4320 run took about 19 s in the exact profile and 14 s in the default profile.
- Allow for larger buffers as output size grows. While tiles run one at a time, the float32 RGB accumulator and
  weight map use 16 bytes per padded output pixel. After the last tile, the blended RGB result brings the three
  buffers to 28 bytes per padded pixel (about 0.87 GiB at 7680×4320 and 1.75 GiB at 8192×8192). This figure
  excludes temporary tensors and model memory.
- Key flags: `--enforce-eager --diffusion-attention-config.default.backend TORCH_SDPA` for outputs identical to the
  official package; `--max-generated-image-size` for larger ×4 outputs through `/v1/images/edits`.
- Known limitations:
    - one image per request; tiles are processed sequentially;
    - the pre-process converts embedded ICC profiles to sRGB and applies EXIF orientation, but the shared request
      serializer passes only pixels and mode between processes, so with several replicas or a multi-stage deploy
      these are lost; offline use and single-replica `vllm serve` keep them;
    - `/v1/images/edits` has no `creativity` field: use `strength` with a timestep from the table above, or chat
      completions, which take `creativity` but not `strength`;
    - launching by Hub ID (`Omni(model="kandinskylab/Kandinsky-ImageSR-2.0")`) works, but the shared snapshot download
      also fetches the repository's assets (about 32 MB: a promo video and images); the command under Weights
      downloads only the files the pipeline reads.

## Supported features

| Feature | Status |
| --- | --- |
| [TeaCache, Cache-DiT](../../docs/user_guide/diffusion_features.md) | ❌ one flow step per tile, nothing to cache |
| [Step execution](../../docs/user_guide/diffusion/execution_modes.md) | ❌ |
| Regional `torch.compile` | ✅ default profile |
| Tensor parallel, FP8, VAE patch parallel | ❓ wired through the shared layers, not verified |
| Sequence parallel, CFG parallel, pipeline parallel, HSDP, layerwise offload | ❌ |

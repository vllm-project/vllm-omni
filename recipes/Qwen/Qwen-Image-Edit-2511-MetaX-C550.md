# Qwen-Image-Edit-2511 — MetaX C550

> Text-guided single-image and multi-image editing on a single MetaX C550 64 GiB GPU

## Summary

- Vendor: Qwen
- Model: [`Qwen/Qwen-Image-Edit-2511`](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
- Task: Text-guided single-image and multi-image editing (1 to 3 reference images)
- Mode: Online serving (`vllm serve --omni`) and offline inference (`Omni`)
- Hardware: 1x MetaX C550 (64 GiB VRAM)
- Maintainer: Community

## When to use this recipe

Use this recipe to deploy `Qwen/Qwen-Image-Edit-2511` (`QwenImageEditPlusPipeline`, 60-layer DiT with `zero_cond_t=true`, 24 attention heads × 128 head dim per [`transformer/config.json`](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/blob/main/transformer/config.json)) on a single MetaX C550 64 GiB GPU using unmodified upstream vLLM-Omni `v0.32.0` source with the MetaX plugins (`vllm-metax` and `vllm-omni-metax`) enabled.

Two offline single-image memory profiles were compared on the same card (single observation per profile, 1024×1024, 50 steps, `true_cfg_scale=4.0`, `negative_prompt=" "`, Cache-DiT disabled):

| Offline profile (1-image) | Offload flag | Peak VRAM (device-wide) | Warm latency (single run) | Recommendation |
| --- | --- | ---: | ---: | --- |
| Full GPU resident | none | 62,587.2 MiB (61.12 GiB) | 147.99 s | Lowest offline latency; 2.88 GiB headroom vs 65,536 MiB total |
| Model-level CPU offload | `--enable-cpu-offload` | 47,042.7 MiB (45.94 GiB) | 150.36 s | Recommended default; saves 15.18 GiB VRAM (+2.37 s / +1.6% offline warm) |

## Supported model contract

| Field | Qualified scope on 1x MetaX C550 |
| --- | --- |
| Entrypoints | Online `/v1/chat/completions` via `vllm serve --omni`; offline `examples/offline_inference/image_to_image/image_edit.py` and Python `Omni` API |
| Input modalities | Text prompt + 1, 2, or 3 RGB PNG images (`vllm-omni` `v0.32.0` caps inputs at 4 images; 4-image inputs were not qualified here, and >4 images are rejected) |
| Tested output geometry | 1024×1024 RGB PNG (`width=1024`, `height=1024`) |
| Tested denoising settings | `true_cfg_scale=4.0`, `guidance_scale=1.0`, `negative_prompt=" "`, `seed=42`, Cache-DiT disabled |
| Execution mode | `--enforce-eager` (BF16 weights, unmodified upstream `v0.32.0` with MetaX plugins enabled) |

Exact qualified workload matrix on 1x MetaX C550:

| Mode | CPU offload | Input images | Denoising steps |
| --- | --- | --- | ---: |
| Offline (`Omni`) | Disabled | 1–2 | 50 |
| Offline (`Omni`) | Enabled (`--enable-cpu-offload`) | 1–3 | 50 |
| Online (`vllm serve --omni`) | Enabled (`--enable-cpu-offload`) | 1 | 50 |
| Online (`vllm serve --omni`) | Enabled (`--enable-cpu-offload`) | 2 | 20 |

Other output resolutions or aspect ratios, 4-image inputs, online 3-image serving, online serving without CPU offload, Cache-DiT / TeaCache, `torch.compile`, multi-GPU parallelism, and `/v1/images/edits` multipart form uploads were not qualified in this recipe.

## References

- Upstream model card and config: <https://huggingface.co/Qwen/Qwen-Image-Edit-2511>, [`transformer/config.json`](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/blob/main/transformer/config.json)
- H200 base-model recipe: [`Qwen-Image-Edit.md`](./Qwen-Image-Edit.md)
- MetaX Omni plugin and installation docs: <https://github.com/MetaX-MACA/vllm-omni-metax>
- MetaX vLLM backend plugin: <https://github.com/MetaX-MACA/vLLM-metax>
- Related offline example: [`examples/offline_inference/image_to_image/image_edit.py`](../../examples/offline_inference/image_to_image/image_edit.py)
- Related online serving guide: [`examples/online_serving/image_to_image/README.md`](../../examples/online_serving/image_to_image/README.md)
- Related issue or discussion: None (community qualification recipe)

## Hardware

- Accelerator model and per-device memory: 1x MetaX C550, 65,536 MiB (64.00 GiB) total VRAM reported by `mx-smi` (65,120 MiB visible to PyTorch `torch.cuda.get_device_properties(0)`, 104 SMs, 8 MiB L2 cache, 450 W power cap)
- Number of devices: 1 (single-card qualification)
- Device interconnect: PCIe (no multi-GPU communication tested)
- Host memory: 256 GiB system RAM, 16 GiB `/dev/shm` (sampled summed parent+worker process RSS peak: 15.46 GiB without offload, 17.55 GiB with `--enable-cpu-offload`)
- Storage: 196 GiB writable workspace volume mounted at `/data` (checkpoint requires 57.72 GB / 53.76 GiB on disk: ~40.9 GB transformer, ~16.6 GB text encoder, ~254 MB VAE)
- Qualification scope: single-card, concurrency 1, sequential requests

## Software environment

This recipe is qualified on the pinned **`0.32.0`** release train required by `vllm-omni-metax` (`pyproject.toml` pins `vllm-omni==0.32.0` and `vllm_metax==0.32.0`). Per [`recipes/README.md`](../README.md), upstream `vllm-omni` `main` targets vLLM `0.34.0`; these measurements record the pinned `0.32.0` MetaX runtime and do not establish acceptance on `0.34.0` / `main`.

| Component | Verified version |
| --- | --- |
| OS / Kernel | Ubuntu 24.04.1 LTS (Linux 5.15.0-119-generic, x86_64) |
| Python | 3.12.11 |
| MX-SMI / KMD driver | 3.100.1 (BIOS 1.38.5.0) |
| MACA SDK | 3.10.2.6 (`/opt/maca -> /opt/maca-3.10.2`) |
| PyTorch / Triton (vendor base image) | `2.10.0+metax3.10.2.6` / `3.6.0+metax3.10.2.6torch2.10` |
| MetaX operator packages | `mcoplib 0.4.13+g7419a0a.maca3.9.0.31.torch2.10` (passes `>=3.7.0` runtime check on MACA 3.10.2.6), `flash_attn 2.6.3+metax3.10.2.6torch2.10`, `flash_attn_3 3.0.0+metax3.10.2.6torch2.10` |
| vLLM | Source tag `v0.32.0`, installed as `0.32.0+empty` (`VLLM_TARGET_DEVICE=empty`) |
| vLLM-MetaX | Commit `0962c873` (`v0.32.0-dev`), installed as `0.32.0+maca3.10.2.6.torch2.10.0` (`USE_PRECOMPILED_KERNEL=1`) |
| vLLM-Omni | Source tag `v0.32.0` (`5917730a4`), installed as `0.32.0+cpu` (`VLLM_OMNI_TARGET_DEVICE=cpu`) |
| vLLM-Omni-MetaX | Commit `c5cf4ba`, installed as `0.32.0+gc5cf4b` |
| Transformers / Diffusers / Accelerate / Cache-DiT | `5.19.0` / `0.40.0` / `1.12.0` / `1.5.0` |

Note: The `+cpu` suffix on `vllm-omni` selects portable Python dependencies during installation and does not indicate CPU execution; GPU execution is provided by the MetaX PyTorch runtime and `vllm-omni-metax`.

### Prerequisites and environment setup

Prerequisites: a MetaX MACA 3.10.2.6 Python 3.12 container with vendor `torch 2.10.0+metax*`, `triton 3.6.0+metax*`, `mcoplib` (matching `torch 2.10` / `cp312`), `git`, `wget`, `python3`, `pillow`, a downloader (`hf` or `modelscope`), and at least 60 GB of free writable space under `/data`.

Create an isolated virtual environment that inherits the vendor PyTorch/Triton/mcoplib packages, write a constraints file pinning the installed MetaX wheels, and install the aligned `0.32.0` stack in order:

```bash
export WORK_DIR=/data/work
export MODEL_DIR=/data/models/Qwen-Image-Edit-2511
export ASSETS_DIR=/data/test_assets
mkdir -p "${WORK_DIR}" "${ASSETS_DIR}"
cd "${WORK_DIR}"

export MACA_PATH=/opt/maca
export CUCC_PATH=/opt/maca/tools/cu-bridge
export CUDA_PATH=${HOME}/cu-bridge/CUDA_DIR
export CUCC_CMAKE_ENTRY=2
export LD_LIBRARY_PATH=${MACA_PATH}/lib:${MACA_PATH}/ompi/lib:${MACA_PATH}/ucx/lib:${MACA_PATH}/mxgpu_llvm/lib:/opt/mxdriver/lib:${LD_LIBRARY_PATH}
export PATH=${MACA_PATH}/mxgpu_llvm/bin:${MACA_PATH}/bin:${CUCC_PATH}/tools:${CUCC_PATH}/bin:${PATH}

python3 -m venv --system-site-packages /data/venv-v032
source /data/venv-v032/bin/activate

# Pin vendor MetaX torch/triton wheels so pip never replaces them
cat << 'EOF' > "${WORK_DIR}/constraints.txt"
torch==2.10.0+metax3.10.2.6
triton==3.6.0+metax3.10.2.6torch2.10
torchvision==0.25.0+metax3.10.2.6torch2.10
torchaudio==2.4.1+metax3.10.2.6torch2.10
EOF

pip install 'setuptools>=78.1.1,<81' 'setuptools-scm>=8' setuptools-rust wheel cmake ninja packaging jinja2

# 1. Install vLLM v0.32.0 (empty device target; MetaX backend comes from vllm-metax)
git clone --depth 1 --branch v0.32.0 https://github.com/vllm-project/vllm.git
VLLM_TARGET_DEVICE=empty pip install --no-build-isolation -c "${WORK_DIR}/constraints.txt" -e "${WORK_DIR}/vllm"

# 2. Install vLLM-MetaX at pinned commit 0962c873 (reusing precompiled kernels from mcoplib)
git clone --branch v0.32.0-dev https://github.com/MetaX-MACA/vLLM-metax.git
git -C "${WORK_DIR}/vLLM-metax" checkout 0962c873
USE_PRECOMPILED_KERNEL=1 pip install --no-deps --no-build-isolation -e "${WORK_DIR}/vLLM-metax"

# 3. Install vLLM-Omni v0.32.0 and vllm-omni-metax at pinned commit c5cf4ba
git clone --depth 1 --branch v0.32.0 https://github.com/vllm-project/vllm-omni.git
VLLM_OMNI_TARGET_DEVICE=cpu pip install --no-build-isolation -c "${WORK_DIR}/constraints.txt" -e "${WORK_DIR}/vllm-omni"

git clone https://github.com/MetaX-MACA/vllm-omni-metax.git
git -C "${WORK_DIR}/vllm-omni-metax" checkout c5cf4ba
pip install --no-deps --no-build-isolation -e "${WORK_DIR}/vllm-omni-metax"
```

Download the checkpoint (qualification used the 36-file ModelScope `Qwen/Qwen-Image-Edit-2511@master` snapshot totaling 57,720,465,119 bytes across the 36 manifest files, ~57.72 GB / 53.76 GiB):

```bash
# Via ModelScope (used in this qualification):
modelscope download --model Qwen/Qwen-Image-Edit-2511 --local_dir "${MODEL_DIR}"
# Or via Hugging Face:
# hf download Qwen/Qwen-Image-Edit-2511 --local-dir "${MODEL_DIR}"
```

### Prepare shared test images

Download the public mascot image and generate the deterministic 512×512 secondary reference images used in the 2-image and 3-image runs:

```bash
wget -O "${ASSETS_DIR}/qwen-bear.png" \
  https://vllm-public-assets.s3.us-west-2.amazonaws.com/omni-assets/qwen-bear.png

python3 - << 'PY'
import os
from PIL import Image, ImageDraw

assets_dir = os.environ.get("ASSETS_DIR", "/data/test_assets")

# Reference image 2: 512x512 red wizard hat with gold band and star
img2 = Image.new("RGB", (512, 512), (255, 255, 255))
d2 = ImageDraw.Draw(img2)
d2.ellipse([60, 340, 452, 430], fill=(210, 30, 40), outline=(40, 10, 10), width=8)
d2.polygon([(256, 60), (110, 380), (402, 380)], fill=(220, 35, 45), outline=(40, 10, 10), width=8)
d2.rectangle([135, 345, 377, 378], fill=(250, 200, 30), outline=(40, 10, 10), width=5)
d2.polygon(
    [(256, 175), (272, 220), (320, 220), (282, 248), (296, 292),
     (256, 265), (216, 292), (230, 248), (192, 220), (240, 220)],
    fill=(255, 215, 40), outline=(40, 10, 10), width=4,
)
img2.save(os.path.join(assets_dir, "red-wizard-hat.png"))

# Reference image 3: 512x512 starry night sky with crescent moon and green hills
img3 = Image.new("RGB", (512, 512), (20, 32, 72))
d3 = ImageDraw.Draw(img3)
d3.ellipse([330, 50, 440, 160], fill=(255, 240, 170))
d3.ellipse([360, 40, 465, 145], fill=(20, 32, 72))
for cx, cy, r in [(90, 80, 10), (180, 120, 8), (260, 70, 12), (120, 200, 7), (430, 220, 9), (300, 180, 6)]:
    d3.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 245, 190))
d3.ellipse([-80, 320, 360, 560], fill=(34, 110, 60))
d3.ellipse([180, 340, 620, 580], fill=(24, 88, 48))
d3.rectangle([235, 330, 275, 385], fill=(255, 200, 80), outline=(80, 50, 20), width=5)
d3.polygon([(225, 330), (255, 305), (285, 330)], fill=(90, 55, 25))
img3.save(os.path.join(assets_dir, "starry-hill.png"))
PY
```

## Command

### Online serving (qualified profile, with CPU offload)

```bash
CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0 \
vllm serve "${MODEL_DIR}" --omni \
  --served-model-name Qwen/Qwen-Image-Edit-2511 \
  --host 0.0.0.0 \
  --port 8092 \
  --enable-cpu-offload \
  --enforce-eager
```

Wait until the server log prints `Application startup complete.` (or `GET http://127.0.0.1:8092/health` returns HTTP `200`, ~62 s on the tested host), then run the online verification script below from a second terminal. Stop the server (`Ctrl+C`) before running standalone offline inference on the same single card so GPU memory is released.

### Offline CLI (single-image and multi-image)

Run from the `vllm-omni` checkout directory (`cd "${WORK_DIR}/vllm-omni"`). Include `--negative-prompt " "` so true CFG (`--cfg-scale 4.0`) stays enabled (omitting `--negative-prompt` silently disables true CFG in `QwenImageEditPlusPipeline`).

Single-image edit (add `--enable-cpu-offload` to match the 45.94 GiB peak-VRAM profile, or omit it for the 61.12 GiB full-GPU profile):

```bash
cd "${WORK_DIR}/vllm-omni"

python examples/offline_inference/image_to_image/image_edit.py \
  --model "${MODEL_DIR}" \
  --image "${ASSETS_DIR}/qwen-bear.png" \
  --prompt "Add a white art board written with colorful text vLLM-Omni on grassland. Add a paintbrush in the bear hands. Position the bear standing in front of the art board as if painting" \
  --negative-prompt " " \
  --output output_1img.png \
  --width 1024 \
  --height 1024 \
  --num-inference-steps 50 \
  --cfg-scale 4.0 \
  --guidance-scale 1.0 \
  --seed 42 \
  --enable-cpu-offload \
  --enforce-eager
```

2-image edit (also qualified without `--enable-cpu-offload`):

```bash
python examples/offline_inference/image_to_image/image_edit.py \
  --model "${MODEL_DIR}" \
  --image "${ASSETS_DIR}/qwen-bear.png" "${ASSETS_DIR}/red-wizard-hat.png" \
  --prompt "Put the red wizard hat with the gold star from the second image onto the bear mascot from the first image while keeping the Qwen T-shirt unchanged" \
  --negative-prompt " " \
  --output output_2img.png \
  --width 1024 \
  --height 1024 \
  --num-inference-steps 50 \
  --cfg-scale 4.0 \
  --guidance-scale 1.0 \
  --seed 42 \
  --enable-cpu-offload \
  --enforce-eager
```

3-image edit (qualified with `--enable-cpu-offload`):

```bash
python examples/offline_inference/image_to_image/image_edit.py \
  --model "${MODEL_DIR}" \
  --image "${ASSETS_DIR}/qwen-bear.png" "${ASSETS_DIR}/red-wizard-hat.png" "${ASSETS_DIR}/starry-hill.png" \
  --prompt "Place the bear mascot from the first image wearing the red wizard hat from the second image standing on the starry night hills from the third image, keeping the Qwen T-shirt intact" \
  --negative-prompt " " \
  --output output_3img.png \
  --width 1024 \
  --height 1024 \
  --num-inference-steps 50 \
  --cfg-scale 4.0 \
  --guidance-scale 1.0 \
  --seed 42 \
  --enable-cpu-offload \
  --enforce-eager
```

## Verification

### Online single-image and 2-image edit verification

Use Python rather than passing Base64 PNG strings as shell arguments (the Base64 payload for `qwen-bear.png` is 229 KB, which exceeds Linux's 128 KiB `MAX_ARG_STRLEN` limit for `jq --arg` / `curl -d`). The script below checks HTTP status, verifies the decoded PNG with Pillow, and runs both the 50-step single-image and 20-step 2-image online workloads:

```bash
python3 - << 'PY'
import base64
import json
import os
import time
import urllib.request
from PIL import Image

assets_dir = os.environ.get("ASSETS_DIR", "/data/test_assets")
url = "http://127.0.0.1:8092/v1/chat/completions"

def run_edit(image_names, prompt, out_path, steps):
    content = [{"type": "text", "text": prompt}]
    for name in image_names:
        with open(os.path.join(assets_dir, name), "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    payload = {
        "model": "Qwen/Qwen-Image-Edit-2511",
        "messages": [{"role": "user", "content": content}],
        "extra_body": {
            "height": 1024,
            "width": 1024,
            "num_inference_steps": steps,
            "true_cfg_scale": 4.0,
            "guidance_scale": 1.0,
            "negative_prompt": " ",
            "seed": 42,
        },
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        assert resp.status == 200, f"HTTP {resp.status}"
        body = json.loads(resp.read().decode())
    dt = time.perf_counter() - t0
    img_url = body["choices"][0]["message"]["content"][0]["image_url"]["url"]
    _, b64_data = img_url.split(",", 1)
    with open(out_path, "wb") as f:
        f.write(base64.b64decode(b64_data))
    with Image.open(out_path) as im:
        assert im.format == "PNG", f"Unexpected format: {im.format}"
        assert im.size == (1024, 1024), f"Unexpected size: {im.size}"
        assert im.mode == "RGB", f"Unexpected mode: {im.mode}"
        im.verify()
    print(f"OK {out_path}: 1024x1024 RGB PNG in {dt:.2f}s ({steps} steps)")

# 1-image edit (50 steps)
run_edit(
    ["qwen-bear.png"],
    "Add a white art board written with colorful text vLLM-Omni on grassland. Add a paintbrush in the bear hands. Position the bear standing in front of the art board as if painting",
    "online_1img.png",
    steps=50,
)
# 2-image edit (20 steps)
run_edit(
    ["qwen-bear.png", "red-wizard-hat.png"],
    "Put the red wizard hat with the gold star from the second image onto the bear mascot from the first image while keeping the Qwen T-shirt unchanged",
    "online_2img.png",
    steps=20,
)
PY
```

### Benchmark methodology

- **Scope**: All numbers below are single observations per configuration on unmodified upstream `v0.32.0` with MetaX plugins enabled, 1024×1024 RGB output, `true_cfg_scale=4.0`, `guidance_scale=1.0`, `negative_prompt=" "`, `seed=42`, `--enforce-eager`, and Cache-DiT disabled.
- **Cold vs. warm timing**: Offline benchmarks reused a single Python `Omni(...)` engine instance across consecutive `omni.generate()` calls (`Cold` = first call after model load; `Warm` = second identical call on the same engine; note that invoking `image_edit.py` repeatedly starts a fresh process each time rather than measuring warm reuse). Online benchmarks measured client-side HTTP round-trip time around `POST /v1/chat/completions` on one long-lived server: the 1-image workload ran first (`Cold` = first request after startup; `Warm` = second identical request), followed sequentially by the 2-image 20-step request on the already-warmed server (functional verification; fresh-server cold 2-image latency was not separately measured). End-to-end latency uses `time.perf_counter()` and excludes model load while including prompt/image preprocessing, text encoding, denoising, and VAE decode. Per-step time is taken from the denoising progress bar.
- **Memory semantics**: VRAM is device-wide memory sampled every 200–250 ms via `pymxsml` (`nvmlDeviceGetMemoryInfo`, matching `mx-smi --show-memory`) and **includes** the 860.7 MiB idle driver baseline; `Static VRAM` is sampled after model load before the first request. `Peak summed RSS` sums `psutil` RSS across the parent process and child workers (which may double-count shared pages).

### Measured results on 1x MetaX C550

#### Offline inference (`Omni`, reusable engine)

| Workload | Offload | Steps | Static VRAM | Peak VRAM | Peak summed RSS | Cold latency | Warm latency | Step time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1-image edit | none | 50 | 61,811.2 MiB (60.36 GiB) | 62,587.2 MiB (61.12 GiB) | 15.46 GiB | 148.82 s | 147.99 s | 2.92 s/step |
| 1-image edit | `--enable-cpu-offload` | 50 | 43,055.7 MiB (42.05 GiB) | 47,042.7 MiB (45.94 GiB) | 17.55 GiB | 158.02 s | 150.36 s | 2.95 s/step |
| 2-image edit | none | 50 | 61,811.2 MiB (60.36 GiB) | 62,597.2 MiB (61.13 GiB) | 15.45 GiB | 245.96 s | not measured | 4.88 s/step |
| 2-image edit | `--enable-cpu-offload` | 50 | 43,055.7 MiB (42.05 GiB) | 47,414.7 MiB (46.30 GiB) | 17.54 GiB | 255.33 s | not measured | 4.92 s/step |
| 3-image edit | `--enable-cpu-offload` | 50 | 43,055.7 MiB (42.05 GiB) | 47,264.7 MiB (46.16 GiB) | 17.55 GiB | 369.58 s | not measured | 7.19 s/step |

#### Online serving (`vllm serve --omni --enable-cpu-offload --enforce-eager`)

Server startup time: `62.05 s`; static VRAM: `43,055.7 MiB` (42.05 GiB).

| Workload | Steps | Cold latency | Warm-server latency | Peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| 1-image edit (`/v1/chat/completions`) | 50 | 157.24 s | 150.75 s | 47,042.7 MiB (45.94 GiB) |
| 2-image edit (`/v1/chat/completions`) | 20 | not measured | 101.99 s | 47,458.7 MiB (46.35 GiB) |

#### Output verification checklist

All generated 1024×1024 PNGs were inspected against concrete element-level criteria:

- **1-image edit**: Original bear mascot identity, white T-shirt, and purple `Qwen` logo/text are preserved; green grassland background, wooden easel with white board and colorful text, paintbrush in paw, and paint palette are added.
- **2-image edit**: Original bear mascot and `Qwen` T-shirt from image 1 are preserved; the red wizard hat with gold band and gold star from image 2 is placed on the bear's head.
- **3-image edit**: Bear mascot and `Qwen` T-shirt from image 1 wear the red wizard hat with gold band/star from image 2 while standing on the dark-blue starry sky, crescent moon, and green hill background from image 3.

## Notes

- **Memory usage**: All three model components (57.72 GB / 53.76 GiB BF16 weights on disk) fit on a single 64 GiB MetaX C550 without offload, reaching 62,587.2 MiB (61.12 GiB) peak VRAM for 1-image and 62,597.2 MiB (61.13 GiB) for 2-image editing (leaving ~2.88 GiB against the 65,536 MiB total reported by `mx-smi`). In offline single-image testing, enabling `--enable-cpu-offload` lowered peak VRAM by 15,544.5 MiB (15.18 GiB, -24.8%) to 47,042.7 MiB (45.94 GiB) while adding 2.37 s (+1.6%) to warm latency and ~2.09 GiB to peak summed RSS.
- **Key flags**: Pass `--enforce-eager` on MACA, and pass `--negative-prompt " "` whenever `true_cfg_scale > 1.0`.
- **Cache-DiT**: The upstream `examples/offline_inference/image_to_image/run_qwen_image_edit_2511.sh` enables `--cache-backend cache_dit` by default; all measurements above disable caching so they reflect uncached denoising (50 steps for all offline runs and online 1-image; 20 steps for online 2-image).
- **Known limitations**: In unmodified upstream `v0.32.0`, the fused Select01 modulation Triton kernel is gated on CUDA and falls back to the native PyTorch modulation path on MACA.

## Supported features

| Feature | Status on 1x MetaX C550 | Guide |
| --- | --- | --- |
| Single-image editing | Qualified offline (no offload and `--enable-cpu-offload`, 50 steps) and online (`/v1/chat/completions` with `--enable-cpu-offload`, 50 steps) | [`examples/online_serving/image_to_image/README.md`](../../examples/online_serving/image_to_image/README.md) |
| Multi-image editing (2–3 inputs) | Qualified offline (2 inputs without offload, 2–3 inputs with `--enable-cpu-offload`, 50 steps) and online (2 inputs with `--enable-cpu-offload`, 20 steps); 3-image online and 4-image inputs not qualified | [`docs/user_guide/examples/offline_inference/image_to_image.md`](../../docs/user_guide/examples/offline_inference/image_to_image.md) |
| Model-level CPU offload (`--enable-cpu-offload`) | Qualified (15.18 GiB peak VRAM reduction in offline 1-image comparison) | [`docs/user_guide/diffusion/cpu_offload.md`](../../docs/user_guide/diffusion/cpu_offload.md) |
| Cache-DiT / TeaCache | Not qualified in this recipe | [`cache_dit.md`](../../docs/user_guide/diffusion/cache_acceleration/cache_dit.md) · [`teacache.md`](../../docs/user_guide/diffusion/cache_acceleration/teacache.md) |
| `torch.compile` (non-eager mode) | Not qualified in this recipe (`--enforce-eager` used) | [`docs/user_guide/diffusion/execution_modes.md`](../../docs/user_guide/diffusion/execution_modes.md) |
| `/v1/images/edits` multipart endpoint | Not qualified in this recipe (`/v1/chat/completions` verified) | [`docs/serving/image_edit_api.md`](../../docs/serving/image_edit_api.md) |
| Multi-GPU parallelism (TP / SP / CFG-Parallel / HSDP) | Not qualified; single-card recipe | [`docs/user_guide/diffusion/parallelism/overview.md`](../../docs/user_guide/diffusion/parallelism/overview.md) |

# GPU

vLLM-Omni is a Python library that supports the following GPU variants. The library itself mainly contains python implementations for framework and models.

## Requirements

- OS: Linux
- Python: 3.12

!!! note
    vLLM-Omni is currently not natively supported on Windows.

=== "NVIDIA CUDA"

    --8<-- "docs/getting_started/installation/gpu/cuda.inc.md:requirements"

=== "AMD ROCm"

    --8<-- "docs/getting_started/installation/gpu/rocm.inc.md:requirements"

=== "Intel XPU"

    --8<-- "docs/getting_started/installation/gpu/xpu.inc.md:requirements"

=== "MThreads MUSA"

    --8<-- "docs/getting_started/installation/gpu/musa.inc.md:requirements"

## Set up using Python

### Create a new Python environment

--8<-- "docs/getting_started/installation/python_env_setup.inc.md"

### Pre-built wheels

Note: Pre-built wheels are currently available for vLLM-Omni 0.11.0rc1, 0.12.0rc1, 0.14.0rc1, 0.14.0, 0.16.0, 0.18.0, 0.20.0, 0.21.0, 0.22.0, 0.23.0, 0.24.0, 0.25.0, 0.26.0, 0.28.0, 0.30.0, 0.32.0, 0.34.0, and 0.36.0. Availability depends on the platform. If you need a newer unreleased revision, please [build from source](https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/installation/gpu/#build-wheel-from-source).

=== "NVIDIA CUDA"

    --8<-- "docs/getting_started/installation/gpu/cuda.inc.md:pre-built-wheels"

=== "AMD ROCm"

    --8<-- "docs/getting_started/installation/gpu/rocm.inc.md:pre-built-wheels"

=== "Intel XPU"

    --8<-- "docs/getting_started/installation/gpu/xpu.inc.md:pre-built-wheels"

=== "MThreads MUSA"

    --8<-- "docs/getting_started/installation/gpu/musa.inc.md:pre-built-wheels"

<a id="build-from-source"></a>

### Build wheel from source

=== "NVIDIA CUDA"

    --8<-- "docs/getting_started/installation/gpu/cuda.inc.md:build-wheel-from-source"

=== "AMD ROCm"

    --8<-- "docs/getting_started/installation/gpu/rocm.inc.md:build-wheel-from-source"

=== "Intel XPU"

    --8<-- "docs/getting_started/installation/gpu/xpu.inc.md:build-wheel-from-source"

=== "MThreads MUSA"

    --8<-- "docs/getting_started/installation/gpu/musa.inc.md:build-wheel-from-source"

## Set up using Docker

### Pre-built images

=== "NVIDIA CUDA"

    --8<-- "docs/getting_started/installation/gpu/cuda.inc.md:pre-built-images"

=== "AMD ROCm"

    --8<-- "docs/getting_started/installation/gpu/rocm.inc.md:pre-built-images"

=== "Intel XPU"

    --8<-- "docs/getting_started/installation/gpu/xpu.inc.md:pre-built-images"

=== "MThreads MUSA"

    --8<-- "docs/getting_started/installation/gpu/musa.inc.md:pre-built-images"

### Build your own docker image

=== "NVIDIA CUDA"

    --8<-- "docs/getting_started/installation/gpu/cuda.inc.md:build-docker"

=== "AMD ROCm"

    --8<-- "docs/getting_started/installation/gpu/rocm.inc.md:build-docker"

=== "Intel XPU"

    --8<-- "docs/getting_started/installation/gpu/xpu.inc.md:build-docker"

=== "MThreads MUSA"

    --8<-- "docs/getting_started/installation/gpu/musa.inc.md:build-docker"

## Troubleshoot Hygon BW1000 startup and verify image generation

If Omni fails before the first image request, check device discovery and
HIP library loading before debugging the model. On the tested BW1000,
the vendor HCU adapter provided vLLM's `HcuPlatform` and Omni selected
`RocmOmniPlatform` automatically. No platform override was needed.

### Check device discovery and HIP on BW1000

Use this check before loading a model in a vendor DTK environment. It was
tested on one BW1000 (`gfx936`) with DTK 26.10, the vendor builds of
PyTorch 2.13 and vLLM 0.33.0, HCU adapter 0.5.22 and vLLM-Omni 0.33.0rc1.
This is a version-specific diagnostic. It does not establish support for
other releases or for the AMD ROCm installation commands above.

Keep the vendor's PyTorch, vLLM and HCU adapter together. In a container,
expose `/dev/kfd` and `/dev/dri` and make the matching HyHAL installation
available at `/opt/hyhal` (a read-only mount worked in the tested setup).
Run the following in a fresh shell with vLLM-Omni already installed.

- If importing `amdsmi` fails with a missing `libamd_smi.so` or an undefined
  symbol, check that the Python bindings and the HyHAL library come from
  the same installation.
- If vLLM reports that `libcudart` is not loaded, check the resolved path of
  `libamdhip64.so.4`. The tested DTK image uses `libgalaxyhip.so` for HIP.
  Use the paths below only if they match your installation.

```bash
export HIP_VISIBLE_DEVICES=0
export PYTHONPATH="/opt/hyhal/share/amd_smi${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_CUDART_SO_PATH=/opt/dtk/lib/libgalaxyhip.so

python - <<'PY'
import torch
from vllm.platforms import current_platform
from vllm_omni.platforms import current_omni_platform

print(type(current_platform).__name__, type(current_omni_platform).__name__)
device = current_omni_platform.get_torch_device(0)
props = torch.cuda.get_device_properties(device)
print(device, props.name, props.gcnArchName, props.total_memory)
x = torch.ones((32, 32), device=device, dtype=torch.float16)
if not x.is_cuda or not (x @ x).eq(32).all().item():
    raise RuntimeError("Expected FP16 matrix multiplication on the DCU to return all 32s")
print("DCU matmul passed")
PY
```

Check for `HcuPlatform` in vLLM, `RocmOmniPlatform` in vLLM-Omni, a
`gfx936` architecture and `DCU matmul passed`. PyTorch uses the `cuda:0`
device name for HIP here. This verifies device selection and FP16 execution
only.

### Test local image generation on BW1000

For an optional serving check, use a local Stable Diffusion pipeline in
Diffusers format. The test used a tiny, randomly initialized pipeline with
a CLIP text encoder, a conditional UNet, a VAE and a DDIM scheduler. The
64×64 request below is for this small fixture. Choose dimensions supported
by your checkpoint.

In the same environment, check that `rocminfo` lists a compute unit count.
If `lsmod` is missing, `rocminfo` can fail to report the count and LightOP
can fail during startup. Make the distribution's `kmod` utilities available
in the container and rerun `rocminfo` before retrying Omni. Start the server on loopback.
Omit `--enforce-eager` because the tested Diffusers backend rejects it.

```bash
MODEL=/job/tiny-bw  # Replace with your local pipeline directory.
python -m vllm_omni.entrypoints.cli.main serve "$MODEL" --omni \
    --diffusion-load-format diffusers --dtype float16 \
    --host 127.0.0.1 --port 8089
```

From another shell in the same container, wait for `/health` to return
HTTP 200. Then check that the server returns a decodable image.

```bash
curl -fsS http://127.0.0.1:8089/health
python - <<'PY'
import base64
import io
import json
from urllib.request import Request, urlopen

from PIL import Image

base = "http://127.0.0.1:8089"
with urlopen(base + "/v1/models", timeout=30) as response:
    model = json.load(response)["data"][0]["id"]
payload = dict(model=model, prompt="red cube", size="64x64", n=1,
               num_inference_steps=2, seed=1000, guidance_scale=1.0,
               response_format="b64_json")
req = Request(base + "/v1/images/generations", data=json.dumps(payload).encode(),
              headers={"Content-Type": "application/json"})
with urlopen(req, timeout=480) as response:
    raw = base64.b64decode(json.load(response)["data"][0]["b64_json"], validate=True)
with Image.open(io.BytesIO(raw)) as image:
    image.load()
    print(image.format, image.mode, image.size)
PY
```

The tiny pipeline returned `PNG RGB (64, 64)`. Random weights exercise the
request and decoding paths without measuring image quality or throughput.

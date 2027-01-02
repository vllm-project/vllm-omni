# Installation

!!! important
    This source checkout targets the official [vLLM 0.36.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) at commit `770a0d5eab903ce8c34f7fd24334cb190dabae94`. CUDA uses the CUDA 13.2 (`cu132`) wheel and PyTorch runtime. The ROCm Dockerfile builds vLLM from the same source revision over `vllm/vllm-openai-rocm:v0.34.0`. The XPU Dockerfile layers on top of the published `vllm/vllm-openai-xpu:v0.36.0` image and verifies the installed version and commit. Install the platform runtime that matches the Omni release; see the platform guides below for runtime requirements.

The CUDA Dockerfiles rebuild LMCache 0.5.6 against the selected Torch 2.14
runtime to preserve the extension's native ABI. They retain its CUDA architecture
coverage and check dependency consistency. Release-container validation remains pending.

vLLM-Omni supports the following hardware platforms:

- [GPU](gpu.md)
    - [NVIDIA CUDA](gpu.md)
    - [AMD ROCm](gpu.md)
    - [Intel XPU](gpu.md)
    - [MThreads MUSA](gpu.md)
- [NPU](npu.md)
- [SAIL PPU](#sail-ppu)

## SAIL PPU

Use a PPU image with compatible builds of vLLM 0.35, `vllm-sail`, and SAIL
PyTorch. The tested stack is vLLM 0.35.0, `vllm-sail` 0.35.0rc2, SAIL SDK 2.2.1
and FlashAttention 3 `3.0.0+v1.0.0.ppu2.2.1`. Install Omni from this checkout
in the image's Python environment:

```bash
VLLM_OMNI_TARGET_DEVICE=sail python -m pip install --no-build-isolation .
```

Without `VLLM_OMNI_TARGET_DEVICE`, the build selects the `sail` target when
`ppu-smi` is on `PATH`, before checking for CUDA.

Omni detects SAIL PPU when `ppu-smi` runs successfully on `PATH` and the
SAIL platform class can be imported. In that case Omni selects SAIL immediately,
skipping CUDA and all other platform plugins, including external plugins.
The SAIL runtime uses the CUDA-compatible
`torch.cuda` API and `CUDA_VISIBLE_DEVICES`.
Diffusion defaults to the SDK's FlashAttention 3 when available and Torch SDPA
otherwise. If you set a `VLLM_PLUGINS` allowlist, include `ppu` and
`vllm_omni_register_models`. To verify platform selection:

```bash
python -c 'from vllm_omni.platforms import current_omni_platform; assert current_omni_platform.is_ppu(); print(type(current_omni_platform).__name__)'
```

## Upgrade to v0.36.0

Install [vLLM-Omni v0.36.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.36.0)
with vLLM 0.36.0 in a fresh environment. CUDA 0.36.0 wheels use CUDA 13.2
(`cu132`) rather than `cu130`; use an NVIDIA driver compatible with CUDA 13.2
or the published `vllm/vllm-omni:v0.36.0` container image. On Ascend, use the
matching `v0.36.0` `vllm-ascend` or `ascend/vllm-omni` image for your hardware.
Follow the platform guides above for pinned installation commands.

LLM stages use [Model Runner V2](../../configuration/stage_configs.md#model-runner-v2).
Remove retired `model_runner` settings from custom deployments, stages and platform
overrides. The loader ignores these settings and logs a warning.

## Source development and demo dependencies

For a source installation, the `[dev]` and `[demo]` extras need a temporary
Gradio source backport to satisfy vLLM's Pillow 13 requirement. From the repository
root, after installing the matching vLLM runtime for your platform. The builder
requires Git and uv 0.11.8 or newer:

```bash
python tools/build_gradio_pillow13.py --output-dir /tmp/gradio-pillow13
uv pip install -e '.[dev,demo]' \
  /tmp/gradio-pillow13/gradio-6.31.0+omni.pillow13-py3-none-any.whl
uv pip check
```

Select just `.[dev]` or `.[demo]` when appropriate, keeping the explicit wheel
in the same install command. Preserve the platform's target-device and build
options shown in the GPU installation instructions. The isolated build verifies
pinned source and wheel hashes and retains the original licenses.

The local distribution `gradio==6.31.0+omni.pillow13` derives from the exact
official Gradio 6.31.0 source archive. It backports the Pillow `<14` bound and
I-mode PNG error guidance from upstream [Gradio PR #14005](https://github.com/gradio-app/gradio/pull/14005),
merged to `7.0-dev`; it is not an official Gradio 6 release. Hash-pinned source,
patch and build-tool versions are recorded under `tools/gradio_pillow13/`;
the builder preserves the original licenses. I-mode PNG output requires an explicit `I;16`
conversion for in-range values or a format such as TIFF to preserve 32-bit values.

# Installation

!!! important
    The CUDA, ROCm and XPU source builds target [vLLM 0.35.0rc2](https://github.com/vllm-project/vllm/releases/tag/v0.35.0rc2) at commit `c16520179720fa8b49a6c0af2333fee21c33bafc`. CUDA uses the commit-scoped CUDA 13.2 wheel. The ROCm Dockerfile builds vLLM from the same source revision. The XPU Dockerfile installs the commit-scoped `0.35.0rc2+xpu` wheel over the published vLLM 0.34.0 XPU image, which has the same Torch and Triton builds, and verifies the installed version and commit; XPU runtime qualification is pending. Published 0.34.0 install recipes still pair with vLLM 0.34.0. See the platform guides for runtime requirements.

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

## Upgrade to v0.34.0

Install [vLLM-Omni v0.34.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.34.0)
with vLLM 0.34.0 in a fresh environment. On Ascend, use the matching
vLLM-Ascend 0.34.0 image for your hardware. Follow the platform guides above
for pinned installation commands.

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

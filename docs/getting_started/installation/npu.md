# NPU

vLLM-Omni supports NPU through the vLLM Ascend Plugin (vllm-ascend). This is a community maintained hardware plugin for running vLLM on NPU.

## Requirements

- OS: Linux
- Python: 3.12

!!! note
    vLLM-Omni is currently not natively supported on Windows.

=== "NPU"

    --8<-- "docs/getting_started/installation/npu/npu.inc.md:requirements"

## Installation

### Set up using Docker

=== "NPU"

    --8<-- "docs/getting_started/installation/npu/npu.inc.md:pre-built-images"

### Build wheel from source

=== "NPU release"

    --8<-- "docs/getting_started/installation/npu/npu.inc.md:installation-release"

=== "NPU from main"

    --8<-- "docs/getting_started/installation/npu/npu.inc.md:installation-main"

### Optional Qwen-Image-2.1 BF16 MegaKernel

Normal installs skip CATLASS, including on Ascend. To compile just the
Qwen-Image-2.1 BF16 decode block, source the CANN environment and run
the following from a vLLM-Omni source checkout. Use CANN 9.1.0 and a
[CATLASS checkout](https://gitcode.com/cann/catlass) at commit
`41bf90da655bba3c66d0acd7e00abe33960ecfd6`, including FlashAttention example 23.

```bash
VLLM_OMNI_TARGET_DEVICE=npu \
VLLM_OMNI_BUILD_MEGAKERNELS=qwen_image_21:bf16 \
CATLASS_ROOT=/path/to/catlass \
python -m pip install .
```

Use `pip install -e .` with the same variables for an editable install.
The build selector accepts comma-separated targets. The only registered
target is currently `qwen_image_21:bf16`. Unknown targets and missing
build prerequisites fail the requested build. The single block library
includes its GEMM and attention code and supports variable image sizes.
The installer skips the standalone linear library. Installing an existing
wheel never invokes the compiler.

To use the installed library, configure every worker before constructing
the transformer. Keep the default attention configuration.

```python
od_config.enforce_eager = True
od_config.extras["qwen_image_21_megakernel"] = True
```

Omit the runtime setting to keep the regular model path even with the
library installed. This experimental path requires Ascend 910B with at
least 20 Cube and 40 Vector cores, batch size 1, TP1 and static BF16
weights. Packing 32 layers needs about 13 GiB of additional memory per
rank, plus workspace. Prefill, LoRA, offload, quantization and unsupported
devices use the regular path. A missing library also falls back without
compiling at inference time.

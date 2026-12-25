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

A normal install, including `python -m pip install -e .`, skips CATLASS.
You can run the regular model immediately. To develop the optional kernel,
source the CANN 9.1.0 environment and use a [CATLASS checkout](https://gitcode.com/cann/catlass)
at commit `41bf90da655bba3c66d0acd7e00abe33960ecfd6`, including FlashAttention
example 23. From the root of your editable vLLM-Omni checkout, run

```bash
export CATLASS_ROOT=/path/to/catlass
python tools/build_megakernel.py qwen_image_21:bf16
```

Repeat the same command after editing native code. CMake reuses
`build/megakernel/qwen21_block/` and prefers Ninja when available.
The block compiles as a single translation unit. Changing an included
header such as `gemm.hpp` rebuilds the block. Edits to Python or unrelated
headers skip native compilation. The tool puts `libqwen21_block.so` next
to the model code. Restart workers to load it. No pip reinstall is needed.
Use a fresh build directory after changing the CANN toolchain.

To package the kernel in a platform wheel instead, use the same
`CATLASS_ROOT` and run

```bash
VLLM_OMNI_TARGET_DEVICE=npu \
VLLM_OMNI_BUILD_MEGAKERNELS=qwen_image_21:bf16 \
python -m pip wheel . --no-deps
```

The same variables work with `pip install .` and `pip install -e .`.
The build selector accepts comma-separated targets. The only registered
target is currently `qwen_image_21:bf16`. Unknown targets and missing
build prerequisites fail the requested build. The block includes its GEMM
and attention code, supports variable image sizes and skips the standalone
linear library. Installing an existing wheel never invokes the compiler.

Configure every worker before constructing the transformer. Keep the
default attention configuration.

```python
od_config.enforce_eager = True
od_config.extras["qwen_image_21_megakernel"] = True
```

Omit the runtime setting to keep the regular model path even with the
library installed. When explicitly enabled on NPU, a missing or incompatible
library fails model initialization with the build command. All sequence-parallel
ranks must have the library. Inference never triggers compilation.

This experimental path requires Ascend 910B with at least 20 Cube and 40
Vector cores, batch size 1, TP1 and static BF16 weights. Packing 32 layers
needs about 13 GiB of additional memory per rank, plus workspace. Prefill,
LoRA, offload, quantization and unsupported hardware use the regular path.

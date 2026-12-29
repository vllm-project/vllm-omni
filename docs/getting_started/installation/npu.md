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

### Optional Qwen-Image-2.1 BF16 MonoKernel

A normal install, including `python -m pip install -e .`, skips CATLASS.
You can run the regular model immediately. To build the optional kernel,
point `CATLASS_ROOT` at a compatible [CATLASS source tree](https://gitcode.com/cann/catlass)
that includes FlashAttention example 23. Local edits are supported.
The tested combination is CANN 9.1.0 and CATLASS commit
`41bf90da655bba3c66d0acd7e00abe33960ecfd6`. The build does not check the Git revision.

From the root of your editable vLLM-Omni checkout, run

```bash
source /usr/local/Ascend/cann/set_env.sh
export CATLASS_ROOT=/path/to/catlass
python tools/build_monokernel.py qwen_image_21:bf16
```

The builder detects the current NPU through torch-npu. To build for a
910B without a visible device, append `--arch 2201`. The command-line
option takes precedence over `VLLM_OMNI_MONOKERNEL_ARCH`, then detection.
Only 910B is supported. Ascend 950DT and 950PR require a separate 3510
implementation. Selecting 2201 on another host produces a 910B binary.

Repeat the same command after editing native code. CMake reuses
`build/monokernel/qwen21_block/2201/` and prefers Ninja when available.
The block compiles as a single translation unit. Changing an included
header such as `gemm.hpp` rebuilds the block. Edits to Python or unrelated
headers skip native compilation. The tool installs the library under
`npu/monokernel/bf16/2201/libqwen21_block.so` in the model directory.
Rebuild once if your library is directly under `bf16/` or lacks the
`q21_plan_v2` entry point for windowed projection scratch.
Restart workers to load it. No pip reinstall is needed.
Use a fresh build directory after changing the CANN toolchain.

To package the kernel in a platform wheel instead, use the same
`CATLASS_ROOT` and run

```bash
VLLM_OMNI_TARGET_DEVICE=npu \
VLLM_OMNI_MONOKERNEL_ARCH=2201 \
VLLM_OMNI_BUILD_MONOKERNELS=qwen_image_21:bf16 \
python -m pip wheel . --no-deps
```

The same variables work with `pip install .` and `pip install -e .`.
The build selector accepts comma-separated targets. The only registered
target is currently `qwen_image_21:bf16`. Unknown targets and missing
build prerequisites fail the requested build. One library handles all
supported image sizes. Installing a prebuilt wheel never runs the compiler.

Enable the split plan for Qwen-Image-2.1-Turbo with the default attention
configuration. Set `MODEL` to the checkpoint directory.

```bash
vllm serve "$MODEL" --omni --enforce-eager --monokernel
```

The default plan is `catlass`. To select it explicitly, append
`--additional-config '{"monokernel_plan":"catlass"}'`.
In Python, set `od_config.enforce_eager = True` and
`od_config.monokernel = True` before constructing the model.

Omit both the switch and plan name to run ordinary inference. An explicit
request checks the actual device family, available cores, binary architecture
and required symbols on every worker. Any failure stops model initialization.
The build override has no effect on runtime selection. Inference never
invokes a compiler.

Use Ascend 910B with at least 20 Cube and 40 Vector cores, batch size 1,
TP1 and static BF16 weights. Packing 32 layers costs about 13 GiB per
rank plus workspace. Disable LoRA, offload, quantization and cache
acceleration. Step 0 computes prefix KV on the regular path. Eligible
decode layers run pre-attention, CATLASS FlashAttention and post-attention
on one stream. Single-device masked decode uses the regular path.

For large untiled images, the pipeline may release packed weights before
VAE decode and rebuild them on the next eligible request. To reduce VAE
memory use further, enable `--vae-use-tiling`. Tiling can change the
output pixels.

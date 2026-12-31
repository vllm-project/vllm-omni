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

NPU source installs and wheel builds fetch [CATLASS v2.3.0](https://gitcode.com/cann/catlass/tree/v2.3.0)
with Git. They stage headers, licenses and notices
under `vllm_omni/platforms/npu/third_party/catlass/`. Editable installs
put these files in the checkout. Regular wheels include them alongside the
Omni C++ sources and CMake files. Other platforms skip CATLASS.

Use the NPU installation commands above. Set `VLLM_OMNI_TARGET_DEVICE=npu`
when build isolation hides torch-npu. For an offline source build, set
`CATLASS_ROOT` to a complete local CATLASS checkout before running pip.
Installing a prebuilt NPU wheel and starting the model require no CATLASS
download. CATLASS is distributed for Huawei AI processors under the
[CANN Open Software License Agreement 2.0](https://gitcode.com/cann/catlass/blob/v2.3.0/LICENSE).
Keep the bundled license and third-party notices when redistributing it.

By default, installation compiles no kernels. With `--monokernel`, the
Qwen-Image-2.1 `catlass` plan checks for a precompiled library at model
initialization. On a cache miss it builds just the selected BF16 library
using the local CANN toolkit, CMake and, when available, Ninja. This
requires Ascend 910B (architecture 2201). Ascend 950 requires a separate
3510 implementation.

To warm the cache before starting workers, run the following in the
serving environment.

```bash
source /usr/local/Ascend/cann/set_env.sh
vllm-omni-build-monokernel qwen_image_21:bf16
```

The checkout shortcut `python tools/build_monokernel.py qwen_image_21:bf16`
uses the same builder. Without a visible NPU, append `--arch 2201`.
The CLI option takes precedence over `VLLM_OMNI_MONOKERNEL_ARCH` and
automatic detection. Runtime always checks the actual device.

The default cache is `$XDG_CACHE_HOME/vllm-omni/monokernel` or
`~/.cache/vllm-omni/monokernel`. Set `VLLM_OMNI_MONOKERNEL_CACHE` to
override it. Workers sharing a cache and installation serialize the first
build with a file lock. All supported image sizes share one library.
Restart workers after native edits. CMake reuses its build directory
and recompiles the affected translation units. Qwen has one translation
unit, so editing an included header such as `gemm.hpp` rebuilds that block.
Python edits skip native compilation. Set `CATLASS_ROOT` at runtime to
develop against a local tree in place of bundled sources or a prebuilt library.

To include a compiled library in a wheel, specify the targets explicitly.

```bash
VLLM_OMNI_TARGET_DEVICE=npu \
VLLM_OMNI_MONOKERNEL_ARCH=2201 \
VLLM_OMNI_BUILD_MONOKERNELS=qwen_image_21:bf16 \
python -m pip wheel . --no-deps
```

The same variables work with `pip install .` and `pip install -e .`.
An editable prebuild warms the user cache. The selector accepts comma-separated
targets. Currently only `qwen_image_21:bf16` is registered.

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
and required symbols on every worker. A build or load failure stops
initialization across SP ranks. No compilation happens in the decode loop.

Use Ascend 910B with at least 20 Cube and 40 Vector cores, batch size 1,
TP1 and static BF16 weights. Packing 32 layers costs about 13 GiB per
rank plus workspace. Disable LoRA, offload, quantization and cache
acceleration. On one device or with pure strict Ulysses and a replicated
prefix, CATLASS runs the prefill projections and MLP around the model's
original block-causal attention and writes the prefix KV cache. With
Ulysses, Omni exchanges the target tokens and gathers the prefix heads.
Other SP layouts and masked padding use the regular prefill path.
Eligible single-device decode layers run pre-attention,
CATLASS FlashAttention and post-attention on one stream. Masked
single-device decode uses the regular path.

For large untiled images, the pipeline may release packed weights before
VAE decode and rebuild them on the next eligible request. To reduce VAE
memory use further, enable `--vae-use-tiling`. Tiling can change the
output pixels.

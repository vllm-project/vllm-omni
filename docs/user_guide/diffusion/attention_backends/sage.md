# SageAttention

SageAttention backends provide lossy low-precision attention for diffusion
models. Validate output quality against `TORCH_SDPA` at the same seed before
using either backend in production.

## `SAGE_ATTN`

`SAGE_ATTN` uses SageAttention 2.2 with INT8-quantized attention and FP16
accumulation.

### Installation

Install SageAttention into the same environment as vLLM-Omni:

```bash
git clone https://github.com/thu-ml/SageAttention.git
cd SageAttention
export EXT_PARALLEL=4 NVCC_APPEND_FLAGS="--threads 8" MAX_JOBS=32
pip install . --no-build-isolation
```

Verify the installation:

```bash
python -c "import sageattention; print(sageattention.__file__)"
```

Select it globally:

```bash
vllm-omni serve <model> --diffusion-attention-backend SAGE_ATTN
```

### `SAGE_ATTN` on Intel XPU

On Intel XPU, `SAGE_ATTN` prefers DeepKLOX when installed and falls back to
`auto-round-lib` (`sagev1`). `SAGE_ATTN_PRECISION` (see
[XPU precision](#xpu-sage_attn_precision)) selects the DeepKLOX precision
(`mxfp8` runs DeepKLOX `mxfp8`, every other value `auto`) and is
ignored by the `auto-round-lib` fallback.

## `SAGE_ATTN_3`

`SAGE_ATTN_3` uses the SageAttention3 Blackwell implementation.

### SageAttention3 installation

```bash
git clone https://github.com/thu-ml/SageAttention.git
cd SageAttention/sageattention3_blackwell
python setup.py install
```

Verify the installation:

```bash
python -c "import sageattn3; print(sageattn3.__file__)"
```

```bash
vllm-omni serve <model> --diffusion-attention-backend SAGE_ATTN_3
```

`SAGE_ATTN_3` requires CUDA, an importable `sageattn3`, and a supported
Blackwell GPU (`sm_120` or `sm_121`; `sm_100`/`sm_103` are rejected at runtime
by upstream `sageattention3_blackwell`). Its kernel assumes the query-head count
equals the key/value-head count; GQA and MQA diffusion calls therefore fall back
to PyTorch SDPA for correctness. Both `SAGE_ATTN` and `SAGE_ATTN_3` support
mask-free trailing-padding slicing via `valid_kv_length`.

### `SAGE_ATTN_3` options (`sage3`)

On long non-causal sequences with `per_block_mean=True` (the upstream default),
`sageattn3_blackwell` allocates an FP4 `delta_s` table whose TMA batch stride
overflows `int32` at extreme sequence/head sizes unless Q-chunking (such as
`thu-ml/SageAttention#394`) is built into `sageattn3`. Configure `sage3` in
`--diffusion-attention-config` to tune these parameters:

```bash
vllm-omni serve <model> \
  --diffusion-attention-config '{"default":{"backend":"SAGE_ATTN_3","sage3":{"per_block_mean":true,"q_chunk_size":4096}}}'
```

- `per_block_mean` (`bool`, default `true`): disable (`false`) only after
  validating visual quality at the same seed, as disabling per-block Q-mean
  centering significantly increases quantization error on long video models.
- `q_chunk_size` (`int | null`, positive multiple of `128`): requires a
  `sageattn3` build exposing `q_chunk_size`.

### `SAGE_ATTN_3` on Intel XPU

On XPU, `SAGE_ATTN_3` runs the deepklox SageAttention V3 kernels instead of
`sageattn3`: `hybrid` (default: MXFP4 QK^T, MXFP8 PV) or `pure` (MXFP4 for
both, `SAGE_ATTN_PRECISION=mxfp4`). Calls the kernel cannot
take run on `FLASH_ATTN`, or PyTorch SDPA without a flash kernel:
cross-attention, BF16 blocks listed in `SAGE_ATTN_FORCE_SDPA_BLOCKS`, and shapes
outside the kernel contract (batch 1, equal query and key/value heads, head
size 128, non-causal). With `VLLM_LOGGING_LEVEL=DEBUG` the backend counts how
many calls took each path, logs the counts at exit, and reruns a non-finite
kernel output through the fallback.

### XPU `SAGE_ATTN_PRECISION`

On Intel XPU, `SAGE_ATTN_PRECISION` selects the precision, and with it the
kernel, of `SAGE_ATTN`, `SAGE_ATTN_3` and ring attention. Ring attention runs
on DeepSymm whenever deep_symm is built with ring attention; every other path
runs on DeepKLOX.

| Value | `SAGE_ATTN_3` kernel | DeepSymm ring | Ring without deep_symm | Forced blocks |
| --- | --- | --- | --- | --- |
| unset (`auto`) | hybrid | `bf16` | SDPA ring | BF16 |
| `mxfp_hybrid` | hybrid (MXFP4 Q/K, MXFP8 P/V) | `fp8_mixed` | DeepKLOX Sage V3 hybrid | MXFP8 |
| `mxfp4` | pure (MXFP4 Q/K and P/V) | `mxfp4` | DeepKLOX Sage V3 pure | MXFP8 |
| `mxfp8` | hybrid | `mxfp8` (SageAttention V2 MXFP8) | SDPA ring | MXFP8 |

The DeepKLOX Sage V3 ring is used only when deep_symm is not installed; with a
deep_symm built without ring attention the ring falls back to the SDPA ring
with `VLLM_OMNI_RING_COMM_TRANSPORT=auto`. In a ring process deep_symm owns the
pure-MXFP4 kernel names, so a `mxfp4` `SAGE_ATTN_3` call outside the ring
raises a clear error instead of failing in the kernel launch.

Masked and piecewise calls (`attn_mask`, `full_attn_spans`) are served by
`FLASH_ATTN` through the backend's declared mask fallback, so they compute
exactly what `FLASH_ATTN` computes. This needs the flash fallback; without a
flash kernel, `SAGE_ATTN_3` keeps rejecting masks. The XPU `FLASH_ATTN` fallback does
not consume dense 4D masks; the attention layer rejects them for an explicit
selection and diverts an automatic selection to SDPA.

A model can mark self-attention over a cached prefix (K/V longer than Q) with
`extra["cached_prefix_kv"]`; `SAGE_ATTN_3` then runs it on the kernel instead
of the cross-attention fallback. Qwen-Image-2.1 does this for its decode steps.
Use `hybrid` for Qwen-Image-2.1. The prefill step keeps `FLASH_ATTN`, while
decode uses the cached-prefix path.

### XPU: forced-layer MXFP8 fallback

On Intel XPU (Xe3P), `SAGE_ATTN_3` uses DeepKLOX V3 Hybrid by default
(`SAGE_ATTN_PRECISION=mxfp4` selects V3 pure MXFP4). With a
`SAGE_ATTN_PRECISION` MX value, explicitly selected transformer layers run
SageAttention V2 MXFP8 with fused Q/K Hadamard rotation; unset, they run BF16
on `FLASH_ATTN`:

```bash
export SAGE_ATTN_PRECISION=mxfp4   # V3 pure; forced blocks at MXFP8
export SAGE_ATTN_FORCE_SDPA_BLOCKS=0,33,34,38
vllm-omni serve <model> --diffusion-attention-backend SAGE_ATTN_3
```

Set these variables before starting the process. The historical
`SAGE_ATTN_FORCE_SDPA_BLOCKS` name selects transformer **layer IDs** extracted
from the attention prefix, not attention tiles, quantization blocks or heads.
MXFP8 computes the whole self-attention call in each selected layer; unselected
layers retain their existing V3 path. Under Ring SP, the same block list
switches those layers to the DeepSymm BF16 ring (or to the DeepSymm ring at
precision `mxfp8` for an MX `SAGE_ATTN_PRECISION` value); the remaining blocks keep
their ring precision. This option applies to the local `sage_attn3.py` backend
and the XPU ring selector.

The call uses `deepklox.sageattn(..., tensor_layout="NHD",
precision="mxfp8", qk_rotation="rh128", rotation_seed=42, smooth_k=False,
smooth_v=True)`, with the standard softmax scale and no LSE output. This
preserves SageV2 MXFP8's V smoothing and deterministic rotation defaults;
it is not ordinary FP8 or V3 Hybrid's `hmt` option. Install DeepKLOX with
SageAttention V2 enabled. Missing V2 support, non-Xe3P hardware and launch
errors are surfaced, not silently replaced with a different quality backend.

The forced MXFP8 contract is deliberately conservative:

- BF16 Q/K/V on the same Xe3P XPU, with identical `[1, S, H, 128]` shapes and
  positive `S` and `H`; no GQA/MQA or implicit dtype conversion.
- Noncanonical NHD views are copied to exact packed strides only for forced
  MXFP8 calls; already packed inputs are reused. Copies add latency and memory.
- `S*H*128 <= 2**31 - 1` for V2's signed 32-bit strides. Non-32-aligned
  lengths pass directly to V2 without padding; tail correctness and memory
  safety remain unqualified.
- Non-causal, zero-dropout attention with scale `1/sqrt(128)` only. When the
  MXFP8 path is reached directly, masks, joint/piecewise attention,
  packed/varlen metadata and `valid_kv_length` prefixes are rejected rather
  than ignored; at the layer boundary, masked and piecewise calls use the
  declared mask fallback.

With `SAGE_ATTN_PRECISION` unset (`auto`), the forced blocks run on flash attention.
With an MX value, only explicitly forced self-attention calls use MXFP8. Cross-attention (even in a selected layer), unsupported V3
contracts, unavailable/unsupported V3 kernels, and debug-detected nonfinite
outputs retain the safe default: flash attention, then SDPA if flash is
unavailable or rejects the call. Nonzero dropout uses SDPA. Rejected forced
MXFP8 inputs raise instead of silently taking this safety path.

Reporting retains the historical reason counters such as `forced_sdpa`
and adds `fallback_mxfp8` alongside `fallback_flash` and `fallback_sdpa` to
identify the implementation that successfully served a call. With debug
logging, MXFP8 output is also checked and a nonfinite result reruns through the
safe fallback.

MXFP8 is still lossy: compare model quality against BF16/SDPA at the same
seed before deployment. This routing option does not establish model-quality
equivalence, a speedup or an end-to-end benefit.

For common configuration and platform routing, see the
[attention backend overview](../attention_backends.md).

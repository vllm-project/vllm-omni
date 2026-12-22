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
`auto-round-lib` (`sagev1`). `SAGE_ATTN_PRECISION` selects the DeepKLOX
precision (default `auto`; for example `mxfp8`) and is ignored by the
`auto-round-lib` fallback.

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

`SAGE_ATTN_3` requires CUDA, an importable `sageattn3`, and a Blackwell-class
GPU. Its kernel assumes the query-head count equals the key/value-head count.
GQA and MQA diffusion calls therefore fall back to PyTorch SDPA for
correctness.

### `SAGE_ATTN_3` on Intel XPU

On XPU, `SAGE_ATTN_3` runs the deepklox SageAttention V3 kernels instead of
`sageattn3`. `SAGE_ATTN3_XPU_KERNEL` selects `hybrid` (default: MXFP4 QK^T,
MXFP8 PV) or `pure` (MXFP4 for both). Calls the kernel cannot take run on
`FLASH_ATTN` (`SAGE_ATTN_FALLBACK=sdpa` selects PyTorch SDPA instead):
cross-attention, blocks listed in `SAGE_ATTN_FORCE_SDPA_BLOCKS`, and shapes
outside the kernel contract (batch 1, equal query and key/value heads, head
size 128, non-causal). `SAGE_ATTN_REPORT_FALLBACKS=1` prints how many calls took
each path at exit.

Masked and piecewise calls (`attn_mask`, `full_attn_spans`) are served by
`FLASH_ATTN` through the backend's declared mask fallback, so they compute
exactly what `FLASH_ATTN` computes. This needs the flash fallback: it is
available with `SAGE_ATTN_FALLBACK=flash` (default) and with
`SAGE_ATTN_FALLBACK=mxfp8`. With `SAGE_ATTN_FALLBACK=sdpa`, or without a flash
kernel, `SAGE_ATTN_3` keeps rejecting masks. The XPU `FLASH_ATTN` fallback does
not consume dense 4D masks; the attention layer rejects them for an explicit
selection and diverts an automatic selection to SDPA.

A model can mark self-attention over a cached prefix (K/V longer than Q) with
`extra["cached_prefix_kv"]`; `SAGE_ATTN_3` then runs it on the kernel instead
of the cross-attention fallback. Qwen-Image-2.1 does this for its decode steps.
Use `hybrid` for Qwen-Image-2.1. The prefill step keeps `FLASH_ATTN`, while
decode uses the cached-prefix path.

### XPU: forced-layer MXFP8 fallback

On Intel XPU (Xe3P), `SAGE_ATTN_3` uses DeepKLOX V3 Hybrid by default
(`SAGE_ATTN3_XPU_KERNEL=pure` selects V3 pure MXFP4). For explicitly selected
transformer layers, opt into SageAttention V2 MXFP8 with fused Q/K Hadamard
rotation:

```bash
export SAGE_ATTN_FALLBACK=mxfp8
export SAGE_ATTN_FORCE_SDPA_BLOCKS=0,33,34,38
export SAGE_ATTN_REPORT_FALLBACKS=1
vllm-omni serve <model> --diffusion-attention-backend SAGE_ATTN_3
```

Set these variables before starting the process. The historical
`SAGE_ATTN_FORCE_SDPA_BLOCKS` name selects transformer **layer IDs** extracted
from the attention prefix, not attention tiles, quantization blocks or heads.
MXFP8 computes the whole self-attention call in each selected layer; unselected
layers retain their existing V3 path. Under Ring SP, the same block list
switches those layers to the DeepSymm BF16 ring (or to the DeepSymm ring at
precision `mxfp8` when `SAGE_ATTN_FALLBACK=mxfp8`); the remaining blocks keep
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

`SAGE_ATTN_FALLBACK=flash` remains the default; `sdpa` preserves the explicit
PyTorch SDPA override. With `mxfp8`, only explicitly forced self-attention
calls use MXFP8. Cross-attention (even in a selected layer), unsupported V3
contracts, unavailable/unsupported V3 kernels, and debug-detected nonfinite
outputs retain the safe default: flash attention, then SDPA if flash is
unavailable or rejects the call. Nonzero dropout uses SDPA. Rejected forced
MXFP8 inputs raise instead of silently taking this safety path.

Reporting retains the historical reason counters such as `forced_sdpa`
and adds `fallback_mxfp8` alongside `fallback_flash` and `fallback_sdpa` to
identify the implementation that successfully served a call.
`SAGE_ATTN_DEBUG_CHECK_FINITE=1` also checks MXFP8 output and reruns a
nonfinite result through the safe fallback.

MXFP8 is still lossy: compare model quality against BF16/SDPA at the same
seed before deployment. This routing option does not establish model-quality
equivalence, a speedup or an end-to-end benefit.

For common configuration and platform routing, see the
[attention backend overview](../attention_backends.md).

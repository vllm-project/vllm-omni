# SageAttention

SageAttention backends provide lossy low-precision attention for diffusion
models. Validate output quality against `TORCH_SDPA` at the same seed before
using either backend in production.

## `SAGE_ATTN`

On CUDA, `SAGE_ATTN` uses SageAttention 2.2 with INT8-quantized attention and
FP16 accumulation.

On Intel XPU:

- **Intel Xe3P**: `SAGE_ATTN` uses [DeepKLOX](https://github.com/intel/DeepKLOX)
  SageAttention V2 **MXFP8** (`deepklox.sageattn(precision="mxfp8")`) with
  native BF16/FP16 I/O, GQA, causal and non-causal attention, `valid_kv_length`
  prefix slicing, and full `torch.compile` support via an opaque custom op.
  Supported head sizes are `64`, `128`, and `256` (subject to the head sizes
  compiled into the installed DeepKLOX build).
- **Intel Xe2 (Arc B-series)**: `SAGE_ATTN` continues to use `auto-round-lib`
  (`auto_round_kernel.sagev1`).

### Installation

#### CUDA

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

#### Intel XPU (Xe3P)

Install [DeepKLOX](https://github.com/intel/DeepKLOX) with SageAttention V2
enabled into the same environment as vLLM-Omni, then verify:

```bash
python -c "import deepklox; print(deepklox.__file__, hasattr(deepklox._C, 'sageattn_v2'))"
```

#### Intel XPU (Xe2)

```bash
pip install auto-round-lib
```

### Usage

Select `SAGE_ATTN` globally:

```bash
vllm-omni serve <model> --diffusion-attention-backend SAGE_ATTN
```

On Intel XPU (Xe3P), you can tune MXFP8 numerics through `AttentionSpec.sage`
(`qk_rotation`: `"auto"`, `"rh128"`, or `"none"`; `smooth_v`: `true`/`false`;
`rotation_seed`: integer):

```bash
vllm-omni serve <model> \
  --diffusion-attention-config '{"default": {"backend": "SAGE_ATTN", "sage": {"qk_rotation": "auto", "smooth_v": true}}}'
```

## `SAGE_ATTN_3`

On CUDA, `SAGE_ATTN_3` uses the SageAttention3 Blackwell implementation.

On Intel XPU:

- **Intel Xe3P**: `SAGE_ATTN_3` uses [DeepKLOX](https://github.com/intel/DeepKLOX)
  SageAttention V3 with two selectable variants:
  - **Hybrid** (`variant="hybrid"`, the default; `deepklox.sageattn_v3_hybrid`):
    MXFP4 Q/K and MXFP8 P/V, with head dimensions `128` or `256` (subject to
    the head dimensions compiled into the installed DeepKLOX build).
  - **Pure-MXFP4** (`variant="pure"`; `deepklox.sageattn_v3`): MXFP4 Q/K and
    MXFP4 P/V, with head dimension `128` only. An optional `bf16_scores` flag
    (default `false`) selects BF16 score accumulation instead of FP32 scores.

  Both variants accept BF16 inputs with batch size `1`, MHA
  (`num_heads == num_kv_heads`), and non-causal attention, and support
  rectangular `Sq != Skv` inputs and full `torch.compile` support via opaque
  custom ops. `attn_mask` and dropout are not supported.
- **Intel Xe2 (Arc B-series)**: `SAGE_ATTN_3` is not supported; use
  `SAGE_ATTN`.

The backend advertises prefix K/V slicing so models can pass tail-padded K/V
tensors with `valid_kv_length` metadata instead of materializing an attention
mask. On Intel Xe3P, Hybrid forwards `valid_kv_length` natively to DeepKLOX;
Pure-MXFP4 slices K/V to the valid prefix before dispatching to
`deepklox.sageattn_v3`.

### Installation

#### CUDA

```bash
git clone https://github.com/thu-ml/SageAttention.git
cd SageAttention/sageattention3_blackwell
python setup.py install
```

Verify the installation:

```bash
python -c "import sageattn3; print(sageattn3.__file__)"
```

#### Intel XPU (Xe3P)

Install [DeepKLOX](https://github.com/intel/DeepKLOX) with SageAttention V3
enabled into the same environment as vLLM-Omni (V3 variants are enabled by
default in DeepKLOX SageAttention builds), then verify:

```bash
python -c "import deepklox; print(deepklox.__file__, hasattr(deepklox._C, 'sageattn_v3_hybrid'))"
python -c "import deepklox; print(deepklox.__file__, hasattr(deepklox._C, 'sageattn_v3'))"
python -c "import deepklox; print(callable(getattr(deepklox, 'sageattn_v3_hybrid', None)))"
python -c "import deepklox; print(callable(getattr(deepklox, 'sageattn_v3', None)))"
```

A DeepKLOX build that exposes at least one V3 entry point
(`sageattn_v3_hybrid` or `sageattn_v3` with its matching `_C` symbol) can be
selected with `SAGE_ATTN_3`. Selecting a variant that is not present in the
installed DeepKLOX build fails fast when the attention backend is initialized.

#### Intel XPU (Xe2)

`SAGE_ATTN_3` is not available on Intel Xe2. Use `SAGE_ATTN` with
`auto-round-lib`.

### Usage

Select `SAGE_ATTN_3` globally:

```bash
vllm-omni serve <model> --diffusion-attention-backend SAGE_ATTN_3
```

On Intel XPU (Xe3P), configure the V3 variant and its options through
`AttentionSpec.sage`.

Hybrid (MXFP4 Q/K + MXFP8 P/V, `head_dim` `128` or `256`):

```bash
vllm-omni serve <model> \
  --diffusion-attention-config '{"default": {"backend": "SAGE_ATTN_3", "sage": {"variant": "hybrid", "hmt": true}}}'
```

Pure-MXFP4 (MXFP4 Q/K + MXFP4 P/V, `head_dim=128`):

```bash
vllm-omni serve <model> \
  --diffusion-attention-config '{"default": {"backend": "SAGE_ATTN_3", "sage": {"variant": "pure", "hmt": true, "bf16_scores": true}}}'
```

`variant` supports `"hybrid"` (default) and `"pure"`. `hmt` enables the fused
Hadamard rotation of Q and K before MXFP4 quantization for `head_dim=128`; the
kernel disables it for other head dimensions. `bf16_scores` applies to
`"pure"` only: `true` accumulates BF16 scores and runs the BF16 probability
producer, while `false` keeps FP32 scores. The value is always passed
explicitly to DeepKLOX.

On CUDA, `SAGE_ATTN_3` requires an importable `sageattn3` and a
Blackwell-class GPU. Its kernel assumes the query-head count equals the
key/value-head count. GQA and MQA diffusion calls therefore fall back to
PyTorch SDPA for correctness.

For common configuration and platform routing, see the
[attention backend overview](../attention_backends.md).

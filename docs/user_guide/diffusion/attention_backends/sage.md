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
  SageAttention V3 **Hybrid** (`deepklox.sageattn_v3_hybrid`) with MXFP4 Q/K
  and MXFP8 P/V. It accepts BF16 inputs with batch size `1`, MHA
  (`num_heads == num_kv_heads`), non-causal attention, and head dimensions
  `128` or `256` (subject to the head dimensions compiled into the installed
  DeepKLOX build). Rectangular `Sq != Skv` inputs, native `valid_kv_length`
  tail padding, and full `torch.compile` support via an opaque custom op are
  supported. `attn_mask` and dropout are not supported.
- **Intel Xe2 (Arc B-series)**: `SAGE_ATTN_3` is not supported; use
  `SAGE_ATTN`.

The backend advertises prefix K/V slicing so models can pass tail-padded K/V
tensors with `valid_kv_length` metadata instead of materializing an attention
mask. On Intel Xe3P, `valid_kv_length` is forwarded natively to DeepKLOX.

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
Hybrid enabled into the same environment as vLLM-Omni (V3 variants are enabled
by default in DeepKLOX SageAttention builds), then verify:

```bash
python -c "import deepklox; print(deepklox.__file__, hasattr(deepklox._C, 'sageattn_v3_hybrid'))"
python -c "import deepklox; print(callable(getattr(deepklox, 'sageattn_v3_hybrid', None)))"
```

#### Intel XPU (Xe2)

`SAGE_ATTN_3` is not available on Intel Xe2. Use `SAGE_ATTN` with
`auto-round-lib`.

### Usage

Select `SAGE_ATTN_3` globally:

```bash
vllm-omni serve <model> --diffusion-attention-backend SAGE_ATTN_3
```

On Intel XPU (Xe3P), configure the V3 variant and optional Hadamard rotation
(HMT) through `AttentionSpec.sage`:

```bash
vllm-omni serve <model> \
  --diffusion-attention-config '{"default": {"backend": "SAGE_ATTN_3", "sage": {"variant": "hybrid", "hmt": true}}}'
```

`variant` currently supports `"hybrid"` (MXFP4 Q/K + MXFP8 P/V). `hmt`
enables the fused Hadamard rotation of Q and K before MXFP4 quantization for
`head_dim=128`; the kernel disables it for other head dimensions.

On CUDA, `SAGE_ATTN_3` requires an importable `sageattn3` and a
Blackwell-class GPU. Its kernel assumes the query-head count equals the
key/value-head count. GQA and MQA diffusion calls therefore fall back to
PyTorch SDPA for correctness.

For common configuration and platform routing, see the
[attention backend overview](../attention_backends.md).

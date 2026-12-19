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
  SageAttention V3 with three selectable variants:
    - **Hybrid** (`variant="hybrid"`, the default; `deepklox.sageattn_v3_hybrid`):
      MXFP4 Q/K and MXFP8 P/V, with head dimensions `128` or `256` (subject to
      the head dimensions compiled into the installed DeepKLOX build).
    - **Pure-MXFP4** (`variant="pure"`; `deepklox.sageattn_v3`): MXFP4 Q/K and
      MXFP4 P/V, with head dimension `128` only. An optional `bf16_scores` flag
      (default `false`) selects BF16 score accumulation instead of FP32 scores.
    - **Per-head hybrid (opt-in)** (`variant="phhybrid"`; `deepklox.sageattn_phhybrid`):
      keeps `outlier_heads` selected heads on a BF16 or MXFP8 fallback path and
      runs the remaining heads with FP8, V3 Hybrid, or V3 Pure attention, with
      head dimension `128` only. `main_head_method` selects `"fp8"` (default),
      `"v3_pure"`, or `"v3_hybrid"`; `outlier_mode` selects the ranking metric
      (`"k"` default, `"q"`, `"qk"`, or `"q+k"`); and `fallback_backend` selects
      `"bf16"` (default) or `"mxfp8"`. The MXFP8 fallback reuses `qk_rotation`
      (`"auto"` maps to `"rh128"` for `head_dim=128`), `smooth_v`, and
      `rotation_seed`. `hmt` and `bf16_scores` apply to the main heads.

  All variants accept BF16 inputs with batch size `1`, MHA
  (`num_heads == num_kv_heads`), and non-causal attention, and provide full
  `torch.compile` support via opaque custom ops. `attn_mask` and dropout are
  not supported. Per-head hybrid requires `0 <= outlier_heads < num_heads` and
  at most `128` heads. It supports rectangular `Sq != Skv` inputs only with
  `fallback_backend="bf16"`; `fallback_backend="mxfp8"` requires self-attention
  (`Sq == Skv`) and fails with a clear error otherwise. Hybrid and Pure-MXFP4
  support rectangular `Sq != Skv` inputs.
- **Intel Xe2 (Arc B-series)**: `SAGE_ATTN_3` is not supported; use
  `SAGE_ATTN`.

The backend advertises prefix K/V slicing so models can pass tail-padded K/V
tensors with `valid_kv_length` metadata instead of materializing an attention
mask. On Intel Xe3P, Hybrid forwards `valid_kv_length` natively to DeepKLOX;
Pure-MXFP4 and per-head hybrid slice K/V to the valid prefix before dispatch.
For per-head hybrid, the `Sq == Skv` requirement for `fallback_backend="mxfp8"`
is evaluated after that prefix slicing.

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
enabled into the same environment as vLLM-Omni (Hybrid and Pure-MXFP4 are
enabled by default in DeepKLOX SageAttention builds), then verify:

```bash
python -c "import deepklox; print(deepklox.__file__, hasattr(deepklox._C, 'sageattn_v3_hybrid'))"
python -c "import deepklox; print(deepklox.__file__, hasattr(deepklox._C, 'sageattn_v3'))"
python -c "import deepklox; print(deepklox.__file__, hasattr(deepklox._C, 'sageattn_phhybrid'))"
python -c "import deepklox; print(callable(getattr(deepklox, 'sageattn_v3_hybrid', None)))"
python -c "import deepklox; print(callable(getattr(deepklox, 'sageattn_v3', None)))"
python -c "import deepklox; print(callable(getattr(deepklox, 'sageattn_phhybrid', None)))"
```

A DeepKLOX build that exposes at least one V3 entry point
(`sageattn_v3_hybrid`, `sageattn_v3`, or `sageattn_phhybrid` with its matching
`_C` symbol) can be selected with `SAGE_ATTN_3`. Selecting a variant that is not
present in the installed DeepKLOX build fails fast when the attention backend
is initialized.

Per-head hybrid is opt-in and requires `DEEPKLOX_SAGEATTN_PHYBRID=1` in
addition to `DEEPKLOX_ENABLED_KERNELS=sageattn`:

```bash
DEEPKLOX_ENABLED_KERNELS=sageattn DEEPKLOX_SAGEATTN_PHYBRID=1 \
  uv pip install --no-build-isolation -e .
```

Additional dependencies depend on the selected options:

- `fallback_backend="mxfp8"` requires SageAttention V2 MXFP8 with `head_dim=128`
  and BF16 inputs (`DEEPKLOX_SAGEATTN_V2=1`,
  `DEEPKLOX_SAGEATTN_V2_BACKENDS=mxfp8`, `DEEPKLOX_SAGEATTN_V2_HEAD_DIMS=128`,
  and `DEEPKLOX_SAGEATTN_DTYPES=bf16`).
- `main_head_method="v3_pure"` requires V3 Pure-MXFP4 (`DEEPKLOX_SAGEATTN_V3=1`);
  `main_head_method="v3_hybrid"` requires V3 Hybrid
  (`DEEPKLOX_SAGEATTN_V3_HYBRID=1`).
- `main_head_method="fp8"` and `fallback_backend="bf16"` require no extra V2/V3
  main-head or fallback builds beyond the per-head hybrid entry itself.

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

Per-head hybrid (BF16 or MXFP8 outlier heads + FP8, V3 Hybrid, or V3 Pure main
heads; `head_dim=128`):

```bash
vllm-omni serve <model> \
  --diffusion-attention-config '{"default": {"backend": "SAGE_ATTN_3", "sage": {"variant": "phhybrid", "outlier_heads": 2, "main_head_method": "v3_hybrid", "hmt": true, "outlier_mode": "k", "fallback_backend": "mxfp8", "qk_rotation": "auto", "smooth_v": true, "rotation_seed": 42}}}'
```

`variant` supports `"hybrid"` (default), `"pure"`, and `"phhybrid"`. `hmt`
enables the fused Hadamard rotation of Q and K before main-head quantization for
`head_dim=128`; the kernel disables it for other head dimensions. `bf16_scores`
applies to `"pure"` and to the main heads of `"phhybrid"`: `true` accumulates
BF16 scores, while `false` keeps FP32 scores. Both values are always passed
explicitly to DeepKLOX.

For `"phhybrid"`, `outlier_heads` (default `1`) selects how many heads use the
fallback path, `main_head_method` selects `"fp8"` (default), `"v3_pure"`, or
`"v3_hybrid"`, `outlier_mode` selects `"k"` (default), `"q"`, `"qk"`, or
`"q+k"`, and `fallback_backend` selects `"bf16"` (default) or `"mxfp8"`.
`qk_rotation`, `smooth_v`, and `rotation_seed` configure the MXFP8 fallback;
`"auto"` maps to `"rh128"` for `head_dim=128`.

On CUDA, `SAGE_ATTN_3` requires an importable `sageattn3` and a
Blackwell-class GPU. Its kernel assumes the query-head count equals the
key/value-head count. GQA and MQA diffusion calls therefore fall back to
PyTorch SDPA for correctness.

For common configuration and platform routing, see the
[attention backend overview](../attention_backends.md).

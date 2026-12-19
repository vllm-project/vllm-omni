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

### Intel XPU (Xe3P) Ring Sequence Parallelism

Multi-card Ring SP (`--ring` / `--ring-degree` greater than `1`) on Intel Xe3P
uses [DeepSymm](https://github.com/intel/DeepSymm) through
`deep_symm.ring_attn.ring_attn_ipc_forward`:

- Explicit `SAGE_ATTN` runs with `precision="mxfp8"` and forwards `smooth_v`,
  `qk_rotation`, and `rotation_seed` from `AttentionSpec.sage`.
- Explicit `SAGE_ATTN_3` with `variant="hybrid"` runs with
  `precision="fp8_mixed"` by default, or `precision="fp8_mixed_hmt"` when
  `hmt=true`, and forwards the per-rank `valid_kv_lens` derived from
  `valid_kv_length`.
- Explicit `SAGE_ATTN_3` with `variant="pure"` runs with
  `precision="mxfp4"` by default, or `precision="mxfp4_hmt"` when `hmt=true`,
  and forwards the per-rank `valid_kv_lens` derived from `valid_kv_length`.
  DeepSymm's `ring_attn_ipc_forward` does not accept a `bf16_scores` argument,
  so pure-MXFP4 Ring SP uses DeepSymm's native MXFP4 score format/default;
  `AttentionSpec.sage.bf16_scores` is not forwarded on this path.
- Explicit `SAGE_ATTN_3` with `variant="phhybrid"` runs with
  `precision="phhybrid"` and forwards `outlier_heads`, `main_head_method`,
  `outlier_mode="k"`, `fallback_backend`, `fallback_qk_rotation`,
  `fallback_rotation_seed`, `fallback_smooth_v`, and `hmt`, with
  `fp8_scale_mode="per_head"`. `qk_rotation="auto"` maps to
  `fallback_qk_rotation="rh128"` for `head_dim=128`, while `"rh128"` and
  `"none"` pass through; `smooth_v` and `rotation_seed` map to
  `fallback_smooth_v` and `fallback_rotation_seed`. `bf16_scores` is validated
  but not forwarded because `ring_attn_ipc_forward` does not accept it.
- Non-Sage/dense layers use `precision="bf16"` when DeepSymm is available and
  the inputs are supported; otherwise the existing PyTorch SDPA XPU Ring
  fallback is used.
- Explicit `SAGE_ATTN` and `SAGE_ATTN_3` Ring SP require DeepSymm. Missing
  `deep_symm` or ring symbols raise an error instead of silently falling back.
- `SAGE_ATTN_3` Ring SP supports `variant="hybrid"`, `variant="pure"`, and
  `variant="phhybrid"`.

DeepSymm Ring SP constraints:

- Targets Intel Xe3P and single-node XPU peer IPC; inference-only and
  non-causal.
- `SAGE_ATTN` MXFP8, `SAGE_ATTN_3` Hybrid (`fp8_mixed` / `fp8_mixed_hmt`),
  `SAGE_ATTN_3` Pure-MXFP4 (`mxfp4` / `mxfp4_hmt`), and `SAGE_ATTN_3` Per-Head
  Hybrid (`phhybrid`) require BF16 Q/K/V, batch size `1`, MHA (`Q` heads equal
  `KV` heads), head dimension `128`, and the default softmax scale. Dropout,
  sliding window, softcap, ALiBi, and attention masks are unsupported.
- `SAGE_ATTN_3` Ring SP requires local `Q` and image `K/V` lengths to match.
  With front joint folding, local `Q` length must equal local image `K/V`
  length plus the joint length, and the padded K/V ring blocks have that same
  length, so per-hop self-attention (`Sq == Skv`) holds. Rectangular `Sq != Skv`
  inputs and head dimension `256`, which single-card Hybrid supports, are not
  supported by the DeepSymm ring path.
- `SAGE_ATTN_3` `variant="phhybrid"` Ring SP supports `outlier_mode="k"` only
  (K-amax selection), requires `0 <= outlier_heads < num_heads`, and accepts
  `main_head_method` values `"fp8"`, `"v3_pure"`, or `"v3_hybrid"` with
  `fallback_backend` `"bf16"` or `"mxfp8"`. `bf16_scores` is not forwarded on
  the Ring SP path.
- `valid_kv_length` is partitioned across ring ranks for non-causal attention
  and is rejected with causal attention.
- Front joint prefixes (`joint_strategy="front"`) are folded once into the
  padded K/V ring blocks, so each query attends to the joint prefix exactly
  once. Joint K/V must be replicated (`joint_sharded=False`);
  `joint_strategy="rear"` is rejected for DeepSymm.

Build DeepSymm with ring attention enabled (`DEEPSYMM_ENABLE_RING_ATTN=1`)
and install it into the same environment as vLLM-Omni, then verify the public
API:

```bash
python -c "from deep_symm.ring_attn import ring_attn_ipc_forward, ring_attn_ipc_clear_cache; print('ok')"
```

Select `SAGE_ATTN` with Ring SP:

```bash
vllm-omni serve <model> --ring 4 \
  --diffusion-attention-config '{"default": {"backend": "SAGE_ATTN", "sage": {"qk_rotation": "auto", "smooth_v": true, "rotation_seed": 42}}}'
```

Select `SAGE_ATTN_3` Hybrid with Ring SP:

```bash
vllm-omni serve <model> --ring 4 \
  --diffusion-attention-config '{"default": {"backend": "SAGE_ATTN_3", "sage": {"variant": "hybrid", "hmt": true}}}'
```

Set `hmt` to `true` to use `precision="fp8_mixed_hmt"` or to `false` to use
`precision="fp8_mixed"`.

Select `SAGE_ATTN_3` Pure-MXFP4 with Ring SP:

```bash
vllm-omni serve <model> --ring 4 \
  --diffusion-attention-config '{"default": {"backend": "SAGE_ATTN_3", "sage": {"variant": "pure", "hmt": true}}}'
```

Set `hmt` to `true` to use `precision="mxfp4_hmt"` or to `false` to use
`precision="mxfp4"`.

Select `SAGE_ATTN_3` Per-Head Hybrid with Ring SP:

```bash
vllm-omni serve <model> --ring 4 \
  --diffusion-attention-config '{"default": {"backend": "SAGE_ATTN_3", "sage": {"variant": "phhybrid", "outlier_heads": 2, "main_head_method": "v3_hybrid", "outlier_mode": "k", "fallback_backend": "mxfp8", "qk_rotation": "auto", "smooth_v": true, "rotation_seed": 42, "hmt": true}}}'
```

For per-head hybrid Ring SP, `outlier_mode` must be `"k"`; other single-card
outlier selectors are rejected. `bf16_scores` is not forwarded on the DeepSymm
Ring SP path.

`--ring` is equivalent to `--ring-degree`. DeepSymm transport settings are read
before `deep_symm.ring_attn` is imported:

- `IPC_CE_WRITE=1` (default) uses producer-initiated writes; set `IPC_CE_WRITE=0`
  for receiver-initiated reads.
- `DEEPSYMM_RING_IPC_TIMEOUT_MS` sets the positive control-path timeout.
- `DEEPSYMM_RING_RUN_ID` adds a launch-specific ID to IPC names.

When DeepSymm Ring is loaded, `DiffusionWorker.sleep` and
`DiffusionWorker.shutdown` call `ring_attn_ipc_clear_cache()` on all ranks
before process-group teardown so cached IPC mappings are released between
requests and across sleep/wake cycles.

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

For multi-card Ring SP on Intel Xe3P, `SAGE_ATTN_3` Hybrid uses DeepSymm with
`precision="fp8_mixed"` (`hmt=false`) or `precision="fp8_mixed_hmt"`
(`hmt=true`), `SAGE_ATTN_3` Pure-MXFP4 uses `precision="mxfp4"` (`hmt=false`)
or `precision="mxfp4_hmt"` (`hmt=true`), and `SAGE_ATTN_3` Per-Head Hybrid uses
`precision="phhybrid"`. DeepSymm's `ring_attn_ipc_forward` does not accept a
`bf16_scores` argument, so `bf16_scores` is not forwarded on the Ring pure-MXFP4
or per-head hybrid paths. For per-head hybrid Ring SP, `outlier_mode` must be
`"k"`, `qk_rotation` maps to `fallback_qk_rotation` (`"auto"` maps to `"rh128"`
for `head_dim=128`), `smooth_v` and `rotation_seed` map to `fallback_smooth_v`
and `fallback_rotation_seed`, and `hmt` is forwarded as the phhybrid HMT flag.
See
[Intel XPU (Xe3P) Ring Sequence Parallelism](#intel-xpu-xe3p-ring-sequence-parallelism)
for Ring SP usage and constraints.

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

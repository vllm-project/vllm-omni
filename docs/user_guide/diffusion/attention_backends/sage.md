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
- Non-Sage/dense layers use `precision="bf16"` when DeepSymm is available and
  the inputs are supported; otherwise the existing PyTorch SDPA XPU Ring
  fallback is used.
- Explicit `SAGE_ATTN` and `SAGE_ATTN_3` Ring SP require DeepSymm. Missing
  `deep_symm` or ring symbols raise an error instead of silently falling back.
- `SAGE_ATTN_3` Ring SP currently supports only `variant="hybrid"`; other V3
  variants are rejected.

DeepSymm Ring SP constraints:

- Targets Intel Xe3P and single-node XPU peer IPC; inference-only and
  non-causal.
- `SAGE_ATTN` MXFP8 and `SAGE_ATTN_3` Hybrid (`fp8_mixed` / `fp8_mixed_hmt`)
  require BF16 Q/K/V, batch size `1`, MHA (`Q` heads equal `KV` heads), head
  dimension `128`, and the default softmax scale. Dropout, sliding window,
  softcap, ALiBi, and attention masks are unsupported.
- `SAGE_ATTN_3` Ring SP requires local `Q` and image `K/V` lengths to match.
  With front joint folding, local `Q` length must equal local image `K/V`
  length plus the joint length. Rectangular `Sq != Skv` inputs and head
  dimension `256`, which single-card `SAGE_ATTN_3` supports, are not supported
  by the DeepSymm prepared-MX ring path.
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

For multi-card Ring SP on Intel Xe3P, `SAGE_ATTN_3` Hybrid uses DeepSymm with
`precision="fp8_mixed"` (`hmt=false`) or `precision="fp8_mixed_hmt"`
(`hmt=true`). See
[Intel XPU (Xe3P) Ring Sequence Parallelism](#intel-xpu-xe3p-ring-sequence-parallelism)
for Ring SP usage and constraints.

On CUDA, `SAGE_ATTN_3` requires an importable `sageattn3` and a
Blackwell-class GPU. Its kernel assumes the query-head count equals the
key/value-head count. GQA and MQA diffusion calls therefore fall back to
PyTorch SDPA for correctness.

For common configuration and platform routing, see the
[attention backend overview](../attention_backends.md).

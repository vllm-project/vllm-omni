# MiniMax-H3 SLA on Ascend

`SLA_ATTN` runs MiniMax-H3's main DiT self-attention through MindIE-SD
SparseLinearAttention. It combines block-sparse attention with a learned
linear correction, including the checkpoint's `proj_l`. The text token
refiner remains dense.

BF16 is the default sparse-branch precision. Set `sla.precision=fp8` to use
block-scaled E4M3 Q/K/V and quantized BlockSparseAttention. Both modes accept
BF16 attention inputs and retain the BF16 linear correction. Linear-layer
quantization is configured independently.

## Prerequisites

Use compatible Ascend hardware, vLLM-Ascend, torch-npu, CANN and MindIE-SD.
MindIE-SD must export `mindiesd.layers.SparseLinearAttention` and include its
SLA dependencies, including triton-ascend.
The Ascend A5 regression suite has run on MindIE-SD 3.3.3 and 3.3.1.

FP8 additionally requires torch-npu E4M3 dynamic quantization and MindIE-SD
BlockSparseAttention with FP8 operands and dequantization-scale support.
The FP8 path accepts head dimensions 64 or 128. Missing dependencies,
unsupported shapes or unavailable FP8 support raise an error; the backend
does not fall back to dense attention.
If a MindIE-SD sparse-attention helper is unavailable, the error identifies
the affected SLA path and required export. Check that MindIE-SD, torch-npu
and triton-ascend are installed as a compatible stack.

Use a transformer checkpoint containing the learned projection parameters
listed under [Projection weights](#projection-weights).

## Configuration

Add one of the following options to an existing H3 serving command. These
complete configurations differ only in `sla.precision`; both require trained
projection parameters with `zero_init=false`.

### BF16 SLA

```bash
--diffusion-attention-config '{
  "default": {"backend": "FLASH_ATTN"},
  "per_role": {
    "self": {
      "backend": "SLA_ATTN",
      "sla": {
        "precision": "bf16",
        "topk": 0.05,
        "blkq": 64,
        "blkk": 64,
        "feature_map": "softmax",
        "zero_init": false
      }
    },
    "minimax_h3.token_refiner": {
      "backend": "FLASH_ATTN"
    }
  }
}'
```

### FP8 SLA

```bash
--diffusion-attention-config '{
  "default": {"backend": "FLASH_ATTN"},
  "per_role": {
    "self": {
      "backend": "SLA_ATTN",
      "sla": {
        "precision": "fp8",
        "topk": 0.05,
        "blkq": 64,
        "blkk": 64,
        "feature_map": "softmax",
        "zero_init": false
      }
    },
    "minimax_h3.token_refiner": {
      "backend": "FLASH_ATTN"
    }
  }
}'
```

Select SLA for the `self` category or the exact `minimax_h3.dit` role,
and keep `minimax_h3.token_refiner` dense. H3 supplies the exact role
to the backend while preserving `self` as the configuration category.
Legacy H3 block callers using `role="self"` are normalized inside H3.
Generic self-attention callers, including Wan, cannot use this backend.
Selecting `SLA_ATTN` globally also selects it for the token refiner and is
rejected. Keep the backend fixed throughout the denoising schedule.

| Option | Default | Meaning |
| --- | --- | --- |
| `precision` | `bf16` | Sparse branch precision: `bf16` or block-scaled E4M3 `fp8` |
| `topk` | `0.05` | Retained KV-block fraction, in `(0, 1]` |
| `blkq`, `blkk` | `64` | Query/KV block sizes; each accepts `64` or `128` |
| `feature_map` | `softmax` | Linear branch feature map: `softmax`, `elu`, or `relu` |
| `zero_init` | `false` | Permit missing projection tensors and initialize only those tensors to zero for wiring checks |
| `protect_prefix_kv` | `false` | Keep every KV block that overlaps the packed prefix and apply top-k to the remaining video blocks |

Match the feature map and block sizes to the checkpoint's inference
configuration. The `precision` option changes sparse-branch arithmetic;
it does not replace or disable the learned projection.

## Projection weights

The transformer checkpoint must contain both tensors for every main block:

```text
blocks.<index>.attn.sla_module.proj_l.weight   [head_dim, head_dim]
blocks.<index>.attn.sla_module.proj_l.bias     [head_dim]
```

H3 registers the same provider module used by attention as `attn.sla_module`
before loading the checkpoint. Its projection parameters move with the
block during offload and are replicated across head-parallel ranks rather
than sharded along the head dimension.

Package the tensors with the transformer weights and update the safetensors
index when applicable. Native projection names can accompany a
Diffusers-format base. A separate projection file is not loaded automatically.
With `zero_init=false`, missing projection tensors fail loading. Duplicate or
unrecognized SLA tensor names also fail; selecting a dense backend does not
silently discard projection tensors.

For a wiring check with a checkpoint that has no projections, explicitly set
`"zero_init": true` inside the `sla` block. Only missing tensors are set to
zero; supplied projection tensors still load normally. Use trained
projections for checkpoint evaluation.

## Execution contract

Both precision modes require noncausal, square self-attention with equal
Q/K/V heads and BF16 Q/K/V in BSND layout. The backend processes one packed
request at a time, locally or with pure Ulysses (`ring_degree=1`). H3 uses its
existing per-request path for multiple requests.

Structural suffix padding is removed before block selection, FP8
quantization and linear reduction. The output restores the original packed
shape and fills padding rows with zeros.

Ring/AllGather-KV, attention schedules, reference isolation, reference-KV
reuse/compaction, VDN windows, arbitrary masks and quantized KV are not
supported by this backend and are rejected.

### Block selection

By default, SLA uses a global top-k block map. The number of KV blocks is
`ceil(valid_tokens / blkk)`; the retained count is
`floor(topk * kv_blocks)`. A configuration selecting zero blocks fails before
the provider call. For example, `topk=0.05` requires at least 20 KV blocks,
or at least 1217 valid tokens when `blkk=64`.

`topk=0.05` requests nominal 95% sparsity of the sparse block map. Block
rounding changes the retained fraction, and the linear branch still runs.
This setting is not a measurement of overall model sparsity.

Set `"protect_prefix_kv": true` in the `sla` block to retain the prefix KV
blocks for every query. This option requires a packed H3 layout with one
target video tail. It includes the full KV block at the prefix/video boundary.
The `topk` fraction then applies to the remaining video KV blocks, with at
least one video block selected when any remain. Report the total retained
fraction using both the protected prefix and selected video blocks.

BF16 prefix protection requires Ascend A5 and head dimension 64 or 128.
FP8 uses head dimension 64 or 128 with or without prefix protection.

## Verify execution

After a successful SLA dispatch, both precisions log the configured block
sizes and top-k fraction. For example, the default BF16 configuration logs
the following message once.

```text
Executed MindIE-SD SparseLinearAttention: topk=0.05 BLKQ=64 BLKK=64
```

BF16 with prefix KV protection also logs the explicit block-mask path once.

```text
Executed MindIE-SD BF16 SparseLinearAttention with explicit block mask
```

FP8 logs the quantized sparse branch once, with or without prefix KV
protection.

```text
Executed MindIE-SD FP8 SparseLinearAttention sparse branch; linear correction is BF16
```

When prefix KV protection builds the mask, either precision also logs how
many KV blocks it retained. For example, a mask with 20 KV blocks could log
the following counts.

```text
SLA prefix KV protected: kv_blocks=20 protected_blocks=2 video_kept=1 kept_blocks=3
```

## Validation

Run from the repository root with the project's test dependencies, PyTorch
and vLLM installed.

### CPU contracts and numerical references

```bash
python -m pytest -q \
  tests/diffusion/attention/test_sla_attn.py \
  tests/diffusion/attention/test_sla_reference.py \
  tests/diffusion/models/minimax_h3/test_minimax_h3_sla.py \
  tests/diffusion/models/minimax_h3/test_minimax_h3_quantization.py \
  -m 'core_model and cpu' --run-level core_model
```

Provider test doubles cover loading, parameter registration, layout,
padding and explicit rejection paths. The reference tests check the ideal
FP32 sparse formula against dense masked attention, an analytic nonzero
linear projection, and the A5 BF16/FP8 rounding boundaries.

The analytic fixtures isolate these boundaries:

- With head dimension 2, the BF16 attention scale is `0.70703125` and the
  chosen QK scores become `[1.4140625, 0]`. The smaller exponent rounds to
  `0.2431640625` in BF16 or `112/448` in the FP8 PV input; the denominator
  retains the unrounded exponent.
- Uniform Q/K features reduce the linear branch to the token mean before
  projection. In this fixture, `1 + epsilon` rounds to 1 in BF16.
- Fixpipe discards low FP32 scale mantissa bits. Near 1, its retained scale
  increment is `2**-10`; a scale of `1.0009` truncates to 1. Equal QK scores
  isolate this V-scale boundary from score rounding.
- A QK scale of `1.00395` truncates to `1.00390625`. Twice that value is a
  BF16 midpoint that rounds to 2 with ties to even. Keeping the original
  scale would round upward and change the softmax denominator.

Projection-loader fixtures construct the module tree used by the production
loader. A projection-only stream checks native SLA names before Diffusers
translation, without loading base weights.

### Real Ascend A5 operator checks

The following tests require one Ascend A5 with the compatible MindIE-SD
BF16 and FP8 kernels; they do not require full model weights:

```bash
python -m pytest -q tests/diffusion/attention/test_sla_attn_npu.py \
  -m 'core_model and npu and A5 and cards_1' --run-level core_model
```

The module exercises the real BF16/FP8 provider, projection loading through
H3's normal attention dispatch, nonzero projection effects and padding.
With a 65-token prefix, 64-token blocks and `topk=0.5`, both precisions must
retain two prefix blocks and select one video block at valid lengths 255
and 257 or two at length 383. For every head and query block, the video
columns passed to the kernel must exactly match a CPU reference that
averages centered FP32 token-pair scores over each valid tile. Changing
only the padded K/V values must preserve every valid output exactly and
leave the padded outputs zero.
Numerical cases use nonconstant Q/K/V, head dimensions 64/128, block sizes
64/128 and partial final blocks. Independent per-head/block quantization
checks encoded Q/K/V and scales exactly, then compares the sparse and final
outputs. An incorrect V scale is a negative control.

Structural padding is filled with large sentinel values so it cannot enter
selection, quantization or linear correction unnoticed. The scale negative
control changes one selected head/block rather than every block. The BF16
comparison uses the same block map as FP8, separating quantization error from
kernel/reference disagreement. H3 integration fixtures replace only linear
layer constructors to avoid a tensor-parallel process group; attention
construction, loading, packing, shared dispatch and MindIE-SD remain real.

The ideal FP32 reference is retained separately from the A5
implementation-precision reference. The latter models BF16 QK storage and
scaling, BF16/FP8 exponent-weight rounding before PV, the unrounded FP32
denominator and Fixpipe scale truncation. The FP8 multi-block case selects
two nonadjacent 128-token KV blocks per query block, including a partial final
block. An independent CPU reference visits the selected KV blocks in mask
order and rescales the running numerator and denominator when the row
maximum rises. The sparse kernel output and final SLA output each use
`atol=0.02` and `rtol=0.02`. Kernel/reference error and FP8-versus-BF16
quantization error are reported separately.

### Full model request

Use the trained transformer and its projection parameters with
`zero_init=false`. Keep the checkpoint, input, seed, denoising steps and
sampling configuration fixed when comparing BF16 and FP8.

Verify that the request returns HTTP 200, that the appropriate execution
logs appear, and that the generated video and audio fully decode. Record
actual frame counts and durations from the output, including any model frame
alignment. Evaluate media quality and performance with the same inputs and
settings.

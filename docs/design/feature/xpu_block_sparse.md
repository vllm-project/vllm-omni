# Shared block-sparse attention on XPU

This page covers the XPU executors for the shared block selection introduced by
[PR #8335](https://github.com/vllm-project/vllm-omni/pull/8335) and tracked by
[issue #10604](https://github.com/vllm-project/vllm-omni/issues/10604). The
selector, budgets and protected-prefix policy are the shared ones; XPU supplies
execution adapters only. Two providers are available: ARK `block_sparse_sdpa`
through `TORCH_SDPA`, and [DeepKLOX](https://github.com/intel/DeepKLOX) BSA
through `BSA_ATTN`.

## ARK configuration

Pin the XPU provider explicitly. The kernel is `block_sparse_sdpa` from
`auto-round-lib >= 0.17.0`, exposed through the `TORCH_SDPA` provider on XPU.

```json
{
  "name": "block_sparse",
  "config": {
    "block_size": [256, 64],
    "selection": {"name": "block_topk", "config": {"target_sparsity": 0.5}},
    "backend": {"require": "TORCH_SDPA", "implementation": "auto"}
  }
}
```

`FLASH_ATTN` exposes the FA4 adapter; the platform gate rejects it on non-CUDA
platforms, and `prepare()` requires CUDA tensors. Pinning a provider without a
usable adapter fails during resolution; there is no fallback.
The configuration snippet above is the matching recipe; a follow-up docs
change adds it under `recipes/attention/`. The 256Q geometry changes selection
granularity and still needs a quality gate; use `(64, 64)` for the native
per-64Q geometry.

## ARK execution contract

The ARK adapter consumes `BlockSelection` unchanged:

- `indices`: `[B, Hq, ceil(Sq / Bq), capacity]` int32, each active prefix
  sorted and unique.
- `counts`: `[B, Hq, ceil(Sq / Bq)]` int32.

Selection stays model-side. The ARK adapter converts the compact selection into the
kernel's gap-encoded lookup table on device:

1. Mask entries at or past `counts` (trailing storage is unspecified).
2. The gap of an active entry is its block ID minus the previous active block ID
   (zero for the first entry), which is exactly the run-length LUT the kernel
   reads.
3. The dense LUT is `[B, Hq, Qblocks, Kblocks]` int32 and `counts` is passed as
   `valid_block_num`.

The dense LUT is built from the compact selection, not by re-deriving a block
map, so no host synchronization or sort is needed. The ARK conversion and kernel
launch are wrapped in a `torch.library.custom_op` named
`vllm_omni::xpu_block_sparse_selected_attention` so `torch.compile` sees an
opaque call; the fake implementation only returns the output shape.

As of `auto-round-lib` 0.17.0, ARK validates the LUT at its dense
`[B, Hq, Qblocks, Kblocks]` shape, so the ARK adapter cannot pass a capacity-sized
LUT. At the 70k-token MiniMax-H3 shape with 56 Q heads, the transient int32 LUT
is about 268 MB for 64Q and 67 MB for 256Q per attention call; account for that
in memory headroom on 24 GB cards.

## ARK geometry

| `block_size` | Kernel mode | Requirement |
| --- | --- | --- |
| `(256, 64)` | Native 256Q x 64K (`q_tile_override=256`, `sparse_q_block_tokens=256`) | `head_dim=128` |
| `(64, 64)` | 64Q rows; 256Q multirow when the installed kernel supports it | `head_dim` 64 or 128 |

Native 256Q changes selection granularity: one
selection is shared by four 64Q subrows. A `(64, 64)` selection must not be
silently mapped onto the 256Q kernel, and the ARK adapter rejects any other block
geometry. Inputs use BSHD, which maps to the kernel's `NHD` layout without a
transpose; Q/K/V are made contiguous at the op boundary.

Partial heads and sequence tails are bounded by `Sq`/`Skv`; the ARK adapter does not
pad, expand or retile blocks. Causal masks, attention masks and multi-document
packing remain rejected by the shared router.

## DeepKLOX BSA executor

`BSA_ATTN` executes the same shared `BlockSelection` through DeepKLOX's
external-metadata APIs. It selects precision and geometry from `block_size`:

| `block_size` | DeepKLOX API | Precision | Requirement |
| --- | --- | --- | --- |
| `(64, 64)` | `BSA.block_sparse_attention_fp8_forward` | FP8 Q64 | `head_dim=128`, MHA, `B=1`, non-causal |
| `(128, 128)` | `BSA.block_sparse_attention_forward` | BF16 Q128 | `head_dim=128`, MHA, `B=1`, non-causal |

```json
{
  "name": "block_sparse",
  "config": {
    "block_size": [64, 64],
    "selection": {"name": "block_topk", "config": {"target_sparsity": 0.8}},
    "backend": {"require": "BSA_ATTN", "implementation": "auto"}
  }
}
```

The adapter passes `selection.indices` and `selection.counts` directly as
`q2k_block_index` and `q2k_block_nums`; it does not call DeepKLOX's internal
router, build a LUT, expand K/V or fall back to dense attention. Both APIs
accept partial sequence tails and per-row counts in `[1, capacity]`. A
`(64, 64)` selection therefore keeps the existing per-64Q granularity, while
`(128, 128)` is a coarser BF16 selection and needs a separate quality gate.

DeepKLOX BSA requires an Intel Xe3P (CRI) device and a DeepKLOX build with BSA
enabled (`DEEPKLOX_BSA=1`). It currently supports MHA only, so GQA/MQA calls are
rejected rather than expanded. The kernel uses the standard
`head_dim**-0.5` scale; custom scales, FP16 inputs, `B>1`, causal masks and
other block widths are rejected at preparation or execution. The provider is
block-sparse-only: dense requests must select a dense backend such as
`FLASH_ATTN` or `TORCH_SDPA`.

DeepKLOX's FP8 external-metadata cache reads `Tensor._version`. Because
inference tensors do not track a version counter, the adapter materializes
normal metadata tensors before the FP8 call.

The Xe3P test suite carries the `Xe3P` hardware marker. The current shared XPU
Buildkite lane selects B60/B70, so the suite is manual-only until an Xe3P CI
lane exists.

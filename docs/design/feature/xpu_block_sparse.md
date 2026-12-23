# Shared block-sparse attention on XPU

This page covers the XPU executor for the shared block selection introduced by
[PR #8335](https://github.com/vllm-project/vllm-omni/pull/8335) and tracked by
[issue #10604](https://github.com/vllm-project/vllm-omni/issues/10604). The
selector, budgets and protected-prefix policy are the shared ones; XPU supplies
an executor only.

## Configuration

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

## Execution contract

The adapter consumes `BlockSelection` unchanged:

- `indices`: `[B, Hq, ceil(Sq / Bq), capacity]` int32, each active prefix
  sorted and unique.
- `counts`: `[B, Hq, ceil(Sq / Bq)]` int32.

Selection stays model-side. The adapter converts the compact selection into the
kernel's gap-encoded lookup table on device:

1. Mask entries at or past `counts` (trailing storage is unspecified).
2. The gap of an active entry is its block ID minus the previous active block ID
   (zero for the first entry), which is exactly the run-length LUT the kernel
   reads.
3. The dense LUT is `[B, Hq, Qblocks, Kblocks]` int32 and `counts` is passed as
   `valid_block_num`.

The dense LUT is built from the compact selection, not by re-deriving a block
map, so no host synchronization or sort is needed. The conversion and kernel
launch are wrapped in a `torch.library.custom_op` named
`vllm_omni::xpu_block_sparse_selected_attention` so `torch.compile` sees an
opaque call; the fake implementation only returns the output shape.

As of `auto-round-lib` 0.17.0, ARK validates the LUT at its dense
`[B, Hq, Qblocks, Kblocks]` shape, so the adapter cannot pass a capacity-sized
LUT. At the 70k-token MiniMax-H3 shape with 56 Q heads, the transient int32 LUT
is about 268 MB for 64Q and 67 MB for 256Q per attention call; account for that
in memory headroom on 24 GB cards.

## Geometry

| `block_size` | Kernel mode | Requirement |
| --- | --- | --- |
| `(256, 64)` | Native 256Q x 64K (`q_tile_override=256`, `sparse_q_block_tokens=256`) | `head_dim=128` |
| `(64, 64)` | 64Q rows; 256Q multirow when the installed kernel supports it | `head_dim` 64 or 128 |

Native 256Q changes selection granularity: one
selection is shared by four 64Q subrows. A `(64, 64)` selection must not be
silently mapped onto the 256Q kernel, and the adapter rejects any other block
geometry. Inputs use BSHD, which maps to the kernel's `NHD` layout without a
transpose; Q/K/V are made contiguous at the op boundary.

Partial heads and sequence tails are bounded by `Sq`/`Skv`; the adapter does not
pad, expand or retile blocks. Causal masks, attention masks and multi-document
packing remain rejected by the shared router.

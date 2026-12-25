# DeepKLOX BSA on Intel XPU

`BSA_ATTN` is an XPU-only block-sparse provider. It reuses the shared
`block_topk` selector and passes its selected block IDs and counts to
[DeepKLOX](https://github.com/intel/DeepKLOX) BSA. DeepKLOX does not run its own
top-k on this path.

## Requirements

- Intel Xe3P (CRI) XPU.
- A DeepKLOX build with BSA enabled (`DEEPKLOX_BSA=1`).
- BF16 Q/K/V with `B=1`, MHA (`Hq == Hkv`), non-causal attention, and
  `head_dim=128`.

Use `block_size` to select the precision:

| `block_size` | Kernel | Selection granularity |
| --- | --- | --- |
| `[64, 64]` | FP8 Q64 | 64-token query and KV blocks |
| `[128, 128]` | BF16 Q128 | 128-token query and KV blocks |

The BF16 path preserves native Q/K/V precision but makes coarser routing
decisions than the 64-token FP8 path. Validate quality separately for each
geometry and sparsity.

## Configuration

Keep the token refiner dense and enable BSA only for MiniMax-H3 DiT blocks:

```bash
vllm serve /path/to/MiniMax-H3/FL2VA --omni --task-type fl2va \
  --diffusion-attention-config '{
    "default": {"backend": "FLASH_ATTN"},
    "per_role": {
      "minimax_h3.dit": {
        "name": "block_sparse",
        "config": {
          "block_size": [64, 64],
          "selection": {"name": "block_topk", "config": {"target_sparsity": 0.8}},
          "backend": {"require": "BSA_ATTN", "implementation": "auto"}
        }
      }
    }
  }'
```

For BF16 execution change `block_size` to `[128, 128]`. `target_sparsity` is the
fraction of candidate KV blocks dropped; the selector rounds the retained
budget to eight blocks. `implementation` must be `auto`.

## Limits

- `BSA_ATTN` is block-sparse only. Dense selection fails with an error; use
  `FLASH_ATTN` or `TORCH_SDPA` for dense roles.
- GQA/MQA is rejected instead of replicating K/V or merging per-head
  selections.
- Only the standard `head_dim**-0.5` scale, BF16 inputs, `B=1`, and the two
  block widths above are supported.
- Causal attention, attention masks, multi-document packing, and custom scales
  are rejected.

## Testing

The Xe3P suite uses the `Xe3P` hardware marker. The current shared XPU CI lane
selects B60/B70, so run it manually on a Xe3P host:

```bash
pytest -m Xe3P tests/diffusion/attention/test_bsa_attn_xpu.py
```

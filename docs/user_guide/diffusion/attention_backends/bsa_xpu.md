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

## Quality status

`BSA_ATTN` is experimental and opt-in. MiniMax-H3 FL2VA joint video/audio
quality is **not qualified**. On a fixed-seed 1344x768, 209-frame, 50-step, 4x
Xe3P Ulysses SP4 run against dense `FLASH_ATTN`, none of the four BSA arms met
the MiniMax-H3 quality gate. Metrics were measured on the decoded MP4 outputs:

| BSA arm | Video LPIPS vs dense (max 0.20) | 32 kHz audio spectral cosine vs dense (min 0.80) | Audio RMS ratio (0.50-2.00) |
| --- | ---: | ---: | ---: |
| FP8 Q64, sparsity 0.9 | 0.602 | 0.478 | 2.03 |
| FP8 Q64, sparsity 0.8 | 0.454 | 0.309 | 0.82 |
| BF16 Q128, sparsity 0.9 | 0.614 | 0.519 | 2.67 |
| BF16 Q128, sparsity 0.8 | 0.531 | 0.304 | 1.07 |

`target_sparsity` is the dropped fraction, so 0.9 and 0.8 retain only 10% and
20% of candidate KV blocks. PSNR and MAE are report-only metrics, not
acceptance gates. A full-video, multi-seed quality-gate follow-up is required
before enabling BSA by default or making model-quality claims.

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

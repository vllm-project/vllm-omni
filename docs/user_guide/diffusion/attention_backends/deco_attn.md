# DeCo-Attention emulation

`DECO_ATTN` emulates the numerics of DeCo-Attention in plain PyTorch and then
calls SDPA. It uses fake quantization only. **It does not make attention
faster; it is slower than BF16 attention.** Use it to measure output quality,
not speed.

## What it computes

For each call with head size 128, no causal mask, no `attn_mask` and no joint
tensors:

- Q and K are rotated with a 128x128 Hadamard matrix (random row signs, seed 0).
- Q and K are quantized to NVFP4 (E2M1 values, E4M3 scale per 16 channels,
  power-of-two scale per head).
- In `deco` mode, a low-rank compensation adds `2 * rank` channels to Q and K.
  One basis per K/V head is computed from sampled rows of Q and K, so
  grouped-query attention is supported.
- V is quantized to FP8 (E4M3) after subtracting the mean of each block of 128
  keys.
- P is not quantized.

All other calls (other head size, causal, masked, joint tensors, or
`Skv < VLLM_OMNI_DECO_MIN_LEN`) run the SDPA path. Each fallback reason is
logged once.

## Environment variables

| Variable | Default | Values |
| --- | --- | --- |
| `VLLM_OMNI_DECO_MODE` | `deco` | `bf16` (reference), `fp8` (Q, K, V in FP8), `nvfp4` (no compensation), `deco` |
| `VLLM_OMNI_DECO_RANK` | `32` | Rank of the compensation basis |
| `VLLM_OMNI_DECO_V` | `fp8` | `fp8` or `bf16` (format of V in `nvfp4` and `deco`) |
| `VLLM_OMNI_DECO_MIN_LEN` | `1024` | Smallest K/V length that uses the emulation |

The variables are read once when the attention layer is created.

## Example: Cosmos3

Use `DECO_ATTN` for the video attention only. Other roles keep their default
backend.

```bash
VLLM_OMNI_DECO_MODE=deco \
vllm-omni serve <cosmos3-model> \
  --diffusion-attention-config '{"per_role":{"cosmos3.gen":{"backend":"DECO_ATTN"}}}'
```

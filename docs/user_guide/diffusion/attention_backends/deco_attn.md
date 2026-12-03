# DeCo-Attention emulation

`DECO_ATTN` emulates the numerics of DeCo-Attention in plain PyTorch and then
calls SDPA. It uses fake quantization only. **In the emulation modes it does
not make attention faster; it is slower than BF16 attention.** Use these modes
to measure output quality, not speed. The `kernel` mode runs the real DeCo
kernels (see below).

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
| `VLLM_OMNI_DECO_MODE` | `deco` | `bf16` (reference), `fp8` (Q, K, V in FP8), `nvfp4` (no compensation), `deco`, `kernel` (real kernels) |
| `VLLM_OMNI_DECO_RANK` | `32` | Rank of the compensation basis (ignored by `kernel`: rank 32) |
| `VLLM_OMNI_DECO_V` | `fp8` | `fp8` or `bf16` (format of V in `nvfp4` and `deco`; ignored by `kernel`: FP8 V) |
| `VLLM_OMNI_DECO_MIN_LEN` | `1024` | Smallest K/V length that uses the emulation |

The variables are read once when the attention layer is created.

## Kernel mode

`VLLM_OMNI_DECO_MODE=kernel` runs the DeCo-Attention CuTe DSL kernels of
TensorRT-LLM PR #22614, vendored in
`vllm_omni/diffusion/attention/backends/deco_kernels/` (see its `README.md`).
The kernels use rank 32 and FP8 V (E4M3, V smoothed over 128 keys).

- **GPU support:** the `tcgen05` kernels run on SM100, SM103 and SM107
  (B200, GB300, Rubin) with FP8 PV. The `sm120` kernels are vendored too, but
  the backend only uses the FP8 PV format (`pv="fp8"`). The package needs
  `nvidia-cutlass-dsl` 4.8.x.
- **Native GQA:** the `tcgen05` kernels take K and V with fewer heads than Q
  (the Q head count must be a multiple of the K/V head count). K' and V stay
  at the K/V head count. The preparation computes one compensation basis per
  K/V group (the K/V head and its Q heads). Native GQA is validated on
  SM100 (B200) only. The `sm120` kernels take equal head counts only. See
  `deco_kernels/NOTICE.md` for the changes to the vendored code.
- **Q padding:** the kernels take Q and K of one length. When `Sq < Skv`, Q is
  zero-padded at the front to `Skv` rows (text keys come first in Cosmos3, so
  the video queries are the last rows) and the last `Sq` rows of the output
  are returned.
- **Fallback:** a call with `Sq > Skv` or a dtype other than BF16 runs the SDPA
  path. The other fallback reasons above apply too.
- The first call compiles the kernels (several seconds).

## Example: Cosmos3

Use `DECO_ATTN` for the video attention only. Other roles keep their default
backend.

```bash
VLLM_OMNI_DECO_MODE=deco \
vllm-omni serve <cosmos3-model> \
  --diffusion-attention-config '{"per_role":{"cosmos3.gen":{"backend":"DECO_ATTN"}}}'
```

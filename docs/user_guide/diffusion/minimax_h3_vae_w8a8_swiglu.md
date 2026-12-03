# MiniMax H3 Video VAE W8A8 + SwiGLU

The native MiniMax H3 Video VAE decoder can opt into the MindIE-SD W8A8 QBMM + SwiGLU operator on Ascend 910B. This option is disabled by default and is independent of the RMSNorm and RoPE proposal in [PR #9414](https://github.com/vllm-project/vllm-omni/pull/9414).

```bash
vllm serve /path/to/MiniMax-H3/Ref2VA --omni --trust-remote-code \
  --additional-config '{"video_vae_w8a8_swiglu": true}'
```

Set the option to `false`, or omit it, to retain the original floating-point decoder. The value must be a JSON boolean; strings, numbers and explicit `null` are rejected before checkpoint loading. Both the full H3 pipeline and the standalone decoder consume this option. It requires a matching MindIE-SD plugin and OPP exporting `torch.ops.mindiesd.eagle_quant_batch_matmul_swiglu_vae`; vLLM-Omni does not install the operator binary.

Only biased SiLU-gated FFN expansion linears are quantized. Every transformer block must expose that native expansion, with `w1.out_features == 2 * w2.in_features` and a positive `w2.in_features` divisible by 16 for NZ weights; installation validates all blocks, constructs all adapters before assigning any, is idempotent, and rejects a partially installed decoder. Weights use symmetric INT8 per-channel quantization and activations use the native dynamic quantizer. FP32 bias is added inside the quantized matmul; each projected channel is rounded to FP16 before FP32 SwiGLU, and the final output is FP16. The output projection and encoder retain their original computation.

The INT8 weight buffer has `[N,K]` logical dimensions, is packed to FRACTAL_NZ on NPU, and uses `transpose_x2=True`. CPU residency restores ND storage; the adapter repacks it before the next call while preserving the buffer object held by the stager. Installation occurs before temporal patches and residency snapshots.

This option requires the native NPU decoder. It cannot be combined with an encode-only VAE, LiteVAE, a replacement NVFP4 decoder, or Video VAE MXFP8. It is not jointly validated with `video_vae_fused_ops=true` on Ascend A5. The INT8 conversion changes the floating-point model's output; preservation of the split W8A8 projection boundary is a separate fusion contract. No equivalence to the unquantized model or end-to-end speedup is implied.

The owning [diffusion model integration contract](../../design/module/diffusion/diffusion_model_integration.md) applies. CPU regression coverage is in `tests/diffusion/models/minimax_h3/test_minimax_h3_vae_w8a8_swiglu.py`; device accuracy and layout comparisons use the paired MindIE-SD tests and the evidence attached to the PR.

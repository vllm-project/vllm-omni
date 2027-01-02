# MiniMax-H3 optimized operators

This package contains eager optimizations whose contracts are specific to the
MiniMax-H3 model implementation. Keeping them beside the model is intentional,
not an assumption that their underlying operations can never be shared.

## Why model-owned

The optimized path must preserve the H3 VAE's exact operation order, dtype and
rounding behavior, tensor layout, execution mode, and remote-code contract. A
kernel that implements a mathematically similar expression may still change the
decoded video, and a kernel that is beneficial on one platform may regress on
another. The model package therefore owns the capability checks, per-operation
input guards, reference fallbacks, numerical evidence, and performance evidence.

This placement is one point in the design space being discussed in the
[diffusion operator-boundary RFC](https://github.com/vllm-project/vllm-omni/issues/6305).
If that RFC establishes a suitable shared tier for any of these operations,
migration can be handled separately without weakening the current contract.

## Current boundary

For the existing bit-exact operator sets, the VAE installer validates the
official model structure before making any change. It then binds the selected
operator set, reuses Omni's existing
`SiluAndMul`, and materializes only the decoder-block Linear weights in the FP16
dtype already selected by decode autocast. Unsupported model contracts, tensor
inputs, execution modes, and devices retain the original implementation.

The encoder installer (`install_h3_vae_encoder_fusion`, SM90 only) fuses the layout copy,
SiLU, and reflect/causal padding in front of each padded encoder convolution into one
bit-exact Triton kernel; `VLLM_OMNI_H3_VAE_ENCODER_FUSION=0` keeps the checkpoint forwards.
That switch is a temporary rollback (Deprecate/remove in the environment-variable inventory),
to be removed once the fused encoder has shipped in a release without regression reports.
On H200 the first `encode_video` of a process JIT-compiles its 10 kernel variants: about
+2.9 s with an empty Triton cache and +0.7 s with a populated one (checkpoint encoder: +0.3 s).

Hardware dispatch is an explicit allowlist. SM89, SM90, SM100, SM103, and SM120 are enabled;
other capabilities fall back to the reference path. Bit-exact full-decode and
operator evidence has been collected on SM89, SM90, and SM120, with independent full-decode and
stress validation on SM103. Enabling a target and claiming it as validated are
kept separate so the evidence remains clear.

Eligible native Ascend non-A5 (A2/A3) decoders enable the fused RMSNorm, RoPE
and SwiGLU operators by default; A5 decoders keep the reference operators by
default. Set `--additional-config '{"video_vae_fused_ops": false}'` to disable
fusion on any NPU, or `true` to opt in on A5. For
`minimax_h3_disaggregated_decode`, set the same key in the decoder stage's
`additional_config`. The NPU installer reads this boolean from the stage's
diffusion configuration and rejects non-boolean values. Fusion is independent
of MXFP8 selection. Unsupported decoder structures and RMSNorm or RoPE inputs
retain the reference operations.
Set `MINIMAX_H3_VAE_DECODER_VIT_ROPE_TORCH_COMPILE=1` at startup to let the
checkpoint manage RoPE compilation while allowing the other NPU fusions.
The NPU kernels can differ from the reference in floating-point rounding. Full
decoded-output validation of the non-A5 default on Ascend910_9382 measured
video PSNR average 48.09 dB (min 44.70 dB), bit-identical audio PCM, and
non-bit-identical MP4 output; A5 remains opt-in pending maintainer agreement on
its quality criteria.

## Extending platform support

Validation and improvements for other platforms are welcome. A contribution
should keep the model-facing installation path unchanged and add a complete
operator-set entry with conservative fallback behavior. Please include:

- the GPU product, compute capability, driver, CUDA, PyTorch, and Triton versions;
- representative production shapes plus edge-shape and unsupported-input tests;
- complete decoded-output comparison against the reference path;
- direct numerical checks for every optimized operation;
- warmed latency measurements for both complete decode and individual operations;
- tests proving that unsupported targets and contracts still use the reference path.

Bitwise equality is the numerical contract for the bit-exact operator sets
above. For platforms whose fused kernels differ in rounding (such as Ascend
NPU), the default path must be accompanied by full decoded-output accuracy
evidence and an explicit quality contract agreed with maintainers.

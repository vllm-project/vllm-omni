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

Hardware dispatch is an explicit allowlist. SM89, SM90, SM100, SM103, and SM120 are enabled;
other capabilities fall back to the reference path. Bit-exact full-decode and
operator evidence has been collected on SM89, SM90, and SM120, with independent full-decode and
stress validation on SM103. Enabling a target and claiming it as validated are
kept separate so the evidence remains clear.

Eligible native Ascend A5 decoders use the reference operators by default.
To opt into fused RMSNorm, RoPE and SwiGLU, set
`--additional-config '{"video_vae_fused_ops": true}'`. For
`minimax_h3_disaggregated_decode`, set the same key in the decoder stage's
`additional_config`. The A5 installer reads this boolean from the stage's
diffusion configuration. Fusion is independent of MXFP8 selection. Unsupported
decoder structures and RMSNorm or RoPE inputs retain the reference operations.
Set `MINIMAX_H3_VAE_DECODER_VIT_ROPE_TORCH_COMPILE=1` at startup to let the
checkpoint manage RoPE compilation while allowing the other A5 fusions.
The A5 kernels can differ from the reference in floating-point rounding.
Before enabling them by default, validate the full decoded output and agree
with maintainers on the quality criteria.

## Extending platform support

### Experimental NPU encoder temporal padding

`VLLM_OMNI_H3_VAE_TEMPORAL_PAD_FUSION=1` opts into a separate encoder-only
Conv3D path. It is disabled by default and read at NPU video VAE construction;
`true`/`on` also enable it, `0`/`false`/`off` or an empty value disable it,
and any other value raises `ValueError`. Restart workers when changing it.
This temporary model switch is classified as deprecate/remove: remove it or
move validated behavior into the normal operator dispatch after device
accuracy and latency qualification.

The loaded checkpoint must expose `EncoderFCN3D` and its concrete
`SpatialParallelConv3d`, with a CPU-probed causal padding contract. In eager
FP32 inference, D=17, temporal kernel 3, dilation 1, groups 1, and temporal
stride 1 or 2, the path replaces the explicit left two-frame zero pad with
Conv3D's symmetric `(2, 0, 0)` padding, then keeps the original output prefix.
Spatial padding retains the checkpoint's operation. The cropped output is a
view and may be non-contiguous; downstream layout cost must be included in
device measurements. Other shapes, devices, spatial parallelism, training,
gradients, autocast, hooks, and compilation use the original forward.

CPU operator tests cover prefix equivalence and the fallbacks. Public NPU
bitwise accuracy, complete encoding latency, and end-to-end media checks have
not been run; mathematical equivalence alone does not establish those gates.

### Platform qualification

Validation and improvements for other platforms are welcome. A contribution
should keep the model-facing installation path unchanged and add a complete
operator-set entry with conservative fallback behavior. Please include:

- the GPU product, compute capability, driver, CUDA, PyTorch, and Triton versions;
- representative production shapes plus edge-shape and unsupported-input tests;
- complete decoded-output comparison against the reference path;
- direct numerical checks for every optimized operation;
- warmed latency measurements for both complete decode and individual operations;
- tests proving that unsupported targets and contracts still use the reference path.

Bitwise equality is the current numerical contract. If a platform cannot meet
it, please discuss the proposed quality contract and validation criteria before
changing the default path.

# Diffusion Graph Fusion Passes

Tracking RFC: [#11389](https://github.com/vllm-project/vllm-omni/issues/11389).

Diffusion transformers compile through plain `torch.compile` (see
[Regional Compilation](../../user_guide/diffusion/regional_compilation.md)),
not through vLLM's `VllmBackend`, so vLLM's post-grad fusion passes never run
on them. This feature adds an opt-in post-grad pass manager for the diffusion
compile path and a first device-agnostic pass that fuses an activation into the
quantizer that consumes it.

## Scope

The first pass, `act_quant`, rewrites

```text
h = silu(x[..., :F]) * x[..., F:]      # native or _C.silu_and_mul
q, s = quant_op(h, *extra_args)        # e.g. MXFP4 / MXFP8 online quant
```

into a single platform fused op `q, s = fused_op(x, ...)`. Without the fusion
the activation output `h` (`[M, F]`, BF16/FP16) is written to device memory and
read back by the quantizer; the fused op reads `x` once and writes only the
quantized tensor and scales.

The pass reuses vLLM's matcher infrastructure (`VllmFusionPatternMatcherPass`,
`VllmPatternReplacement`, `MatcherSiluAndMul`, `QuantKey`), so pattern shapes
stay aligned with vLLM's `fuse_act_quant`. The omni-specific parts are the
diffusion pass manager, the platform fusion registry, and the match guards.

## Components

| Component | Location | Responsibility |
| --- | --- | --- |
| Fusion registry | `vllm_omni/diffusion/compilation/fusion_registry.py` | `FusionKey(act, QuantKey)` → `FusedOpSpec` contract |
| Pass | `vllm_omni/diffusion/compilation/passes/act_quant_fusion.py` | Patterns, guards, rewrite |
| Pass manager | `vllm_omni/diffusion/compilation/pass_manager.py` | Builds, caches, and injects the post-grad pass |
| Platform hook | `OmniPlatform.get_diffusion_fused_ops()` | Returns the platform's specs (`{}` by default) |
| XPU ops | `vllm_omni/platforms/xpu/fused_ops.py` | `vllm_omni::xpu_silu_mul_mxfp{4,8}_quant` |

### Platform contract

A platform opts in by returning `{FusionKey: FusedOpSpec}` from
`get_diffusion_fused_ops()`. A `FusedOpSpec` declares:

- `quant_op` / `fused_op`: the unfused quantizer to match and its fused
  replacement. Both must return the same `(q, scales)` dtypes and shapes.
- `group_size`, `quant_extra_args`, `supported_input_dtypes`.
- `validate_match` (optional): reject a match from the activation input, for
  example on shape or alignment limits of the kernel.
- `bind_fused_args` (optional): map the activation input to the fused op's
  arguments.
- `variant_id`: bump when kernel semantics change.

Every spec field that changes the rewrite is part of `FusedOpSpec.identity()`
and therefore of the pass `uuid()`, which keys Inductor's FX graph cache.

The pass itself has no device-specific logic: adding a platform only requires
the fused kernels and their specs.

### Match guards

Inductor's pattern matcher ignores integers in the generic pattern, so the pass
verifies each match before rewriting:

- the activation input is split into `[gate | up]` halves on the last dim, with
  the gate slice first (native SiLU form);
- the optional flatten before the quantizer only merges leading dims (rows are
  preserved);
- `F` is divisible by `group_size`, the input dtype is supported, and the
  quantizer has no extra keyword arguments;
- the activation output has no other users (enforced by the matcher);
- `validate_match` accepts the input.

A rejected match leaves the graph unchanged.

The MX quantizer outputs (`float8_e8m0fnu` scales, packed FP4) are dtypes that
Inductor cannot code-generate, so `PatternMatcherPass.apply` would skip them as
anchors. The pass allows only the `getitem`s of a registered `quant_op` while it
runs; the replacement is an opaque custom op, so no Triton code is generated for
these nodes.

### Integration

`DiffusionModelRunner.load_model` builds the manager once when compilation is
enabled and `diffusion_fusion_passes` is non-empty, and sets it as active.
`regionally_compile` and the full-granularity path merge it into the Inductor
options as `post_grad_custom_post_pass` through `with_fusion_passes()`. The
manager is skipped when:

- `enforce_eager` is set or the platform does not support Inductor;
- the platform registers no specs, or no pattern can be built;
- the compile backend is not Inductor, or the caller already set
  `post_grad_custom_post_pass` (a warning is logged).

Pipelines that call `torch.compile` directly, or keep their transformer eager
in `setup_compile()` (for example MiniMax-H3's DiT), are not rewritten.

## XPU example

On Intel XPU (CRI), `get_xpu_diffusion_fused_ops()` registers MXFP4 and MXFP8
specs when both `torch.ops.vllm.xpu_mxfp{4,8}_quantize` and the
vllm-xpu-kernels fused kernels (`_C.silu_and_mul_per_token_group_quant_mxfp4`,
`_C.silu_and_mul_per_block_quant`) are available. The fused
custom ops return the same dtypes as the unfused quantizers (`float4_e2m1fn_x2`
or `float8_e4m3fn` data, `float8_e8m0fnu` scales), so the downstream GEMM is
unchanged.

## Adding a fusion

1. Implement the fused kernel and register it as a custom op with a fake
   implementation.
2. Return a `FusedOpSpec` for the matching `FusionKey` from the platform's
   `get_diffusion_fused_ops()`.
3. Add unit coverage with a fake quantizer, as in
   `tests/diffusion/compilation/test_act_quant_fusion.py`.

New activation or norm patterns follow the same registry and pass-manager
structure as separate passes listed in `SUPPORTED_FUSION_PASSES`.

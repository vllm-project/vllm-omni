# Configurable VAE dtype

This document describes the `vae_dtype` option for the Helios pipeline: what
it controls, how it affects numerical fidelity beyond decode, and measured
end-to-end trade-offs on Ascend.

---

## Overview

Helios previously hardcoded FP32 when loading the shared Wan VAE
(`AutoencoderKLWan`). `OmniDiffusionConfig.vae_dtype` makes that weight dtype
configurable independently of the diffusion model:

- Accepted values: `float32` (default), `float16`, `bfloat16`. The mapping is
  a closed map (`VAE_DTYPE_NAMES` in `vllm_omni/diffusion/data.py`), so alias
  spellings such as `float` or `half` are rejected.
- The value is validated at the config boundary (`resolve_vae_dtype` is
  called in `OmniDiffusionConfig.__post_init__`) and again before any heavy
  `from_pretrained` call in the pipeline, so an invalid value fails fast.
- With the option unset, Helios keeps loading the VAE in FP32; no other
  pipeline default changes.

## Semantics: encode and decode, not just decode

The Wan VAE is a single shared module used both to encode conditioning inputs
(image / video conditioning latents) and to decode generated output latents.
`vae_dtype` therefore changes the precision of **both** paths:

- **Decode**: output latents are decoded by the BF16 VAE. The error is a
  single pass and stays local to the rendered pixels.
- **Encode (conditioning)**: conditioning images/videos are encoded by the
  BF16 VAE. The quantization error enters the diffusion model as a perturbed
  conditioning latent and is amplified through iterative sampling, so
  generation trajectories diverge from the FP32 run even though the latent
  noise seed is identical.

Consequently `vae_dtype` should be described as an end-to-end precision
knob, not a decode-only knob. Deployments that require FP32-grade
reproducibility of conditioned generations, or maximum conditioning
fidelity, should keep the option unset.

## Measured A/B on Ascend 910C

End-to-end A/B comparing the default FP32 VAE against
`vae_dtype=bfloat16`, everything else identical.

| Setting | Value |
| --- | --- |
| Model | Helios-Base, image-conditioned (I2V) |
| Hardware | Ascend 910C, tensor parallel 4 |
| Resolution / frames | 384x640, 33 frames |
| Sampling | 10 steps, guidance scale 5.0, seed 42 |
| Metric | PSNR of BF16-run frames against FP32-run frames |

Determinism control: two FP32 runs with the same seed produced
**bit-identical** frames, so NPU non-determinism contributes nothing and all
FP32-vs-BF16 differences below are attributable to the dtype change.

| Metric | FP32 (default) | BF16 (`--vae-dtype bfloat16`) |
| --- | --- | --- |
| End-to-end generation time | 22.72 s | 21.46 s (~5% faster) |
| PSNR vs FP32 reference | — | 28.65 dB |
| Per-frame abs diff vs FP32 (normalized pixels), p50 / p99 / max | — | 0.002 / 0.161 / 0.972 |
| Per-frame PSNR range vs FP32 | — | 26.7–30.1 dB |

Observations:

- The end-to-end speedup is modest (~5%) because the VAE is a small fraction
  of total runtime at TP4 with 10 sampling steps. Decode-only micro-benchmarks
  show a much larger ratio (1.79x on a single 910 A3 die at 480x832 with 9
  latent frames), which is why end-to-end numbers should be used when
  deciding whether to enable the option.
- Frame-level differences are small but visible in the tail (p99 0.161),
  consistent with the conditioning-encode error being amplified through
  sampling: later frames drift slightly more (trajectory divergence), rather
  than showing a uniform per-pixel degradation.

### When to enable

- Latency-sensitive deployments where a ~5% end-to-end gain matters and the
  output tolerance accepts ~28-30 dB PSNR against the FP32 reference.
- Decode-throughput-bound workloads (large resolution, many latent frames),
  where the VAE share of runtime — and therefore the gain — is larger.

### When not to enable

- Regressions that compare outputs bit-exactly or at FP32-grade PSNR against
  a reference implementation.
- Conditioning-heavy workloads where encode fidelity of the first frames is
  critical; BF16 encoding of the conditioning input perturbs the whole
  trajectory.

## How to set

CLI:

```bash
vllm serve <model> --vae-dtype bfloat16
```

Or in an OmniDiffusionConfig-based deployment config:

```python
OmniDiffusionConfig(vae_dtype="bfloat16")
```

Only `HeliosPipeline` reads this option today; other diffusion models ignore
it and keep their existing VAE loading behavior.

## Testing

`tests/diffusion/models/helios/test_vae_dtype.py` covers the default
(FP32), each supported dtype, and invalid values, all in isolation without a
running runtime.

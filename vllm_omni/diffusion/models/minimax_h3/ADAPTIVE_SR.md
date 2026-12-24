# Adaptive MiniMax-H3 Ref2VA inference

Use the same code on the encoder and diffusion workers. Run in request
mode with TP=1, eager execution, no AdaLN sidecar, no lossy cache or
offloading, and a single Ref2VA Turbo LoRA at scale 1. Use
`lora_application=runtime` so student projections run on every layer. Supply
`adaptive_sr_bundle` in the worker additional config, pointing at a trusted
FlashGen phase C inference bundle with the matching Turbo filename.
Set `H3_SR_2D_PATH` on every worker to the dual-scale LBH 2D conv v1 BF16
safetensors file. The bundle supplies the frozen 3D state. For a phase B
preview only, set `adaptive_sr_allow_preview` to true in the worker config.

Use `quality=lossless`, Euler and even pixel dimensions. Pass
`{"task": "ref2va", "adaptive_sr": true}` in the extra arguments to use
the trained split. Omit `adaptive_sr` to keep the native pipeline, including
its independent `latent_upscale` and `latent_refine` options. Do not combine
adaptive SR with those options, step-index attention schedules, editing,
continuation or layout overrides.

| LR + HR | num_inference_steps | Ref2VA Turbo | Video / audio shift |
| --- | --- | --- | --- |
| 6 + 2 or 5 + 3 | 8 | 8step_v1.1_768p | 6 / 3 |
| 3 + 1 | 4 | 4step_v0.1 | 12 / 3 |

For a per-request experiment above 384p, set
`{"task": "ref2va", "adaptive_sr": {"lr_steps": 5, "refine_steps": 3}}`.
Both counts must be positive integers and sum to the active Turbo step
count. Changing the split shifts the noise boundary without retraining the
students. Prefer a bundle trained for that split. A 3+1 request requires
a matching four-step hybrid bundle and Turbo LoRA.

| Requested short side | LR sampling | Bridge |
| --- | --- | --- |
| Up to 384 | Native unless Pika preview is configured | None |
| Above 384 and below 768 | 384 short edge | LBH 2D, tier 1, target size |
| 768 or higher | Half the aligned HR canvas | LBH 3D, exact 2x |

For a 384x672 LR-only preview, set `adaptive_sr_pika_checkpoint` in the worker
additional config to the raw attention-only student state dict instead of a
phase C bundle. Activate the matching six-step Pika Ref2VA LoRA at scale 1
with shifts 12/3, six steps, lossless quality and `adaptive_sr=true`.
The request seed initializes the paired 768x1344 noise and audio. The five
subsequent paired noise draws use the training stream seeded at 127.
Omit `adaptive_sr` to run the base adapter without the student.
For parity checks, keep the DiT backend and sequence-parallel degree fixed.
Matching the sampler does not establish parity across different DiT runtimes.

LR updates use paired video noise and the original audio noise.
After SR and the residual Adapter, the native refine schedule selects
the last `refine_steps` updates. The bundle's `config.renoise_variant` selects
`fullband` (native interpolation of the entire video latent) or `highband`
(preserve low frequencies, the default for older bundles). The phase C
objective must match, e.g. `hr8_renoise_fullband` for full-band 6+2.
Both variants re-noise the full audio latent and reuse the original noise
at each modality's sigma at index `lr_steps`. Routing
uses the requested dimensions before padding. Decode crops the result
to the requested size. Test geometry, student hook cleanup, schedule
slicing and routing with `tests/diffusion/models/minimax_h3/test_adaptive_sr.py`.

# Adaptive MiniMax-H3 Ref2VA inference

Use the same code on the encoder and diffusion workers. Run in request
mode with TP=1, eager execution, no AdaLN sidecar, no lossy cache or
offloading, and a single Ref2VA Turbo 8-step LoRA at scale 1. Supply
`adaptive_sr_bundle` in the worker additional config, pointing at a trusted
FlashGen phase C inference bundle with the matching Turbo filename.
Set `H3_SR_2D_PATH` on every worker to the dual-scale LBH 2D conv v1 BF16
safetensors file. The bundle supplies the frozen 3D state. For a phase B
preview only, set `adaptive_sr_allow_preview` to true in the worker config.

Set `quality` to `lossless`, request eight Euler steps with video/audio shifts
6 and 3 and pass `{"task": "ref2va", "adaptive_sr": true}` in the extra
arguments. Provide explicit even pixel dimensions. Do not combine this
path with another upscaler, refine pass, continuation, layout overrides
or editing. Omitting the opt-in preserves the default pipeline.

| Requested short side | LR sampling | Bridge |
| --- | --- | --- |
| Up to 384 | Native | None |
| Above 384 and below 768 | 384 short edge | LBH 2D, tier 1, target size |
| 768 or higher | Half the aligned HR canvas | LBH 3D, exact 2x |

The six LR updates use paired video noise and the original audio noise.
After SR and the residual Adapter, re-noise the video high band and full
audio at sigma index 6, then perform the final two HR updates. Routing
uses the requested dimensions before padding. Decode crops the result
to the requested size. Test geometry, student hook cleanup, schedule
slicing and routing with `tests/diffusion/models/minimax_h3/test_adaptive_sr.py`.

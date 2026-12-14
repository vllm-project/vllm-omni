# Diffusion review questions

Trace a representative request through the change. Follow only the affected
parts of the [diffusion path](../../review-pr/references/modules/diffusion.md)
and its [acceleration features](../../review-pr/references/features/diffusion-acceleration.md).
Reuse evidence from the applicable checklists.

## What belongs in the change?

- **Scope.** Name the bottleneck or defect. For each group of edits, ask what
  breaks if it is reverted. Keep required loading, fallback, tests and docs.
  Separate independent gains before attributing them. Suggest splitting
  unrelated cleanup when the change stands on its own. For example, a
  checkpoint loader change may be essential to a new offload path even
  though only the transfer itself gets faster.
- **Simplicity.** Count work per model load, request, denoising step and block.
  Can a repeated conversion or allocation move out of the loop? Check what
  varies with timestep, conditioning, device and request before caching.
  Removing a layout guard can introduce a copy on every fallback call.
- **Abstraction.** Find the existing implementation in Omni or vLLM. Check
  whether model-specific math belongs in the pipeline, device selection in
  a backend, or shared policy in the runtime. Consolidate repeated decisions
  when their invariants and lifetimes match. Name the smaller alternative
  and how to verify it before recommending a refactor. Check whether
  caller-specific flags in a proposed abstraction hide different contracts.

## Which behavior is at risk?

Pick a representative supported case and the boundary most likely to fail.
Verify that the relevant test reached that path and checked its output.
For a new default, verify how to recover the reference behavior. Check
unsupported combinations for a safe fallback or an actionable error.

| Changed path | Targeted question |
| --- | --- |
| Pipeline or scheduler | Do the effective timesteps, initial noise, conditioning order, masks and guidance match the intended sampler? Check CFG on/off when branch packing changes. |
| DiT, attention or quantization | Which kernel actually runs for the measured shape, strides, dtype and device? Exercise a fallback or disabled path. Check compilation and graph replay when affected. |
| Cache, batching or adapters | After changing the prompt, shape or LoRA, or cancelling one request, can stale state or another request's generator affect the next output? |
| Parallelism or offload | Check shard padding, gather order, collective symmetry and buffer lifetime. Can a transfer or the next step overwrite data still in use? Compare with a supported single-rank path. |
| VAE and output conversion | Check tiling seams, odd sizes, cropping, range and channels. For video, check frame order, length and temporal boundaries. Include encoding cost in serving claims. |

## What does the evidence establish?

- **Quality.** Use the [reference contract](../../diffusion-accuracy-test/references/reference-contract.md).
  Align actual inputs, checkpoint, schedule and initial noise where applicable.
  Equal seeds can produce different noise. For drift, locate the first mismatch
  in conditioning, step predictions, final latents or decoded output. Check
  the final image, video or audio after the full denoising schedule. Separate
  bitwise equality, numerical tolerance and perceptual quality. Surface any
  proposed change to the default quality contract for an owner decision.
- **Performance.** Use the [measurement contract](../../diffusion-perf-test/references/measurement-contract.md).
  Compare against the existing dispatched path with matched work. Separate
  fewer steps or lower resolution from faster execution of the same workload.
  Compare repeated end-to-end results and peak memory with stage timings.
  Keep diagnostic profiling separate. Distinguish client concurrency, server
  batch size and queue time. If a claimed gain exceeds the time the affected
  stage could save, check overlap, configuration and measurement noise.
  Account for added synchronization, layout copies, compilation and memory
  costs at the request shapes the PR claims to improve.

Keep the author report short. For each material issue, give the location,
affected request, observed effect and smallest fix or missing check. Label
unverified configurations explicitly. A proposed cleanup alone is advisory.

# Diffusion review questions

Trace a representative request through the change. Follow only the affected
parts of the [diffusion path](../../review-pr/references/modules/diffusion.md)
and its [acceleration features](../../review-pr/references/features/diffusion-acceleration.md).
Reuse evidence from the applicable checklists.

## What belongs in the change?

Name the bottleneck or defect. For each group of edits, ask what would
break if you reverted it.

| Role in the change | Recommendation |
| --- | --- |
| Direct fix or speedup | Keep it and identify the affected request. |
| Required loading, fallback, tests or docs | Keep it and explain the dependency. A new offload path may need a loader change. |
| Independent optimization | Measure it separately before attributing a gain. Consider a separate PR. |
| Unrelated refactor or formatting | Split the refactor or drop incidental edits. |

Count conversions and allocations per load, request, denoising step and block.
Before moving work out of a loop, identify what varies with
timestep, conditioning, device and request. Removing a layout guard may
add a copy to every fallback call.

Use the simplification pass to check ownership. Does a fix belong to one
pipeline, a device backend or the shared runtime? Compare a second caller's
state lifetime and output contract before extracting a shared policy.
For example, moving a PIL transfer into the runtime must preserve callers
that expect device tensors.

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
  Check actual steps, resolution, per-rank shapes and memory budgets.
  Separate client concurrency, batch size and queue time. Keep diagnostic
  profiling separate from timing runs. If a gain exceeds what the affected
  stage could save, check overlap, configuration and run-to-run variation.

## Does the benefit justify the complexity?

Check the actual baseline. If the default already fuses matrix multiplication
and activation in Triton, compare the new kernel against that fused path at
the same shape, precision and device. Verify dispatch in the end-to-end run.

What would users lose if the new path were removed? Weigh repeatable
end-to-end latency, throughput or peak memory gains against new layout
state, copies, synchronization, fallback paths and maintenance. Could
extending the existing path capture most of the benefit?

If the gain falls within measurement noise, narrow the claim or ask for
better evidence. For a repeatable but workload-specific gain, explain the
trade-off between default and opt-in behavior for the owner to decide.
A cleanup preference alone is advisory.

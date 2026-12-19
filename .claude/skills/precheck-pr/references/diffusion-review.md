# Diffusion review questions

Trace one request through the affected [diffusion path](../../review-pr/references/modules/diffusion.md)
and [acceleration features](../../review-pr/references/features/diffusion-acceleration.md).
Reuse the evidence gathered in Step 4.

## What belongs in the change?

Name the bottleneck or defect. What breaks if each group of edits is reverted?

| Role | Action |
| --- | --- |
| Direct fix or speedup | Identify the affected request. |
| Required loading, fallback, tests or docs | Keep and explain the dependency. A new offload path may need a loader change. |
| Independent optimization | Measure separately. Consider splitting it out. |
| Unrelated refactor or formatting | Split the refactor or drop incidental edits. |

Count work per load, request, denoising step and block. Before moving a
conversion out of a loop, check what varies with timestep or conditioning.
Before moving a model fix into the runtime, compare a second caller's
lifetime and output contract. A shared PIL transfer must preserve callers
that expect device tensors.

## Which behavior is at risk?

Check a supported request and the boundary most likely to fail. Verify
fallback or an actionable error for unsupported combinations.

| Changed path | Targeted question |
| --- | --- |
| Pipeline or scheduler | Do noise, timesteps, masks and conditioning match the sampler with CFG on and off? |
| DiT, attention or quantization | Which kernel runs for the actual per-rank shape, strides, dtype and device? Check fallback and graph replay when affected. |
| Cache, batching or adapters | Can a prompt or LoRA change, cancellation or another request leak state into the next output? |
| Parallelism or offload | Do ranks agree on padding, gather order and collectives? Can a transfer overwrite a live buffer? |
| VAE or output | Check seams, odd sizes, cropping, channels and video frame order. Include encoding cost in serving claims. |

Use the [quality checks](../../diffusion-accuracy-test/references/reference-contract.md)
to align initial noise and compare final outputs. Equal seeds alone do
not establish equal inputs. Flag changes to default quality for the owner.

## Does the benefit justify the complexity?

Use the [measurement checks](../../diffusion-perf-test/references/measurement-contract.md)
to verify dispatch and isolate gains. If Triton already fuses the operation,
compare against that path with matched work and memory budgets. If a gain
exceeds what the affected stage could save, check overlap and configuration.

Weigh repeatable end-to-end gains against new layout state, copies,
synchronization and fallback paths. Could a simpler change capture most
of the benefit? Narrow claims if gains fall within measurement noise.
For workload-specific gains, explain the default versus opt-in trade-off.

# Check implementation boundaries

Apply each relevant check to changed behavior, including model-local code,
shared framework changes and single-line follow-ups. For a large integration,
group the diff by behavior and account for every changed dispatch decision.
A successful run of the recommended configuration covers only that path.

Before implementation, identify the existing owner and the cases that must
keep working. At review time, record the following in working notes for each
affected decision. Group consumers only when they share the same constraint.

```text
changed path:line -> owner and selection rule -> actual consumer
  -> contrasting case (where applicable) -> observed behavior and evidence
```

## Follow the decision to its consumers

- **Model code.** Compare new helpers, copied pipelines and local overrides
  with the existing hook, shared operation or upstream implementation. Which
  checkpoint, layout or lifecycle difference requires the fork? Flag a second
  implementation when the same owner already handles the case and a fix would
  have to land twice. Keep genuinely model-specific math local.
- **Shared code.** Trace the motivating caller and an existing unrelated
  caller through the changed default, dispatch or fallback. If there is no
  second caller, check the framework contract with a focused test. Look for a model
  name or private flag in shared policy where a registered hook already fits.
- **Hardware.** Separate what can run from what runs by default. Identify the
  actual platform, instruction, dtype, layout or resource requirement of each
  operation behind a device check. A measured device-specific default can be
  valid. A device name alone does not explain why a portable operation needs
  that device. Compare enabled, disabled and unavailable paths through the
  dispatcher, including fallback or explicit rejection where required.
- **Configuration.** List the operations controlled by each new or changed
  config class, preset or flag. Trace defaults and explicit overrides through
  normalization to each consumer. For independent A and B, check A alone,
  B alone, both and neither where supported. Can an existing config select
  A without adopting B? Accept presets that preserve overrides and bundles
  with a demonstrated dependency. Do not demand a public flag per kernel.

For example, if one accelerator check selects both a fused kernel and host
video buffering, a required device instruction explains only the kernel.
Trace whether other callers lose streaming, keep equivalent behavior through
a fallback, or were never eligible.

## Decide from evidence

Use the smallest production-path test or source trace that distinguishes the
cases. For a small fix, check whether it bypasses the owning validator or
hides a failure behind a new default. Verify what actually runs with an
explicit off value or another caller's unchanged default. A config round
trip alone cannot prove dispatch. Keep missing device measurements separate
from evidence of a defect.

Block a demonstrated break to a supported path, including a silently ignored
override or a broken fallback. For avoidable coupling with safe behavior,
name the concrete restriction or duplicated maintenance work and the smallest
fix. A name match, diff size or hypothetical future platform alone warrants
no finding. If a material path remains unreviewed, report the gap and do not
declare the review complete.

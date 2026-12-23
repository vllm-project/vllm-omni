# Advisory PR Review Score

Use this score on request after the normal review workflow. Base each rating on
the pinned diff and evidence from that review. Apply the existing blocker and
review verdict rules independently of the score.

Apply the [implementation boundary checks](implementation-boundaries.md)
before rating production changes. For each gap cite the decision, consumer
and consequence. Count each cause once in the first matching dimension
below. Stricter rules still apply.

- **Correctness and safety** scores zero for a confirmed material contract
  break, even if the recommended model or device works. Keep the blocker
  regardless of the total.
- **Simplicity** has a material gap when an unnecessary device or config gate
  makes independent optimizations inseparable or excludes an otherwise
  eligible caller. Duplicated logic with a proven maintenance cost is at
  least a bounded gap. Justified specialization carries no deduction.
- **Validation** has at least a bounded gap for a missing regression case
  that protects a changed fallback, override or shared caller. Identify the
  assertion that would catch the regression. Do not deduct again for the
  same defect.

| Dimension | Weight | What to assess |
| --- | ---: | --- |
| Scope and intent | 15 | User outcome, boundaries, affected models and entry points, and the match between the diff and the stated goal. |
| Correctness and safety | 25 | Reachable behavior, compatibility, stage and device contracts, lifecycle, failure paths, and security. |
| Validation | 20 | Regression tests for changed paths, the relevance of CI, and the scope of runtime checks actually performed. |
| Claim evidence | 30 | Reproducible performance and quality comparisons, output artifacts, and traceable environment and revision pins. Use [perf-verification](perf-verification.md). |
| Simplicity | 10 | Focused changes, clear ownership, and avoidable duplication, state, or copies. |

## Hard scoring requirements

- **Claim evidence is 0/3** if any required output or benchmark artifact from
  the [modality matrix](perf-verification.md#required-output-artifacts-by-modality)
  is missing or inaccessible. Apply the zero even when hashes, metrics, or
  other validation are available.
- **Simplicity is 0/3** if the diff adds or rewrites any explanatory code
  comment. Apply this check to changed source, tests, scripts, and config.
  License headers, shebangs, tool directives, and required docstrings are exempt.
  Express the underlying behavior through code, tests, or relevant docs.

## Rating and delivery

Apply the hard scoring requirements first. For each remaining applicable
dimension, choose the highest rating supported by the evidence.

- **3** — the applicable checks are supported by matching evidence.
- **2** — the main checks are supported, with a bounded gap.
- **1** — some checks are supported, with a material gap or inconsistency.
- **0** — the dimension lacks usable evidence or a material contract violation
  is confirmed.

Use `N/A` when a dimension is outside the change's scope. For example, claim
evidence can be `N/A` for a docs-only change without a performance, quality, or
model support claim. Count each gap in its primary dimension. Identify the
source of each rating, including the difference between contributor evidence
and checks you ran.

The formula is `100 * sum(weight * rating) / (3 * sum(applicable weights))`.
Round to the nearest integer, with halves up. Withhold the total
if the snapshot is stale or a material portion of the diff could not be
reviewed. Report the base and head, total, dimension ratings with evidence,
and the highest-priority remaining action. Use the same authorization and
delivery rules as the normal review.

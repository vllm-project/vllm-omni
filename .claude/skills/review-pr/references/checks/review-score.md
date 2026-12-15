# Advisory PR Review Score

Use this score on request after the normal review workflow. Base each rating on
the pinned diff and evidence from that review. Apply the existing blocker and
review verdict rules independently of the score.

| Dimension | Weight | What to assess |
| --- | ---: | --- |
| Scope and intent | 15 | User outcome, boundaries, affected models and entry points, and the match between the diff and the stated goal. |
| Correctness and safety | 35 | Reachable behavior, compatibility, stage and device contracts, lifecycle, failure paths, and security. |
| Validation | 25 | Regression tests for changed paths, the relevance of CI, and the scope of runtime checks actually performed. |
| Claim evidence | 20 | Reproducible performance and quality comparisons, output artifacts, and traceable environment and revision pins. Use [perf-verification](perf-verification.md). |
| Simplicity | 5 | Focused changes, clear ownership, and avoidable duplication, state, or copies. |

## Hard scoring requirements

- **Claim evidence is 0/10** if any required output or benchmark artifact from
  the [modality matrix](perf-verification.md#required-output-artifacts-by-modality)
  is missing or inaccessible. Apply the zero even when hashes, metrics, or
  other validation are available.
- Rate simplicity on structure, reuse and ownership. Never reward line deletion
  alone. A redundant ordinary comment costs at most one point across the entire
  PR after rounding, and only if simplicity has a positive rating. Cite the
  path and explain the redundancy. Do not also lower
  the structural rating for it. Exempt useful explanations of intent, contracts
  and edge cases, docstrings, license headers, shebangs and tool directives.

## Rating and delivery

Use integer ratings from 0 through 10. Anchor them at 10 for matching evidence
across all applicable checks and 8 for minor limitations regardless of count.
Reserve 7 or below for concrete material gaps. Use 7 for a bounded gap, 3 for
partial support with major gaps and 0 for no usable evidence or a confirmed
material violation. Explain intermediate ratings with specific evidence.
Count each gap in one primary dimension. Record inaccessible CI logs or
unchanged dependencies under validation alone unless there is independent
evidence of a defect. Reserve `N/A` for inapplicable
dimensions. Use `N/A` for claim evidence on tooling, CI or documentation
changes without model support, output quality or performance claims. Check
ordinary functional test results under validation only.

For V2, round `10 * sum(weight * rating) / sum(applicable weights)` to the
nearest integer, with halves up. Apply the comment deduction once and floor
the result at zero. For example, all tens except validation at 8 with all
dimensions applicable yield 95 before any comment deduction.

Report the frozen base and head, total, dimension ratings, evidence sources
and highest-priority remaining action. Mark incomplete assessments provisional,
identify unassessed dimensions and count them as zero until verified. If no
weight applies, report provisional zero and explain the missing assessment.
A provisional score cannot satisfy the independent pre-submission score gate.
Do not present a stale snapshot as a review of the latest head. Follow the
normal review authorization and delivery rules.

## Follow-up reviews

Compare the actual changes between reviewed snapshots, including the PR
description, discussion, test results and CI. Trace affected callers and
dependencies. Reuse earlier functional evidence only where the inputs, code
paths, configuration and claims remain applicable. Cite the original revision
and why its results still apply. Verify current CI separately. Expand review
when scope is uncertain or risk crosses component boundaries.

For each substantive suggestion, identify its dimension, location and how to
verify resolution. Recheck affected suggestions first. Preserve supported
ratings for unchanged evidence. Explain any reduction with concrete evidence,
distinguish earlier omissions from new regressions, and withdraw incorrect
advice. Do not downgrade a successful fix solely for following prior guidance.
Compare like scales and disclose rubric changes across versions.

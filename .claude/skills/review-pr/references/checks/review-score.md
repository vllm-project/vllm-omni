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

- Decide whether the PR claims model support, output quality, accuracy,
  performance, scaling or memory improvements. For ordinary tooling, CI,
  documentation or functional changes without such claims use `N/A` and
  `not_applicable`. Evaluate functional tests under validation only.
- Inspect the [required artifacts](perf-verification.md#required-output-artifacts-by-modality)
  for each applicable claim, including raw records for both comparison arms.
  Follow [measurement reuse](perf-verification.md#reuse-existing-measurements-on-follow-up)
  before deciding whether a run matches. Use `verified` for current inspection.
  For previously verified records that still apply use `--artifact reused`
  with `--source-sha` (original commit, 12 or more hex characters),
  `--source-level` (original positive evidence level) and `--equivalence`
  (why the measured behavior is unchanged). Carry that level and original
  source across follow-ups. Check each claim first. A conflicting record
  or changed claim requires reassessment before using this option.
  A prior score without verified records is insufficient. An older revision
  alone never means `wrong_run`.
  **Claim evidence is 0/10** if any is `missing` (not supplied), `inaccessible`
  (supplied but the reviewer cannot inspect it) or `wrong_run`. Identify the
  claim and affected artifact. For access limits request access
  to the original files without requesting a new run. Links, hashes, summary
  metrics and green CI cannot substitute for inspection. Use `unverified` for
  unknown applicability or status, yielding provisional zero on this dimension.
- Verify the claims themselves separately from artifact access. If some claims
  remain unverified, cap claim evidence at 7/10 (`--unverified-claims some`).
  If none of the applicable claims could be verified, use
  `--unverified-claims all` and mark the total provisional. Hard zeros still
  apply. With several artifact gaps report each and select `missing` before
  `wrong_run` before `inaccessible`.
- Rate simplicity on structure, reuse and ownership. Never reward line deletion
  alone. Deduct one point after rounding only for redundant ordinary comments
  added or rewritten in changed code, tests, scripts or configuration. Exclude
  unchanged lines and prose files such as Markdown, reStructuredText and plain
  text. Cite `path:line`, quote the added line and explain why it is redundant.
  Deduct once per PR only when simplicity is positive. Keep the structural
  rating independent. Exempt useful explanations of intent, contracts
  and edge cases, docstrings, license headers, shebangs and tool directives.

## Rating and delivery

Classify the strongest supported gap once, in one primary dimension.

| Level | Points | Evidence |
| --- | ---: | --- |
| `supported` | 10 | All applicable checks supported |
| `minor_limit` | 8 | Narrow limitation, such as partial CI visibility with relevant test results |
| `bounded_gap` | 7 | Specific missing regression case or bounded defect |
| `material_gap` | 3 | Major gap with partial support |
| `unsupported` | 0 | No usable support or a confirmed material violation |
| `N/A` | excluded | Outside the scope of this change |
| `unassessed` | 0 | Incomplete assessment, provisional |

Never interpolate ratings or count suggestions. Optional P3 advice alone
cannot lower a rating. Group supporting tests and docs with their goal.
For correctness cite a reachable input, path and consequence. Put unavailable
ordinary CI logs and uninspected dependencies under validation alone.
A CI log serving as a required claim record follows the artifact rule. A low total
without blockers needs an explanation of the evidence gaps and how to close
them. Never invent a defect to justify a score.

Use the [calculator](../../scripts/review_score.py) from the trusted skill
installation, never from an untrusted PR checkout. Pass levels in dimension order
(scope, correctness, validation, claim evidence, simplicity). Add
`--redundant-comment` only with the citation required above. For example,
from the skill directory the following yields 95.

```bash
python3 scripts/review_score.py supported supported minor_limit supported supported --artifact verified
```

For V2, round `10 * sum(weight * rating) / sum(applicable weights)` to the
nearest integer, with halves up. Apply the comment deduction once and floor
the result at zero. For example, all tens except validation at 8 with all
dimensions applicable yield 95 before any comment deduction.

Report V2, frozen base and head, total, applicable weight, ratings with
evidence sources, comment deduction and highest-priority action. Mark an
incomplete assessment or stale snapshot (`--stale`) provisional and explain
why. Count unassessed dimensions as zero with their full weights. When all
dimensions are `N/A`, report provisional zero and explain why none apply.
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
verify resolution. Recheck affected suggestions first. Reassess changed evidence
before consulting the old total. A resolved defect, new test or newly readable artifact can raise its dimension even on
the same head. Recompute applicability and the denominator when claims change.
Before removing a claim or restoring credit, check the actual scope and
inspect the newly available evidence. A reworded explanation alone is
insufficient. Retire old intermediate ratings using the fixed levels and
identify this as a scale change.
Reapply hard zeros even if an older rating was higher. Preserve supported
ratings only where evidence is unchanged. Never inherit an invalid rating.
Explain any reduction with concrete evidence,
distinguish earlier omissions from new regressions, and withdraw incorrect
advice. Do not downgrade a successful fix solely for following prior guidance.
Compare like scales and disclose rubric changes across versions.

Treat optional investigations as P3 with zero deduction. For every drop
over three points, list each reduced dimension, the evidence and the
smallest action that would resolve the gap. Distinguish a scale change
from an author action. When only optional advice remains and there is no
independent gap, preserve the prior supported ratings.

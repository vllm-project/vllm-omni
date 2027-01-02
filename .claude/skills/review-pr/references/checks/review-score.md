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
| Correctness and safety | 35 | Reachable behavior, compatibility, stage and device contracts, lifecycle, failure paths, and security. |
| Validation | 25 | Regression tests for changed paths, the relevance of CI, and the scope of runtime checks actually performed. |
| Claim evidence | 20 | Reproducible performance and quality comparisons, output artifacts, and traceable environment and revision pins. Use [perf-verification](perf-verification.md). |
| Simplicity | 5 | Focused changes, clear ownership, and avoidable duplication, state, or copies. |

## Hard scoring requirements

- Decide whether the PR claims model support, output quality, accuracy,
  performance, scaling or memory improvements. A claim that generated
  outputs agree, such as captions matching streaming text deltas, needs
  the corresponding records even without a quality gain. A recording
  linked only as a UI demonstration does not establish such a claim.
  For ordinary tooling, CI,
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
  **Claim evidence is 0/10** for confirmed absence (`missing`) or
  a demonstrably non-equivalent run (`wrong_run`). Name the claim and record.
  An agent-side 403 or sparse checkout alone proves neither. Retry the
  original link, inspect the pinned source and check for documented
  verification by an authorized reviewer. If access remains unresolved,
  use `inaccessible`. For unknown applicability use `unverified`. Both
  mark the dimension unassessed and the score provisional automatically.
  Seek access to the original record before asking the author to act.
  Links, hashes, summary metrics and green CI cannot replace inspection.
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
| `minor_limit` | 8 | Narrow, demonstrated limitation in otherwise relevant coverage |
| `bounded_gap` | 7 | Specific missing regression case or bounded defect |
| `material_gap` | 3 | Major gap with partial support |
| `unsupported` | 0 | No usable support or a confirmed material violation |
| `N/A` | excluded | Outside the scope of this change |
| `unassessed` | 0 | Incomplete assessment, provisional |

Never interpolate ratings or count suggestions. Optional P3 advice alone
cannot lower a rating. Group supporting tests and docs with their goal.
For correctness cite a reachable input, path and consequence. Check expected CI triggers and retry unavailable ordinary CI logs or
pinned dependencies before judging coverage. Queue time alone costs no
points. Mark validation unassessed if a material check remains impossible.
Use `minor_limit` only for a concrete limitation that would remain after
the missing files were available and CI finished.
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

### Worked example from #8761

One output claim requires a recording. The reviewer cannot open the
linked audio. Verify the existing recording through an authorized read.
Do not request another GPU run to fix an access problem.

```bash
python3 scripts/review_score.py supported supported supported supported supported --artifact inaccessible --unverified-claims all
```

With all other checks supported, report **80–100 provisional**. The lower
bound counts zero for unassessed evidence at full weight. The upper bound
shows the maximum if verification succeeds. Neither clears the gate.
Omitting the last flag still yields a provisional result. Reassess after
inspection and report the observed level.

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

Start with findings, including on the first review. Link each lowered
dimension to a distinct required finding at a specific file and line, a
confirmed required CI failure for validation, or a documented artifact gap
for claim evidence. Apply the existing hard rules first. A shared file
alone cannot establish the link. If a deduction has no basis, reassess
without it. Mark unresolved dimensions unassessed and provisional. Never
promote optional advice to justify a deduction.

Match previous issues by path, affected behavior and defect, even when the
line or wording moves. Keep optional advice optional on unchanged evidence.
Explain any newly demonstrated serious failure separately. If the proposed
total moves by more than three points on equivalent inputs, request one
independent read without showing either score, even with no blockers.
Compare dimension evidence. Preserve supported ratings when confirmation
is unavailable. Never average scores or select the higher one.

Treat optional investigations as P3 with zero deduction. For every score
decrease, list each reduced dimension, the evidence and the
smallest action that would resolve the gap. Distinguish a scale change
from an author action. When only optional advice remains and there is no
independent gap, preserve the prior supported ratings.

For example, after a rebase on #8761, check the earlier conflict with
`git merge-tree --write-tree "$base_sha" "$head_sha"` on the current pinned
pair. Retire the conflict on exit 0 without asking for a regression test.
Only interpret exit 1 as a conflict when Git also writes a valid merge tree.
Missing objects or tool errors leave the check
unverified. Refresh queued checks on the same head, first checking whether
a missing job should have run. Required CI remains a merge gate. If the
checkout lacks the runner or data plane, read the exact path with
`git show "$head_sha:$path"` or the pinned repository API. Name any path
still unreadable and mark material uncertainty provisional.

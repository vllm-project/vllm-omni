# Before requesting review

Help the author decide what to resolve before asking a maintainer for review.
Use the pinned candidate and apply only the checks relevant to the change.

## What will a reviewer need to verify?

- **Behavior.** Explain the change for one concrete input. Trace it from the
  public entry point to the actual consumer on base and head. Check the
  default, feature-off and fallback paths. For shared state, verify cleanup
  and the effect on the next request. For distributed changes, check that
  ranks agree on the order of collectives.
- **Design and simplicity.** Identify the existing owner and closest working
  alternative. What does the new flag, helper, layout or cache buy over
  extending that path? Use the Step 4 simplification findings to suggest
  a smaller change only when it preserves the required behavior.
- **Regression coverage.** Identify the assertion that would fail on the old
  behavior. Check that the test reaches the affected boundary and that the
  relevant case actually ran. A test of the selection predicate alone can
  miss a broken fallback in `forward`. Use the
  [test guidance](../../review-pr/references/checks/test-quality-evaluation.md)
  for uncertain coverage.
- **Performance or quality claims.** Apply the
  [comparison guidance](../../review-pr/references/checks/perf-verification.md).
  Verify which implementation each side selected. Recompute the claimed gain
  from available raw measurements and compare it with run-to-run variation.
  Separate component gains from end-to-end results, and measured error from
  allowed tolerance. Narrow unsupported claims or identify the missing evidence.

For example, a new fused kernel may beat separate matrix multiplication and
activation while the default already uses a fused Triton kernel. To claim a
gain over the default, compare against that kernel at matching shapes and
precision and verify dispatch in the end-to-end run.

## What changed since the last review?

Read the PR conversation, review summaries and relevant inline threads,
including replies on moved lines. Group requests by root cause and link to
the original discussion. Recheck the trigger on the current path even if the
thread was resolved. For a test request, verify both the assertion and the
matching run. Revisit new evidence even when the SHA is unchanged. If the
history is incomplete, identify what you could not verify.

## What should the author do next?

Lead the local report with the candidate SHA and one recommendation after
applying the existing precheck and independent review requirements.

- **Fix first** if an author-owned blocker remains. Give the location,
  trigger, impact and smallest change or evidence that would clear it.
- **Ask for a decision** if an owner needs to choose between alternatives.
  State the trade-off, such as a faster default with different outputs.
  Flag pending submission requirements separately.
- **Request review** when applicable checks are satisfied. Summarize the
  behavior change, link the strongest evidence and name any residual risk
  worth a reviewer's attention.

Distinguish checks you ran from source inspection and contributor reports.
Keep maintainer-owned CI admission separate from author work. For a repeat
request, summarize verified fixes once and retain every outstanding blocker,
even if unchanged.

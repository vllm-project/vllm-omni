# Before requesting review

Help the author decide what to resolve before asking a maintainer for review.
Use the pinned candidate and apply only the checks relevant to the change.

## What will a reviewer need to verify?

- **Behavior and design.** Trace one input from entry point to consumer on
  base and head. Check the default, feature-off and fallback paths. For
  shared state, follow cleanup into the next request. For distributed
  changes, verify collective order. Use the Step 4 simplification findings
  to explain what the change buys over the closest existing implementation.
- **Regression coverage.** Find the assertion that would fail on the old
  behavior and verify that it ran. A selection predicate can pass while
  the fallback in `forward` fails. See the
  [test guidance](../../review-pr/references/checks/test-quality-evaluation.md).
- **Performance or quality claims.** Use the
  [comparison guidance](../../review-pr/references/checks/perf-verification.md).
  Verify dispatch on both sides. Recompute gains from raw measurements
  and compare with run-to-run variation. Separate component gains from
  end-to-end results and measured error from allowed tolerance.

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

Distinguish checks you ran, source inspection and author-reported results.
Keep maintainer-owned CI admission separate from author work. On re-review,
summarize verified fixes once and retain every outstanding blocker.

## Author self-review draft

End with a short English draft for the author to verify. Keep it local.
Use only public-safe details and disclose AI assistance. For an existing
PR, describe the published head and keep unpublished fixes out of the draft.

- Name the revision, affected behavior and reason for the chosen design.
- Link the strongest evidence for that revision. Credit the source of each
  result and flag relevant skips, older runs or missing checks.
- For optimizations, weigh any demonstrated benefit against added complexity.
  Close with any remaining blocker or specific decision for the maintainer.

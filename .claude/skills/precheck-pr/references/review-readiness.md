# Before requesting review

Apply these questions only to a verified Step 1 snapshot. Reuse Step 4 findings.

- For runtime changes, trace an affected input through the default and
  fallback paths. Could the existing implementation handle it more simply?
- Check the [test assertions](../../review-pr/references/checks/test-quality-evaluation.md)
  and [pytest evidence](checklists.md#pytest-evidence). Testing a selection
  predicate alone can miss a broken fallback in `forward`.
- For [performance or quality claims](../../review-pr/references/checks/perf-verification.md),
  compare the actual paths. Separate kernel gains from end-to-end results,
  run-to-run variation from improvements, and measured error from tolerance.

## What changed since the last review?

For an existing PR, read the conversation, reviews and threads, including replies on
moved lines. Group requests by cause and link to the discussion. Recheck
the trigger even on resolved threads. For a test request, verify both the
assertion and its run. Revisit new evidence on an unchanged head. Note
missing history and retain every outstanding blocker.

## What should the author do next?

Lead with the selected SHA and one recommendation after the applicable
checks. Keep maintainer-owned CI admission separate from author work.

- **Fix first** for an author-owned blocker. Give the location, trigger,
  impact and smallest fix or missing evidence.
- **Ask for a decision** for an owner trade-off such as a faster default
  with different outputs. Flag pending submission requirements separately.
- **Request review** when the checks pass. Summarize verified fixes and
  residual risk.

## Author self-review draft

End with a short English draft for the author to verify locally. Use only
public-safe details and disclose AI assistance. For existing PRs, cover
only the verified published revision.

- Identify the SHA, behavior change and design choice.
- Link the evidence. Distinguish source inspection, checks you ran and
  author-reported results. Flag skips, older runs or missing checks.
- Weigh any measured gain against added complexity. End with any remaining
  blocker or specific question for the maintainer.

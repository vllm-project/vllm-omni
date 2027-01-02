---
name: precheck-pr
description: Help vLLM-Omni contributors check intent before implementation, validate a branch before submission, or decide when to request review or re-review. Includes independent pre-review for AI-authored changes.
---

# PR Pre-Check

Self-review your branch or your own PR against `vllm-project/vllm-omni`.
Report locally to the contributor. For an independent review of someone
else's change, use [review-pr](../review-pr/SKILL.md).

## Contributor intent gate

Before self-checking, read the relevant entries in
[Review and issue lessons](../../../docs/contributing/ci/lessons.md). Verify their
linked evidence against the current change; apply only relevant checks.

Run this gate before implementing a contribution and again before submission
if its intent or scope has changed. It applies to contributor self-review,
not independent review of somebody else's PR or automated review selection.

The human contributor must explicitly answer these four questions:

1. What outcome do you want to achieve?
2. What is the highest-leverage variable for that outcome?
3. How will this work move that variable?
4. Whose customer or user needs does this address, and what are those needs?

Reuse explicit human answers already supplied for this task or in its issue;
do not ask the contributor to repeat them. An agent must not invent answers,
infer approval from a diff, or fill gaps with its own rationale. Ask the human
for any missing or materially ambiguous answers and wait before implementing
or submitting the contribution. Read-only investigation may continue to make
the questions concrete.

Before submission, verify that the human contributor has explicitly answered
all four required questions to the self-review agent, and that the agent has
recorded the answers and their source in the self-review report. Missing or
ambiguous answers and agent-written guesses do not satisfy the gate and block
submission and readiness for review; ask the human and wait.

Once the answers are clear, ask whether achieving the outcome actually needs
a PR. Prefer an existing capability, configuration change, documentation or
support answer, or no change when that meets the need. Documentation changes
may themselves need a PR. If no PR is needed, stop the submission workflow and
explain the smaller next step. If a PR is needed, connect its narrow scope and
validation plan to the human's stated outcome and variable.

For a bug fix, establish an actual failure: record expected versus observed
behavior, the affected revision and environment, and supporting evidence such
as a minimal reproducer, failing regression test, or observed failure trace.
Do not treat a plausible diagnosis or an unexecuted reproducer as verified
failure evidence. If the failure is not established, report the evidence gap
and continue investigation rather than claiming a confirmed fix.

Keep the answers and their source in the self-review report. Do not copy
private task conversations into a public issue or PR; share an intent summary
only within the audience and information-sharing scope the human authorized.

The PR description follows the [PR template](../../../.github/PULL_REQUEST_TEMPLATE.md):
Purpose, Design, and End-to-end evidence for human readers, and revision,
validation, AI pre-review, and follow-up details under Details for agents.

## Mode Selection

| Mode | When | Time |
|------|------|------|
| **Quick** | About to push, final sanity check | ~3 min |
| **Full** | Ready for review, want maintainer-level scan | ~10 min |

Use **full** before marking a PR ready or when the author asks whether
to request review or re-review. Otherwise default to **quick**.

## Workflow

### Step 1: Pin the target and candidate

Record `LOCAL_HEAD_SHA=$(git rev-parse HEAD)`. Select the comparison by task.

- **Before opening a PR**, set `TARGET_BRANCH` to the intended upstream
  branch (usually `main`) and `HEAD_SHA=$LOCAL_HEAD_SHA`. Skip PR lookup.
- **Only for an existing PR**, set `PR_NUMBER` and run
  `gh pr view "$PR_NUMBER" --repo vllm-project/vllm-omni --json baseRefName,headRefOid,title`.
  Use `baseRefName` as `TARGET_BRANCH` and record `headRefOid` as `PUBLISHED_HEAD_SHA`.
  - For an outgoing push, use `HEAD_SHA=$LOCAL_HEAD_SHA`.
  - For review or re-review, use `HEAD_SHA=$PUBLISHED_HEAD_SHA`. If absent
    locally, fetch `refs/pull/<number>/head` from upstream and verify that
    `git rev-parse FETCH_HEAD` matches GitHub before fetching the target.

```bash
git fetch --no-tags https://github.com/vllm-project/vllm-omni.git "$TARGET_BRANCH" &&
TARGET_SHA=$(git rev-parse FETCH_HEAD) &&
BASE_SHA=$(git merge-base "$TARGET_SHA" "$HEAD_SHA") &&
git diff --name-only "${BASE_SHA}...${HEAD_SHA}"
```

Deepen a shallow checkout if needed. Use this range for every check and
referenced skill. Read files with `git show "$HEAD_SHA:<path>"` or use a
clean matching checkout. Match test evidence to that revision. If local
and published heads differ, label both and keep unpublished work separate.

Before reporting readiness, recheck the target branch and selected head at
their source. If either moved, refresh the snapshot and affected checks.
If verification fails, report readiness as unverified and withhold both
the recommendation and draft. Never substitute local work for a published revision.

### Step 2: Validate PR Title

Apply the [title checklist](references/checklists.md#all-prs-title-format-check-first)
to the proposed title for a new PR or the GitHub title for an existing PR.
Mark a missing title unverified. A commit subject is only a suggestion.

### Step 3: Categorize the PR

| Diff contains | PR type |
|---------------|---------|
| New files under `vllm_omni/model_executor/models/<name>/` | **New Model** |
| Changes to diffusion models, runtime, kernels or effective diffusion settings | **Diffusion Model** |
| `[Bugfix]` prefix or single-file fix | **Bug Fix** |
| Performance claims in the title, description, commit message or diff | **Performance** |
| Everything else | **General** |

Combine applicable checklists. A new diffusion model also uses **New Model**.
An optimization to an existing diffusion path also uses **Performance**.

### Step 4: Run Checklist

Use the selected mode to walk the [checklists](references/checklists.md)
for the detected PR types. Each item produces ✓, ✗, or ⚠.
For a readiness check, also use the [review readiness questions](references/review-readiness.md).

For [new user-facing performance optimizations](../../../docs/contributing/README.md#new-user-facing-performance-optimizations),
check the effective default, fallback conditions, opt-in instructions and
trade-offs where applicable, and the baseline for any reported results.

**Also resolve affected design contracts** using the canonical review
[design-contract resolver](../review-pr/references/process/design-contracts.md).
Use the candidate head's existing module and feature pages; update an affected
active contract in the same PR. Check user guides and examples when public
configuration, defaults, or supported behavior changes. Treat draft invariants
as review questions, not automatic blockers. In the PR description, put
before/after behavior, the affected documentation (or why it is unchanged),
and the supporting regression evidence under Purpose and End-to-end evidence.
Documentation-only changes may omit End-to-end evidence only when they do
not introduce or change a user-facing behavior claim. New or changed
performance and hardware support claims still need evidence, including in
recipes. Put lint and other validation checks under Details for agents; do not
present them as end-to-end evidence. Report checks not run explicitly under
Details for agents.

**Also run the Code-Quality sweep on every PR**, regardless of type or mode: the five diff-scoped checks in [references/code-quality.md](references/code-quality.md) — kwargs fragility, broad-except swallow, `Any`/wrong type hints, hot-path `.clone()`/`deepcopy`, and event-loop blocking — plus the advisory conventions (log level, structured logging, synchronization, cleanup, dependencies, naming) in [checklists.md](references/checklists.md). These count only lines the PR *adds* — the pre-existing backlog across the repo is out of scope.

In both modes, check [implementation boundaries](../review-pr/references/checks/implementation-boundaries.md)
on every production diff. For each gap, report the consumer and consequence.
Block broken contracts and warn on avoidable coupling with safe behavior.

**Also run the Examples-Policy check on every PR** using [references/examples-policy.md](references/examples-policy.md). Inspect only Python paths introduced by the diff. Treat a new model-, checkpoint-, vendor-, or family-specific Python example as blocking; do not report pre-existing example debt.

**Also run the Simplification pass on every PR** using [find-simplifications](../find-simplifications/SKILL.md). Keep it diff-scoped: inspect added or modified public APIs, state, abstractions, fallback and compatibility paths, data movement, and only the adjacent ownership needed to prove a candidate. Do not expand the pass into a repository-wide audit. Zero candidates is a valid pass; report only evidence-backed opportunities. Mark a candidate as blocking only when it proves a correctness or merge-readiness problem, such as newly unreachable code. Otherwise report it as a warning.

**Also confirm local pre-commit gates** from [docs/contributing/README.md](../../../docs/contributing/README.md#linting). GitHub Actions `SKIP` does not prove they passed. Full new-hook list: Omni SPDX (`vLLM-Omni project`); forbidden imports (stdlib `re`/`base64`, pickle, Hugging Face Hub API, Triton/TileLang); no new `torch.cuda` call sites; shellcheck (macOS/Windows must install the binary); mypy-3.10; test files have CI level + hardware marks; TTS `_tts_model_type` branches in `serving_speech.py` must not increase; markdownlint on `docs/`; Buildkite YAML schema. ✗ for growing `allowed_files` / `ALLOWED_FILES` or raising `MAX_MODEL_TYPE_BRANCHES` without review.

### Step 5: Independently score AI-authored changes

Apply this step when a coding agent wrote or modified any submitted code,
tests, or documentation, including PRs with human-authored changes.
Finish applicable local tests and pre-commit hooks on the committed
candidate. Before opening the PR, updating its head, or marking a draft
ready, start a separate subagent that did not contribute to the change.
Give it the pinned target, merge base and candidate head SHAs from Step 1,
intended PR body, and check and artifact evidence. Ask it to use
[review-pr](../review-pr/SKILL.md) in local branch mode. Load the review
skill and rubric from the pinned target. If either is absent there, use
both from a pinned upstream `main` revision and keep the comparison range
from Step 1. Request findings and the
[advisory score](../review-pr/references/checks/review-score.md) for that
committed diff.

Submission requires **at least 80/100** and resolution of blocking findings.
If the score is lower or withheld, return the findings to the author for
fixes and request a fresh score after validation. Before submission,
confirm the current target and outgoing head still match the review.
Rescore if either SHA or any material claim or evidence changes. When no
subagent is available, keep submission pending and report the blocker.
This step applies in both modes.

Include the score, reviewed base and head, and material validation gaps in
the Details for agents section of the PR description. Existing human review,
evidence, and CI requirements apply.

### Step 6: Print Report

For readiness checks with a verified snapshot, lead with the recommendation
and include a local [author self-review draft](references/review-readiness.md#author-self-review-draft).

```
Pre-check report for <branch>

  Mode: quick | full
  Type: <new-model | diffusion-model | bug-fix | perf | general>

  Dimension          Result
  ─────────────────  ──────
  PR title format    ✓
  Code quality       ⚠ 1 broad except, 2 Any hints
  Boundaries         ✗ preset ignores explicit decoder opt-out
  Examples policy    ✗ new model-specific Python example
  Simplification     ⚠ helper duplicates an existing owner
  PR desc integrity  ✓
  Registry/config    ✓
  Dead code          ⚠ 2 warnings
  Accuracy           ✓
  Benchmark          ✗ missing software versions
  Independent review <score and head | pending | human-authored PR>

  Verdict: 3 blocking dimensions | 3 dimensions with warnings | fix ✗ before PR
```

**Severity:**

| Mark | Meaning |
|------|---------|
| ✗ | Blocking — fix before opening PR |
| ⚠ | Warning — consider fixing |
| ✓ | Pass |
| — | Skipped (not applicable) |

### Stop Here

Do not post comments, open PRs, or modify files. The report is for the contributor's terminal only.

<!-- markdownlint-disable -->
PLEASE FILL IN THE PR DESCRIPTION HERE.

## Contributor intent (required human answers)

All four questions must be answered by the human contributor before submission.
An agent may reuse explicit human answers with a public-safe source reference;
it must not invent, infer, or prefill missing answers. If an answer is missing
or materially ambiguous, ask the human and wait. Do not publish private
conversation content without authorization.

### 1. What outcome do you want to achieve?

<!-- Required: the human contributor's answer, or a public-safe reference to their explicit answer. -->

### 2. What is the highest-leverage variable for that outcome?

<!-- Required: the human contributor's answer, or a public-safe reference to their explicit answer. -->

### 3. How will this work move that variable?

<!-- Required: the human contributor's answer, or a public-safe reference to their explicit answer. -->

### 4. Whose customer or user needs does this address, and what are those needs?

<!-- Required: the human contributor's answer, or a public-safe reference to their explicit answer. -->

## Purpose

<!-- Describe the behavior before and after this change. Link the affected
module/feature contract and user guide/example, or explain why unchanged.
Use existing pages; a draft invariant is not an automatic blocker. -->

<!-- For a new user-facing performance optimization, what runs by default on
the tested deployment, when does it fall back, and where can users reproduce
the comparison? If opt-in, explain the trade-off and link the recipe, deploy
YAML, or user guide. -->

## Test Plan

**vLLM Version:**

**vLLM-Omni Commit:**

## Test Result

<!-- Name the regression test or other supporting evidence, commands and actual
results at the reported commit. Explicitly list relevant checks not run. -->

**BEFORE SUBMITTING** Read [CONTRIBUTING.md](https://github.com/vllm-project/vllm-omni/blob/main/CONTRIBUTING.md) and run the [precheck-pr skill](https://github.com/vllm-project/vllm-omni/blob/main/.claude/skills/precheck-pr/SKILL.md) with the code agent. If a coding agent wrote or modified submitted code, tests, or documentation, include the independent pre-review score, reviewed base and head, and material validation gaps.

> [!NOTE]
> To avoid agent spam, vLLM-Omni limits contributors without write access to **5 open PRs**. If this blocks well-intentioned critical work, please contact a committer to request bypass list access.
(anything written below this line will be removed by GitHub Actions)

<!-- markdownlint-disable -->

## Purpose

<!-- 2-4 sentences: what changes in user-visible behavior, before vs after.
Link the affected module/feature contract and user guide/example, or say why unchanged. -->

<!-- For a new user-facing performance optimization, what runs by default on
the tested deployment, when does it fall back, and where can users reproduce
the comparison? If opt-in, explain the trade-off and link the recipe, deploy
YAML, or user guide. -->

## Design

<!-- High-level design: a few bullets or a small diagram naming the moving parts
and any contract changed. File inventories, alternatives and trade-offs belong in Details for agents. -->

## End-to-end evidence

<!-- Omit this section for documentation-only changes that do not introduce or
change a user-facing behavior claim. New or changed performance and hardware
support claims still need evidence, including in recipes. Put lint and other
validation checks under Details for agents; they are not end-to-end evidence.

New model:
- Batch 1: <command> -> <result>
- Batch > 1 / parallelism / concurrency: <topology and command> -> <result>
- Accuracy check: <command or artifact link>; metric <name> = <value>; tolerance <...>

Bug fix: reproducer command that fails on base, root cause, fix.
Performance: before/after metric, hardware, commands.
General: command or workflow exercising the affected behavior and its result. -->

<details>
<summary>Details for agents</summary>

- **Environment:** vLLM <version>, vLLM-Omni base <sha> / head <sha>, torch <version>, CUDA <version>, GPU <model x count>, peak memory.
- **Validation:** exact commands, pytest summaries, warmup and measured rounds; checks not run and why.
- **AI assistance:** <tools and role>. Independent pre-review: <score>/100 at base <sha>..head <sha>; findings resolved; material validation gaps.
- **Deferred / follow-ups:** linked issue or PR.

</details>

**BEFORE SUBMITTING** Read [CONTRIBUTING.md](https://github.com/vllm-project/vllm-omni/blob/main/CONTRIBUTING.md) and run the [precheck-pr skill](https://github.com/vllm-project/vllm-omni/blob/main/.claude/skills/precheck-pr/SKILL.md) with a coding agent. If a coding agent wrote or modified submitted code, tests, or documentation, include the independent pre-review score, reviewed base and head, and material validation gaps.

> [!NOTE]
> To avoid agent spam, vLLM-Omni limits contributors without write access to **5 open PRs**. If this blocks well-intentioned critical work, please contact a committer to request bypass list access.
(anything written below this line will be removed by GitHub Actions)

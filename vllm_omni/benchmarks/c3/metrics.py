# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Portions derived from https://github.com/step-out/C3
# (Copyright (c) 2025-2026 C3 Benchmark Authors, MIT License; see vllm_omni/benchmarks/c3/LICENSE).
"""Metric definitions and Markdown/JSON aggregation for the C3 benchmark."""

from __future__ import annotations

from collections import defaultdict

from pydantic import JsonValue

from vllm_omni.benchmarks.c3.dataset import (
    C3_SUBTASK_SPECS,
    PHENOMENA_ORDER,
    C3InstanceRecord,
    EvaluationScope,
    LanguageCode,
    PhenomenonName,
)

PAPER_PHENOMENON_COUNTS: dict[LanguageCode, dict[PhenomenonName, int]] = {
    "english": {
        "phonological": 29,
        "semantic": 51,
        "omission": 102,
        "coreference": 540,
        "multi-turn": 34,
    },
    "chinese": {
        "phonological": 37,
        "semantic": 118,
        "omission": 70,
        "coreference": 60,
        "multi-turn": 38,
    },
}

MANUAL_PHONOLOGICAL_COUNTS: dict[LanguageCode, int] = {
    "english": 12,
    "chinese": 22,
}


def expected_language_categories(language: LanguageCode, scope: EvaluationScope) -> set[str]:
    categories: set[str] = set()
    for spec in C3_SUBTASK_SPECS:
        if spec.language != language:
            continue
        if scope in ("automatic", "single_turn") and spec.requires_manual_audio_judgment:
            continue
        if scope == "single_turn" and spec.is_multiturn:
            continue
        categories.add(spec.category)
    return categories


def expected_language_phenomenon_counts(
    language: LanguageCode,
    scope: EvaluationScope,
) -> dict[PhenomenonName, int]:
    counts = dict(PAPER_PHENOMENON_COUNTS[language])
    if scope in ("automatic", "single_turn"):
        counts["phonological"] -= MANUAL_PHONOLOGICAL_COUNTS[language]
    if scope == "single_turn":
        counts.pop("multi-turn", None)
    return counts


def compute_language_c3_metrics(
    *,
    language: LanguageCode,
    selected_instances: list[C3InstanceRecord],
    verdicts_by_key: dict[str, dict[str, bool]],
    judge_names: tuple[str, ...],
    scope: EvaluationScope,
) -> dict[str, JsonValue]:
    """Compute per-category micro accuracy and 5-phenomenon macro accuracy for one language."""
    if not judge_names:
        raise ValueError("At least one judge name is required to score C3 results")

    lang_instances = [inst for inst in selected_instances if inst.language == language]
    if not lang_instances:
        raise ValueError(f"No selected C3 instances for language={language!r}")

    if scope != "partial":
        expected_cats = expected_language_categories(language, scope)
        observed_cats = {inst.category for inst in lang_instances}
        if observed_cats != expected_cats:
            raise ValueError(
                f"Selected {language} categories do not match scope={scope!r}: "
                f"missing={sorted(expected_cats - observed_cats)}, "
                f"extra={sorted(observed_cats - expected_cats)}; pass --c3-scope partial for subsets"
            )
        expected_counts = expected_language_phenomenon_counts(language, scope)
        observed_counts: dict[PhenomenonName, int] = defaultdict(int)
        for inst in lang_instances:
            observed_counts[inst.phenomenon] += 1
        if dict(observed_counts) != expected_counts:
            raise ValueError(
                f"Selected {language} instance counts do not match scope={scope!r}: "
                f"expected={expected_counts}, actual={dict(observed_counts)}"
            )

    by_category: dict[str, list[C3InstanceRecord]] = defaultdict(list)
    by_phenomenon: dict[PhenomenonName, list[C3InstanceRecord]] = defaultdict(list)
    for inst in lang_instances:
        by_category[inst.category].append(inst)
        by_phenomenon[inst.phenomenon].append(inst)

    def summarize_bucket(bucket: list[C3InstanceRecord]) -> dict[str, JsonValue]:
        total = len(bucket)
        per_judge_out: dict[str, JsonValue] = {}
        resolved_means: list[float] = []
        total_pending = 0
        for judge in judge_names:
            correct = 0
            evaluated = 0
            pending = 0
            for inst in bucket:
                inst_verdicts = verdicts_by_key.get(inst.key, {})
                if judge in inst_verdicts:
                    evaluated += 1
                    if inst_verdicts[judge]:
                        correct += 1
                else:
                    pending += 1
            total_pending += pending
            value: float | None = round(correct / total, 4) if (total > 0 and pending == 0) else None
            if value is not None:
                resolved_means.append(correct / total)
            per_judge_out[judge] = {
                "correct": correct,
                "evaluated": evaluated,
                "denominator": total,
                "pending": pending,
                "accuracy": value,
            }
        mean_acc: float | None = (
            round(sum(resolved_means) / len(judge_names), 4) if len(resolved_means) == len(judge_names) else None
        )
        return {
            "denominator": total,
            "pending_judgments": total_pending,
            "mean_accuracy": mean_acc,
            "by_judge": per_judge_out,
        }

    categories_payload: dict[str, JsonValue] = {cat: summarize_bucket(by_category[cat]) for cat in sorted(by_category)}

    phenomena_payload: dict[str, JsonValue] = {}
    per_judge_phenomenon_ratios: dict[str, list[float]] = {judge: [] for judge in judge_names}
    per_judge_incomplete: dict[str, bool] = {judge: False for judge in judge_names}
    any_phenomenon_incomplete = False

    for phenom in PHENOMENA_ORDER:
        if phenom not in by_phenomenon:
            continue
        phenom_bucket = by_phenomenon[phenom]
        aggregation_mode = "mean_of_branches" if phenom in ("omission", "coreference") else "micro"
        branch_categories = sorted(cat for cat in by_category if by_category[cat][0].phenomenon == phenom)
        per_judge_phenom: dict[str, JsonValue] = {}
        judge_exact_values: list[float] = []
        phenom_pending_total = 0

        for judge in judge_names:
            correct_sum = 0
            evaluated_sum = 0
            pending_sum = 0
            for inst in phenom_bucket:
                jv = verdicts_by_key.get(inst.key, {})
                if judge in jv:
                    evaluated_sum += 1
                    if jv[judge]:
                        correct_sum += 1
                else:
                    pending_sum += 1
            phenom_pending_total += pending_sum

            if pending_sum == 0 and phenom_bucket:
                if aggregation_mode == "mean_of_branches":
                    branch_ratios: list[float] = []
                    for bcat in branch_categories:
                        b_rows = by_category[bcat]
                        b_corr = sum(1 for row in b_rows if verdicts_by_key.get(row.key, {}).get(judge) is True)
                        branch_ratios.append(b_corr / len(b_rows))
                    exact_ratio = sum(branch_ratios) / len(branch_ratios)
                else:
                    exact_ratio = correct_sum / len(phenom_bucket)
                rounded_ratio: float | None = round(exact_ratio, 4)
                per_judge_phenomenon_ratios[judge].append(exact_ratio)
                judge_exact_values.append(exact_ratio)
            else:
                any_phenomenon_incomplete = True
                per_judge_incomplete[judge] = True
                rounded_ratio = None

            per_judge_phenom[judge] = {
                "correct": correct_sum,
                "evaluated": evaluated_sum,
                "denominator": len(phenom_bucket),
                "pending": pending_sum,
                "accuracy": rounded_ratio,
            }

        mean_phenom: float | None = (
            round(sum(judge_exact_values) / len(judge_names), 4)
            if len(judge_exact_values) == len(judge_names)
            else None
        )
        phenomena_payload[phenom] = {
            "aggregation": aggregation_mode,
            "branches": list(branch_categories),
            "denominator": len(phenom_bucket),
            "pending_judgments": phenom_pending_total,
            "mean_accuracy": mean_phenom,
            "by_judge": per_judge_phenom,
        }

    overall_micro = summarize_bucket(lang_instances)
    macro_by_judge: dict[str, JsonValue] = {}
    exact_judge_macros: list[float] = []
    for judge in judge_names:
        ratios = per_judge_phenomenon_ratios[judge]
        if (not per_judge_incomplete[judge]) and ratios and len(ratios) == len(phenomena_payload):
            exact_macro = sum(ratios) / len(ratios)
            macro_by_judge[judge] = round(exact_macro, 4)
            exact_judge_macros.append(exact_macro)
        else:
            macro_by_judge[judge] = None

    mean_macro_accuracy: float | None = (
        round(sum(exact_judge_macros) / len(judge_names), 4) if len(exact_judge_macros) == len(judge_names) else None
    )

    included_cats: list[JsonValue] = [cat for cat in sorted(by_category)]
    included_phenoms: list[JsonValue] = [p for p in PHENOMENA_ORDER if p in by_phenomenon]
    return {
        "language": language,
        "scope": scope,
        "paper_metric_scope_complete": (scope == "full" and not any_phenomenon_incomplete),
        "automatic_scope_complete": (scope in ("automatic", "full") and not any_phenomenon_incomplete),
        "selected_instances": len(lang_instances),
        "included_categories": included_cats,
        "included_phenomena": included_phenoms,
        "macro_accuracy": {
            "aggregation": "mean_of_phenomena",
            "mean_accuracy": mean_macro_accuracy,
            "by_judge": macro_by_judge,
        },
        "micro_accuracy": overall_micro,
        "phenomena": phenomena_payload,
        "categories": categories_payload,
    }


def format_c3_markdown_table(
    language_summaries: dict[str, dict[str, JsonValue]],
    *,
    scope: EvaluationScope,
    judge_names: tuple[str, ...],
    is_complete: bool,
    incomplete_languages: frozenset[str] = frozenset(),
    selected_count: int,
    generated_count: int,
    failed_generation_count: int,
    pending_judge_count: int,
    failed_judge_count: int,
) -> str:
    lines: list[str] = [
        f"**Instance coverage**: selected `{selected_count}`; generated `{generated_count}`; "
        f"failed `{failed_generation_count}`.",
        "",
        f"**Judge coverage**: judges `{', '.join(judge_names)}`; pending `{pending_judge_count}`; "
        f"failed `{failed_judge_count}`.",
        "",
    ]
    if not is_complete:
        lines.extend(
            [
                "> **PARTIAL / INCOMPLETE RUN**: Generation or judge verdicts are incomplete; "
                "unresolved cells are marked `pending`.",
                "",
            ]
        )
    lines.extend(
        [
            f"**Scope**: `{scope}` (`macro_accuracy = mean_of_phenomena`, `micro_accuracy = pooled_instances`).",
            "",
            (
                "| Language | Instances | Macro Acc. | Micro Acc. | Phonological "
                "| Semantic | Omission | Coreference | Multi-turn |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    def fmt_pct(val: JsonValue, pending: int = 0) -> str:
        if isinstance(val, int | float) and not isinstance(val, bool):
            return f"{float(val) * 100.0:.2f}%"
        if pending > 0:
            return f"pending ({pending})"
        return "n/a"

    for lang in ("english", "chinese"):
        if lang not in language_summaries:
            continue
        summary = language_summaries[lang]
        inst_n = summary.get("selected_instances", 0)
        macro_block = summary.get("macro_accuracy")
        micro_block = summary.get("micro_accuracy")
        phenom_block = summary.get("phenomena")
        assert isinstance(macro_block, dict)
        assert isinstance(micro_block, dict)
        assert isinstance(phenom_block, dict)

        micro_pending_raw = micro_block.get("pending_judgments", 0)
        micro_pending = micro_pending_raw if type(micro_pending_raw) is int else 0
        macro_cell = fmt_pct(macro_block.get("mean_accuracy"), micro_pending)
        micro_cell = fmt_pct(micro_block.get("mean_accuracy"), micro_pending)

        phenom_cells: list[str] = []
        for phenom in PHENOMENA_ORDER:
            p_entry = phenom_block.get(phenom)
            if not isinstance(p_entry, dict):
                phenom_cells.append("n/a")
            else:
                p_pend_raw = p_entry.get("pending_judgments", 0)
                p_pend = p_pend_raw if type(p_pend_raw) is int else 0
                phenom_cells.append(fmt_pct(p_entry.get("mean_accuracy"), p_pend))

        lang_is_complete = (
            (lang not in incomplete_languages)
            and (micro_pending == 0)
            and (
                isinstance(macro_block.get("mean_accuracy"), int | float)
                and not isinstance(macro_block.get("mean_accuracy"), bool)
            )
        )
        label = lang if lang_is_complete else f"{lang} [PARTIAL]"
        lines.append(f"| {label} | {inst_n} | {macro_cell} | {micro_cell} | " + " | ".join(phenom_cells) + " |")
    return "\n".join(lines) + "\n"

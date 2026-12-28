# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Metrics for the SocialOmni paper protocol."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def wilson_interval(successes: int, total: int) -> dict[str, float]:
    """Return a two-sided Wilson 95% confidence interval."""
    if not 0 <= successes <= total:
        raise ValueError("Wilson interval requires 0 <= successes <= total")
    if total == 0:
        return {"low": 0.0, "high": 0.0}
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    radius = z * math.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / denominator
    return {"low": max(0.0, center - radius), "high": min(1.0, center + radius)}


def _classification(gold: Sequence[int], predicted: Sequence[int | None], labels: Sequence[int]) -> dict[str, Any]:
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted lengths differ")
    correct = sum(expected == actual for expected, actual in zip(gold, predicted))
    per_class: dict[str, dict[str, Any]] = {}
    f1s: list[float] = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted))
        precision = _ratio(tp, tp + fp)
        recall = _ratio(tp, tp + fn)
        f1 = _ratio(2 * precision * recall, precision + recall)
        f1s.append(f1)
        per_class[str(label)] = {
            "support": tp + fn,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": precision,
            "precision_ci95": wilson_interval(tp, tp + fp),
            "recall": recall,
            "recall_ci95": wilson_interval(tp, tp + fn),
            "f1": f1,
        }
    return {
        "total_samples": len(gold),
        "correct": correct,
        "accuracy": _ratio(correct, len(gold)),
        "accuracy_ci95": wilson_interval(correct, len(gold)),
        "macro_f1": _ratio(sum(f1s), len(labels)),
        "per_class": per_class,
        "unparsable_or_failed": sum(value is None for value in predicted),
    }


def _choice(value: object) -> int | None:
    text = str(value or "").strip().upper()
    return ord(text) - ord("A") if text in {"A", "B", "C", "D"} else None


def compute_socialomni_level1_metrics(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute fixed-denominator Level 1 metrics and visibility strata."""
    rows = list(records)
    gold = [_choice(row["gold_answer"]) for row in rows]
    if any(value is None for value in gold):
        raise ValueError("invalid Level 1 gold answer")
    predicted = [(_choice(row.get("predicted_answer", "")) if row.get("is_success", True) else None) for row in rows]
    result = _classification(gold, predicted, (0, 1, 2, 3))  # type: ignore[arg-type]
    strata: dict[str, Any] = {}
    for name in ("speaker_visible", "visibility_mismatch"):
        indices = [i for i, row in enumerate(rows) if row["visibility"] == name]
        if not indices:
            strata[name] = {"total_samples": 0, "correct": 0, "accuracy": None, "accuracy_ci95": None}
            continue
        current = _classification(
            [gold[i] for i in indices],  # type: ignore[list-item]
            [predicted[i] for i in indices],
            (0, 1, 2, 3),
        )
        strata[name] = {key: current[key] for key in ("total_samples", "correct", "accuracy", "accuracy_ci95")}
    result["strata"] = strata
    visible = strata["speaker_visible"]["accuracy"]
    mismatch = strata["visibility_mismatch"]["accuracy"]
    result["visible_minus_mismatch_accuracy"] = (
        visible - mismatch if visible is not None and mismatch is not None else None
    )
    return result

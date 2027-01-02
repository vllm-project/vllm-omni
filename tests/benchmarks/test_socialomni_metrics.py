# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from benchmarks.socialomni.metrics import (
    compute_socialomni_level1_metrics,
    compute_socialomni_when_metrics,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("present", "missing"),
    [("speaker_visible", "visibility_mismatch"), ("visibility_mismatch", "speaker_visible")],
)
def test_level1_single_group_has_no_accuracy_gap(present: str, missing: str) -> None:
    metrics = compute_socialomni_level1_metrics([{"gold_answer": "A", "predicted_answer": "A", "visibility": present}])
    assert metrics["strata"][present]["accuracy"] == 1.0
    assert metrics["strata"][present]["accuracy_ci95"] is not None
    assert metrics["strata"][missing] == {
        "total_samples": 0,
        "correct": 0,
        "accuracy": None,
        "accuracy_ci95": None,
    }
    assert metrics["visible_minus_mismatch_accuracy"] is None


def test_level1_uses_fixed_denominator_and_visibility_strata() -> None:
    metrics = compute_socialomni_level1_metrics(
        [
            {
                "gold_answer": "A",
                "predicted_answer": "A",
                "visibility": "speaker_visible",
                "is_success": True,
            },
            {
                "gold_answer": "B",
                "predicted_answer": "",
                "visibility": "speaker_visible",
                "is_success": False,
            },
            {
                "gold_answer": "C",
                "predicted_answer": "A",
                "visibility": "visibility_mismatch",
                "is_success": True,
            },
            {
                "gold_answer": "D",
                "predicted_answer": "D",
                "visibility": "visibility_mismatch",
                "is_success": True,
            },
        ]
    )

    assert metrics["total_samples"] == 4
    assert metrics["accuracy"] == 0.5
    assert metrics["unparsable_or_failed"] == 1
    assert len(metrics["per_class"]) == 4
    assert metrics["strata"]["speaker_visible"]["accuracy"] == 0.5
    assert metrics["strata"]["visibility_mismatch"]["accuracy"] == 0.5
    assert metrics["strata"]["speaker_visible"]["total_samples"] == 2
    assert metrics["strata"]["speaker_visible"]["accuracy_ci95"] is not None
    assert metrics["strata"]["visibility_mismatch"]["accuracy_ci95"] is not None
    assert metrics["visible_minus_mismatch_accuracy"] == 0


def test_level2_computes_when_metrics() -> None:
    records = [
        {
            "sample_id": "yes-covered",
            "gold_when": "YES",
            "predicted_when": "YES",
            "when_success": True,
        },
        {
            "sample_id": "yes-missed",
            "gold_when": "YES",
            "predicted_when": "NO",
            "when_success": True,
        },
        {
            "sample_id": "false-positive",
            "gold_when": "NO",
            "predicted_when": "YES",
            "when_success": True,
        },
        {
            "sample_id": "unparsable",
            "gold_when": "NO",
            "predicted_when": "",
            "when_success": True,
        },
    ]

    metrics = compute_socialomni_when_metrics(records)

    assert metrics["accuracy"] == 0.25
    assert metrics["unparsable_or_failed"] == 1

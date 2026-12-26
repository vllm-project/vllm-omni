# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from benchmarks.socialomni.metrics import (
    compute_socialomni_level1_metrics,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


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
    assert metrics["visible_minus_mismatch_accuracy"] == 0

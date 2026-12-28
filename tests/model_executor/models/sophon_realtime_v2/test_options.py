# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The options of a Sophon-Realtime v2 deployment: the released package's defaults, and a deployment's own values."""

import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.options import SophonV2Options

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_the_turn_taking_defaults_are_those_of_the_released_package() -> None:
    options = SophonV2Options()
    assert options.turn_question_language == "zh"
    assert options.turn_thresholds == [0.7, 0.6, 0.5, 0.35, 0.25, 0.15]
    assert options.fallback == 2.0 and options.long_hold == 0.0
    config = options.turn_config()
    assert config.thresholds == options.turn_thresholds and config.fallback == 2.0


def test_a_deployment_sets_its_own_values() -> None:
    options = SophonV2Options().with_custom(
        {
            "turn_question_language": "auto",
            "turn_thresholds": [0.8, 0.7, 0.55, 0.4, 0.3, 0.2],
            "fallback": 1,
            "long_hold": 0.5,
        }
    )
    assert options.turn_question_language == "auto" and options.fallback == 1.0 and options.long_hold == 0.5
    assert options.turn_config().thresholds == [0.8, 0.7, 0.55, 0.4, 0.3, 0.2]
    assert options.reply_options().tool_thinking is False
    assert SophonV2Options().with_custom({"tool_thinking": True}).reply_options().tool_thinking is True
    # Nothing given: the defaults.
    assert SophonV2Options().with_custom({}) == SophonV2Options()


@pytest.mark.parametrize(
    "custom",
    [
        {"turn_threshold": [0.7]},
        {"fallback": "2"},
        {"side_gate": 1},
        {"think_budget": True},
        {"turn_thresholds": [0.7, 0.6]},
        {"turn_thresholds": "0.7,0.6"},
        # A negative lead holds a reply in its pacing loop for ever; nothing measured is negative or infinite.
        {"lead": -0.1},
        {"lead": float("inf")},
        {"hold_max": float("nan")},
        {"turn_thresholds": [0.7, 0.6, 0.5, 0.35, 0.25, -0.15]},
        {"think_budget": 0},
    ],
)
def test_a_wrong_name_or_value_is_refused(custom) -> None:
    with pytest.raises(ValueError):
        SophonV2Options().with_custom(custom)


def test_zero_is_a_valid_measure() -> None:
    options = SophonV2Options().with_custom({"lead": 0, "long_hold": 0.0, "barge_ms": 0})
    assert options.lead == 0.0 and options.reply_options().lead == 0.0

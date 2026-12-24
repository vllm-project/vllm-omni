# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CONFIG = Path("tests/dfx/perf/tests/test_tts.json")
C1 = "test_qwen3_tts_base_single_card_c1"


def test_a3_two_device_selector_preserves_other_tts_cases():
    pipeline = yaml.safe_load(Path(".buildkite/npu/test-npu-nightly.yml").read_text())
    commands = [
        cmd
        for group in pipeline["steps"]
        for job in group.get("steps", [])
        for cmd in job.get("commands", [])
        if str(CONFIG) in cmd
    ]
    assert len(commands) == 2
    assert any('-m "npu and cards_2"' in cmd for cmd in commands)
    other_npu_cases = {
        case["test_name"]: mark["hardware_marks"]["num_cards"]
        for case in json.loads(CONFIG.read_text())
        if case["test_name"] != C1
        for mark in case["mark"]
        if isinstance(mark, dict) and "hardware_marks" in mark and "npu" in mark["hardware_marks"]["res"]
    }
    assert other_npu_cases and set(other_npu_cases.values()) == {2}

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.engine import startup_timing_config as module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_build_startup_timing_dir_attributes_stage_replica_and_launch():
    assert (
        module.build_startup_timing_dir(
            "/tmp/omni-startup",
            stage_id=3,
            replica_id=7,
            launch_id="abc123",
        )
        == "/tmp/omni-startup/stage-3/replica-7/launch-abc123"
    )


def test_repeated_launches_are_isolated_under_one_timing_root():
    first = module.build_startup_timing_dir("/tmp/omni-startup", stage_id=1, replica_id=2, launch_id="first")
    second = module.build_startup_timing_dir("/tmp/omni-startup", stage_id=1, replica_id=2, launch_id="second")

    assert first != second
    assert first.endswith("stage-1/replica-2/launch-first")
    assert second.endswith("stage-1/replica-2/launch-second")

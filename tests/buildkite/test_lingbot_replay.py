# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".buildkite" / "common" / "scripts"))

import upload_pipeline  # noqa: E402

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
NPU_BOOTSTRAP_STEPS = Path(".buildkite/npu/bootstrap-upload-steps.yml")


def test_lingbot_replay_rebuilds_recorded_image():
    replay = yaml.safe_load(upload_pipeline._render_comment_job("lingbot-12225-ablation", NPU_BOOTSTRAP_STEPS))
    image, job = replay["steps"]
    assert image["key"] == job["depends_on"] == "image-build-a2"
    assert image["command"] == "bash .buildkite/npu/scripts/replay-11412.sh build"
    assert job["agents"] == upload_pipeline._load_mirror_hardwares()["a2b3_npu_4"]["agents"]
    assert job["commands"] == ["bash .buildkite/npu/scripts/replay-11412.sh"]

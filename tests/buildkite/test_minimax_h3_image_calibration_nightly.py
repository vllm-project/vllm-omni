# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Run the AMD MiniMax-H3-Image calibration job's metrics check against artifact layouts."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

METRICS = {"t2i": {"ssim": 0.91, "psnr_db": 30.1}, "edit": {"ssim": 0.88, "psnr_db": "inf"}}


def _metrics_check() -> str:
    pipeline = yaml.safe_load(Path(".buildkite/amd/test-amd-nightly.yml").read_text())
    step = next(
        step
        for group in pipeline["steps"]
        for step in group.get("steps", [])
        if step.get("label") == "MiniMax-H3-Image · Diffusers Accuracy Calibration"
    )
    command = step["commands"][0]
    return command.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]


@pytest.mark.parametrize(
    ("layout", "message"),
    [
        ("20261211T092835547554Z/default-dlo", ""),
        ("20261211T092835547554Z", "found 0"),
        ("20261211T092835547554Z/cuda-tp1-nightly", "Unexpected calibration profile"),
    ],
)
def test_calibration_check_reads_profile_metrics(tmp_path, layout, message):
    output = tmp_path / layout
    output.mkdir(parents=True)
    (output / "metrics.json").write_text(json.dumps(METRICS))
    result = subprocess.run(
        [sys.executable, "-c", _metrics_check(), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) == (not message), result.stdout + result.stderr
    assert message in result.stderr

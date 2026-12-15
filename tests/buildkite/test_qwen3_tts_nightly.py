# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import shlex
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".buildkite" / "common" / "scripts"))

from upload_pipeline import _render_comment_job  # noqa: E402

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CONFIG = Path("tests/dfx/perf/tests/test_tts.json")
C1 = "test_qwen3_tts_base_single_card_c1"


@pytest.mark.parametrize(
    ("platform", "resource", "key", "image_key"),
    [
        ("cuda", "H100", "nightly-tts-performance-qwen3-tts-base-c1", "image-build"),
        ("npu", "A3", "nightly-tts-performance-qwen3-tts-base-c1-a3", "image-build-a3"),
    ],
)
def test_single_device_latency_job(platform, resource, key, image_key):
    bootstrap = Path(".buildkite") / platform / "bootstrap-upload-steps.yml"
    image, job = yaml.safe_load(_render_comment_job(key, bootstrap))["steps"]
    assert image["key"] == job["depends_on"] == image_key
    (command,) = [cmd for cmd in job["commands"] if str(CONFIG) in cmd]
    args = shlex.split(command)
    assert "--assert-baseline" in args
    assert args[args.index("-k") + 1] == C1.removeprefix("test_")
    assert args[args.index("-m") + 1] == f"full_model and tts and {platform} and {resource} and cards_1"

    (case,) = [c for c in json.loads(CONFIG.read_text()) if c["test_name"] == C1]
    hardware = next(m["hardware_marks"] for m in case["mark"] if isinstance(m, dict) and "hardware_marks" in m)
    assert hardware["num_cards"] == 1
    assert hardware["res"][platform] == resource
    assert case["server_params"]["stage_overrides"] == {"0": {"devices": "0"}, "1": {"devices": "0"}}
    (params,) = case["benchmark_params"]
    assert (params["max_concurrency"], params["num_prompts"], params["num_warmups"]) == ([1], [20], 2)
    assert "audio_icl" in params["percentile-metrics"].split(",")
    baseline = params["baseline"][resource]
    assert {
        "median_audio_ttfp_ms",
        "mean_audio_ttfp_ms",
        "median_audio_rtf",
        "mean_audio_rtf",
        "request_throughput",
        "audio_throughput",
        "mean_e2el_ms",
    } <= baseline.keys()
    assert all(len(values) == 1 and values[0] > 0 for values in baseline.values())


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

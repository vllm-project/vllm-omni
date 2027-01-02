# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Keep reduced Ready workloads covered by their original hardware lanes."""

import json
import sys
from pathlib import Path
from shlex import split

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".buildkite/common/scripts"))

import runtime_shard  # noqa: E402
from upload_pipeline import filter_pipeline_by_source_dependencies  # noqa: E402

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

READY = Path(".buildkite/cuda/test-ready.yml")
NIGHTLY = Path(".buildkite/cuda/test-nightly.yml")


def _leaves(steps):
    for step in steps:
        if "steps" in step:
            yield from _leaves(step["steps"])
        else:
            yield step


def _job(path, name):
    return next(
        step
        for step in _leaves(yaml.safe_load(path.read_text(encoding="utf-8"))["steps"])
        if name in (step.get("key"), step.get("label"))
    )


def _benchmark_config(job):
    command = next(command for command in job["commands"] if "--test-config-file" in command)
    args = split(command)
    path = Path(args[args.index("--test-config-file") + 1])
    return path, json.loads(path.read_text(encoding="utf-8"))[0]


def test_minicpmo_ready_keeps_overlap_and_nightly_retains_full_sweep():
    ready = _job(READY, "Omni · MiniCPM-o 4.5 Perf Test")
    nightly = _job(NIGHTLY, "nightly-minicpmo-4-5-concurrency-sweep")
    smoke_path, smoke = _benchmark_config(ready)
    _, full = _benchmark_config(nightly)
    smoke_params, full_params = smoke["benchmark_params"][0], full["benchmark_params"][0]
    assert smoke["server_params"] == full["server_params"]
    assert smoke_params["dataset_path"] == full_params["dataset_path"]
    assert full_params["num_prompts"] == [10, 80, 160]
    assert full_params["max_concurrency"] == [1, 8, 16]
    assert smoke_params["max_concurrency"][0] == 1
    assert max(smoke_params["max_concurrency"]) > 1
    assert len(smoke_params["num_prompts"]) == len(smoke_params["max_concurrency"])
    assert all(n >= c for n, c in zip(smoke_params["num_prompts"], smoke_params["max_concurrency"]))
    assert sum(smoke_params["num_prompts"]) < sum(full_params["num_prompts"])
    assert ready["mirror_hardwares"] == nightly["mirror_hardwares"] == "h100_1"
    filtered = filter_pipeline_by_source_dependencies(
        yaml.safe_load(READY.read_text(encoding="utf-8")), [smoke_path.as_posix()], pipeline_path=READY
    )
    assert ready["label"] in {step.get("label") for step in _leaves(filtered["steps"])}


def test_uaa_perf_moves_to_l4_nightly_without_removing_ready_correctness():
    job = _job(NIGHTLY, "nightly-ulysses-uaa-comm-perf")
    args = split(job["commands"][0])
    path = Path(args[args.index("-sv") + 1])
    assert job["mirror_hardwares"] == "l4_4"
    assert runtime_shard._file_matches_marker(path, args[args.index("-m") + 1]) is True
    assert runtime_shard._file_matches_marker(path, "core_model and cuda and L4 and cards_4") is False
    assert (
        runtime_shard._file_matches_marker(
            Path("tests/diffusion/attention/test_ulysses_uaa.py"), "core_model and cuda and L4 and cards_4"
        )
        is True
    )


def test_pinned_staging_keeps_l4_and_rocm_without_h100_duplicate():
    path = Path("tests/diffusion/models/hy_nomas/test_hy_nomas_staging_cuda.py")
    assert runtime_shard._file_matches_marker(path, "core_model and cuda and L4") is True
    assert runtime_shard._file_matches_marker(path, "core_model and cuda and H100") is False
    assert runtime_shard._file_matches_marker(path, "core_model and rocm and MI325") is True

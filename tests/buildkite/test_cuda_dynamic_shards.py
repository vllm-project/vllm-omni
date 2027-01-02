# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA ready/merge directory sweeps shard from measured durations.

``automatic_shard: true`` does not set parallelism in the YAML. With no usable timings the
uploader opens the smaller of ``MAX_AUTOMATIC_SHARDS`` and the files whose marks satisfy
``-m`` (and still records ``timings/jobs/*.json``). A profile that exceeds the file budget packs
files into bins, writes each bin as a file list, and sets ``parallelism``. A
shard runs only its list.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".buildkite" / "common" / "scripts"))

import pytest_file_timings  # noqa: E402
import upload_pipeline as upload_pipeline_mod  # noqa: E402
from merge_shard_timings import (  # noqa: E402
    HISTORY_LOOKUP_BUDGET_SECONDS,
    MAX_CONSECUTIVE_MISSES,
    MAX_PUBLIC_PAGES,
    build_step_details,
    details_from_download,
    list_recent_build_ids,
    merge_build_details,
    merge_build_observations,
    percentile,
    prepare_profile_from_history,
    write_merged_profile,
)
from runtime_shard import (  # noqa: E402
    FILE_TIME_BUDGET_RATIO,
    MAX_AUTOMATIC_SHARDS,
    PLUGIN_MODULE,
    _file_matches_marker,
    _file_shard_command,
    _inject_plugin,
    apply_automatic_shard,
    discover_test_files,
    fallback_file_bins,
    fallback_shard_count,
    pack_files,
    plan_shard_count,
)
from upload_pipeline import _render_test_pipeline, filter_pipeline_by_source_dependencies  # noqa: E402

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

READY = Path(".buildkite/cuda/test-ready.yml")
NUM_SHARDS = "--num-shards=$$BUILDKITE_PARALLEL_JOB_COUNT"
SHARD_ID = "--shard-id=$$BUILDKITE_PARALLEL_JOB"


@pytest.fixture(autouse=True)
def _skip_timing_download(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_OMNI_SKIP_SHARD_TIMINGS_DOWNLOAD", "1")
    monkeypatch.delenv("VLLM_OMNI_SHARD_TIMINGS", raising=False)
    # A shard job exports these for its own pytest. Tests that call the plugin
    # hook, or chdir, must not inherit that relative list or the agent queue.
    monkeypatch.delenv("VLLM_OMNI_FILE_SHARD_LIST", raising=False)
    monkeypatch.delenv("BUILDKITE_AGENT_META_DATA_QUEUE", raising=False)
    monkeypatch.delenv("BUILDKITE_API_TOKEN", raising=False)
    monkeypatch.delenv("BUILDKITE_TOKEN", raising=False)
    upload_pipeline_mod._shard_timings_prepared = False
    upload_pipeline_mod._shard_timings_pipeline = None
    yield
    shards = Path("timings/file-shards")
    if shards.exists():
        shutil.rmtree(shards)
    timings = Path("timings")
    if timings.is_dir() and not any(timings.iterdir()):
        timings.rmdir()


def _leaves(steps: list) -> list[dict]:
    leaves: list[dict] = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        if "wait" in step:
            continue
        nested = step.get("steps")
        if nested is not None:
            leaves.extend(_leaves(nested))
        else:
            leaves.append(step)
    return leaves


def _ready_commands(changed: list[str] | None) -> list[str]:
    ready = yaml.safe_load(READY.read_text(encoding="utf-8"))
    filtered = filter_pipeline_by_source_dependencies(ready, changed, pipeline_path=READY)
    return [command for step in _leaves(filtered["steps"]) for command in step["commands"]]


@pytest.mark.parametrize("changed", [[], ["unmapped/file.py"]])
def test_ready_unmatched_diff_runs_only_the_cpu_group(changed: list[str]) -> None:
    commands = _ready_commands(changed)
    assert len(commands) > 1
    assert all("core_model and cpu" in command for command in commands)
    assert commands == [command for command in _ready_commands(None) if "core_model and cpu" in command]


def test_ready_selects_the_union_of_matching_directories() -> None:
    cache = _ready_commands(["tests/diffusion/cache/test_example.py"])
    assert any("tests/diffusion/cache" in command and "cuda" in command for command in cache)
    assert any("tests/diffusion/" in command and "core_model and cpu" in command for command in cache)
    tools = _ready_commands(["vllm_omni/config/example.py"])
    assert any("tests/config/" in command and "core_model and cpu" in command for command in tools)
    assert not set(cache).intersection(tools)
    combined = _ready_commands(
        ["tests/diffusion/cache/test_example.py", "vllm_omni/config/example.py", "unmapped/file.py"]
    )
    assert sorted(combined) == sorted(cache + tools)


@pytest.mark.parametrize(
    ("source", "consumer"),
    [
        ("quantization/fp8_config.py", "diffusion/models/magi2/test_magi2_weights.py"),
        ("quantization/factory.py", "diffusion/models/magi2/test_magi2_flashinfer.py"),
        ("quantization/component_config.py", "model_executor/models/qwen2_5_omni/test_talker_quant_routing.py"),
        ("quantization/__init__.py", "config/test_omni_config.py"),
        ("config/config_factory.py", "diffusion/test_diffusion_config_propagation.py"),
        ("config/live_session.py", "entrypoints/openai/live/test_live_config.py"),
        ("platforms/__init__.py", "diffusion/test_cpu_stage_platform.py"),
        ("diffusion/model_loader/diffusers_loader.py", "distributed/weight_sharing/test_shared_postload.py"),
        ("model_executor/stage_input_processors/diffusion_disagg.py", "diffusion/test_diffusion_disagg.py"),
    ],
)
def test_ready_routes_shared_sources_to_cpu_consumers(source: str, consumer: str) -> None:
    changed = f"vllm_omni/{source}"
    assert Path(changed).is_file()
    assert any(
        "core_model and cpu" in command and f"tests/{consumer}" in discover_test_files(command, Path.cwd())
        for command in _ready_commands([changed])
    )


def test_ready_fp8_change_only_selects_the_affected_cpu_suites() -> None:
    def cpu_commands(changed: list[str]) -> set[str]:
        return {command for command in _ready_commands(changed) if "core_model and cpu" in command}

    consumers = ["tests/quantization/test_online_factory.py", "tests/diffusion/models/magi2/test_magi2_weights.py"]
    assert cpu_commands(["vllm_omni/quantization/fp8_config.py"]) == cpu_commands(consumers)


def test_ready_pipeline_edits_still_filter_jobs() -> None:
    selected = _ready_commands([READY.as_posix()])
    assert any("core_model and cpu" in command for command in selected)
    assert set(selected) < set(_ready_commands(None))


@pytest.mark.parametrize(
    ("module", "implementation"),
    [
        ("test_device_reduction.py", "postprocess/device_reduction.py"),
        ("test_wan_device_reduction.py", "postprocess/media.py"),
        ("test_mossimage_ops.py", "models/mossimage/ops.py"),
    ],
)
def test_ready_routes_top_level_diffusion_cuda_tests(module: str, implementation: str) -> None:
    target = f"tests/diffusion/{module}"
    for changed in (target, f"vllm_omni/diffusion/{implementation}"):
        commands = _ready_commands([changed])
        assert any(
            "core_model and cuda" in command and target in discover_test_files(command, Path.cwd())
            for command in commands
        ), changed


def test_ready_cpu_directory_jobs_cover_the_full_suite_once() -> None:
    changed = [
        "tests/diffusion/attention/",
        "tests/model_executor/",
        "tests/engine/",
        "tests/entrypoints/",
        "tests/buildkite/",
    ]
    root = Path.cwd()
    expected = discover_test_files(SIMPLE_TEST_COMMAND, root)
    for diff in (changed, [*changed, "tests/conftest.py"], None):
        commands = [command for command in _ready_commands(diff) if "core_model and cpu" in command]
        assert len(commands) > 1
        assert sorted(file for command in commands for file in discover_test_files(command, root)) == expected


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("models/cosmos3/test_cosmos3_strategy_parallel_compile.py", [(2, "l4_2"), (4, "l4_4")]),
        ("models/minimax_h3/test_adaln_cache_device.py", [(1, "l4_1"), (2, "l4_2")]),
        ("models/sana_wm/test_reverse_delta_scan.py", [(1, "l4_1")]),
        ("attention/test_sparse_ulysses.py", [(2, "l4_2")]),
        ("models/cosmos3/test_cosmos3_sparse_ulysses.py", [(1, "h100_1"), (2, "h100_2")]),
        ("models/minimax_h3/test_minimax_h3_strategy_ulysses.py", [(2, "l4_2")]),
        ("models/minimax_h3/test_minimax_h3_sparse_ulysses.py", [(1, "h100_1")]),
        ("models/minimax_h3/test_minimax_h3_vae_encoder_fusion_cuda.py", [(1, "h100_1"), (2, "h100_2")]),
        ("attention/test_flashinfer_sparse_adapter.py", [(1, "h100_1"), (1, "l4_1")]),
        ("attention/test_vsa2_cuda.py", [(1, "l4_1")]),
    ],
)
def test_ready_diffusion_cases_run_once_on_matching_gpus(path: str, expected: list[tuple[int, str]]) -> None:
    target = Path("tests/diffusion") / path
    assert target.is_file()
    ready = yaml.safe_load(READY.read_text(encoding="utf-8"))
    filtered = filter_pipeline_by_source_dependencies(ready, [target.as_posix()], pipeline_path=READY)
    matches = []
    for step in _leaves(filtered["steps"]):
        for command in step["commands"]:
            if "pytest " not in command or "tests/diffusion/" not in command:
                continue
            argv = shlex.split(command)
            if not any(arg.startswith("tests/") and target.is_relative_to(arg) for arg in argv):
                continue
            selector = argv[argv.index("-m") + 1]
            for count in (1, 2, 4):
                if _file_matches_marker(target, f"({selector}) and cards_{count}"):
                    matches.append((count, step["mirror_hardwares"]))
    assert sorted(matches) == expected


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        ("vllm_omni/diffusion/models/cosmos3/transformer_cosmos3.py", True),
        ("vllm_omni/diffusion/models/minimax_h3/ops/vae/dispatch.py", True),
        ("vllm_omni/diffusion/attention/block_sparse.py", True),
        ("vllm_omni/diffusion/distributed/parallel_state.py", True),
        ("vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py", False),
        ("vllm_omni/diffusion/models/sana_wm/sana_wm_transformer.py", False),
        ("tests/diffusion/attention/test_sparse_ulysses.py", False),
    ],
)
def test_dual_h100_model_dependencies(changed: str, expected: bool) -> None:
    ready = yaml.safe_load(READY.read_text(encoding="utf-8"))
    filtered = filter_pipeline_by_source_dependencies(ready, [changed], pipeline_path=READY)
    assert (
        any(step.get("label") == "Diffusion · Model Test with 2*H100" for step in _leaves(filtered["steps"]))
        is expected
    )


def test_source_filter_does_not_plan_cuda_shards() -> None:
    """AMD nightly filtering imports this uploader and must not plan shards."""
    document = {
        "steps": [
            {
                "label": "Nightly",
                "commands": ["pytest tests/amd_test.py"],
                "source_file_dependencies": ["tests/amd_test.py"],
                "automatic_shard": True,
            }
        ]
    }
    filtered = filter_pipeline_by_source_dependencies(
        document,
        ["tests/amd_test.py"],
        pipeline_path=Path(".buildkite/amd/test-amd-nightly.yml"),
    )
    step = filtered["steps"][0]
    assert step["label"] == "Nightly"
    assert step["automatic_shard"] is True
    assert "parallelism" not in step
    assert upload_pipeline_mod._shard_timings_prepared is False


def _render_sharded_cpu_step() -> dict:
    step = {
        "label": "CPU sweep",
        "commands": [SIMPLE_TEST_COMMAND],
        "timeout_in_minutes": 25,
        "automatic_shard": True,
        "mirror_hardwares": "l4_1",
    }
    return _render_test_pipeline({"steps": [step]}, changed_files=None, pipeline_path=READY)["steps"][0]


def test_uploader_splits_without_timings_up_to_the_job_cap(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    suite = tmp_path / "suite"
    matching, rejected = _write_marker_suite(suite)
    monkeypatch.setattr(upload_pipeline_mod, "ROOT", suite)
    monkeypatch.delenv("MIRROR_HW", raising=False)
    monkeypatch.delenv("VLLM_OMNI_SHARD_TIMINGS", raising=False)
    step = _render_sharded_cpu_step()
    bins = fallback_file_bins(SIMPLE_TEST_COMMAND, suite)
    assert bins is not None
    assert step["parallelism"] == fallback_shard_count(len(matching))
    assert step["parallelism"] == len(bins)
    assert step["label"] == "CPU sweep · Shard %N/%t"
    lists = _read_shard_lists("cpu-sweep", suite)
    assert lists == bins
    listed = {path for group in lists for path in group}
    assert listed == set(matching) | set(rejected)
    assert rejected[0] in lists[0]
    assert rejected[1] in lists[1]
    for group in lists:
        assert any(_file_matches_marker(suite / path, "core_model and cpu") is True for path in group)
    assert "automatic_shard" not in step
    assert "mirror_hardwares" not in step
    assert step["agents"]["queue"] == "l4-k8s"
    assert "timings/jobs/*.json" in step["artifact_paths"]
    text = "\n".join(step["commands"])
    assert PLUGIN_MODULE in text
    assert "-n 4 --dist loadgroup" in text
    assert ".buildkite/common/scripts" in text
    assert "$${PYTHONPATH:+:$$PYTHONPATH}" in text
    assert NUM_SHARDS not in text
    assert SHARD_ID not in text


def test_uploader_splits_cpu_sweep_when_durations_exceed_the_budget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    files = ["tests/a_test.py", "tests/b_test.py"]
    timings = tmp_path / "timings.json"
    timings.write_text(
        json.dumps({"steps": {"CPU sweep": {name: 1000 for name in files}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("VLLM_OMNI_SHARD_TIMINGS", str(timings))
    monkeypatch.delenv("MIRROR_HW", raising=False)
    monkeypatch.setattr(
        "runtime_shard.discover_test_files",
        lambda command, root: list(files) if "tests/" in command else [],
    )

    step = _render_sharded_cpu_step()
    assert step["parallelism"] == 2
    assert step["label"] == "CPU sweep · Shard %N/%t"
    assert "automatic_shard" not in step
    assert "timings/jobs/*.json" in step["artifact_paths"]
    command = step["commands"][-1]
    assert NUM_SHARDS not in command
    assert SHARD_ID not in command
    assert "timings/file-shards/cpu-sweep/$${BUILDKITE_PARALLEL_JOB:-0}.txt" in command
    assert PLUGIN_MODULE in command
    lists = _read_shard_lists("cpu-sweep")
    assert lists == [["tests/a_test.py"], ["tests/b_test.py"]]


def test_file_budget_leaves_room_beyond_measured_test_time(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 700+700 = 1400s fits a 25 min job, but not 80% of it. Three shards do.
    files = ["tests/a_test.py", "tests/b_test.py", "tests/c_test.py"]
    weights = [700, 700, 700]
    full_budget = 25 * 60
    file_budget = full_budget * FILE_TIME_BUDGET_RATIO
    assert plan_shard_count(weights, budget_seconds=full_budget) == 2
    assert plan_shard_count(weights, budget_seconds=file_budget) == 3

    timings = tmp_path / "timings.json"
    timings.write_text(
        json.dumps({"steps": {"CPU sweep": dict(zip(files, weights))}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("VLLM_OMNI_SHARD_TIMINGS", str(timings))
    monkeypatch.delenv("MIRROR_HW", raising=False)
    monkeypatch.setattr(
        "runtime_shard.discover_test_files",
        lambda command, root: list(files) if "tests/" in command else [],
    )

    step = _render_sharded_cpu_step()
    assert step["parallelism"] == 3


def test_shorter_file_time_still_stays_one_job(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    files = ["tests/a_test.py", "tests/b_test.py"]
    timings = tmp_path / "timings.json"
    timings.write_text(
        json.dumps({"steps": {"CPU sweep": {name: 400 for name in files}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("VLLM_OMNI_SHARD_TIMINGS", str(timings))
    monkeypatch.delenv("MIRROR_HW", raising=False)
    monkeypatch.setattr(
        "runtime_shard.discover_test_files",
        lambda command, root: list(files) if "tests/" in command else [],
    )

    step = _render_sharded_cpu_step()
    assert "parallelism" not in step


def _read_shard_lists(slug: str, root: Path | None = None) -> list[list[str]]:
    directory = (root or Path()) / "timings" / "file-shards" / slug
    lists = []
    for path in sorted(directory.glob("*.txt"), key=lambda item: int(item.stem)):
        lists.append([line for line in path.read_text(encoding="utf-8").splitlines() if line])
    return lists


_CPU_MODULE = """\
import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_cpu():
    pass
"""

_CARDS_MODULE = """\
@pytest.mark.advanced_model
@hardware_test(res={"cuda": "L4"}, num_cards=2)
def test_two():
    pass
"""

SIMPLE_TEST_COMMAND = "pytest -sv tests/ -m 'core_model and cpu' -n 4 --dist loadgroup"


def _write_marker_suite(root: Path, cpu_files: int = 6) -> tuple[list[str], list[str]]:
    """A constructed ``tests/`` tree: ``cpu_files`` Simple Test matches, two ``cards_2`` misses."""
    tests = root / "tests"
    tests.mkdir(parents=True)
    matching = [f"tests/test_cpu_{index}.py" for index in range(cpu_files)]
    for name in matching:
        (root / name).write_text(_CPU_MODULE, encoding="utf-8")
    rejected = ["tests/test_cards_a.py", "tests/test_cards_b.py"]
    for name in rejected:
        (root / name).write_text(_CARDS_MODULE, encoding="utf-8")
    return matching, rejected


def test_packed_bins_separate_slow_files() -> None:
    bins = pack_files({"a.py": 8, "b.py": 7, "c.py": 3, "d.py": 2}, budget_seconds=15)
    assert bins == [["a.py", "d.py"], ["b.py", "c.py"]]


def test_unmeasured_file_stays_weight_zero_and_still_runs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    discovered = ["tests/a_test.py", "tests/b_test.py", "tests/new_test.py"]
    timings = tmp_path / "timings.json"
    timings.write_text(
        json.dumps({"steps": {"CPU sweep": {"tests/a_test.py": 1000, "tests/b_test.py": 1000}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("VLLM_OMNI_SHARD_TIMINGS", str(timings))
    monkeypatch.delenv("MIRROR_HW", raising=False)
    monkeypatch.setattr(
        "runtime_shard.discover_test_files", lambda command, root: list(discovered) if "tests/" in command else []
    )

    step = _render_sharded_cpu_step()
    assert step["parallelism"] == 2
    placed = [name for shard in _read_shard_lists("cpu-sweep") for name in shard]
    assert sorted(placed) == sorted(discovered)


def test_one_over_budget_file_does_not_open_extra_jobs() -> None:
    assert plan_shard_count([4000], budget_seconds=25 * 60) == 1


def test_plan_uses_a_greedy_shard_count() -> None:
    assert plan_shard_count([1000, 1000], budget_seconds=25 * 60) == 2
    assert plan_shard_count([400, 400, 400], budget_seconds=25 * 60) == 1
    assert plan_shard_count([1000, 1000, 1000, 1000], budget_seconds=25 * 60) == 4
    # Two bins can hold 16 exactly (8+4+4 and 6+5+5). Greedy placement returns 3.
    assert plan_shard_count([8, 6, 5, 5, 4, 4], budget_seconds=16) == 3


def test_merge_build_observations_uses_p80() -> None:
    builds = [
        {"tests/a_test.py": 10},
        {"tests/a_test.py": 20},
        {"tests/a_test.py": 30},
        {"tests/a_test.py": 40},
        {"tests/a_test.py": 100},
    ]
    merged = merge_build_observations(builds)
    assert merged["tests/a_test.py"] == round(percentile([10, 20, 30, 40, 100], 0.8), 3)


def _job_timing(
    path: Path,
    *,
    job_id: str,
    label: str,
    file_seconds: Mapping[str, float],
    parallel_job: int | None = None,
    queue: str = "",
) -> None:
    path.write_text(
        json.dumps(
            {
                "job_id": job_id,
                "label": label,
                "parallel_job": parallel_job,
                "queue": queue,
                "file_seconds": file_seconds,
            }
        ),
        encoding="utf-8",
    )


def test_different_jobs_take_the_max_per_file(tmp_path: Path) -> None:
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(
        json.dumps({"job_id": "a", "label": "Simple Test", "file_seconds": {"tests/a_test.py": 3}}),
        encoding="utf-8",
    )
    b.write_text(
        json.dumps({"job_id": "b", "label": "Simple Test", "file_seconds": {"tests/a_test.py": 9}}),
        encoding="utf-8",
    )
    assert build_step_details([a, b]) == {"Simple Test": ({"tests/a_test.py": 9}, "")}


def test_hash_shards_sum_slices_and_retries_keep_the_max(tmp_path: Path) -> None:
    files = {
        "tests/buildkite/test_cuda_dynamic_shards.py": 500,
        "tests/buildkite/test_upload_pipeline.py": 500,
    }
    retry = {name: 400 for name in files}
    _job_timing(
        tmp_path / "s0.json", job_id="s0", label="Simple Test", file_seconds=files, parallel_job=0, queue="l4-k8s"
    )
    _job_timing(
        tmp_path / "s0-retry.json",
        job_id="s0-retry",
        label="Simple Test",
        file_seconds=retry,
        parallel_job=0,
        queue="l4-k8s",
    )
    _job_timing(
        tmp_path / "s1.json", job_id="s1", label="Simple Test", file_seconds=files, parallel_job=1, queue="l4-k8s"
    )
    observed, _queue = build_step_details(sorted(tmp_path.glob("*.json")))["Simple Test"]
    assert observed == {name: 1000 for name in files}
    assert plan_shard_count(list(observed.values()), budget_seconds=1500) == 2


def test_two_invocations_in_one_job_keep_both_measurements(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "job-1")
    monkeypatch.setenv("BUILDKITE_LABEL", "Entrypoints Test · Shard 1/2")
    pytest_file_timings._timings.clear()
    pytest_file_timings._timings["tests/entrypoints/test_async_omni.py"] = 3
    monkeypatch.setattr(pytest_file_timings.os, "getpid", lambda: 111)
    pytest_file_timings._write()
    pytest_file_timings._timings["tests/entrypoints/test_async_omni.py"] = 4
    monkeypatch.setattr(pytest_file_timings.os, "getpid", lambda: 222)
    pytest_file_timings._write()
    pytest_file_timings._timings.clear()

    written = sorted((tmp_path / "timings" / "jobs").glob("*.json"))
    assert [path.name for path in written] == ["job-1-111.json", "job-1-222.json"]
    assert build_step_details(written) == {"Entrypoints Test": ({"tests/entrypoints/test_async_omni.py": 7}, "")}


def test_xdist_worker_does_not_double_count_a_controller_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker subset under the same Buildkite job must not be summed onto the controller file."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "job-1")
    monkeypatch.setenv("BUILDKITE_LABEL", "Simple Test · Shard 1/2")
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    location = ("tests/a_test.py", 0, "test_a")
    pytest_file_timings._timings.clear()
    pytest_file_timings._started.clear()
    try:
        pytest_file_timings._timings["tests/a_test.py"] = 10
        monkeypatch.setattr(pytest_file_timings.os, "getpid", lambda: 10)
        pytest_file_timings._write()

        monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
        monkeypatch.setattr(pytest_file_timings.os, "getpid", lambda: 99)
        pytest_file_timings._timings.clear()
        pytest_file_timings._started.clear()
        pytest_file_timings.pytest_runtest_logstart("tests/a_test.py::test_a", location)
        pytest_file_timings.pytest_runtest_logfinish("tests/a_test.py::test_a", location)
        pytest_file_timings.pytest_sessionfinish(session=None, exitstatus=0)

        assert pytest_file_timings._timings == {}
        assert pytest_file_timings._started == {}
        written = sorted((tmp_path / "timings" / "jobs").glob("*.json"))
        assert [path.name for path in written] == ["job-1-10.json"]
        assert build_step_details(written) == {"Simple Test": ({"tests/a_test.py": 10}, "")}
    finally:
        pytest_file_timings._timings.clear()
        pytest_file_timings._started.clear()


def test_xdist_controller_writes_each_file_once(tmp_path: Path) -> None:
    """The controller file is the whole shard. Workers must not add timings/jobs files."""
    proj = tmp_path / "proj"
    tests = proj / "tests"
    tests.mkdir(parents=True)
    (proj / "pyproject.toml").write_text("[tool.pytest.ini_options]\naddopts = []\n", encoding="utf-8")
    for name in ("test_one.py", "test_two.py"):
        (tests / name).write_text("import time\n\ndef test_sleep():\n    time.sleep(0.05)\n", encoding="utf-8")
    env = os.environ.copy()
    env["BUILDKITE_JOB_ID"] = "job-xdist"
    env["BUILDKITE_LABEL"] = "Simple Test · Shard 1/5"
    env.pop("PYTEST_XDIST_WORKER", None)
    env.pop("PYTEST_XDIST_WORKER_COUNT", None)
    env.pop("PYTEST_XDIST_TESTRUNUID", None)
    scripts = Path(".buildkite/common/scripts").resolve()
    env["PYTHONPATH"] = str(scripts) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-p",
            "pytest_file_timings",
            "-n",
            "2",
            "--dist",
            "loadgroup",
            "-q",
            "tests",
        ],
        cwd=proj,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output
    written = sorted((proj / "timings" / "jobs").glob("*.json"))
    assert len(written) == 1, output
    assert written[0].name.startswith("job-xdist-"), written[0].name
    payload = json.loads(written[0].read_text(encoding="utf-8"))
    assert set(payload["file_seconds"]) == {"tests/test_one.py", "tests/test_two.py"}
    observed, _queue = build_step_details(written)["Simple Test"]
    assert set(observed) == {"tests/test_one.py", "tests/test_two.py"}
    assert observed == {name: float(payload["file_seconds"][name]) for name in payload["file_seconds"]}


def test_profile_uses_raw_job_files_not_a_previous_merged_profile(tmp_path: Path) -> None:
    def build(root: Path, raw_seconds: float, rolled_seconds: float) -> None:
        jobs = root / "timings" / "jobs"
        jobs.mkdir(parents=True)
        (jobs / "job.json").write_text(
            json.dumps(
                {
                    "job_id": "job",
                    "label": "Simple Test · Shard 1/2",
                    "file_seconds": {"tests/a_test.py": raw_seconds},
                }
            ),
            encoding="utf-8",
        )
        (root / "timings").mkdir(exist_ok=True)
        (root / "timings" / "merged.json").write_text(
            json.dumps({"steps": {"Simple Test": {"tests/a_test.py": rolled_seconds}}}),
            encoding="utf-8",
        )

    build(tmp_path / "b1", 10, 100)
    build(tmp_path / "b2", 30, 100)
    per_build = [details_from_download(tmp_path / "b1"), details_from_download(tmp_path / "b2")]
    assert None not in per_build
    steps, _queues = merge_build_details([item for item in per_build if item is not None])
    assert steps["Simple Test"]["tests/a_test.py"] == round(percentile([10, 30], 0.8), 3)
    assert steps["Simple Test"]["tests/a_test.py"] != 100


def test_public_history_keeps_only_successful_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BUILDKITE_ORGANIZATION_SLUG", "vllm")
    monkeypatch.setenv("BUILDKITE_PIPELINE_SLUG", "vllm-omni")
    monkeypatch.delenv("BUILDKITE_API_TOKEN", raising=False)
    monkeypatch.delenv("BUILDKITE_TOKEN", raising=False)
    listing = " ".join(f'href="/vllm/vllm-omni/builds/{number}"' for number in ("4", "3", "2", "1"))
    details = {
        "4": {"id": "unknown-id", "branch_name": "main", "state": ""},
        "3": {"id": "failed-id", "branch_name": "main", "state": "failed", "artifacts": ["timings/jobs/a.json"]},
        "2": {"id": "running-id", "branch_name": "main", "state": "running", "artifacts": ["timings/jobs/a.json"]},
        "1": {"id": "passed-id", "branch_name": "main", "state": "passed", "artifacts": ["timings/jobs/a.json"]},
    }

    def fetch(url: str, token: str | None = None) -> tuple[str, str | None]:
        del token
        if url.endswith("/builds?branch=main"):
            return listing, None
        number = url.rsplit("/", 1)[-1].removesuffix(".json")
        return json.dumps(details[number]), None

    assert list_recent_build_ids(branch="main", limit=20, fetch=fetch) == [("passed-id", "1")]


def test_public_history_follows_the_html_next_page(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BUILDKITE_ORGANIZATION_SLUG", "vllm")
    monkeypatch.setenv("BUILDKITE_PIPELINE_SLUG", "vllm-omni")
    monkeypatch.delenv("BUILDKITE_API_TOKEN", raising=False)
    monkeypatch.delenv("BUILDKITE_TOKEN", raising=False)
    pages = {
        "https://buildkite.com/vllm/vllm-omni/builds?branch=main": (
            'href="/vllm/vllm-omni/builds/3" '
            '<a class="btn btn-default" rel="next" href="/vllm/vllm-omni/builds?branch=main&amp;page=2">'
        ),
        "https://buildkite.com/vllm/vllm-omni/builds?branch=main&page=2": (
            'href="/vllm/vllm-omni/builds/1" <a rel="next" href="/vllm/vllm-omni/builds?branch=main&page=3">'
        ),
    }
    details = {
        "3": {"id": "failed-id", "branch_name": "main", "state": "failed"},
        "1": {"id": "passed-id", "branch_name": "main", "state": "passed"},
    }
    seen: list[str] = []

    def fetch(url: str, token: str | None = None) -> tuple[str, str | None]:
        del token
        seen.append(url)
        if url in pages:
            return pages[url], None
        number = url.rsplit("/", 1)[-1].removesuffix(".json")
        return json.dumps(details[number]), None

    assert list_recent_build_ids(branch="main", limit=1, fetch=fetch) == [("passed-id", "1")]
    assert seen == [
        "https://buildkite.com/vllm/vllm-omni/builds?branch=main",
        "https://buildkite.com/vllm/vllm-omni/builds/3.json",
        "https://buildkite.com/vllm/vllm-omni/builds?branch=main&page=2",
        "https://buildkite.com/vllm/vllm-omni/builds/1.json",
    ]


def test_public_history_stops_at_the_page_cap(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("BUILDKITE_ORGANIZATION_SLUG", "vllm")
    monkeypatch.setenv("BUILDKITE_PIPELINE_SLUG", "vllm-omni")
    monkeypatch.delenv("BUILDKITE_API_TOKEN", raising=False)
    monkeypatch.delenv("BUILDKITE_TOKEN", raising=False)
    seen: list[str] = []

    def fetch(url: str, token: str | None = None) -> tuple[str, str | None]:
        del token
        seen.append(url)
        if url.endswith(".json"):
            return json.dumps({"id": "failed-id", "branch_name": "topic", "state": "failed"}), None
        page = 1
        query = url.split("?", 1)[1] if "?" in url else ""
        for part in query.split("&"):
            if part.startswith("page="):
                page = int(part.removeprefix("page="))
        body = f'href="/vllm/vllm-omni/builds/{page}" <a rel="next" href="/vllm/vllm-omni/builds?page={page + 1}">'
        return body, None

    assert list_recent_build_ids(branch="", limit=20, fetch=fetch) == []
    listings = [url for url in seen if not url.endswith(".json")]
    assert listings[0] == "https://buildkite.com/vllm/vllm-omni/builds"
    assert listings[1] == "https://buildkite.com/vllm/vllm-omni/builds?page=2"
    assert len(listings) == MAX_PUBLIC_PAGES
    assert f"stopped public list after {MAX_PUBLIC_PAGES} pages" in capsys.readouterr().err


def test_public_history_leaves_time_for_an_artifact_download(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("BUILDKITE_ORGANIZATION_SLUG", "vllm")
    monkeypatch.setenv("BUILDKITE_PIPELINE_SLUG", "vllm-omni")
    monkeypatch.delenv("BUILDKITE_API_TOKEN", raising=False)
    monkeypatch.delenv("BUILDKITE_TOKEN", raising=False)
    phase = {"fetched_json": False}

    def monotonic() -> float:
        return 1_000.0 if phase["fetched_json"] else 0.0

    monkeypatch.setattr("merge_shard_timings.time.monotonic", monotonic)
    seen: list[str] = []

    def fetch(url: str, token: str | None = None) -> tuple[str, str | None]:
        del token
        seen.append(url)
        if url.endswith(".json"):
            phase["fetched_json"] = True
            return json.dumps({"id": "passed-id", "branch_name": "main", "state": "passed"}), None
        listing = 'href="/vllm/vllm-omni/builds/8" <a rel="next" href="/vllm/vllm-omni/builds?branch=main&page=2">'
        return listing, None

    assert list_recent_build_ids(branch="main", limit=20, deadline=100.0, fetch=fetch) == [("passed-id", "8")]
    assert all("page=2" not in url for url in seen)
    assert "leave download time" in capsys.readouterr().err


def test_api_history_rejects_a_non_passed_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BUILDKITE_ORGANIZATION_SLUG", "vllm")
    monkeypatch.setenv("BUILDKITE_PIPELINE_SLUG", "vllm-omni")
    monkeypatch.setenv("BUILDKITE_API_TOKEN", "token")

    def fetch(url: str, token: str | None = None) -> tuple[str, str | None]:
        assert token == "token"
        assert "state=passed" in url
        return (
            json.dumps(
                [
                    {"id": "bad", "number": 9, "state": "failed"},
                    {"id": "blank", "number": 8, "state": ""},
                    {"id": "good", "number": 7, "state": "passed"},
                ]
            ),
            None,
        )

    assert list_recent_build_ids(branch="main", limit=20, fetch=fetch) == [("good", "7")]


def test_ready_history_excludes_main_passed_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BUILDKITE_ORGANIZATION_SLUG", "vllm")
    monkeypatch.setenv("BUILDKITE_PIPELINE_SLUG", "vllm-omni")
    monkeypatch.setenv("BUILDKITE_API_TOKEN", "token")

    def fetch(url: str, token: str | None = None) -> tuple[str, str | None]:
        assert token == "token"
        assert "branch=" not in url
        assert "state=passed" in url
        return (
            json.dumps(
                [
                    {"id": "main-build", "number": 3, "state": "passed", "branch": "main"},
                    {"id": "failed-pr", "number": 2, "state": "failed", "branch": "ready-pr"},
                    {"id": "ready-pr", "number": 1, "state": "passed", "branch": "ready-pr"},
                ]
            ),
            None,
        )

    assert list_recent_build_ids(branch="", limit=20, exclude_branches={"main"}, fetch=fetch) == [("ready-pr", "1")]


def test_api_history_follows_the_next_page_after_excluded_main_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BUILDKITE_ORGANIZATION_SLUG", "vllm")
    monkeypatch.setenv("BUILDKITE_PIPELINE_SLUG", "vllm-omni")
    monkeypatch.setenv("BUILDKITE_API_TOKEN", "token")
    first = "https://api.buildkite.com/v2/organizations/vllm/pipelines/vllm-omni/builds?state=passed&per_page=100"
    second = "https://api.example/builds?page=2"
    pages = {
        first: (
            json.dumps(
                [
                    {"id": f"main-{index}", "number": 50 - index, "state": "passed", "branch": "main"}
                    for index in range(3)
                ]
            ),
            second,
        ),
        second: (
            json.dumps([{"id": "ready-pr", "number": 1, "state": "passed", "branch": "ready-pr"}]),
            None,
        ),
    }
    seen: list[str] = []

    def fetch(url: str, token: str | None = None) -> tuple[str, str | None]:
        assert token == "token"
        seen.append(url)
        return pages[url]

    assert list_recent_build_ids(branch="", limit=20, exclude_branches={"main"}, fetch=fetch) == [("ready-pr", "1")]
    assert seen == [first, second]
    assert "per_page=200" not in first


def test_history_scan_stops_after_consecutive_misses(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[str] = []

    def list_ids(**_kwargs: object) -> list[tuple[str, str]]:
        return [(f"id-{index}", str(index)) for index in range(MAX_CONSECUTIVE_MISSES + 15)]

    def download(build_id: str, dest: Path, timeout: int = 180) -> None:
        del dest, timeout
        calls.append(build_id)

    monkeypatch.setattr("merge_shard_timings.list_recent_build_ids", list_ids)
    monkeypatch.setattr("merge_shard_timings.download_build_timings", download)
    assert prepare_profile_from_history(tmp_path / "out.json", branch="") is None
    assert len(calls) == MAX_CONSECUTIVE_MISSES


def test_history_scan_keeps_going_when_a_hit_breaks_the_miss_streak(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    streak = MAX_CONSECUTIVE_MISSES - 1
    ids = [f"miss-{index}" for index in range(streak)] + ["hit-a"]
    ids += [f"miss-{index}" for index in range(streak, streak * 2)] + ["hit-b"]

    def list_ids(**_kwargs: object) -> list[tuple[str, str]]:
        return [(build_id, str(index)) for index, build_id in enumerate(ids)]

    def download(build_id: str, dest: Path, timeout: int = 180) -> None:
        del timeout
        calls.append(build_id)
        if not build_id.startswith("hit-"):
            return
        jobs = dest / "timings" / "jobs"
        jobs.mkdir(parents=True)
        (jobs / "job.json").write_text(
            json.dumps({"job_id": build_id, "label": "Simple Test", "file_seconds": {"tests/a_test.py": 1}}),
            encoding="utf-8",
        )

    monkeypatch.setattr("merge_shard_timings.list_recent_build_ids", list_ids)
    monkeypatch.setattr("merge_shard_timings.download_build_timings", download)
    path = prepare_profile_from_history(tmp_path / "out.json", branch="")
    assert path is not None
    assert json.loads(path.read_text(encoding="utf-8"))["builds"] == 2
    assert calls == ids


def test_history_scan_stops_at_the_lookup_budget(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[str] = []
    ticks = iter([0.0, 0.0, float(HISTORY_LOOKUP_BUDGET_SECONDS)])

    def list_ids(**_kwargs: object) -> list[tuple[str, str]]:
        return [(f"id-{index}", str(index)) for index in range(30)]

    def download(build_id: str, dest: Path, timeout: int = 180) -> None:
        del dest, timeout
        calls.append(build_id)

    monkeypatch.setattr("merge_shard_timings.list_recent_build_ids", list_ids)
    monkeypatch.setattr("merge_shard_timings.download_build_timings", download)
    monkeypatch.setattr("merge_shard_timings.time.monotonic", lambda: next(ticks))
    assert prepare_profile_from_history(tmp_path / "out.json", branch="") is None
    assert calls == ["id-0"]


def test_ready_plans_cpu_sweep_from_non_main_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = {
        "tests/buildkite/test_cuda_dynamic_shards.py": 500.0,
        "tests/buildkite/test_upload_pipeline.py": 500.0,
    }
    upload_pipeline_mod._shard_timings_prepared = False
    monkeypatch.delenv("VLLM_OMNI_SHARD_TIMINGS", raising=False)
    monkeypatch.delenv("VLLM_OMNI_SKIP_SHARD_TIMINGS_DOWNLOAD", raising=False)
    monkeypatch.delenv("MIRROR_HW", raising=False)
    seen_branch = ""
    seen_excluded: frozenset[str] = frozenset()

    def list_ids(
        *,
        branch: str = "",
        limit: int = 0,
        current_build_id: str = "",
        exclude_branches: frozenset[str] | set[str] = frozenset(),
        **_kwargs: object,
    ) -> list[tuple[str, str]]:
        nonlocal seen_branch, seen_excluded
        del limit, current_build_id, _kwargs
        seen_branch = branch
        seen_excluded = frozenset(exclude_branches)
        return [("ready-pr", "42")]

    def download(build_id: str, dest: Path, timeout: int = 180) -> None:
        del timeout
        assert build_id == "ready-pr"
        jobs = dest / "timings" / "jobs"
        jobs.mkdir(parents=True)
        for index in (0, 1):
            _job_timing(
                jobs / f"shard-{index}.json",
                job_id=f"shard-{index}",
                label="CPU sweep",
                file_seconds=files,
                parallel_job=index,
                queue="l4-k8s",
            )
        _job_timing(
            jobs / "shard-0-retry.json",
            job_id="shard-0-retry",
            label="CPU sweep",
            file_seconds={name: 400 for name in files},
            parallel_job=0,
            queue="l4-k8s",
        )

    monkeypatch.setattr("merge_shard_timings.list_recent_build_ids", list_ids)
    monkeypatch.setattr("merge_shard_timings.download_build_timings", download)
    profile = upload_pipeline_mod.ROOT / "timings" / "upload-profile.json"
    try:
        step = _render_sharded_cpu_step()
        assert seen_branch == ""
        assert seen_excluded == frozenset({"main"})
        assert step["parallelism"] == 2
    finally:
        profile.unlink(missing_ok=True)
        try:
            profile.parent.rmdir()
        except OSError:
            pass


def test_ready_ignores_timings_recorded_on_another_queue(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    suite = tmp_path / "suite"
    matching, rejected = _write_marker_suite(suite)
    timed = matching[:2]
    profile = tmp_path / "timings.json"
    profile.write_text(
        json.dumps(
            {
                "steps": {"CPU sweep": {name: 1000 for name in timed}},
                "step_queues": {"CPU sweep": "mithril-h100-pool"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(upload_pipeline_mod, "ROOT", suite)
    monkeypatch.setenv("VLLM_OMNI_SHARD_TIMINGS", str(profile))
    monkeypatch.delenv("MIRROR_HW", raising=False)
    step = _render_sharded_cpu_step()
    assert step["parallelism"] == fallback_shard_count(len(matching))
    lists = _read_shard_lists("cpu-sweep", suite)
    assert lists == fallback_file_bins(SIMPLE_TEST_COMMAND, suite)
    listed = {path for group in lists for path in group}
    assert listed == set(matching) | set(rejected)
    assert rejected[0] in lists[0]
    assert rejected[1] in lists[1]
    assert set(timed) != listed


def test_missing_profile_uses_the_smaller_of_job_cap_and_file_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_OMNI_SHARD_TIMINGS", raising=False)
    monkeypatch.delenv("MIRROR_HW", raising=False)

    def render(files: list[str]) -> dict:
        monkeypatch.setattr(
            "runtime_shard.discover_test_files",
            lambda command, root: list(files) if "tests/" in command else [],
        )
        return _render_sharded_cpu_step()

    one = render(["tests/a_test.py"])
    assert "parallelism" not in one
    assert one["label"] == "CPU sweep"

    three = ["tests/a_test.py", "tests/b_test.py", "tests/c_test.py"]
    step = render(three)
    assert step["parallelism"] == 3
    assert sorted(path for group in _read_shard_lists("cpu-sweep") for path in group) == three

    six = [f"tests/f{index}_test.py" for index in range(6)]
    step = render(six)
    assert step["parallelism"] == MAX_AUTOMATIC_SHARDS
    assert sorted(path for group in _read_shard_lists("cpu-sweep") for path in group) == six


def test_no_profile_puts_a_marker_match_in_every_shard(tmp_path: Path) -> None:
    tests = tmp_path / "tests"
    tests.mkdir()
    match = """
@pytest.mark.advanced_model
@hardware_test(res={"cuda": "L4"}, num_cards=2)
def test_two():
    pass
"""
    other = """
import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_cpu():
    pass
"""
    (tests / "test_match_a.py").write_text(match, encoding="utf-8")
    (tests / "test_match_b.py").write_text(match.replace("def test_two", "def test_two_b"), encoding="utf-8")
    (tests / "test_cpu_a.py").write_text(other, encoding="utf-8")
    (tests / "test_cpu_b.py").write_text(other.replace("def test_cpu", "def test_cpu_b"), encoding="utf-8")
    command = 'pytest -s -v tests/ -m "advanced_model and cuda and L4 and cards_2"'

    def plan() -> dict:
        return apply_automatic_shard(
            {
                "label": "Entrypoint Test with L4 · 2-GPU",
                "automatic_shard": True,
                "timeout_in_minutes": 60,
                "commands": [command],
            },
            timings=None,
            root=tmp_path,
            log=lambda _message: None,
        )

    split = plan()
    assert split["parallelism"] == 2
    slug = tmp_path / "timings" / "file-shards" / "entrypoint-test-with-l4-2-gpu"
    lists = [path.read_text(encoding="utf-8").split() for path in sorted(slug.glob("*.txt"))]
    assert sorted(path for group in lists for path in group) == [
        "tests/test_cpu_a.py",
        "tests/test_cpu_b.py",
        "tests/test_match_a.py",
        "tests/test_match_b.py",
    ]
    assert lists[0] == ["tests/test_match_a.py", "tests/test_cpu_a.py"]
    assert lists[1] == ["tests/test_match_b.py", "tests/test_cpu_b.py"]
    for group in lists:
        assert any(name.startswith("tests/test_match_") for name in group)

    (tests / "test_match_b.py").unlink()
    single = plan()
    assert "parallelism" not in single


@pytest.mark.parametrize("ignore_option", ["--ignore", "--ignore-glob"], ids=["path", "glob"])
@pytest.mark.parametrize("with_timings", [False, True], ids=["fallback", "weighted"])
def test_shard_planning_respects_pytest_ignore(tmp_path: Path, with_timings: bool, ignore_option: str) -> None:
    label = "Diffusion · Model Test"
    kept = "tests/test_kept.py"
    ignored_file = "tests/test_ignored.py"
    ignored_dir = "tests/ignored"
    nested = f"{ignored_dir}/test_nested.py"
    for name in (kept, ignored_file, nested):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "import pytest\npytestmark = [pytest.mark.core_model, pytest.mark.cuda]\ndef test_example(): pass\n",
            encoding="utf-8",
        )

    file_pattern = "tests/test_ignor*.py" if ignore_option == "--ignore-glob" else ignored_file
    dir_pattern = "tests/ignor[ea]d" if ignore_option == "--ignore-glob" else ignored_dir
    command = f"pytest tests {ignore_option}={shlex.quote(file_pattern)} {ignore_option} {shlex.quote(dir_pattern)}"
    command += " -m 'core_model and cuda'"
    assert discover_test_files(command, tmp_path) == [kept]

    step = apply_automatic_shard(
        {
            "label": label,
            "automatic_shard": True,
            "timeout_in_minutes": 1,
            "commands": [command],
        },
        timings={label: {kept: 1, ignored_file: 40, nested: 40}} if with_timings else None,
        root=tmp_path,
        log=lambda _message: None,
    )

    assert "parallelism" not in step
    assert not (tmp_path / "timings" / "file-shards").exists()


def test_ignore_glob_matches_the_path_relative_to_the_invocation_directory(tmp_path: Path) -> None:
    nested = "tests/sub/test_model_slow.py"
    path = tmp_path / nested
    path.parent.mkdir(parents=True)
    path.write_text("def test_example(): pass\n", encoding="utf-8")

    assert discover_test_files("pytest tests --ignore-glob='*_slow.py'", tmp_path) == []
    assert discover_test_files("pytest tests --ignore-glob=test_model_slow.py", tmp_path) == [nested]


def test_discover_test_files_preserves_explicit_ignore_glob_targets(tmp_path: Path) -> None:
    test_dir = tmp_path / "tests" / "ignored"
    test_dir.mkdir(parents=True)
    (test_dir / "test_kept.py").write_text("def test_example(): pass\n", encoding="utf-8")

    command = "pytest tests/ignored/test_kept.py --ignore-glob='tests/*'"

    assert discover_test_files(command, tmp_path) == ["tests/ignored/test_kept.py"]


@pytest.mark.parametrize("targets", ["tests tests/sub/test_a.py", "tests/sub tests", "tests tests/sub/test_a*.py"])
@pytest.mark.parametrize("exclude", ["--ignore=tests/sub", "--ignore-glob='tests/s?b'", "-o norecursedirs=tests/sub"])
def test_ignore_applies_to_targets_covered_by_a_parent(tmp_path: Path, targets: str, exclude: str) -> None:
    child = "tests/sub/test_a.py"
    sibling = "tests/sub/test_sibling.py"
    kept = "tests/test_b.py"
    (tmp_path / "tests/sub").mkdir(parents=True)
    for name in (child, sibling, kept):
        (tmp_path / name).write_text("def test_example(): pass\n", encoding="utf-8")

    command = f"pytest {targets} {exclude}"
    assert discover_test_files(command, tmp_path) == [kept]
    assert discover_test_files(f"{command} --keep-duplicates", tmp_path) == [child, sibling, kept]
    assert discover_test_files(f"{command} --keepduplicates --ignore={sibling}", tmp_path) == [child, kept]


@pytest.mark.parametrize("option", ["--confcutdir tests", "--rootdir ."])
def test_directory_option_value_is_not_a_collection_target(tmp_path: Path, option: str) -> None:
    (tmp_path / "tests").mkdir()
    for name in ("test_a.py", "test_b.py", "test_c.py"):
        (tmp_path / "tests" / name).write_text("def test_example(): pass\n", encoding="utf-8")

    command = f"pytest {option} tests/test_a.py tests/test_b.py --ignore=tests/test_a.py"
    assert discover_test_files(command, tmp_path) == ["tests/test_a.py", "tests/test_b.py"]


def test_shell_glob_targets_include_visible_directories(tmp_path: Path) -> None:
    for directory in ("sub", ".hidden"):
        path = tmp_path / "tests" / directory / "test_a.py"
        path.parent.mkdir(parents=True)
        path.write_text("def test_example(): pass\n", encoding="utf-8")

    assert discover_test_files("pytest tests/*", tmp_path) == ["tests/sub/test_a.py"]
    assert discover_test_files('pytest "tests"/*', tmp_path) == ["tests/sub/test_a.py"]


def test_hidden_directory_requires_an_explicit_target(tmp_path: Path) -> None:
    hidden = "suite/.hidden/test_a.py"
    (tmp_path / "suite/.hidden").mkdir(parents=True)
    (tmp_path / hidden).write_text("def test_example(): pass\n", encoding="utf-8")

    assert discover_test_files("pytest suite", tmp_path) == []
    assert discover_test_files("pytest sui*", tmp_path) == []
    assert discover_test_files("pytest suite/.hidden", tmp_path) == [hidden]
    assert discover_test_files("pytest suite suite/.hidden --keep-duplicates", tmp_path) == [hidden]
    assert discover_test_files("pytest -o norecursedirs= suite", tmp_path) == [hidden]
    assert discover_test_files("pytest --override-ini=norecursedirs=.hidden suite", tmp_path) == []


@pytest.mark.parametrize("option", ["--ignore", "--ignore-glob"])
def test_shell_expands_unquoted_exclusion_values_before_pytest(tmp_path: Path, option: str) -> None:
    child = "tests/sub/test_a.py"
    sibling = "tests/sub/test_sibling.py"
    kept = "tests/test_b.py"
    (tmp_path / "tests/sub").mkdir(parents=True)
    for name in (child, sibling, kept):
        (tmp_path / name).write_text("def test_example(): pass\n", encoding="utf-8")

    args = f"{option} tests/sub/test_*.py tests"
    assert discover_test_files(f"pytest {args}", tmp_path) == [sibling, kept]
    assert discover_test_files(f'pytest {option} "tests/sub"/test_*.py tests', tmp_path) == [sibling, kept]
    assert _inject_plugin(f"pytest {args}") == f"pytest -p {PLUGIN_MODULE} {args}"
    quoted = f"{option} 'tests/sub/test_*.py' tests"
    expected = [kept] if option == "--ignore-glob" else [child, sibling, kept]
    assert discover_test_files(f"pytest {quoted}", tmp_path) == expected
    assert _inject_plugin(f"pytest {quoted}") == f"pytest -p {PLUGIN_MODULE} {quoted}"


@pytest.mark.parametrize("prefix", ["", "timeout\t60\t"], ids=["pytest", "timeout"])
def test_single_job_preserves_explicit_shell_glob_targets(tmp_path: Path, prefix: str) -> None:
    label = "Diffusion shell glob"
    test_dir = tmp_path / "tests"
    test_dir.mkdir()
    files = ["tests/test_ignored.py", "tests/test_kept.py"]
    for name in files:
        (tmp_path / name).write_text("def test_example(): pass\n", encoding="utf-8")

    args = "tests/test_*.py --ignore=tests/test_ignored.py --ignore-glob='tests/test_ignor*.py'"
    command = f"{prefix}pytest {args}"
    assert discover_test_files(command, tmp_path) == files

    step = apply_automatic_shard(
        {
            "label": label,
            "automatic_shard": True,
            "timeout_in_minutes": 1,
            "commands": [command],
        },
        timings={label: dict.fromkeys(files, 1)},
        root=tmp_path,
        log=lambda _message: None,
    )

    assert "parallelism" not in step
    assert f"{prefix}pytest -p {PLUGIN_MODULE} {args}" in step["commands"]


def test_marker_match_follows_each_item(tmp_path: Path) -> None:
    mixed = tmp_path / "test_mixed.py"
    mixed.write_text(
        """
import pytest


@pytest.mark.core_model
@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards={"cuda": 4, "rocm": 2})
def test_mixed():
    pass


@pytest.mark.core_model
@pytest.mark.parametrize("device", [pytest.param("cpu", marks=pytest.mark.cpu)])
def test_param_cpu():
    pass


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "L4"}, num_cards=2)
def test_only_two():
    pass
""",
        encoding="utf-8",
    )
    assert _file_matches_marker(mixed, "cards_2") is True
    assert _file_matches_marker(mixed, "H100 and cards_2") is False
    assert _file_matches_marker(mixed, "H100 and cards_4") is True
    assert _file_matches_marker(mixed, "core_model and cpu") is True
    assert _file_matches_marker(mixed, "not cards_2") is True

    only_two = tmp_path / "test_only_two.py"
    only_two.write_text(
        """
@pytest.mark.advanced_model
@hardware_test(res={"cuda": "L4"}, num_cards=2)
def test_only_two():
    pass
""",
        encoding="utf-8",
    )
    assert _file_matches_marker(only_two, "advanced_model and cuda and L4 and cards_2") is True
    assert _file_matches_marker(only_two, "not cards_2") is False

    opaque = tmp_path / "test_opaque.py"
    opaque.write_text(
        """
@pytest.mark.parametrize("x", [pytest.param(1, marks=SOME)])
def test_dynamic():
    pass
""",
        encoding="utf-8",
    )
    assert _file_matches_marker(opaque, "core_model") is None

    root = upload_pipeline_mod.ROOT
    own = root / "tests/buildkite/test_cuda_dynamic_shards.py"
    sleep = root / "tests/entrypoints/test_omni_sleep_mode.py"
    assert _file_matches_marker(own, "core_model and cpu") is True
    assert _file_matches_marker(own, "advanced_model and cuda and L4 and cards_2") is False
    assert _file_matches_marker(sleep, "advanced_model and cuda and L4 and cards_2") is True


def test_schema_check_plans_without_writing_shard_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_OMNI_SKIP_SHARD_FILE_WRITE", "1")
    monkeypatch.delenv("VLLM_OMNI_SHARD_TIMINGS", raising=False)
    monkeypatch.delenv("MIRROR_HW", raising=False)
    monkeypatch.setattr(
        "runtime_shard.discover_test_files",
        lambda command, root: ["tests/a_test.py", "tests/b_test.py", "tests/c_test.py"] if "tests/" in command else [],
    )
    dest = Path("timings") / "file-shards" / "cpu-sweep"
    shutil.rmtree(dest, ignore_errors=True)
    step = _render_sharded_cpu_step()
    assert step["parallelism"] == 3
    assert not dest.exists()


def test_file_shard_command_reads_the_parallel_job_list(tmp_path: Path) -> None:
    bash = _shell_bash()
    slug = "simple-test"
    shard_dir = tmp_path / "timings" / "file-shards" / slug
    shard_dir.mkdir(parents=True)
    (shard_dir / "1.txt").write_text("tests/b_test.py\n", encoding="utf-8")
    dumper = tmp_path / "dump_argv.py"
    dumper.write_text(
        "import os, sys\n"
        "print('\\n'.join(sys.argv[1:]))\n"
        "print('SHARD=' + os.environ.get('VLLM_OMNI_FILE_SHARD_LIST', ''))\n",
        encoding="utf-8",
    )
    interpreter = _shell_python(bash)
    dumper_arg = _bash_command(dumper, bash=bash)
    rendered = _inject_plugin(
        _file_shard_command("pytest -sv tests/ -m 'core_model and cpu' -n 4 --dist loadgroup", slug)
    )
    assert NUM_SHARDS not in rendered
    assert SHARD_ID not in rendered
    assert "'$" not in rendered
    assert PLUGIN_MODULE in rendered
    assert "VLLM_OMNI_FILE_SHARD_LIST" in rendered
    # Directory targets stay so each directory conftest.py is collected.
    # -p pytest_file_timings is injected; -n 4 --dist loadgroup stays.
    assert "pytest -p pytest_file_timings -sv tests/ -m 'core_model and cpu' -n 4 --dist loadgroup" in rendered
    expanded = rendered.replace("$$", "$").replace("pytest ", f"{interpreter} {dumper_arg} ", 1)
    if sys.platform == "win32" and "system32" in bash.lower():
        expanded = expanded.replace("$", r"\$")
    shell = "buildkite-agent() { return 0; }; export BUILDKITE_PARALLEL_JOB=1; " + expanded
    completed = subprocess.run(
        [bash, "-c", shell],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    argv = completed.stdout.splitlines()
    assert "tests/" in argv, completed.stderr
    assert "tests/b_test.py" not in argv, completed.stderr
    assert any(line.startswith("SHARD=") and line.endswith("1.txt") for line in argv), completed.stderr
    assert "pytest_file_timings" in argv
    assert "-n" in argv and argv[argv.index("-n") + 1] == "4", completed.stderr
    assert "--dist" in argv and argv[argv.index("--dist") + 1] == "loadgroup", completed.stderr


def test_shard_list_keeps_directory_conftest_and_drops_other_files(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    pkg = proj / "tests" / "pkg"
    pkg.mkdir(parents=True)
    (proj / "pyproject.toml").write_text("[tool.pytest.ini_options]\naddopts = []\n", encoding="utf-8")
    (pkg / "conftest.py").write_text(
        "import pytest\n\n@pytest.fixture\ndef contracts():\n    return 1\n",
        encoding="utf-8",
    )
    (pkg / "test_one.py").write_text("def test_one(contracts):\n    assert contracts == 1\n", encoding="utf-8")
    (pkg / "test_two.py").write_text("def test_two(contracts):\n    assert contracts == 1\n", encoding="utf-8")
    shard = proj / "0.txt"
    shard.write_text("tests/pkg/test_one.py\n", encoding="utf-8")
    env = os.environ.copy()
    env["VLLM_OMNI_FILE_SHARD_LIST"] = str(shard)
    scripts = Path(".buildkite/common/scripts").resolve()
    env["PYTHONPATH"] = str(scripts) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-o", "addopts=", "-p", "pytest_file_timings", "-q", "tests/pkg"],
        cwd=proj,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output
    assert "1 passed" in output
    assert "1 deselected" in output


def test_cpu_sweep_ignores_durations_recorded_by_another_step(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    files = ["tests/a_test.py", "tests/b_test.py"]
    timings = tmp_path / "timings.json"
    timings.write_text(
        json.dumps(
            {
                "steps": {
                    "Diffusion · Model Test": {name: 1000 for name in files},
                    "CPU sweep · Shard 1/2": {name: 1 for name in files},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("VLLM_OMNI_SHARD_TIMINGS", str(timings))
    monkeypatch.delenv("MIRROR_HW", raising=False)
    monkeypatch.setattr(
        "runtime_shard.discover_test_files",
        lambda command, root: list(files) if "tests/" in command else [],
    )
    step = _render_sharded_cpu_step()
    assert "parallelism" not in step
    assert NUM_SHARDS not in "\n".join(step["commands"])


def _shell_bash() -> str:
    if sys.platform == "win32":
        for candidate in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"):
            if Path(candidate).is_file():
                return candidate
    found = shutil.which("bash")
    if not found:
        raise AssertionError("bash is required to check shard-flag expansion")
    return found


def _shell_python(bash: str) -> str:
    if sys.platform == "win32" and "system32" in bash.lower():
        return "python3"
    return _bash_command(sys.executable, bash=bash)


def _bash_command(path: str | Path, *, bash: str) -> str:
    text = Path(path).resolve().as_posix()
    if sys.platform == "win32" and len(text) >= 2 and text[1] == ":":
        prefix = "/mnt/" if "system32" in bash.lower() else "/"
        text = f"{prefix}{text[0].lower()}{text[2:]}"
    return shlex.quote(text)


def test_write_merged_profile_round_trip(tmp_path: Path) -> None:
    path = write_merged_profile(
        {"Simple Test": {"tests/a_test.py": 1.5}},
        tmp_path / "merged.json",
        builds=2,
        build_ids=["x"],
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["builds"] == 2
    assert payload["steps"]["Simple Test"]["tests/a_test.py"] == 1.5

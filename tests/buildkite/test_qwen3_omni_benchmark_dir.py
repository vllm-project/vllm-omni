# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Each Qwen3-Omni perf attempt counts only the results it wrote."""

import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

RUNNER = Path(".buildkite/amd/scripts/run-qwen3-omni-rocm-nightly.sh")
ATTEMPT_DIR = 'benchmark_dir="$(mktemp -d "${benchmark_root}/run-XXXXXX")"'
COUNT_DIR = "find \"${benchmark_dir}\" -maxdepth 1 -type f -name 'result_*.json'"


def _write_results(directory: Path, count: int, label: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (directory / f"result_{label}_{index}.json").write_text("{}", encoding="utf-8")


def _invoke_attempt(artifact_dir: Path, count: int) -> list[str]:
    """Run the wrapper's per-attempt directory and count commands."""
    script = f"""
set -euo pipefail
artifact_dir={str(artifact_dir)!r}
benchmark_root="${{artifact_dir}}/benchmark-results"
mkdir -p "${{artifact_dir}}" "${{benchmark_root}}"
{ATTEMPT_DIR}
for index in $(seq 1 {count}); do
    printf '%s\\n' '{{"completed": 1, "failed": 0}}' > "${{benchmark_dir}}/result_${{index}}.json"
done
{COUNT_DIR} -print | sort
"""
    completed = subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True)
    return [line for line in completed.stdout.splitlines() if line]


def test_runner_counts_only_the_current_attempt_directory() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert ATTEMPT_DIR in source
    assert 'export BENCHMARK_DIR="${benchmark_dir}"' in source
    assert COUNT_DIR in source
    assert 'benchmark_dir="${artifact_dir}/benchmark-results"' not in source


def test_two_attempts_do_not_count_each_others_results(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "artifacts" / "rocm-qwen3-omni-async-chunk-perf"
    benchmark_root = artifact_dir / "benchmark-results"
    _write_results(benchmark_root, 6, "stale")
    _write_results(benchmark_root / "run-previous", 6, "previous")

    first = _invoke_attempt(artifact_dir, 6)
    second = _invoke_attempt(artifact_dir, 6)

    assert len(first) == 6
    assert len(second) == 6
    assert set(first).isdisjoint(second)
    first_dirs = {Path(path).parent for path in first}
    second_dirs = {Path(path).parent for path in second}
    assert len(first_dirs) == 1
    assert len(second_dirs) == 1
    assert first_dirs != second_dirs
    first_dir = next(iter(first_dirs))
    second_dir = next(iter(second_dirs))
    assert first_dir.parent == benchmark_root
    assert second_dir.parent == benchmark_root
    assert first_dir.name.startswith("run-")
    assert second_dir.name.startswith("run-")
    counted = {Path(path).name for path in first + second}
    leftovers = {path.name for path in benchmark_root.rglob("result_*.json")} - counted
    assert leftovers == {f"result_stale_{index}.json" for index in range(6)} | {
        f"result_previous_{index}.json" for index in range(6)
    }
    assert len(list(benchmark_root.rglob("result_*.json"))) == 24

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU comparison cases collect inside an SGLang image that does not ship vLLM."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / ".buildkite/cuda/test-sglang-omni.yml"
NPU_CASE_KEYS = (
    "perf-sglang-npu-minicpm-o-duplex-eval-c1",
    "perf-sglang-npu-minicpm-o-duplex-eval-c8",
    "perf-sglang-npu-minicpm-o-seed-tts",
    "perf-sglang-npu-qwen3-tts-base-c64",
)
CUDA_CASE_KEYS = (
    "perf-sglang-qwen3-omni-seed-tts",
    "perf-sglang-qwen3-tts-base-c64",
    "perf-sglang-minicpm-o-seed-tts",
    "perf-sglang-minicpm-o-duplex-eval-c1",
    "perf-sglang-qwen3-omni-duplex-eval-c1",
    "perf-sglang-minicpm-o-duplex-eval-c8",
    "perf-sglang-qwen3-omni-duplex-eval-c8",
)
DROPPED_DUPLEX_KEYS = (
    "perf-sglang-npu-qwen3-omni-duplex-eval-c1",
    "perf-sglang-npu-qwen3-omni-seed-tts-c64",
)
# Clear pyproject addopts. `--dist=loadgroup` needs pytest-xdist, which the
# NPU comparison client venv does not install.
PYTEST_FLAGS = ("-o", "addopts=", "--confcutdir=tests/dfx", "-p", "tests.helpers.fixtures.pytest_run_args")


def _steps() -> list[dict]:
    document = yaml.safe_load(PIPELINE.read_text())
    return document["steps"]


def _pytest_line(step: dict) -> str:
    commands = "\n".join(step["commands"])
    matches = [line.strip() for line in commands.splitlines() if "python3 -m pytest" in line]
    assert len(matches) == 1, step["key"]
    return matches[0]


def test_npu_comparison_pytest_skips_root_conftest_and_keeps_run_level():
    by_key = {step["key"]: step for step in _steps()}
    for key in NPU_CASE_KEYS:
        line = _pytest_line(by_key[key])
        for flag in PYTEST_FLAGS:
            assert flag in line.split(), line
        assert "--run-level full_model" in line
        assert "tests/dfx/perf/scripts/run_benchmark.py" in line
    for key in CUDA_CASE_KEYS:
        line = _pytest_line(by_key[key])
        assert "--confcutdir=tests/dfx" not in line
        assert "tests.helpers.fixtures.pytest_run_args" not in line
    assert set(DROPPED_DUPLEX_KEYS).isdisjoint(by_key)


def test_sglang_benchmark_collects_without_vllm(tmp_path: Path):
    config = tmp_path / "resolved.json"
    config.write_text(
        json.dumps(
            [
                {
                    "test_name": "test_sglang_collect",
                    "server_type": "sglang-omni",
                    "server_params": {"model": "org/model", "serve_args": {}, "env": {}},
                    "benchmark_params": [{"enabled": True, "name": "c1", "dataset_name": "seed-tts"}],
                    "mark": [
                        {"hardware_marks": {"res": {"npu": "A3"}, "num_cards": 2}},
                        "full_model",
                    ],
                }
            ]
        )
    )
    script = tmp_path / "collect.py"
    script.write_text(
        textwrap.dedent(
            """
            import sys

            root = sys.argv[1]
            config = sys.argv[2]
            sys.path.insert(0, root)

            class _Block:
                def find_spec(self, fullname, path, target=None):
                    blocked = (
                        fullname == "vllm"
                        or fullname.startswith("vllm.")
                        or fullname == "vllm_omni"
                        or fullname.startswith("vllm_omni.")
                        or fullname == "tests.helpers.runtime"
                        or fullname.startswith("tests.helpers.runtime.")
                        or fullname == "av"
                    )
                    if blocked:
                        raise ModuleNotFoundError(fullname)
                    return None

            sys.meta_path.insert(0, _Block())
            sys.argv = [
                "pytest",
                "-q",
                "-o",
                "addopts=",
                "--confcutdir=tests/dfx",
                "-p",
                "tests.helpers.fixtures.pytest_run_args",
                "tests/dfx/perf/scripts/run_benchmark.py",
                "--test-config-file",
                config,
                "--run-level",
                "full_model",
                "--collect-only",
            ]
            import pytest

            raise SystemExit(pytest.main())
            """
        )
    )
    result = subprocess.run(
        [sys.executable, str(script), str(ROOT), str(config)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test_sglang_collect" in result.stdout

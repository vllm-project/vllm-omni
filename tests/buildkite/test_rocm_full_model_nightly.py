# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU fault injection for the nightly runner, not model qualification."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

RUNNER = Path(".buildkite/amd/scripts/run-rocm-full-model-nightly.sh")


@pytest.mark.parametrize(
    ("overrides", "expected_status", "executes_tests"),
    [
        ({}, 0, True),
        ({"CLOCK_SHIFT": "1"}, 0, True),
        ({"ROCM_E2E_RUN_LEVEL": "core_model"}, 0, True),
        ({"MODEL_KIND": "tts"}, 0, True),
        ({"ROCM_E2E_LEVEL_MARKER": "slow", "ROCM_E2E_TIMEOUT_MINUTES": "75"}, 0, True),
        ({"COLLECTED": "0"}, 1, False),
        ({"COLLECTED": "4"}, 1, False),
        ({"COLLECTION_STATUS": "2"}, 2, False),
        ({"JUNIT_TESTS": "0"}, 5, True),
        ({"JUNIT_SKIPPED": "1"}, 5, True),
        ({"JUNIT_FAILURES": "1"}, 5, True),
        ({"JUNIT_ERRORS": "1"}, 5, True),
        ({"MISSING_XML": "1"}, 1, True),
        ({"PYTEST_STATUS": "1"}, 1, True),
        ({"TIMEOUT_STATUS": "124"}, 124, False),
        ({"LEAK": "1"}, 1, True),
        ({"LEAK": "1", "PYTEST_STATUS": "2"}, 2, True),
        ({"PS_FAILURE": "1"}, 1, True),
    ],
    ids=[
        "pass",
        "wall-clock-correction",
        "core-model-run-level",
        "tts-pass",
        "weekly-marker-and-timeout",
        "empty-collection",
        "missing-case",
        "collection-error",
        "no-results",
        "skip",
        "failure-in-xml",
        "error-in-xml",
        "missing-xml",
        "pytest-failure",
        "timeout",
        "leaked-server",
        "preserve-pytest-error",
        "process-inspection-error",
    ],
)
def test_nightly_runner_fails_closed(
    tmp_path: Path, overrides: dict[str, str], expected_status: int, executes_tests: bool
):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    proc = tmp_path / "proc/100"
    proc.mkdir(parents=True)
    proc.joinpath("stat").write_text("100 (bash) S 1 " + "0 " * 17 + "1000", encoding="utf-8")
    leak_stat = "200 (python) S 1 " + "0 " * 17 + "2000"

    def executable(name: str, body: str) -> None:
        path = fake_bin / name
        path.write_text("#!/bin/bash\nset -euo pipefail\n" + body, encoding="utf-8")
        path.chmod(0o755)

    executable("rocminfo", "exit 0\n")
    executable("git", "exit 1\n")
    executable("rocm-smi", "exit 0\n")
    executable("sleep", "exit 0\n")
    executable(
        "python3",
        'if [[ "$#" == 1 && "$1" == - ]]; then cat >/dev/null; exit 0; fi\n'
        'if [[ "${1:-}" == -m ]]; then exit 0; fi\n'
        'if [[ "${1:-}" == *check_process_cleanup.py && "${2:-}" == snapshot ]]; then\n'
        '  exec "$REAL_PYTHON" "$@" --proc-root "$STATE/proc"; fi\n'
        'exec "$REAL_PYTHON" "$@"\n',
    )
    executable(
        "ps",
        'if [[ -f "$STATE/ps-called" ]]; then\n'
        '  if [[ "$PS_FAILURE" == 1 ]]; then exit 1; fi\n'
        '  if [[ "$LEAK" == 1 ]]; then\n'
        '    mkdir -p "$STATE/proc/200"\n'
        f'    printf "%s\\n" "{leak_stat}" > "$STATE/proc/200/stat"\n'
        "  fi\n"
        '  if [[ "$CLOCK_SHIFT" == 1 ]]; then echo "100 1 Mon Nov 2 09:59:59 2026 S bash baseline"; exit 0; fi\n'
        "fi\n"
        'echo "100 1 Mon Nov 2 10:00:00 2026 S bash baseline"\n'
        'touch "$STATE/ps-called"\n',
    )
    executable(
        "timeout",
        'printf "%s\\n" "$@" >> "$STATE/timeout-args"\n'
        'shift 3\nif [[ "$1" == pytest && "$TIMEOUT_STATUS" != 0 ]]; then exit "$TIMEOUT_STATUS"; fi\nexec "$@"\n',
    )
    executable(
        "pytest",
        'printf "%s\\n" "$@" >> "$STATE/pytest-args"\n'
        'if [[ "$1" == --collect-only ]]; then\n'
        '  for ((i=0; i<COLLECTED; i++)); do echo "tests/fake.py::test_$i"; done\n'
        '  exit "$COLLECTION_STATUS"\n'
        "fi\n"
        'touch "$STATE/executed"\n'
        'for arg in "$@"; do\n'
        '  if [[ "$arg" == --junitxml=* && "$MISSING_XML" == 0 ]]; then\n'
        '    printf \'<testsuite tests="%s" skipped="%s" failures="%s" errors="%s"/>\' \\\n'
        '      "$JUNIT_TESTS" "$JUNIT_SKIPPED" "$JUNIT_FAILURES" "$JUNIT_ERRORS" > "${arg#*=}"\n'
        "  fi\n"
        "done\n"
        'exit "$PYTEST_STATUS"\n',
    )
    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "REAL_PYTHON": sys.executable,
        "BUILDKITE_BUILD_CHECKOUT_PATH": str(tmp_path),
        "BUILDKITE_COMMIT": "fixture-buildkite-commit",
        "STATE": str(tmp_path),
        "COLLECTED": "5",
        "COLLECTION_STATUS": "0",
        "JUNIT_TESTS": "5",
        "JUNIT_SKIPPED": "0",
        "JUNIT_FAILURES": "0",
        "JUNIT_ERRORS": "0",
        "MISSING_XML": "0",
        "PYTEST_STATUS": "0",
        "TIMEOUT_STATUS": "0",
        "LEAK": "0",
        "PS_FAILURE": "0",
        "CLOCK_SHIFT": "0",
        "ROCM_E2E_RUN_LEVEL": "full_model",
        "MODEL_KIND": "omni",
        "ROCM_E2E_LEVEL_MARKER": "full_model",
        "ROCM_E2E_TIMEOUT_MINUTES": "105",
        **overrides,
    }
    result = subprocess.run(
        [
            "bash",
            str(RUNNER),
            "tests/fake.py",
            "5",
            env["MODEL_KIND"],
            "nightly-test",
            "tests/fake_extra.py",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == expected_status, result.stdout + result.stderr
    assert (tmp_path / "executed").exists() == executes_tests
    args = (tmp_path / "pytest-args").read_text()
    assert (
        f"{env['ROCM_E2E_LEVEL_MARKER']} and {env['MODEL_KIND']} and rocm and MI325 and cards_1 and not nvidia_only"
        in args
    )
    assert "tests/fake.py\ntests/fake_extra.py\n" in args
    assert f"--run-level\n{env['ROCM_E2E_RUN_LEVEL']}\n" in args
    assert "--shard-id\n0\n--num-shards\n1\n" in args
    collection_succeeded = env["COLLECTED"] == "5" and env["COLLECTION_STATUS"] == "0"
    if collection_succeeded:
        assert f"{env['ROCM_E2E_TIMEOUT_MINUTES']}m" in (tmp_path / "timeout-args").read_text()
    inventory = (tmp_path / "artifacts/nightly-test/runtime-inventory.txt").read_text()
    assert "buildkite_commit=fixture-buildkite-commit" in inventory
    assert "target=tests/fake.py\ntarget=tests/fake_extra.py\n" in inventory
    assert "checkout_head=" not in inventory
    assert (tmp_path / "artifacts/nightly-test/process-cleanup.txt").exists() != (overrides.get("PS_FAILURE") == "1")

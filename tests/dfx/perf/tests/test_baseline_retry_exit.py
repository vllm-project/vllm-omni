# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Process exit status for pure performance-threshold regressions."""

import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

REPO_ROOT = Path(__file__).resolve().parents[4]
CONFTEST = REPO_ROOT / "tests" / "dfx" / "conftest.py"


def test_dfx_conftest_registers_baseline_retry_hooks() -> None:
    imported: set[str] = set()
    tree = ast.parse(CONFTEST.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "tests.dfx.baseline_retry":
            imported.update(alias.name for alias in node.names)
    assert {
        "BUILDKITE_BASELINE_FAILURE_EXIT_STATUS",
        "PerformanceBaselineRegressionError",
        "pytest_configure",
        "pytest_runtest_makereport",
        "pytest_sessionfinish",
    } <= imported


@pytest.mark.parametrize("workers", [None, "1"])
@pytest.mark.parametrize(
    ("mode", "branch", "expected"),
    [
        ("threshold", True, 42),
        ("threshold", False, 1),
        ("ordinary", True, 1),
        ("mixed", True, 1),
        ("pass", True, 0),
        ("pass", False, 0),
    ],
)
def test_baseline_retry_exit_status(
    tmp_path: Path, mode: str, branch: bool, workers: str | None, expected: int
) -> None:
    (tmp_path / "conftest.py").write_text(
        textwrap.dedent(
            """
            from tests.dfx.baseline_retry import pytest_configure as pytest_configure
            from tests.dfx.baseline_retry import pytest_runtest_makereport as pytest_runtest_makereport
            from tests.dfx.baseline_retry import pytest_sessionfinish as pytest_sessionfinish
            """
        ),
        encoding="utf-8",
    )
    (tmp_path / "test_probe.py").write_text(
        textwrap.dedent(
            """
            import os

            from tests.dfx.baseline_retry import PerformanceBaselineRegressionError

            def _threshold():
                raise PerformanceBaselineRegressionError(
                    "performance baseline regression",
                    failed_metrics={"request_throughput"},
                    threshold_metrics={"request_throughput"},
                )

            def test_primary():
                mode = os.environ["BASELINE_EXIT_MODE"]
                if mode == "threshold":
                    _threshold()
                elif mode == "ordinary":
                    raise AssertionError("ordinary")
                elif mode == "mixed":
                    _threshold()

            def test_secondary():
                if os.environ["BASELINE_EXIT_MODE"] == "mixed":
                    raise AssertionError("ordinary")
            """
        ),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["BASELINE_EXIT_MODE"] = mode
    if branch:
        env["BUILDKITE_BRANCH"] = "baseline-retry-test"
    else:
        env.pop("BUILDKITE_BRANCH", None)
    command = [
        sys.executable,
        "-m",
        "pytest",
        "test_probe.py",
        "-q",
        "--tb=line",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
    ]
    if workers is not None:
        command.extend(["-n", workers])
    completed = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, check=False)
    assert completed.returncode == expected, completed.stdout + completed.stderr

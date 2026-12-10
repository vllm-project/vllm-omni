# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Execute DFX baseline logic on CPU without importing the serving runtime."""

import ast
import logging
import math
import os
import subprocess
import sys
import textwrap
import typing
from collections.abc import Mapping
from pathlib import Path

import pytest

from tests.helpers.mark import get_hardware_mark_list

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _definition_nodes(path: Path, names: set[str]) -> list[ast.stmt]:
    nodes: list[ast.stmt] = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            nodes.append(node)
    return nodes


@pytest.fixture
def baseline_functions():
    path = Path("tests/dfx/conftest.py")
    names = {
        "BASELINE_REGRESSION_TOLERANCE",
        "PerformanceBaselineRegressionError",
        "_LOWER_IS_BETTER_TOKENS",
        "_HIGHER_IS_BETTER_TOKENS",
        "metric_lower_is_better",
        "_is_finite_number",
        "_worse_ratio",
        "_regressed",
        "assert_baseline_within_tolerance",
        "is_hardware_nested_baseline",
        "resolve_baseline_value",
        "resolve_baseline_for_sweep",
        "pytest_addoption",
    }
    namespace = {
        "__name__": __name__,
        "math": math,
        "logging": logging,
        "Mapping": Mapping,
        "Any": typing.Any,
        "TypeGuard": typing.TypeGuard,
        "pytest": pytest,
        "get_hardware_mark_list": get_hardware_mark_list,
    }
    nodes = _definition_nodes(path, names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    missing = sorted(name for name in names if name not in namespace)
    assert not missing, f"baseline definitions not found: {missing}"
    return namespace


@pytest.mark.parametrize("hardware", [None, "", "MI325", "MI300"])
@pytest.mark.parametrize("baseline", [None, {}, {"H100": {"mean_ttft_ms": 10.0}}])
def test_required_baseline_rejects_missing_runtime_calibration(baseline_functions, baseline, hardware):
    check = baseline_functions["assert_baseline_within_tolerance"]
    check({}, baseline, hardware)  # Preserve --assert-baseline compatibility.
    with pytest.raises(AssertionError, match="No matching baseline"):
        check({}, baseline, hardware, required=True)


@pytest.mark.parametrize(
    "metric,boundary,beyond", [("mean_ttft_ms", 110.0, 110.01), ("request_throughput", 90.0, 89.99)]
)
def test_required_baseline_keeps_cuda_tolerance(baseline_functions, metric, boundary, beyond):
    check = baseline_functions["assert_baseline_within_tolerance"]
    baseline = {"MI300": {metric: 100.0}}
    check({metric: boundary}, baseline, "MI300", required=True)
    with pytest.raises(AssertionError, match="performance baseline regression"):
        check({metric: beyond}, baseline, "MI300", required=True)
    for invalid in (None, float("nan"), -1.0):
        with pytest.raises(AssertionError):
            check({metric: invalid}, baseline, "MI300", required=True)


def test_mi300_baselines_resolve_with_registered_hardware_and_preserve_cuda(baseline_functions):
    resolve = baseline_functions["resolve_baseline_for_sweep"]
    baseline = {"MI300": {"mean_ttft_ms": [1.0, 2.0]}, "H100": {"mean_ttft_ms": [3.0, 4.0]}}
    assert resolve(baseline, sweep_index=1) == {"MI300": {"mean_ttft_ms": 2.0}, "H100": {"mean_ttft_ms": 4.0}}
    with pytest.raises(IndexError):
        resolve(baseline, sweep_index=2)
    with pytest.raises(ValueError, match="Unknown hardware"):
        resolve({"invented_GPU": {"mean_ttft_ms": 1.0}}, sweep_index=0)


def test_require_flag_enables_gate_without_assert_flag(baseline_functions):
    runner = "run_benchmark.py"
    path = Path("tests/dfx/perf/scripts") / runner
    function = next(
        n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "assert_result"
    )
    namespace = dict(baseline_functions)
    namespace.update(
        {
            "_assert_fixed_stage_workloads": lambda *_: None,
            "assert_duplex_artifact_publication": lambda *_: None,
            "_selected_percentile_metrics": lambda *_: set(),
            "_assert_chat_accuracy": lambda *_: None,
        }
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    args: tuple[object, ...] = ({}, 1)
    result = {"completed": 1, "Hardware": "MI300", "mean_ttft_ms": 100.0}
    with pytest.raises(AssertionError, match="No matching baseline"):
        namespace["assert_result"](result, *args, require_baseline=True)
    result["baseline"] = {"MI300": {"mean_ttft_ms": 100.0}}
    namespace["assert_result"](result, *args, require_baseline=True)
    result["mean_ttft_ms"] = 111.0
    with pytest.raises(AssertionError, match="performance baseline regression"):
        namespace["assert_result"](result, *args, require_baseline=True)


def test_require_baseline_option_is_opt_in(baseline_functions):
    parser = pytest.Parser()
    baseline_functions["pytest_addoption"](parser)
    assert parser.parse([]).require_baseline is False
    options = parser.parse(["--require-baseline"])
    assert options.require_baseline is True
    assert options.assert_baseline is False


REPO_ROOT = Path(__file__).resolve().parents[2]
DFX_CONFTEST = REPO_ROOT / "tests" / "dfx" / "conftest.py"
_RETRY_HOOK_NAMES = {
    "BUILDKITE_BASELINE_FAILURE_EXIT_STATUS",
    "_BASELINE_FAILURE_COUNT",
    "_PLUGIN_NAME",
    "_THRESHOLD_REGRESSION_PROPERTY",
    "PerformanceBaselineRegressionError",
    "_is_threshold_regression_report",
    "_BaselineFailureCounter",
    "pytest_configure",
    "pytest_runtest_makereport",
    "pytest_sessionfinish",
}


def _retry_hook_source() -> str:
    nodes = _definition_nodes(DFX_CONFTEST, _RETRY_HOOK_NAMES)
    found: set[str] = set()
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            found.add(node.name)
        elif isinstance(node, ast.Assign):
            found.update(target.id for target in node.targets if isinstance(target, ast.Name))
    missing = sorted(_RETRY_HOOK_NAMES - found)
    assert not missing, f"baseline retry definitions not found: {missing}"
    module = ast.Module(body=nodes, type_ignores=[])
    return "import os\n\nimport pytest\n\n" + ast.unparse(module) + "\n"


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
    (tmp_path / "conftest.py").write_text(_retry_hook_source(), encoding="utf-8")
    (tmp_path / "test_probe.py").write_text(
        textwrap.dedent(
            """
            import os

            from conftest import PerformanceBaselineRegressionError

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

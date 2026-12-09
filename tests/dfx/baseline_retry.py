# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Buildkite exit status for pure performance-threshold regressions.

``pytest_runtest_makereport`` runs in the xdist worker, and that process's stash
is not the one ``pytest_sessionfinish`` reads on the controller. Mark the call
report and count the mark in ``pytest_runtest_logreport``, which the controller
receives for every worker report. A serial run reports each call once, so the
count is not incremented in both hooks.
"""

from __future__ import annotations

import os

import pytest

BUILDKITE_BASELINE_FAILURE_EXIT_STATUS = 42
_BASELINE_FAILURE_COUNT = pytest.StashKey[int]()
_PLUGIN_NAME = "vllm-omni-baseline-retry"
_THRESHOLD_REGRESSION_PROPERTY = "performance_baseline_threshold_regression"


class PerformanceBaselineRegressionError(AssertionError):
    """One or more measured metrics exceeded their configured envelope."""

    def __init__(
        self,
        message: str,
        *,
        failed_metrics: set[str] | frozenset[str] = frozenset(),
        threshold_metrics: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        super().__init__(message)
        self.failed_metrics = frozenset(failed_metrics)
        self.threshold_metrics = frozenset(threshold_metrics)

    @property
    def is_threshold_regression(self) -> bool:
        return bool(self.failed_metrics) and self.failed_metrics == self.threshold_metrics


def _is_threshold_regression_report(report: pytest.TestReport) -> bool:
    return any(name == _THRESHOLD_REGRESSION_PROPERTY and value is True for name, value in report.user_properties)


class _BaselineFailureCounter:
    """Count threshold regressions on the process that owns the exit status."""

    def __init__(self, config: pytest.Config) -> None:
        self.config = config

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when != "call" or not _is_threshold_regression_report(report):
            return
        stash = self.config.stash
        stash[_BASELINE_FAILURE_COUNT] = stash.get(_BASELINE_FAILURE_COUNT, 0) + 1


def pytest_configure(config: pytest.Config) -> None:
    if config.pluginmanager.has_plugin(_PLUGIN_NAME):
        return
    config.pluginmanager.register(_BaselineFailureCounter(config), _PLUGIN_NAME)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]):
    report = yield
    error = call.excinfo.value if call.excinfo is not None else None
    if (
        report.failed
        and report.when == "call"
        and isinstance(error, PerformanceBaselineRegressionError)
        and error.is_threshold_regression
    ):
        report.user_properties.append((_THRESHOLD_REGRESSION_PROPERTY, True))
    return report


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if exitstatus != pytest.ExitCode.TESTS_FAILED or not os.environ.get("BUILDKITE_BRANCH"):
        return
    baseline_failures = session.config.stash.get(_BASELINE_FAILURE_COUNT, 0)
    if baseline_failures and baseline_failures == session.testsfailed:
        session.exitstatus = BUILDKITE_BASELINE_FAILURE_EXIT_STATUS

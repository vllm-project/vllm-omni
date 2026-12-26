# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import threading
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, TypeGuard

import pytest

if TYPE_CHECKING:
    from tests.helpers.runtime import OmniServerParams

from tests.helpers.hardware import _safe_filename_token, hardware_json_value
from tests.helpers.hardware import get_runtime_resource_label as get_runtime_resource_label
from tests.helpers.mark import get_hardware_mark_list, hardware_marks

BASELINE_REGRESSION_TOLERANCE = 0.10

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


# Substrings, not a closed metric list. ``throughput_qps`` matches the higher
# group only; ``mean_audio_rtf`` and ``peak_memory_mb_mean`` match the lower group.
_LOWER_IS_BETTER_TOKENS = ("latency", "ttft", "tpot", "itl", "e2el", "ttfp", "ttfc", "interval", "rtf", "memory")
_HIGHER_IS_BETTER_TOKENS = ("throughput", "qps", "fps")


def metric_lower_is_better(name: str) -> bool:
    """Return whether a smaller measured value is the better one."""
    key = name.lower().replace("-", "_")
    lower = any(token in key for token in _LOWER_IS_BETTER_TOKENS)
    higher = any(token in key for token in _HIGHER_IS_BETTER_TOKENS)
    if lower and higher:
        raise ValueError(f"baseline metric {name!r} matches both a higher-is-better token and a lower-is-better token")
    if lower:
        return True
    if higher:
        return False
    raise ValueError(
        f"baseline metric {name!r} has no regression direction; "
        "use a latency/memory/rtf-style name or a throughput/qps-style name"
    )


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _worse_ratio(measured: float, baseline: float, *, lower_is_better: bool) -> float:
    """Fraction by which ``measured`` is worse than ``baseline``.

    Zero baseline has no percentage scale: any move in the bad direction is
    treated as an unbounded regression, and a value that is not worse passes.
    """
    if baseline == 0:
        bad = measured > 0 if lower_is_better else measured < 0
        return math.inf if bad else 0.0
    if lower_is_better:
        return (measured - baseline) / baseline
    return (baseline - measured) / baseline


def _regressed(worse_ratio: float, tolerance: float) -> bool:
    # Only regressions strictly beyond tolerance fail; allow float noise at the boundary.
    if worse_ratio <= tolerance:
        return False
    return not math.isclose(worse_ratio, tolerance, rel_tol=1e-9, abs_tol=1e-12)


def assert_baseline_within_tolerance(
    measured: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
    hardware: str | None,
    *,
    tolerance: float = BASELINE_REGRESSION_TOLERANCE,
    required: bool = False,
) -> None:
    """Fail when any metric in the current hardware bucket is more than ``tolerance`` worse.

    ``baseline`` is the sweep-resolved hardware-nested map
    (``{"H100": {"request_throughput": 1.2}}``). Missing or empty baselines
    and missing or unmatched hardware log a warning and skip comparison,
    unless ``required=True`` requests a failure instead.
    """
    baseline_hardware = hardware
    # Ascend runtime labels use the A2/A3 resource buckets when no exact bucket exists.
    if isinstance(baseline, dict) and hardware not in baseline:
        if hardware in ("910B", "910B4") and "A2" in baseline:
            baseline_hardware = "A2"
        elif hardware == "910" and "A3" in baseline:
            baseline_hardware = "A3"
    if (
        not isinstance(baseline, dict)
        or not baseline
        or not isinstance(baseline_hardware, str)
        or not baseline_hardware
        or baseline_hardware not in baseline
    ):
        available = list(baseline) if isinstance(baseline, dict) else []
        message = f"No matching baseline for hardware {hardware!r}; available hardware: {available}"
        if required:
            raise AssertionError(message)
        logging.getLogger(__name__).warning("[baseline-check] SKIP: %s", message)
        print(f"[baseline-check] WARNING SKIP: {message}", flush=True)
        return
    bucket = baseline[baseline_hardware]
    if not isinstance(bucket, dict) or not bucket:
        raise AssertionError(f"baseline[{baseline_hardware!r}] must be a non-empty metric map, got {bucket!r}")

    print(
        f"[baseline-check] START hardware={hardware} baseline_hardware={baseline_hardware} "
        f"tolerance={tolerance:.0%} metrics={len(bucket)}",
        flush=True,
    )
    failures: list[str] = []
    failed_metrics: set[str] = set()
    threshold_metrics: set[str] = set()
    for name, expected in bucket.items():
        if isinstance(expected, (list, tuple)):
            failures.append(f"{name}: baseline is still a sweep list; resolve the sweep step before comparing")
            failed_metrics.add(str(name))
            continue
        if not _is_finite_number(expected):
            failures.append(f"{name}: baseline {expected!r} is not a finite number")
            failed_metrics.add(str(name))
            continue
        if expected < 0:
            failures.append(f"{name}: negative baseline {expected} is not supported")
            failed_metrics.add(str(name))
            continue
        actual = measured.get(name)
        if not _is_finite_number(actual):
            failures.append(f"{name}: measured value {actual!r} is not a finite number")
            failed_metrics.add(str(name))
            continue
        if actual < 0:
            failures.append(f"{name}: negative measured value {actual} is not supported")
            failed_metrics.add(str(name))
            continue
        try:
            lower_is_better = metric_lower_is_better(str(name))
        except ValueError as exc:
            failures.append(str(exc))
            failed_metrics.add(str(name))
            continue
        ratio = _worse_ratio(float(actual), float(expected), lower_is_better=lower_is_better)
        regressed = _regressed(ratio, tolerance)
        print(
            f"[baseline-check] {'FAIL' if regressed else 'PASS'} {name}: "
            f"measured={actual} baseline={expected} regression={ratio:.2%} tolerance={tolerance:.0%}",
            flush=True,
        )
        if not regressed:
            continue
        if lower_is_better:
            limit = float(expected) * (1 + tolerance)
            direction = "above"
        else:
            limit = float(expected) * (1 - tolerance)
            direction = "below"
        failures.append(
            f"{name}: measured {actual} is more than {tolerance:.0%} {direction} "
            f"baseline {expected} on {hardware} (limit {limit})"
        )
        failed_metrics.add(str(name))
        threshold_metrics.add(str(name))
    if failures:
        logging.getLogger(__name__).error("[baseline-check] FAIL hardware=%s: %s", hardware, "; ".join(failures))
        raise PerformanceBaselineRegressionError(
            "performance baseline regression:\n" + "\n".join(failures),
            failed_metrics=failed_metrics,
            threshold_metrics=threshold_metrics,
        )
    print(f"[baseline-check] PASS hardware={hardware}: all {len(bucket)} metrics passed", flush=True)


def _named_pytest_marks(names: list[str]) -> list[pytest.MarkDecorator]:
    marks: list[pytest.MarkDecorator] = []
    for name in names:
        name = name.strip()
        if not name:
            raise ValueError("mark name must be a non-empty string")
        marks.append(getattr(pytest.mark, name))
    return marks


def _hardware_marks_from_dict(hw: Any) -> list[pytest.MarkDecorator]:
    if not isinstance(hw, dict):
        raise ValueError(f"mark.hardware_marks must be a dict, got {type(hw).__name__}")
    res = hw.get("res")
    if not isinstance(res, dict):
        raise ValueError(f"mark.hardware_marks.res must be a dict, got {type(res).__name__}")
    num_cards = hw.get("num_cards", 1)
    return list(hardware_marks(res=res, num_cards=num_cards))


def resolve_pytest_marks(mark_field: Any) -> list[pytest.MarkDecorator]:
    """Convert a JSON ``mark`` field into pytest mark decorators.

    Supported form (per test-case object in perf/stability JSON)::

        "mark": [
            {"hardware_marks": {"res": {"cuda": "H100"}, "num_cards": 2}},
            "full_model",
            "diffusion"
        ]

    Exactly one ``hardware_marks`` object is required when ``mark`` is present.
    ``hardware_marks`` delegates to :func:`tests.helpers.mark.hardware_marks`
    (same shape as ``@hardware_test``). Additional array entries are registered
    pytest marker names (strings).
    """
    if mark_field is None:
        return []

    if isinstance(mark_field, list):
        marks: list[pytest.MarkDecorator] = []
        hw_seen = False
        for item in mark_field:
            if isinstance(item, dict) and "hardware_marks" in item:
                if hw_seen:
                    raise ValueError("mark array must contain at most one hardware_marks object")
                hw_seen = True
                marks.extend(_hardware_marks_from_dict(item["hardware_marks"]))
                unknown_keys = set(item) - {"hardware_marks"}
                if unknown_keys:
                    raise ValueError(
                        f"mark hardware_marks object only allows hardware_marks; unknown keys: {sorted(unknown_keys)}"
                    )
            elif isinstance(item, str):
                item = item.strip()
                if not item:
                    raise ValueError("mark name must be a non-empty string")
                marks.extend(_named_pytest_marks([item]))
            else:
                raise ValueError(
                    f"mark array entries must be hardware_marks objects or marker name strings; got {type(item).__name__}"
                )
        if not hw_seen:
            raise ValueError("mark array must contain a hardware_marks object")
        return marks

    raise ValueError(f"mark must be a list; got {type(mark_field).__name__}")


def _marks_by_test_name(configs: list[dict[str, Any]]) -> dict[str, list[pytest.MarkDecorator]]:
    return {str(cfg["test_name"]): resolve_pytest_marks(cfg.get("mark")) for cfg in configs}


def create_unique_server_pytest_params(
    configs: list[dict[str, Any]],
    stage_configs_dir: Path,
) -> list[Any]:
    """Like :func:`_create_unique_server_params`, but wrap each row in ``pytest.param`` with JSON marks."""
    marks_by_name = _marks_by_test_name(configs)
    return [
        pytest.param(
            row,
            marks=marks_by_name.get(row[0], []),
            id=row[0],
        )
        for row in _create_unique_server_params(configs, stage_configs_dir)
    ]


def create_paired_benchmark_pytest_params(
    server_entries: list[tuple[Any, str]],
    params_by_test_name: dict[str, list[Any]],
    marks_by_name: dict[str, list[pytest.MarkDecorator]],
) -> list[Any]:
    """One ``pytest.param`` per ``(server entry, benchmark index)`` pair.

    Pass ``server_entry`` and ``(test_name, idx)`` as separate ``pytest.param``
    arguments for ``@pytest.mark.parametrize("server_fixture,benchmark_params", ...)``.
    """
    pairs: list[Any] = []
    for server_entry, test_name in server_entries:
        params_list = params_by_test_name.get(test_name, [])
        id_suffixes = _unique_benchmark_param_id_suffixes(params_list)
        for idx, id_suffix in enumerate(id_suffixes):
            pairs.append(
                pytest.param(
                    server_entry,
                    (test_name, idx),
                    marks=marks_by_name.get(test_name, []),
                    id=f"{test_name}-{id_suffix}",
                )
            )
    return pairs


def create_paired_omni_benchmark_pytest_params(
    configs: list[dict[str, Any]],
    stage_configs_dir: Path,
) -> list[Any]:
    """Paired params for ``run_benchmark.py`` (omni/tts)."""
    mapping = create_test_parameter_mapping(configs)
    marks_by_name = _marks_by_test_name(configs)
    server_entries = [(row, row[0]) for row in _create_unique_server_params(configs, stage_configs_dir)]
    params_by_test_name = {
        test_name: get_benchmark_params_for_server(test_name, mapping) for _, test_name in server_entries
    }
    return create_paired_benchmark_pytest_params(server_entries, params_by_test_name, marks_by_name)


def load_configs(config_path: str) -> list[dict[str, Any]]:
    try:
        abs_path = Path(config_path).resolve()
        with open(abs_path, encoding="utf-8") as f:
            configs = json.load(f)

        return configs

    except json.JSONDecodeError as e:
        raise ValueError(f"JSON parsing error: {str(e)}")
    except FileNotFoundError:
        raise ValueError(f"Configuration file not found: {config_path}")
    except Exception as e:
        raise RuntimeError(f"Failed to load configuration file: {str(e)}")


def _reject_retired_perf_schema(configs: list[Any], source: str) -> None:
    """Fail before parametrization when a case still uses the retired perf schema.

    ``benchmark_params[].dataset`` without ``dataset_name`` was the diffusion-client
    shape previously routed to ``run_diffusion_benchmark.py``. That runner is gone.
    Do not skip the case: an explicit file or a leftover JSON in a directory merge
    must not reach ``run_benchmark.py``.
    """
    if not isinstance(configs, list):
        return
    for config in configs:
        if not isinstance(config, dict):
            continue
        params_list = config.get("benchmark_params") or []
        if not isinstance(params_list, list):
            continue
        for params in params_list:
            if isinstance(params, dict) and "dataset" in params and "dataset_name" not in params:
                test_name = config.get("test_name", "<unnamed>")
                raise ValueError(
                    f"{source}: case {test_name!r} uses the retired diffusion-client schema "
                    "(benchmark_params has 'dataset' without 'dataset_name'). "
                    "Migrate to the standard dataset_name schema used by run_benchmark.py; "
                    "run_diffusion_benchmark.py is retired."
                )


def load_benchmark_configs(
    config_path: str | None = None,
    *,
    config_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Load one benchmark JSON file, or merge all ``*.json`` under *config_dir*.

    When *config_path* is omitted, every ``*.json`` in *config_dir* is loaded and
    concatenated. Pytest ``-m`` expressions then select cases via each entry's
    ``mark`` field (e.g. ``-m tts`` after bulk load).

    Both the explicit file and the directory merge reject the retired perf schema
    (``dataset`` without ``dataset_name``) before the caller parametrizes cases.
    ``load_configs`` stays a raw JSON parse for callers that still use that shape.
    """
    if config_path is not None:
        configs = load_configs(config_path)
        _reject_retired_perf_schema(configs, str(Path(config_path).resolve()))
        return configs
    if config_dir is None:
        raise ValueError("load_benchmark_configs requires config_path or config_dir")
    configs = []
    for path in sorted(config_dir.glob("*.json")):
        loaded = load_configs(str(path))
        _reject_retired_perf_schema(loaded, str(path.resolve()))
        configs.extend(loaded)
    if not configs:
        raise ValueError(f"No benchmark JSON files found under {config_dir}")
    return configs


def modify_stage(default_path: str, updates: dict[str, Any] | None, deletes: dict[str, Any] | None) -> str:
    from tests.helpers.stage_config import modify_stage_config

    kwargs: dict[str, Any] = {}
    if updates is not None:
        kwargs["updates"] = updates
    if deletes is not None:
        kwargs["deletes"] = deletes
    if kwargs:
        return modify_stage_config(default_path, **kwargs)
    return default_path


def _build_serve_args(serve_args: Any) -> list[str]:
    """Convert server_params.serve_args to a flat CLI args list."""
    if serve_args is None:
        return []
    if isinstance(serve_args, list):
        return [str(item) for item in serve_args]
    if not isinstance(serve_args, dict):
        raise TypeError(f"serve_args must be dict/list/None, got {type(serve_args).__name__}")

    args: list[str] = []
    for key, value in serve_args.items():
        flag = f"--{str(key).replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                args.append(flag)
            continue
        if value is None:
            continue
        if isinstance(value, (dict, list)):
            args.extend([flag, json.dumps(value, ensure_ascii=False, separators=(",", ":"))])
            continue
        args.extend([flag, str(value)])
    return args


def _create_unique_server_params(
    configs: list[dict[str, Any]],
    stage_configs_dir: Path,
) -> list[tuple[str, str, str | None, str | None, tuple[str, ...], bool]]:
    """Return one row per unique server configuration.

    ``(test_name, model, deploy_yaml_path, stage_overrides_json, extra_cli_args, use_omni)``.

    JSON ``server_params.serve_args`` (dict/list) is expanded via ``_build_serve_args``
    and **prepended** to ``extra_cli_args`` so perf / stability ``omni_server`` fixtures
    stay identical to main while still honoring ``serve_args`` in benchmark JSON.
    """
    unique_params: list[tuple[str, str, str | None, str | None, tuple[str, ...], bool]] = []
    seen: set[tuple[str, str, str | None, str | None, tuple[str, ...], bool]] = set()
    for config in configs:
        test_name = config["test_name"]
        server_params = config["server_params"]
        model = server_params["model"]
        stage_config_name = server_params.get("stage_config_name")
        if stage_config_name:
            stage_config_path = str(stage_configs_dir / stage_config_name)
            delete = server_params.get("delete", None)
            update = server_params.get("update", None)
            stage_config_path = modify_stage(stage_config_path, update, delete)
        else:
            stage_config_path = None

        stage_overrides = server_params.get("stage_overrides")
        stage_overrides_json = json.dumps(stage_overrides) if stage_overrides else None

        # ``extra_cli_args`` passes raw CLI flags straight through to
        # ``vllm_omni.entrypoints.cli.main serve`` — used for flags that
        # don't map to stage-level overrides, e.g. ``--async-chunk`` /
        # ``--no-async-chunk`` toggling the deploy-level async_chunk bool.
        serve_flat = _build_serve_args(server_params.get("serve_args"))
        raw_extra = tuple(server_params.get("extra_cli_args") or ())
        extra_cli_args = tuple(serve_flat) + raw_extra
        # Apply the existing update/delete mechanism to explicit deploy paths too.
        # The generated config is temporary; the source deploy stays unchanged.
        if not stage_config_name and ("update" in server_params or "delete" in server_params):
            args = list(extra_cli_args)
            # Match argparse: the last deploy flag wins over earlier defaults.
            for index in range(len(args) - 1, -1, -1):
                arg = args[index]
                if arg == "--deploy-config" and index + 1 < len(args):
                    args[index + 1] = modify_stage(
                        args[index + 1], server_params.get("update"), server_params.get("delete")
                    )
                    break
                if arg.startswith("--deploy-config="):
                    path = modify_stage(arg.split("=", 1)[1], server_params.get("update"), server_params.get("delete"))
                    args[index] = f"--deploy-config={path}"
                    break
            else:
                raise ValueError("server_params.update/delete requires stage_config_name or --deploy-config")
            extra_cli_args = tuple(args)
        use_omni = bool(server_params.get("use_omni", True))

        server_param = (
            test_name,
            model,
            stage_config_path,
            stage_overrides_json,
            extra_cli_args,
            use_omni,
        )
        if server_param not in seen:
            seen.add(server_param)
            unique_params.append(server_param)

    return unique_params


def extract_server_args_by_test_name(configs: list[dict[str, Any]]) -> dict[str, list[str] | None]:
    mapping: dict[str, list[str] | None] = {}
    for cfg in configs:
        test_name = str(cfg.get("test_name"))
        server_params = cfg.get("server_params") or {}
        raw_args = server_params.get("server_args")
        mapping[test_name] = [str(item) for item in raw_args] if isinstance(raw_args, list) else None
    return mapping


def create_reliability_omni_server_params(
    configs: list[dict[str, Any]], stage_configs_dir: Path
) -> list[OmniServerParams]:
    from tests.helpers.runtime import OmniServerParams

    unique_params = _create_unique_server_params(configs, stage_configs_dir)
    server_args_by_name = extract_server_args_by_test_name(configs)
    runtime_params_by_name = {str(cfg.get("test_name")): cfg.get("server_params") or {} for cfg in configs}
    return [
        OmniServerParams(
            model=model,
            stage_config_path=stage_config_path,
            server_args=server_args_by_name.get(test_name),
            use_omni=use_omni,
            init_timeout=runtime_params_by_name[test_name].get("init_timeout"),
            stage_init_timeout=runtime_params_by_name[test_name].get("stage_init_timeout"),
        )
        for test_name, model, stage_config_path, _stage_overrides_json, _extra_cli_args, use_omni in unique_params
    ]


def supports_video_generation(model_name: str) -> bool:
    lower = model_name.lower()
    return any(key in lower for key in ("wan", "video", "i2v", "t2v"))


def parse_stage_devices(stage_config_path: str) -> str:
    """Devices for the runtime platform, ignoring other ``platforms:`` blocks."""
    from tests.dfx.reliability.helpers import stage_config_device_spec
    from vllm_omni.platforms import current_omni_platform

    device_name = current_omni_platform.device_name
    platform = device_name.lower() if isinstance(device_name, str) and device_name.strip() else None
    return stage_config_device_spec(stage_config_path, platform)


def resolve_oom_device_spec(config: Mapping[str, Any], stage_config_path: str | None) -> str:
    explicit = config.get("device")
    if explicit is not None:
        return str(explicit)
    if not stage_config_path:
        return "0"
    return parse_stage_devices(stage_config_path)


def assert_fault_exception(exc: Exception, error_keywords: tuple[str, ...]) -> None:
    text = str(exc).lower()
    assert any(key in text for key in error_keywords), f"unexpected error under fault injection: {exc}"


def create_test_parameter_mapping(configs: list[dict[str, Any]]) -> dict[str, dict]:
    mapping = {}
    for config in configs:
        test_name = config["test_name"]
        if test_name not in mapping:
            mapping[test_name] = {
                "test_name": test_name,
                "benchmark_params": [],
            }
        for entry in config["benchmark_params"]:
            # Skip disabled entries
            if not entry.get("enabled", True):
                continue
            mapping[test_name]["benchmark_params"].append(entry)
    return mapping


def get_benchmark_params_for_server(test_name: str, server_to_benchmark_mapping: dict[str, dict]) -> list:
    if test_name not in server_to_benchmark_mapping:
        return []
    return server_to_benchmark_mapping[test_name]["benchmark_params"]


def create_benchmark_indices(
    benchmark_configs: list[dict[str, Any]],
    server_to_benchmark_mapping: dict[str, dict],
) -> list[tuple[str, int]]:
    indices = []
    seen = set()
    for config in benchmark_configs:
        test_name = config["test_name"]
        if test_name not in seen:
            seen.add(test_name)
            params_list = get_benchmark_params_for_server(test_name, server_to_benchmark_mapping)
            for idx in range(len(params_list)):
                indices.append((test_name, idx))

    return indices


# Omni perf/stability: ``vllm bench serve --omni`` result template (used if bench exits without writing JSON).
OMNI_RESULT_TEMPLATE_PATH = Path(__file__).resolve().parent / "perf" / "scripts" / "result_omni_template.json"


def _benchmark_param_id_suffix(param: dict[str, Any], *, idx: int) -> str:
    """Derive a readable pytest id suffix from one ``benchmark_params`` entry."""
    name = param.get("name")
    if isinstance(name, str) and name.strip():
        return _safe_filename_token(name.strip())

    parts: list[str] = []
    for key in ("task", "eval_phase", "dataset_name", "dataset"):
        value = param.get(key)
        if value is None or value == "":
            continue
        token = _safe_filename_token(str(value))
        if token != "na":
            parts.append(token)
    if parts:
        return "_".join(parts)

    return f"case{idx}"


def _unique_benchmark_param_id_suffixes(params_list: list[dict[str, Any]]) -> list[str]:
    """Return unique pytest id suffixes for a server's benchmark param list."""
    raw = [_benchmark_param_id_suffix(param, idx=idx) for idx, param in enumerate(params_list)]
    seen: dict[str, int] = {}
    unique: list[str] = []
    for suffix in raw:
        count = seen.get(suffix, 0)
        seen[suffix] = count + 1
        if count == 0:
            unique.append(suffix)
        else:
            unique.append(f"{suffix}_{count}")
    return unique


# ``get_runtime_resource_label`` and ``hardware_json_value`` live in
# ``tests.helpers.hardware`` and are re-exported above.

_FILENAME_OMIT_RESOURCE_LABELS = frozenset({"H100"})


def resource_label_for_filename(resource_label: str | None) -> str:
    """Hardware token embedded in result filenames (H100 omitted on default CI pool)."""
    token = _safe_filename_token(resource_label)
    if token in _FILENAME_OMIT_RESOURCE_LABELS:
        return ""
    return token


def is_hardware_nested_baseline(baseline: dict[str, Any]) -> bool:
    """True for ``{"H100": {"metric": ...}, "A3": {...}}`` baselines.

    Detection is structural + hardware-label allowlist (not metric-name hints):

    - every top-level value is a non-empty dict (per-hardware metric map);
    - every top-level key is in :func:`tests.helpers.mark.get_hardware_mark_list`
      (``[hardware-resource]`` markers from ``pyproject.toml``).

    Metric names under each hardware bucket are unconstrained.
    Runtime device aliases (:data:`tests.helpers.hardware._RUNTIME_DEVICE_ALIASES`) are unrelated.
    """
    if not baseline:
        return False
    if not all(isinstance(value, dict) and bool(value) for value in baseline.values()):
        return False
    allowed = {label.upper() for label in get_hardware_mark_list()}
    return all((token := str(key).strip()) and token.upper() in allowed for key in baseline.keys())


def resolve_baseline_value(
    baseline_raw: Any,
    *,
    sweep_index: int | None,
) -> Any:
    """Pick the baseline threshold for one metric at this sweep step.

    Accepts a sweep-aligned list/tuple (indexed by ``sweep_index``) or a scalar.
    """
    if baseline_raw is None:
        return None
    if isinstance(baseline_raw, dict):
        raise TypeError(
            "per-metric baseline dict keyed by concurrency/request-rate is not supported; "
            "use a sweep-aligned list or a scalar under each hardware bucket"
        )
    if isinstance(baseline_raw, (list, tuple)):
        if sweep_index is None:
            raise ValueError("list baseline requires sweep_index")
        if not (0 <= sweep_index < len(baseline_raw)):
            raise IndexError(f"baseline list len={len(baseline_raw)} has no index {sweep_index}")
        return baseline_raw[sweep_index]
    return baseline_raw


def resolve_baseline_for_sweep(
    baseline_config: dict[str, Any] | None,
    *,
    sweep_index: int | None = None,
) -> dict[str, Any]:
    """Resolve sweep-dependent baselines while keeping every hardware bucket.

    Expects hardware-nested input only::

        {"H100": {"throughput_qps": [a, b, c]}, "A3": {"throughput_qps": [x, y, z]}}

    with ``sweep_index=2`` (e.g. concurrency 32) becomes::

        {"H100": {"throughput_qps": c}, "A3": {"throughput_qps": z}}

    Per-metric values may be a sweep-aligned list or a scalar.
    """
    if not baseline_config:
        return {}
    if not is_hardware_nested_baseline(baseline_config):
        allowed = sorted(get_hardware_mark_list())
        unknown = [
            str(key).strip()
            for key in baseline_config.keys()
            if str(key).strip().upper() not in {label.upper() for label in allowed}
        ]
        nested_shape = all(isinstance(value, dict) and bool(value) for value in baseline_config.values())
        if nested_shape and unknown:
            raise ValueError(
                "baseline top-level keys must be [hardware-resource] pytest markers from "
                "pyproject.toml (tool.pytest.ini_options.markers). "
                f"Unknown hardware label(s): {unknown!r}. "
                f"Known markers: {allowed!r}. "
                "Add a marker such as '\"A100: [hardware-resource] Tests that require A100 GPU\"' "
                "to pyproject.toml, then retry."
            )
        raise ValueError(
            "baseline must be hardware-nested with [hardware-resource] marker names as "
            "top-level keys, e.g. "
            '{"H100": {"throughput_qps": [...]}, "A3": {"custom_metric": 1.0}}. '
            f"got top-level keys={list(baseline_config.keys())!r}; "
            f"known markers={allowed!r}. "
            "If you need a new hardware bucket, add it to pyproject.toml markers with "
            "the [hardware-resource] tag."
        )

    return {
        hardware: {
            metric_name: resolve_baseline_value(
                baseline_raw,
                sweep_index=sweep_index,
            )
            for metric_name, baseline_raw in metrics.items()
        }
        for hardware, metrics in baseline_config.items()
        if isinstance(metrics, dict)
    }


def _cli_argument(args: list[str], name: str, default: str = "") -> str:
    return args[args.index(name) + 1] if name in args else default


def _cli_int_argument(args: list[str], name: str) -> int | None:
    if name not in args:
        return None
    return int(args[args.index(name) + 1])


def _prefixed_accuracy_metrics(result: Mapping[str, object], prefix: str) -> dict[str, object]:
    return {key: value for key, value in result.items() if isinstance(key, str) and key.startswith(prefix)}


def _without_prefixed_keys(result: Mapping[str, object], prefix: str) -> Mapping[str, object]:
    """Drop ``prefix*`` keys from the persisted perf JSON only; callers keep ``result``."""
    if not any(isinstance(key, str) and key.startswith(prefix) for key in result):
        return result
    return {key: value for key, value in result.items() if not (isinstance(key, str) and key.startswith(prefix))}


def _write_chat_accuracy_result(
    result: Mapping[str, object],
    *,
    args: list[str],
    test_name: str,
    dataset_name: str,
    suite: str,
    metric_prefix: str,
    default_acc_dir: Path,
    num_prompt: int,
    returncode: int,
    started_at: datetime,
    current_dt: str,
    benchmark_params_name: str | None,
    accuracy_baseline: Mapping[str, object] | None,
) -> Path | None:
    """Copy Daily-Omni / Seed-TTS scores into ``result_acc_*.json`` when CI opts in.

    Opt-in is ``ACC_BENCH_RESULT_DIR``. Unset jobs keep scores only in the perf JSON.
    When set, the persist path also strips those prefixed keys from the written
    perf JSON and leaves them on the in-memory result for quality assertions.
    """
    if not os.environ.get("ACC_BENCH_RESULT_DIR"):
        return None
    from tests.e2e.accuracy.helpers import (
        _acc_result_filename,
        dfx_accuracy_result_dir,
        write_dfx_accuracy_result,
    )

    model_id = result.get("model_id") or _cli_argument(args, "--model")
    accuracy_path = dfx_accuracy_result_dir(default_acc_dir) / _acc_result_filename(
        str(model_id),
        suite,
        when=started_at,
    )
    accuracy = _prefixed_accuracy_metrics(result, metric_prefix)
    if not accuracy:
        accuracy = {"status": "failed", "error": "benchmark did not produce an accuracy result"}
    write_dfx_accuracy_result(
        accuracy_path,
        test_name=test_name,
        name=benchmark_params_name,
        model_id=str(model_id),
        dataset=suite,
        dataset_path=_cli_argument(args, "--dataset-path", dataset_name),
        date=str(result.get("date") or current_dt),
        hardware=str(result["Hardware"]),
        baseline=accuracy_baseline or {},
        branch=str(result["branch"]),
        num_prompts=num_prompt,
        max_concurrency=_cli_int_argument(args, "--max-concurrency"),
        benchmark_exit_code=returncode,
        generation={
            "completed": result.get("completed", 0),
            "failed": result.get("failed", 0),
        },
        accuracy=accuracy,
    )
    print(f"Accuracy result saved to {accuracy_path}")
    return accuracy_path


def _write_omniinteract_accuracy_result(
    result: dict[str, Any],
    *,
    args: list[str],
    test_name: str,
    dataset_name: str,
    num_prompt: int,
    returncode: int,
    started_at: datetime,
    current_dt: str,
    benchmark_params_name: str | None,
    accuracy_baseline: dict[str, Any] | None,
) -> Path:
    from tests.e2e.accuracy.helpers import (
        _OMNIINTERACT_DATASET,
        _acc_result_filename,
        flatten_omniinteract_accuracy_metrics,
        omniinteract_accuracy_result_dir,
        write_dfx_accuracy_result,
    )

    model_id = result.get("model_id") or _cli_argument(args, "--model")
    subset = _cli_argument(args, "--omniinteract-subsets") or None
    suite = f"{_OMNIINTERACT_DATASET}_{subset}" if subset else _OMNIINTERACT_DATASET
    accuracy_path = omniinteract_accuracy_result_dir() / _acc_result_filename(
        str(model_id),
        suite,
        when=started_at,
    )
    omni = result.get("omniinteract")
    accuracy = omni.get("accuracy") if isinstance(omni, dict) else None
    if not isinstance(accuracy, dict):
        accuracy = {"status": "failed", "error": "benchmark did not produce an accuracy result"}
    else:
        accuracy = flatten_omniinteract_accuracy_metrics(accuracy)
    generation: dict[str, Any] = {
        "completed": result.get("completed", 0),
        "failed": result.get("failed", 0),
    }
    if isinstance(omni, dict):
        generation.update({key: value for key, value in omni.items() if key != "accuracy"})
    write_dfx_accuracy_result(
        accuracy_path,
        test_name=test_name,
        name=subset or benchmark_params_name,
        model_id=str(model_id),
        dataset=_OMNIINTERACT_DATASET,
        dataset_path=_cli_argument(args, "--dataset-path", dataset_name),
        date=str(result.get("date") or current_dt),
        hardware=str(result["Hardware"]),
        baseline=accuracy_baseline or {},
        branch=str(result["branch"]),
        num_prompts=num_prompt,
        max_concurrency=_cli_int_argument(args, "--max-concurrency"),
        benchmark_exit_code=returncode,
        generation=generation,
        accuracy=accuracy,
    )
    print(f"Accuracy result saved to {accuracy_path}")
    return accuracy_path


def prepare_dataset_benchmark(params: dict[str, object], stack: ExitStack) -> dict[str, object]:
    """Apply a scenario's environment and materialize its verified dataset subset."""
    from vllm_omni.benchmarks.data_modules import DatasetSource

    prepared = dict(params)
    environment = params.get("benchmark_env", {})
    if not isinstance(environment, dict):
        raise ValueError("benchmark_env must be an object")
    if environment:
        patch = stack.enter_context(pytest.MonkeyPatch.context())
        for key, value in environment.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise ValueError("benchmark_env keys and values must be strings")
            patch.setenv(key, value)
    raw_source = params.get("dataset_source")
    if raw_source is None:
        return prepared
    if not isinstance(raw_source, dict):
        raise ValueError("dataset_source must be an object")
    source = DatasetSource.from_config(raw_source)
    counts = params.get("num_prompts")
    if (
        not isinstance(counts, list)
        or len(counts) != 1
        or type(counts[0]) is not int
        or not 0 < counts[0] <= source.count
    ):
        raise ValueError("Each pinned dataset scenario requires one positive request count within the source")
    count = counts[0]
    validation = params.get("result_validation")
    if not isinstance(validation, dict) or not isinstance(validation.get("accuracy"), bool):
        raise ValueError("Pinned dataset scenarios require an explicit result_validation.accuracy boolean")
    smoke = validation.get("smoke", False)
    if not isinstance(smoke, bool):
        raise ValueError("result_validation.smoke must be a boolean")
    if validation["accuracy"] and not smoke and count != source.count:
        raise ValueError("Accuracy qualification requires the complete pinned dataset; mark subsets as smoke")
    limits = validation.get("accuracy_baseline", {})
    if not isinstance(limits, dict) or any(not _is_finite_number(value) for value in limits.values()):
        raise ValueError("accuracy_baseline must contain finite numerical thresholds")
    metrics = validation.get("metrics", {})
    if not isinstance(metrics, dict) or any(
        not isinstance(key, str) or not isinstance(value, str) for key, value in metrics.items()
    ):
        raise ValueError("result_validation.metrics must map metric names to sample-count fields")
    if not isinstance(validation.get("require_audio", False), bool):
        raise ValueError("result_validation.require_audio must be a boolean")
    indices = raw_source.get("sample_indices")
    if indices is not None and (
        not smoke or params.get("dataset_name") != "daily-omni" or not isinstance(indices, list)
    ):
        raise ValueError("Sample indices require a matching Daily-Omni smoke subset")
    work = Path(stack.enter_context(TemporaryDirectory(prefix="benchmark-dataset-")))
    if params.get("dataset_name") == "daily-omni":
        from vllm_omni.benchmarks.data_modules.daily_omni_dataset import prepare_daily_omni_inputs

        prepared.update(prepare_daily_omni_inputs(source, count, work, indices=indices))
    elif params.get("dataset_name") == "seed-tts":
        from vllm_omni.benchmarks.data_modules.seed_tts_rows import prepare_seed_tts_inputs

        prepared.update(prepare_seed_tts_inputs(source, count, work))
    else:
        raise ValueError(f"No pinned dataset preparation for {params.get('dataset_name')}")
    return prepared


def annotate_dataset_result(
    result: dict[str, object],
    returncode: int,
    params: Mapping[str, object],
    *,
    check_baseline: bool,
    require_baseline: bool,
) -> dict[str, object]:
    """Persist configured dataset coverage and quality diagnostics before asserting."""
    from tests.e2e.accuracy import helpers
    from vllm_omni.benchmarks.validation import coverage_errors, metric_coverage_errors

    source = params["dataset_source"]
    validation = params["result_validation"]
    counts = params["num_prompts"]
    metadata = params.get("result_metadata", {})
    assert isinstance(source, dict) and isinstance(validation, dict) and isinstance(counts, list)
    assert isinstance(metadata, dict), "result_metadata must be an object"
    expected = counts[0]
    accuracy = validation["accuracy"]
    smoke = validation.get("smoke", False)
    dataset = str(params["dataset_name"])
    errors = coverage_errors(result, expected, require_audio=validation.get("require_audio", False))
    errors += metric_coverage_errors(result, expected, validation.get("metrics", {}))
    limits = validation.get("accuracy_baseline", {}) if accuracy else {}
    if accuracy:
        errors += helpers.dataset_accuracy_errors(result, dataset, expected, limits, enforce_thresholds=not smoke)
    if returncode != 0:
        errors.append(f"Benchmark subprocess exited with {returncode}")
    annotated = dict(result)
    for key, value in metadata.items():
        if key in result and result[key] != value:
            errors.append(f"result_metadata cannot overwrite measured result field {key}")
        else:
            annotated[key] = value
    baseline = result.get("baseline") or {}
    reference = baseline.get(result.get("Hardware")) if isinstance(baseline, dict) else None
    versions = {}
    for package in ("vllm", "vllm-omni", "torch"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not-installed"
    annotated.update(
        accuracy_evaluated=accuracy,
        qualification_scope="smoke"
        if smoke
        else "full-dataset"
        if expected == source["count"]
        else "performance-subset",
        performance_baseline_status="enforced" if require_baseline or (check_baseline and reference) else "collecting",
        performance_baseline=reference,
        dataset=dataset.replace("-", "_"),
        dataset_revision=source["revision"],
        dataset_manifest_sha256=source["sha256"],
        # The ROCm CI image copies the source tree without .git.
        commit=os.environ.get("BUILDKITE_COMMIT")
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        software_versions=versions,
        quality_thresholds=limits,
        benchmark_exit_code=returncode,
        validation_errors=errors,
    )
    if annotated.get("num_tpot_samples") == 0:
        for key in annotated:
            if key.endswith("_tpot_ms"):
                annotated[key] = None
    return helpers._json_safe_metric_value(annotated)


_REPO_ROOT = Path(__file__).resolve().parents[2]
_RESULT_RECORD_KEYS = frozenset({"dataset_name", "model_config_fields", "declared_fields"})
_SGLANG_RECORD_SERVER_TYPES = frozenset({"sglang-omni", "sglang-diffusion"})
_RESULT_RECORD_SERVE_ARGS = frozenset({"deploy-config", "revision", "init-timeout", "stage-init-timeout"})
_RESULT_RECORD_UNSUPPORTED_SERVER_PARAMS = ("extra_cli_args", "update", "delete", "stage_config_name")


def _positive_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _sglang_diffusion_topology(serve_args: Mapping[str, Any]) -> dict[str, int]:
    """Parallel layout of an SGLang Diffusion server from its CLI flag mapping."""
    ulysses = _positive_int(serve_args.get("ulysses-degree", 1), "serve_args.ulysses-degree")
    ring = _positive_int(serve_args.get("ring-degree", 1), "serve_args.ring-degree")
    sequence = _positive_int(serve_args.get("sp-degree", ulysses * ring), "serve_args.sp-degree")
    if sequence != ulysses * ring:
        raise ValueError(f"serve_args sp-degree {sequence} != ulysses-degree {ulysses} x ring-degree {ring}")
    return {
        "tensor_parallel_size": _positive_int(serve_args.get("tp-size", 1), "serve_args.tp-size"),
        "sequence_parallel_size": sequence,
        "ulysses_degree": ulysses,
        "ring_degree": ring,
        "usp": sequence,
    }


def _deep_merge_override(base: Any, override: Any) -> Any:
    """Overlay ``override`` on ``base`` the way ``--stage-overrides`` does: mappings merge, anything else replaces."""
    if not isinstance(base, Mapping) or not isinstance(override, Mapping):
        return override
    merged = dict(base)
    for key, value in override.items():
        merged[key] = _deep_merge_override(base.get(key), value)
    return merged


def _apply_record_stage_overrides(stages: list[Mapping[str, Any]], stage_overrides: Any) -> list[Mapping[str, Any]]:
    """Return the deploy stages with ``server_params.stage_overrides`` applied, as the server sees them."""
    if not stage_overrides:
        return stages
    if not isinstance(stage_overrides, Mapping):
        raise ValueError("server_params.stage_overrides must be an object")
    by_id = {str(stage.get("stage_id", index)): index for index, stage in enumerate(stages)}
    effective = list(stages)
    for stage_id, overrides in stage_overrides.items():
        key = str(stage_id).lstrip("0") or "0"
        if key not in by_id:
            raise ValueError(f"server_params.stage_overrides targets unknown stage {stage_id!r}")
        if not isinstance(overrides, Mapping):
            raise ValueError(f"server_params.stage_overrides[{stage_id!r}] must be an object")
        effective[by_id[key]] = _deep_merge_override(effective[by_id[key]], overrides)
    return effective


def build_result_record_fields(case_config: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    """Typed record fields requested by a benchmark's optional ``result_record`` object.

    ``result_record`` is opt-in per ``benchmark_params`` entry and never reaches the
    benchmark CLI. When present, the persisted result gains:

    * ``dataset_name``: the record-level dataset label, if ``result_record.dataset_name``
      is set. The benchmark still runs with ``params["dataset_name"]`` (the backend
      selector); :func:`apply_result_record_fields` keeps that value as ``dataset_backend``.
    * ``physical_model_cards``: the case's ``hardware_marks.num_cards``; ``platform``: its
      single ``hardware_marks.res`` key (``cuda``, ``npu``, ...).
    * From the case's ``deploy-config`` YAML: ``deploy_config``, ``stage_count``,
      ``dtype`` and, for a single-stage deployment, ``tensor_parallel_size``,
      ``sequence_parallel_size`` (also as ``usp``), ``ulysses_degree``, ``ring_degree``,
      ``enforce_eager`` (``None`` when the stage omits it) and, when the stage sets it,
      ``default_sampling_params.num_inference_steps``.
      ``server_params.stage_overrides`` is applied to the YAML stages first, so these
      fields describe the launched topology rather than the base file; the overrides
      themselves are recorded as ``stage_overrides``. Launch inputs the record cannot
      reflect are rejected: ``serve_args`` other than ``deploy-config``, ``revision``,
      ``init-timeout`` and ``stage-init-timeout``, and ``extra_cli_args``, ``update``,
      ``delete`` or ``stage_config_name``.
    * ``result_record.model_config_fields`` maps stage ``model_config`` keys to the
      pipeline default used when the YAML omits the key; the effective value is recorded.
    * For an SGLang comparison case (``server_type`` ``sglang-*``): ``framework`` is
      ``"sglang"``; an ``sglang-diffusion`` case derives ``tensor_parallel_size``,
      ``sequence_parallel_size``/``usp``, ``ulysses_degree`` and ``ring_degree`` from its
      resolved ``serve_args`` flags. ``result_record.declared_fields`` adds reviewed
      values the server flags cannot express (e.g. dtype); it may not overwrite a
      derived field and is rejected for vLLM-Omni cases, whose deploy YAML is the source.
    """
    record = params.get("result_record")
    if record is None:
        return {}
    if not isinstance(record, Mapping):
        raise ValueError("result_record must be an object")
    if unknown := set(record) - _RESULT_RECORD_KEYS:
        raise ValueError(f"result_record has unknown keys: {sorted(unknown)}")
    fields: dict[str, Any] = {}
    if "dataset_name" in record:
        label = record["dataset_name"]
        if not isinstance(label, str) or not label.strip():
            raise ValueError("result_record.dataset_name must be a non-empty string")
        fields["dataset_name"] = label

    for item in case_config.get("mark") or []:
        if isinstance(item, Mapping) and isinstance(item.get("hardware_marks"), Mapping):
            hardware = item["hardware_marks"]
            fields["physical_model_cards"] = _positive_int(hardware.get("num_cards", 1), "hardware_marks.num_cards")
            res = hardware.get("res")
            if isinstance(res, Mapping) and len(res) == 1:
                fields["platform"] = str(next(iter(res)))

    server_params = case_config.get("server_params") or {}
    stage_overrides = server_params.get("stage_overrides")
    serve_args = server_params.get("serve_args") or {}
    deploy_path = (
        serve_args.get("deploy-config", serve_args.get("deploy_config")) if isinstance(serve_args, dict) else None
    )
    model_config_fields = record.get("model_config_fields", {})
    if not isinstance(model_config_fields, Mapping):
        raise ValueError("result_record.model_config_fields must be an object")
    server_type = case_config.get("server_type", "vllm-omni")
    declared = record.get("declared_fields", {})
    if not isinstance(declared, Mapping):
        raise ValueError("result_record.declared_fields must be an object")
    if declared and server_type not in _SGLANG_RECORD_SERVER_TYPES:
        raise ValueError("result_record.declared_fields is only for SGLang comparison cases")
    if deploy_path is None:
        if model_config_fields:
            raise ValueError("result_record.model_config_fields requires a deploy-config server argument")
        if server_type in _SGLANG_RECORD_SERVER_TYPES:
            fields["framework"] = "sglang"
        if server_type == "sglang-diffusion" and isinstance(serve_args, Mapping):
            fields.update(_sglang_diffusion_topology(serve_args))
        if collision := sorted(set(declared) & set(fields)):
            raise ValueError(f"result_record.declared_fields cannot overwrite derived fields: {collision}")
        fields.update(declared)
        return fields
    if "deploy-config" in serve_args and "deploy_config" in serve_args:
        raise ValueError("result_record deployment metadata requires a single deploy-config server argument")
    unsupported = sorted(
        f"serve_args.{key}" for key in serve_args if str(key).replace("_", "-") not in _RESULT_RECORD_SERVE_ARGS
    ) + [key for key in _RESULT_RECORD_UNSUPPORTED_SERVER_PARAMS if server_params.get(key)]
    if unsupported:
        raise ValueError(f"result_record deployment metadata does not support launch overrides: {unsupported}")

    import yaml

    path = Path(str(deploy_path))
    with open(path if path.is_absolute() else _REPO_ROOT / path, encoding="utf-8") as f:
        deploy = yaml.safe_load(f)
    if not isinstance(deploy, Mapping):
        raise ValueError(f"deploy config {deploy_path} must be a mapping")
    if deploy.get("base_config"):
        from vllm_omni.config.stage_config import resolve_deploy_yaml

        deploy = resolve_deploy_yaml(_REPO_ROOT / path)
    stages = deploy.get("stages")
    if not isinstance(stages, list) or not stages or not all(isinstance(stage, Mapping) for stage in stages):
        raise ValueError(f"deploy config {deploy_path} must define a non-empty stages list")
    if deploy.get("platforms") and "platform" in fields:
        from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config

        cli_overrides: dict[str, Any] = {}
        if isinstance(stage_overrides, Mapping):
            for stage_id, overrides in stage_overrides.items():
                if isinstance(overrides, Mapping):
                    cli_overrides.update({f"stage_{stage_id}_{key}": value for key, value in overrides.items()})
        effective = _apply_platform_overrides(
            load_deploy_config(_REPO_ROOT / path), platform=fields["platform"], cli_overrides=cli_overrides
        )
        stages = [
            {
                **stage.engine_extras,
                "stage_id": stage.stage_id,
                "enforce_eager": stage.enforce_eager,
                "default_sampling_params": stage.default_sampling_params,
            }
            for stage in effective.stages
        ]
    stages = _apply_record_stage_overrides(stages, stage_overrides)
    fields["deploy_config"] = str(deploy_path)
    if stage_overrides:
        fields["stage_overrides"] = stage_overrides
    fields["stage_count"] = len(stages)
    dtypes = {stage.get("dtype", deploy.get("dtype")) for stage in stages}
    fields["dtype"] = dtypes.pop() if len(dtypes) == 1 else None
    if len(stages) == 1:
        parallel = stages[0].get("parallel_config") or {}
        for key in ("tensor_parallel_size", "sequence_parallel_size", "ulysses_degree", "ring_degree"):
            fields[key] = _positive_int(parallel.get(key, 1), f"parallel_config.{key}")
        fields["usp"] = fields["sequence_parallel_size"]
        fields["enforce_eager"] = stages[0].get("enforce_eager")
        steps = (stages[0].get("default_sampling_params") or {}).get("num_inference_steps")
        if steps is not None:
            fields["num_inference_steps"] = _positive_int(steps, "default_sampling_params.num_inference_steps")
    elif model_config_fields:
        raise ValueError("result_record.model_config_fields supports single-stage deployments only")
    model_config = stages[0].get("model_config") or {}
    for key, default in model_config_fields.items():
        fields[str(key)] = model_config.get(key, default)
    return fields


def apply_result_record_fields(result: dict[str, Any], fields: Mapping[str, Any]) -> dict[str, Any]:
    """Merge :func:`build_result_record_fields` output into a benchmark result in place.

    A differing measured ``dataset_name`` is kept as ``dataset_backend``. A measured
    string that spells the same scalar (``--metadata sequence_parallel_size=4``) is
    replaced by the typed value; any other field that would overwrite a different
    measured value is rejected, as :func:`annotate_dataset_result` does for
    ``result_metadata``.
    """

    def same(measured: Any, value: Any) -> bool:
        if measured == value:
            return True
        scalar = value is None or isinstance(value, (bool, int, float, str))
        return scalar and isinstance(measured, str) and measured in {str(value), json.dumps(value)}

    collisions = sorted(
        key for key, value in fields.items() if key != "dataset_name" and key in result and not same(result[key], value)
    )
    if collisions:
        raise ValueError(f"result_record cannot overwrite measured result fields {collisions}")
    if "dataset_name" in fields and "dataset_name" in result and result["dataset_name"] != fields["dataset_name"]:
        result["dataset_backend"] = result["dataset_name"]
    result.update(fields)
    return result


def run_benchmark(
    args: list[str],
    test_name: str,
    flow: Any,
    dataset_name: str,
    num_prompt: int,
    *,
    baseline_config: dict[str, Any] | None = None,
    sweep_index: int | None = None,
    random_input_len: Any | None = None,
    random_output_len: Any | None = None,
    resource_label: str | None = None,
    num_warmups: int = 2,
    benchmark_params_name: str | None = None,
    accuracy_baseline: dict[str, Any] | None = None,
    experiment_metadata: dict[str, object] | None = None,
    check_duplex_eval_exit_code: bool = True,
    result_transform: Callable[[dict[str, Any], int], dict[str, Any]] | None = None,
    record_fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one ``vllm bench serve --omni`` iteration and return parsed metrics.

    After ``vllm bench`` writes the JSON, ``result["baseline"]`` stores the
    sweep-resolved baseline (when ``baseline_config`` is provided). Hardware-nested
    maps keep every hardware bucket, but each metric is reduced to the value for
    this concurrency / request-rate step. If the benchmark exits without writing a
    result file, ``result_omni_template.json`` is used as a fallback.

    ``benchmark_params_name`` (the ``name`` field from ``benchmark_params``) is
    persisted in the result JSON and filename so multiple generation configs
    under one ``test_name`` stay distinguishable (e.g. Wan USP2 832x480 vs
    1280x720). ``record_fields`` (see :func:`build_result_record_fields`) is merged
    into the persisted record; the CLI still runs with ``dataset_name``.
    """
    started_at = datetime.now()
    current_dt = started_at.strftime("%Y%m%d-%H%M%S")
    ri = _safe_filename_token(random_input_len)
    ro = _safe_filename_token(random_output_len)
    hw = resource_label_for_filename(resource_label)
    name_token = _safe_filename_token(benchmark_params_name) if benchmark_params_name else ""
    if name_token == "na":
        name_token = ""
    name_parts = [f"result_{test_name}"]
    if hw:
        name_parts.append(hw)
    if name_token:
        name_parts.append(name_token)
    name_parts.extend(
        [
            str(dataset_name),
            str(flow),
            str(num_prompt),
            f"in{ri}",
            f"out{ro}",
            current_dt,
        ]
    )
    result_filename = "_".join(name_parts) + ".json"
    result_dir = os.environ.get("BENCHMARK_DIR", "tests/dfx/perf/results")
    result_path = os.path.join(result_dir, result_filename)
    # A failed CLI invocation must never reuse an earlier run's result.
    Path(result_path).unlink(missing_ok=True)
    if "--result-filename" in args:
        print(f"The result file will be overwritten by {result_filename}")
    command = (
        ["vllm", "bench", "serve", "--omni"]
        + args
        + [
            "--num-warmups",
            str(num_warmups),
            "--save-result",
            "--result-dir",
            result_dir,
            "--result-filename",
            result_filename,
        ]
    )
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1, universal_newlines=True
    )

    if process.stdout is None or process.stderr is None:
        raise RuntimeError("Failed to capture benchmark process output streams")

    def _forward_stream(stream) -> None:
        try:
            for line in iter(stream.readline, ""):
                print(line, end="")
        finally:
            stream.close()

    stdout_thread = threading.Thread(target=_forward_stream, args=(process.stdout,))
    stderr_thread = threading.Thread(target=_forward_stream, args=(process.stderr,))
    stdout_thread.start()
    stderr_thread.start()
    stdout_thread.join()
    stderr_thread.join()
    returncode = process.wait()

    if "--result-dir" in command:
        index = command.index("--result-dir")
        result_dir = command[index + 1]
    else:
        result_dir = "./"

    result_path = os.path.join(result_dir, result_filename)
    if not os.path.exists(result_path):
        with open(OMNI_RESULT_TEMPLATE_PATH, encoding="utf-8") as f:
            template_result: dict[str, Any] = json.load(f)
        Path(result_path).parent.mkdir(parents=True, exist_ok=True)
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(template_result, f, ensure_ascii=False, indent=2)
        print(f"Benchmark result file not generated, fallback to template: {result_path}")
        result = template_result
    else:
        with open(result_path, encoding="utf-8") as f:
            result = json.load(f)

    if baseline_config:
        # Keep every hardware bucket; resolve list metrics to this sweep step.
        result["baseline"] = resolve_baseline_for_sweep(
            baseline_config,
            sweep_index=sweep_index,
        )
    else:
        result["baseline"] = {}
    if random_input_len is not None:
        result["random_input_len"] = random_input_len
    if random_output_len is not None:
        result["random_output_len"] = random_output_len
    result["Hardware"] = hardware_json_value(resource_label)
    result["branch"] = os.environ.get("BUILDKITE_BRANCH", "")
    result["test_name"] = test_name
    if benchmark_params_name:
        result["name"] = benchmark_params_name
    if experiment_metadata is not None:
        result["experiment_metadata"] = experiment_metadata
    if result_transform is not None:
        result = result_transform(result, returncode)
    if record_fields:
        apply_result_record_fields(result, record_fields)
    # OmniInteract accuracy is published only in ``result_acc_*.json`` below;
    # its perf result must not carry a second copy. ``result`` keeps it in memory so the
    # caller's IA-QTF1 floor assertions still see it.
    persisted: Mapping[str, object] = result
    if isinstance(omniinteract_summary := result.get("omniinteract"), dict) and "accuracy" in omniinteract_summary:
        persisted = {
            **result,
            "omniinteract": {key: value for key, value in omniinteract_summary.items() if key != "accuracy"},
        }
    # Daily-Omni / Seed-TTS follow the same persist split when CI sets
    # ``ACC_BENCH_RESULT_DIR``: prefixed scores live only in ``result_acc_*.json``.
    if os.environ.get("ACC_BENCH_RESULT_DIR") and (
        dataset_name == "daily-omni" or (dataset_name == "seed-tts" and "--seed-tts-wer-eval" in args)
    ):
        from tests.e2e.accuracy.helpers import _DAILY_OMNI_METRIC_PREFIX, _SEED_TTS_METRIC_PREFIX

        prefix = _DAILY_OMNI_METRIC_PREFIX if dataset_name == "daily-omni" else _SEED_TTS_METRIC_PREFIX
        persisted = _without_prefixed_keys(persisted, prefix)
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(persisted, f, ensure_ascii=False, indent=2)
    if dataset_name in {"ovo-bench", "videomme-streaming"}:
        from tests.e2e.accuracy.long_video_qa.validation import write_accuracy_result

        accuracy_path = write_accuracy_result(
            result,
            args=args,
            num_prompts=num_prompt,
            returncode=returncode,
            test_name=test_name,
            name=benchmark_params_name,
            when=started_at,
        )
        print(f"Accuracy result saved to {accuracy_path}")
    # Evaluated scores must be published even when no quality baseline is configured.
    if dataset_name == "omni-duplex-eval" and "--duplex-eval-evaluate" in args:
        from tests.e2e.accuracy.helpers import (
            _DUPLEX_EVAL_DEFAULT_ACC_DIR,
            _acc_result_filename,
            dfx_accuracy_result_dir,
            write_dfx_accuracy_result,
        )

        # Intentional parallel of _write_omniinteract_accuracy_result: no flatten; NPU exit stays after the write.
        model_id = result.get("model_id") or _cli_argument(args, "--model")
        dataset = "omni_duplex_eval"
        accuracy_dir = dfx_accuracy_result_dir(_DUPLEX_EVAL_DEFAULT_ACC_DIR)
        accuracy_path = accuracy_dir / _acc_result_filename(str(model_id), dataset, when=started_at)
        # Persist before quality assertions, including partial or failed judging.
        duplex = result.get("omni_duplex_eval")
        accuracy = duplex.get("accuracy") if isinstance(duplex, dict) else None
        if not isinstance(accuracy, dict):
            accuracy = {"status": "failed", "error": "benchmark did not produce an accuracy result"}
        write_dfx_accuracy_result(
            accuracy_path,
            test_name=test_name,
            name=benchmark_params_name,
            model_id=str(model_id),
            dataset=dataset,
            dataset_path=_cli_argument(args, "--dataset-path", dataset_name),
            date=str(result.get("date") or current_dt),
            hardware=str(result["Hardware"]),
            baseline=accuracy_baseline or {},
            branch=str(result["branch"]),
            num_prompts=num_prompt,
            max_concurrency=_cli_int_argument(args, "--max-concurrency"),
            benchmark_exit_code=returncode,
            generation={
                "completed": result.get("completed", 0),
                "failed": result.get("failed", 0),
                **({k: v for k, v in duplex.items() if k != "accuracy"} if isinstance(duplex, dict) else {}),
            },
            accuracy=accuracy,
        )
        print(f"Accuracy result saved to {accuracy_path}")
        if check_duplex_eval_exit_code and accuracy_baseline is not None:
            from vllm_omni.platforms import current_omni_platform

            # Keep the accuracy-config CLI policy, including the NPU shutdown
            # exception, independent of publishing record-only evaluated scores.
            allowed_exit_codes = (0, -6) if current_omni_platform.is_npu() else (0,)
            assert returncode in allowed_exit_codes, f"benchmark exited with unexpected code {returncode}"
    if dataset_name == "daily-omni" or (dataset_name == "seed-tts" and "--seed-tts-wer-eval" in args):
        from tests.e2e.accuracy.helpers import (
            _DAILY_OMNI_DATASET,
            _DAILY_OMNI_DEFAULT_ACC_DIR,
            _DAILY_OMNI_METRIC_PREFIX,
            _SEED_TTS_DATASET,
            _SEED_TTS_DEFAULT_ACC_DIR,
            _SEED_TTS_METRIC_PREFIX,
        )

        chat_suite = _DAILY_OMNI_DATASET if dataset_name == "daily-omni" else _SEED_TTS_DATASET
        chat_prefix = _DAILY_OMNI_METRIC_PREFIX if dataset_name == "daily-omni" else _SEED_TTS_METRIC_PREFIX
        chat_dir = _DAILY_OMNI_DEFAULT_ACC_DIR if dataset_name == "daily-omni" else _SEED_TTS_DEFAULT_ACC_DIR
        _write_chat_accuracy_result(
            result,
            args=args,
            test_name=test_name,
            dataset_name=dataset_name,
            suite=chat_suite,
            metric_prefix=chat_prefix,
            default_acc_dir=chat_dir,
            num_prompt=num_prompt,
            returncode=returncode,
            started_at=started_at,
            current_dt=current_dt,
            benchmark_params_name=benchmark_params_name,
            accuracy_baseline=accuracy_baseline,
        )
    if dataset_name == "omniinteract" and "--omniinteract-evaluate" in args:
        _write_omniinteract_accuracy_result(
            result,
            args=args,
            test_name=test_name,
            dataset_name=dataset_name,
            num_prompt=num_prompt,
            returncode=returncode,
            started_at=started_at,
            current_dt=current_dt,
            benchmark_params_name=benchmark_params_name,
            accuracy_baseline=accuracy_baseline,
        )
    return result


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register shared CLI options for DFX benchmark suites."""
    parser.addoption(
        "--test-config-file",
        action="store",
        default=None,
        help=("Path to benchmark config JSON. Example: --test-config-file tests/dfx/perf/tests/test_tts.json"),
    )
    parser.addoption(
        "--require-duplex-eval-score-floors",
        action="store_true",
        default=False,
        help="Fail Omni-DuplexEval accuracy cases without score floors for the runtime hardware (default: off).",
    )
    parser.addoption(
        "--assert-baseline",
        action="store_true",
        default=False,
        help=(
            "Fail a perf case when a metric is more than 10% worse than the baseline for this hardware. "
            "Throughput and QPS fail when they fall below 90% of the baseline. "
            "Latency, memory, and real-time factor fail when they rise above 110% of the baseline. "
            "A benchmark_params entry may set baseline_tolerance to replace the default 10% for that entry, "
            "with 0 for explicit limits that already include their margin. "
            "Missing or unmatched hardware logs a warning and skips baseline validation (default: off)."
        ),
    )
    parser.addoption(
        "--require-baseline",
        action="store_true",
        default=False,
        help=(
            "Enforce the same 10% performance tolerance as --assert-baseline, "
            "including any per-entry baseline_tolerance (default 10%, 0 for explicit limits), "
            "and fail when the runtime hardware has no matching baseline (default: off)."
        ),
    )

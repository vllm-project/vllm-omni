# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import math
import os
import statistics
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple, TypeGuard

import pytest

from tests.dfx.conftest import (
    BASELINE_REGRESSION_TOLERANCE,
    BENCHMARK_RESULT_PATH_KEY,
    PerformanceBaselineRegressionError,
    annotate_dataset_result,
    apply_result_record_fields,
    build_result_record_fields,
    assert_baseline_within_tolerance,
    create_paired_benchmark_pytest_params,
    create_paired_omni_benchmark_pytest_params,
    create_test_parameter_mapping,
    get_benchmark_params_for_server,
    get_runtime_resource_label,
    is_diffusion_perf_config,
    load_benchmark_configs,
    prepare_dataset_benchmark,
    resolve_pytest_marks,
    run_benchmark,
)
from tests.dfx.perf.scripts.sglang_omni_server import SGLANG_SERVER_TYPES, SglangOmniServer, sglang_server_entries

# Optional JSON field ``mark`` is applied as pytest marks via
# ``create_paired_omni_benchmark_pytest_params`` (e.g. ``"mark": [{"hardware_marks":
# {"res": {"cuda": "H100"}, "num_cards": 2}}, "full_model", "omni"]``).


os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"


def _get_config_file_from_argv() -> str | None:
    """Read ``--test-config-file`` from ``sys.argv`` at import time so parametrization can use it."""
    import sys

    for i, arg in enumerate(sys.argv):
        if arg == "--test-config-file" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if arg.startswith("--test-config-file="):
            return arg.split("=", 1)[1]
    return None


_PERF_TESTS_DIR = Path(__file__).resolve().parent.parent / "tests"

CONFIG_FILE_PATH = _get_config_file_from_argv()
if CONFIG_FILE_PATH is None:
    _all_configs = load_benchmark_configs(config_dir=_PERF_TESTS_DIR)
    BENCHMARK_CONFIGS = [
        cfg
        for cfg in _all_configs
        if not is_diffusion_perf_config(cfg) and cfg.get("server_type", "vllm-omni") == "vllm-omni"
    ]
    print(
        f"No --test-config-file: loaded {len(BENCHMARK_CONFIGS)} omni/tts/generation case(s) from "
        f"{_PERF_TESTS_DIR}/*.json (skipped {len(_all_configs) - len(BENCHMARK_CONFIGS)} diffusion/other backends; "
        f"use -m to filter, e.g. -m tts; select SGLang-Omni with --test-config-file)"
    )
else:
    _loaded = load_benchmark_configs(CONFIG_FILE_PATH)
    BENCHMARK_CONFIGS = [cfg for cfg in _loaded if not is_diffusion_perf_config(cfg)]
    skipped = len(_loaded) - len(BENCHMARK_CONFIGS)
    if skipped:
        print(
            f"--test-config-file: loaded {len(BENCHMARK_CONFIGS)} omni/tts/generation case(s); "
            f"skipped {skipped} remaining diffusion case(s) (chat completions / custom jsonl)"
        )

DEPLOY_CONFIGS_DIR = Path(__file__).resolve().parents[4] / "vllm_omni" / "deploy"
server_to_benchmark_mapping = create_test_parameter_mapping(BENCHMARK_CONFIGS)
_server_types = {config.get("server_type", "vllm-omni") for config in BENCHMARK_CONFIGS}
if len(_server_types) > 1:
    raise ValueError(f"A benchmark config file must use one server type, got: {sorted(_server_types)}")
SERVER_TYPE = next(iter(_server_types), "vllm-omni")
if SERVER_TYPE in SGLANG_SERVER_TYPES:
    _server_entries = sglang_server_entries(BENCHMARK_CONFIGS)
    paired_benchmark_params = create_paired_benchmark_pytest_params(
        _server_entries,
        {name: get_benchmark_params_for_server(name, server_to_benchmark_mapping) for _, name in _server_entries},
        {config["test_name"]: resolve_pytest_marks(config.get("mark")) for config in BENCHMARK_CONFIGS},
    )
else:
    paired_benchmark_params = create_paired_omni_benchmark_pytest_params(BENCHMARK_CONFIGS, DEPLOY_CONFIGS_DIR)

_omni_server_lock = threading.Lock()


class _SingleActiveContext:
    """Reuse one active context while its configuration key is unchanged."""

    def __init__(self) -> None:
        self._key: Any = None
        self._stack: ExitStack | None = None
        self._value: Any = None

    def acquire(self, key: Any, factory: Callable[[], AbstractContextManager[Any]]) -> Any:
        if self._stack is not None and key == self._key:
            return self._value

        self.close()
        stack = ExitStack()
        value = stack.enter_context(factory())
        self._key = key
        self._stack = stack
        self._value = value
        return value

    def close(self) -> None:
        stack = self._stack
        self._key = None
        self._stack = None
        self._value = None
        if stack is not None:
            stack.close()


def _config_for_test(test_name: str) -> dict[str, object] | None:
    for config in BENCHMARK_CONFIGS:
        if isinstance(config, dict) and config.get("test_name") == test_name:
            return config
    return None


def _judge_server_params_for_test(test_name: str) -> dict[str, object] | None:
    config = _config_for_test(test_name)
    if config is None:
        return None
    raw = config.get("judge_server_params")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise TypeError(f"judge_server_params for {test_name} must be an object")
    return raw


def _resolve_judge_visible_devices(configured: object, device_env: str) -> str:
    """Map a judge card index onto the process-visible device list.

    ``device_index`` is an index into the platform visibility environment:
    ``1`` with ``CUDA_VISIBLE_DEVICES=2,3`` selects physical GPU 3. Without the env it
    is used as a raw device list.
    """
    if not isinstance(configured, str) or not configured:
        raise ValueError("judge_server_params.device_index must be a non-empty string")
    parent = os.environ.get(device_env)
    if parent is None or not parent.strip():
        return configured
    visible = [part.strip() for part in parent.split(",") if part.strip()]
    if configured.isdigit():
        index = int(configured)
        if index < 0 or index >= len(visible):
            raise ValueError(f"judge_server_params.device_index={configured!r} is outside {device_env}={parent!r}")
        return visible[index]
    return configured


@contextmanager
def _start_judge_server(judge_params: dict[str, object]):
    from tests.helpers.runtime import OmniServer
    from vllm_omni.platforms import current_omni_platform

    model = judge_params.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("judge_server_params.model must be a non-empty string")
    extra = judge_params.get("extra_cli_args") or ()
    if not isinstance(extra, list | tuple):
        raise TypeError("judge_server_params.extra_cli_args must be a list")
    device_env = current_omni_platform.device_control_env_var
    # Existing CUDA-only configurations retain their device selection.
    device_index = judge_params.get("device_index", judge_params.get("cuda_visible_devices", "1"))
    visible = _resolve_judge_visible_devices(device_index, device_env)
    print(f"Starting benchmark judge with model: {model} on {device_env}={visible}")
    with OmniServer(
        model,
        [str(item) for item in extra],
        use_omni=bool(judge_params.get("use_omni", False)),
        env_dict={device_env: visible},
        # The primary model is alive on another visible device. Its outer
        # OmniServer owns the final device-memory wait after both servers exit.
        wait_for_device_memory=False,
        defer_stderr=True,
    ) as judge:
        print(f"Benchmark judge started on {judge.host}:{judge.port}")
        yield judge
        print("Benchmark judge stopping...")
    print("Benchmark judge stopped")


# OmniServer defaults for flags not already present in JSON ``serve_args`` /
# ``extra_cli_args``. Add new (flag, value) pairs here rather than special-casing.
_OMNI_DEFAULT_SERVER_ARGS: tuple[tuple[str, str], ...] = (
    ("--stage-init-timeout", "600"),
    ("--init-timeout", "900"),
)


def _cli_flag_names(cli_args: tuple[str, ...] | list[str]) -> set[str]:
    """Return long-option names present in a flat CLI argv list."""
    names: set[str] = set()
    for item in cli_args:
        token = str(item)
        if not token.startswith("--"):
            continue
        names.add(token.split("=", 1)[0])
    return names


def _merge_omni_default_server_args(
    extra_cli_args: tuple[str, ...] | list[str],
    *,
    use_omni: bool,
    defaults: tuple[tuple[str, str], ...] = _OMNI_DEFAULT_SERVER_ARGS,
) -> list[str]:
    """Fill Omni defaults for flags not already set in JSON-derived CLI args.

    JSON ``serve_args`` / ``extra_cli_args`` win; only missing flags are appended.
    """
    if not use_omni:
        return []
    present = _cli_flag_names(extra_cli_args)
    args: list[str] = []
    for flag, value in defaults:
        if flag not in present:
            args += [flag, value]
    return args


def _omni_server_env() -> dict[str, str]:
    """Writable video/image storage for ``/v1/videos`` and related generation APIs."""
    result_dir = Path(os.environ.get("BENCHMARK_DIR", "tests/dfx/perf/results"))
    storage_path = Path(os.environ.get("VLLM_OMNI_STORAGE_PATH", str(result_dir / "storage")))
    storage_path.mkdir(parents=True, exist_ok=True)
    return {"VLLM_OMNI_STORAGE_PATH": str(storage_path)}


def _cli_flag_value(args: tuple[str, ...] | list[str], flag: str) -> str | None:
    # Match argparse when extra_cli_args overrides a serve_args default.
    for index in range(len(args) - 1, -1, -1):
        arg = args[index]
        if arg == flag and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith(f"{flag}="):
            return arg.split("=", 1)[1]
    return None


def _resolve_offline_model(model: str, revision: str | None = None) -> str:
    """Resolve HF ids / MiniMax env overrides the same way as the diffusion runner."""
    import huggingface_hub

    from vllm_omni.transformers_utils.repo_utils import hf_api

    if not model or os.path.isdir(model):
        return model

    model_env_overrides = {
        "MiniMaxAI/MiniMax-H3": "VLLM_TEST_MINIMAX_H3_MODEL",
        "MiniMaxAI/MiniMax-H3/FL2VA": "VLLM_TEST_MINIMAX_H3_FL2VA_MODEL",
        "MiniMaxAI/MiniMax-H3/Ref2VA": "VLLM_TEST_MINIMAX_H3_REF2VA_MODEL",
    }
    env_name = model_env_overrides.get(model)
    if env_name:
        env_model = os.environ.get(env_name)
        if env_model:
            return env_model

    parts = model.split("/")
    if len(parts) >= 3:
        repo_id = "/".join(parts[:2])
        subfolder = "/".join(parts[2:])
        snapshot_root = hf_api().snapshot_download(
            repo_id,
            allow_patterns=[f"{subfolder}/**"],
            local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
        )
        return str(Path(snapshot_root) / subfolder)

    if not huggingface_hub.constants.HF_HUB_OFFLINE:
        return model
    # A pinned download (``hf download --revision <sha>``) caches no refs/main.
    return hf_api().snapshot_download(model, revision=revision, local_files_only=True)


@contextmanager
def _start_omni_server(server_param):
    from tests.helpers.runtime import OmniServer

    test_name, model, stage_config_path, stage_overrides, extra_cli_args, use_omni = server_param
    extra = tuple(extra_cli_args or ())
    server_args: list[str] = _merge_omni_default_server_args(extra, use_omni=use_omni)
    # --deploy-config and --stage-overrides compose at the CLI (see vllm_omni/entrypoints/utils.py):
    # deploy-config sets the base; stage-overrides are applied on top. Both can be set.
    if stage_config_path:
        server_args = ["--deploy-config", stage_config_path] + server_args
    if stage_overrides:
        server_args = ["--stage-overrides", stage_overrides] + server_args
    if extra:
        server_args = list(extra) + server_args
    if use_omni:
        _preflight_server_vad(test_name, server_args)
    model = _resolve_offline_model(model, revision=_cli_flag_value(extra, "--revision"))
    print(f"Starting OmniServer with test: {test_name}, model: {model}")
    judge_params = _judge_server_params_for_test(test_name)
    with OmniServer(
        model,
        server_args,
        use_omni=use_omni,
        env_dict=_omni_server_env(),
        defer_stderr=True,
    ) as server:
        server.test_name = test_name
        server.judge_base_url = None
        print("OmniServer started successfully")
        if judge_params is None:
            yield server
        else:
            with _start_judge_server(judge_params) as judge:
                server.judge_base_url = f"http://{judge.host}:{judge.port}"
                yield server
        print("OmniServer stopping...")

    print("OmniServer stopped")


def _preflight_server_vad(test_name: str, server_args: list[str]) -> None:
    """Validate a required local VAD backend before allocating model GPUs."""
    config = _config_for_test(test_name)
    if config is None:
        return
    benchmark_params = config.get("benchmark_params") or []
    if not isinstance(benchmark_params, list):
        raise TypeError(f"benchmark_params for {test_name} must be a list")
    if not any(
        isinstance(params, dict)
        and params.get("enabled", True)
        and (
            params.get("duplex_eval_turn_detection") == "server_vad"
            or params.get("omniinteract_turn_detection") == "server_vad"
        )
        for params in benchmark_params
    ):
        return

    from vllm_omni.config.stage_config import resolve_deploy_yaml
    from vllm_omni.engine.duplex.vad import SileroVADBackendProvider

    model_path = None
    if deploy_path := _cli_flag_value(server_args, "--deploy-config"):
        model_path = (resolve_deploy_yaml(deploy_path).get("duplex_session") or {}).get("server_vad_model_path")
    print(f"Checking server_vad before model startup: {model_path or 'local cache / silero-vad package'}", flush=True)
    backend = SileroVADBackendProvider(model_path=model_path).get()
    print(f"server_vad preflight passed: {type(backend).__name__}", flush=True)


@pytest.fixture(scope="module")
def omni_server_context():
    """Start vLLM-Omni server as a subprocess with actual model weights.
    Reuse it for adjacent benchmark cases with the same server configuration.
    Multi-stage initialization can take 10-20+ minutes.
    """
    with _omni_server_lock:
        active_context = _SingleActiveContext()
        try:
            yield active_context
        finally:
            active_context.close()


@contextmanager
def _start_sglang_server(server_config: dict[str, Any]):
    judge_params = _judge_server_params_for_test(server_config["test_name"])
    with SglangOmniServer(server_config) as server:
        if judge_params is None:
            yield server
        else:
            with _start_judge_server(judge_params) as judge:
                server.judge_base_url = f"http://{judge.host}:{judge.port}"
                yield server


@pytest.fixture
def omni_server(request, omni_server_context):
    if SERVER_TYPE in SGLANG_SERVER_TYPES:
        key = json.dumps(request.param, sort_keys=True)
        return omni_server_context.acquire(key, lambda: _start_sglang_server(request.param))
    return omni_server_context.acquire(request.param, lambda: _start_omni_server(request.param))


@pytest.fixture
def benchmark_params(request):
    """Benchmark parameters fixture; paired with ``omni_server`` via parametrization."""
    test_name, param_index = request.param

    all_params = get_benchmark_params_for_server(test_name, server_to_benchmark_mapping)

    if not all_params:
        raise ValueError(f"No benchmark parameters found for test: {test_name}")

    if param_index >= len(all_params):
        raise ValueError(f"No benchmark parameters found for index {param_index} in test: {test_name}")

    current = param_index + 1
    total = len(all_params)
    print(f"\n  Running benchmark {current}/{total} for {test_name}")

    params = dict(all_params[param_index])
    with ExitStack() as stack:
        params = prepare_dataset_benchmark(params, stack)
        if params.get("duplex_eval_accuracy_config"):
            # The judge reads these files during evaluation. Keep the temporary
            # directory under the configured root, within its allowed media path.
            response_root = params.get("duplex_eval_response_root", "omni-duplex-eval-output")
            if not isinstance(response_root, str):
                raise ValueError("duplex_eval_response_root must be a string")
            root = Path(response_root).expanduser().resolve()
            root.mkdir(parents=True, exist_ok=True)
            params["duplex_eval_response_root"] = stack.enter_context(TemporaryDirectory(prefix="tmp-", dir=root))
        yield {"test_name": test_name, "params": params}


def _resolve_num_warmups(params: dict[str, Any], *, default: int, sweep_index: int = 0, sweep_size: int = 1) -> int:
    value = params.get("num_warmups")
    if value is None:
        return default
    values = value if isinstance(value, list) else [value]
    if isinstance(value, list) and len(values) != sweep_size:
        raise ValueError("num_warmups must contain one value per sweep point")
    if any(not isinstance(item, int) or isinstance(item, bool) or item < 0 for item in values):
        raise ValueError("num_warmups must be a non-negative integer or a list of them")
    return values[sweep_index] if isinstance(value, list) else value


def _assert_fixed_stage_workloads(result: dict[str, Any], params: dict[str, Any], num_prompts: int) -> None:
    """Reject successful responses that did less work than a fixed-length benchmark requested."""
    extra_body = params.get("extra_body") or params.get("extra-body") or {}
    fixed_lengths = {
        str(stage): sampling["max_tokens"]
        for stage, sampling in enumerate(extra_body.get("sampling_params_list", []))
        if isinstance(sampling, dict)
        and isinstance(sampling.get("max_tokens"), int)
        and sampling["max_tokens"] > 0
        and sampling.get("min_tokens") == sampling["max_tokens"]
    }
    if not fixed_lengths:
        return

    snapshots = result.get("request_stage_metrics")
    assert isinstance(snapshots, list) and len(snapshots) == num_prompts, (
        "Fixed stage workload: missing per-request stage metrics"
    )
    for request_index, snapshot in enumerate(snapshots):
        for stage, expected in fixed_lengths.items():
            metrics = snapshot.get(stage) if isinstance(snapshot, dict) else None
            actual = metrics.get("num_tokens_out") if isinstance(metrics, dict) else None
            assert actual == expected, (
                f"Fixed stage workload: request {request_index}, stage {stage}: "
                f"expected {expected} output tokens, got {actual!r}"
            )
    stages = ", ".join(f"stage {stage}={expected}" for stage, expected in fixed_lengths.items())
    print(f"Fixed stage workload OK: {num_prompts} requests, num_tokens_out {stages}")


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _selected_percentile_metrics(params: Mapping[str, object]) -> set[str]:
    raw = params.get("percentile-metrics") or params.get("percentile_metrics") or ""
    if not isinstance(raw, str):
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


def _assert_chat_accuracy(result: Mapping[str, object], params: Mapping[str, object]) -> None:
    min_accuracy = params.get(_MIN_DAILY_OMNI_ACCURACY)
    if min_accuracy is not None:
        from tests.e2e.accuracy.helpers import validate_daily_omni

        assert _is_finite_number(min_accuracy), "min_daily_omni_accuracy must be a finite number"
        errs = validate_daily_omni(dict(result), min_accuracy=float(min_accuracy))
        assert not errs, "; ".join(errs)
    if not params.get(_SEED_TTS_WER_EVAL):
        return
    from tests.e2e.accuracy.helpers import validate_seed_tts

    max_wer = params.get(_MAX_SEED_TTS_MEAN_WER)
    min_sim = params.get(_MIN_SEED_TTS_MEAN_SIM)
    min_utmos = params.get(_MIN_SEED_TTS_MEAN_UTMOS)
    for label, value in (
        (_MAX_SEED_TTS_MEAN_WER, max_wer),
        (_MIN_SEED_TTS_MEAN_SIM, min_sim),
        (_MIN_SEED_TTS_MEAN_UTMOS, min_utmos),
    ):
        if value is not None:
            assert _is_finite_number(value), f"{label} must be a finite number"
    errs = validate_seed_tts(
        dict(result),
        max_mean_wer=float(max_wer) if _is_finite_number(max_wer) else None,
        min_mean_sim=float(min_sim) if _is_finite_number(min_sim) else None,
        min_mean_utmos=float(min_utmos) if _is_finite_number(min_utmos) else None,
    )
    assert not errs, "; ".join(errs)


_OMNIINTERACT_AGGREGATE_MIN_IA_QTF1 = "omniinteract_aggregate_min_ia_qtf1"
_OMNIINTERACT_AGGREGATE_SUBSETS = "omniinteract_aggregate_subsets"
_OMNIINTERACT_AGGREGATE_GROUP = "omniinteract_aggregate_group"
_OMNIINTERACT_PERSIST_ARTIFACTS = "omniinteract_persist_artifacts"
_OMNIINTERACT_MIN_EVALUATED_CASES = 1
_MIN_DAILY_OMNI_ACCURACY = "min_daily_omni_accuracy"
_MAX_SEED_TTS_MEAN_WER = "max_seed_tts_mean_wer"
_MIN_SEED_TTS_MEAN_SIM = "min_seed_tts_mean_sim"
_MIN_SEED_TTS_MEAN_UTMOS = "min_seed_tts_mean_utmos"
_SEED_TTS_WER_EVAL = "seed_tts_wer_eval"


class _OmniInteractSubsetCounts(NamedTuple):
    tp: float
    fp: float
    fn: float
    num_prompts: int
    completed: int
    failed: int


class _OmniInteractPooledAggregate(NamedTuple):
    tp: float
    fp: float
    fn: float
    ia_qtf1: float
    num_prompts: int
    completed: int
    failed: int


_OMNIINTERACT_AGGREGATE_COUNTS: dict[tuple[str, str], _OmniInteractSubsetCounts] = {}


def _reset_omniinteract_aggregate_counts() -> None:
    _OMNIINTERACT_AGGREGATE_COUNTS.clear()


def _ia_qtf1_from_counts(tp: float, fp: float, fn: float) -> float:
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    return (2.0 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0


def _assert_subset_evaluated(accuracy: dict[str, object]) -> None:
    """Reject a subset whose clipped or cancelled cases left nothing to score.

    Individual ineligible cases may be skipped. A subset with fewer than
    ``_OMNIINTERACT_MIN_EVALUATED_CASES`` evaluated cases must not pass, or its
    zero TP/FP/FN would be pooled as a successful accuracy result.
    """

    evaluated = accuracy.get("evaluated")
    if not isinstance(evaluated, int) or isinstance(evaluated, bool):
        raise AssertionError("OmniInteract accuracy evaluated count is missing")
    if evaluated < _OMNIINTERACT_MIN_EVALUATED_CASES:
        raise AssertionError(
            f"OmniInteract subset evaluated {evaluated} cases (skipped={accuracy.get('skipped')}); "
            f"at least {_OMNIINTERACT_MIN_EVALUATED_CASES} evaluated case is required"
        )


def _finite_accuracy_count(value: object, name: str) -> float:
    assert _is_finite_number(value), f"OmniInteract accuracy summary {name} is missing"
    return float(value)


def _aggregate_accuracy_params_for_test(test_name: str) -> dict[str, object]:
    config = _config_for_test(test_name)
    if config is None:
        return {}
    min_ia_qtf1 = config.get(_OMNIINTERACT_AGGREGATE_MIN_IA_QTF1)
    if min_ia_qtf1 is None:
        return {}
    if not _is_finite_number(min_ia_qtf1):
        raise ValueError("omniinteract_aggregate_min_ia_qtf1 must be a finite number")
    subsets: list[str] = []
    raw_params = config.get("benchmark_params") or []
    if not isinstance(raw_params, list):
        raise TypeError(f"benchmark_params for {test_name} must be a list")
    for item in raw_params:
        if not isinstance(item, dict) or not item.get("omniinteract_evaluate"):
            continue
        subset = item.get("omniinteract_subsets")
        if not isinstance(subset, str) or not subset:
            raise ValueError("omniinteract_aggregate_min_ia_qtf1 requires omniinteract_subsets on each evaluated case")
        subsets.append(subset)
    if not subsets:
        raise ValueError("omniinteract_aggregate_min_ia_qtf1 requires at least one evaluated OmniInteract subset")
    if len(set(subsets)) != len(subsets):
        raise ValueError("omniinteract_aggregate_subsets must not contain duplicates")
    return {
        _OMNIINTERACT_AGGREGATE_MIN_IA_QTF1: float(min_ia_qtf1),
        _OMNIINTERACT_AGGREGATE_SUBSETS: subsets,
        _OMNIINTERACT_AGGREGATE_GROUP: test_name,
    }


def _request_count(value: object, fallback: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return fallback


def _maybe_assert_aggregate_ia_qtf1(
    params: dict[str, object],
    acc_summary: dict[str, object],
    result: Mapping[str, object],
    num_prompt: int,
) -> None:
    min_ia_qtf1 = params.get(_OMNIINTERACT_AGGREGATE_MIN_IA_QTF1)
    if min_ia_qtf1 is None:
        return
    assert _is_finite_number(min_ia_qtf1), "omniinteract_aggregate_min_ia_qtf1 must be a finite number"
    subsets = params.get(_OMNIINTERACT_AGGREGATE_SUBSETS)
    if not isinstance(subsets, list | tuple) or not subsets:
        raise ValueError("omniinteract_aggregate_min_ia_qtf1 requires omniinteract_aggregate_subsets")
    if len(set(subsets)) != len(subsets):
        raise ValueError("omniinteract_aggregate_subsets must not contain duplicates")
    if not all(isinstance(item, str) and item for item in subsets):
        raise ValueError("omniinteract_aggregate_subsets must be non-empty strings")
    subset = params.get("omniinteract_subsets")
    if not isinstance(subset, str) or not subset:
        raise ValueError("omniinteract_aggregate_min_ia_qtf1 requires omniinteract_subsets")
    if subset not in subsets:
        raise ValueError(f"omniinteract_subsets {subset!r} is not in omniinteract_aggregate_subsets")
    group = params.get(_OMNIINTERACT_AGGREGATE_GROUP)
    if not isinstance(group, str) or not group:
        raise ValueError("omniinteract_aggregate_min_ia_qtf1 requires omniinteract_aggregate_group")
    tp = _finite_accuracy_count(acc_summary.get("Global_TP"), "Global_TP")
    fp = _finite_accuracy_count(acc_summary.get("Global_FP"), "Global_FP")
    fn = _finite_accuracy_count(acc_summary.get("Global_FN"), "Global_FN")
    _OMNIINTERACT_AGGREGATE_COUNTS[(group, subset)] = _OmniInteractSubsetCounts(
        tp,
        fp,
        fn,
        num_prompt,
        _request_count(result.get("completed"), num_prompt),
        _request_count(result.get("failed"), 0),
    )
    pooled = _pooled_omniinteract_aggregate(params)
    if pooled is None:
        return
    print(
        f"OmniInteract aggregate All Global IA-QTF1: {pooled.ia_qtf1:.6f} "
        f"(TP={pooled.tp:.6f} / FP={pooled.fp:.6f} / FN={pooled.fn:.6f})"
    )
    assert pooled.ia_qtf1 >= float(min_ia_qtf1), (
        f"OmniInteract aggregate All Global IA-QTF1 {pooled.ia_qtf1} is below {min_ia_qtf1}"
    )


def _pooled_omniinteract_aggregate(params: Mapping[str, object]) -> _OmniInteractPooledAggregate | None:
    subsets = params.get(_OMNIINTERACT_AGGREGATE_SUBSETS)
    group = params.get(_OMNIINTERACT_AGGREGATE_GROUP)
    if not isinstance(subsets, list | tuple) or not subsets or not isinstance(group, str) or not group:
        return None
    recorded = [_OMNIINTERACT_AGGREGATE_COUNTS.get((group, name)) for name in subsets]
    if any(counts is None for counts in recorded):
        return None
    present = [counts for counts in recorded if counts is not None]
    total_tp = sum(counts.tp for counts in present)
    total_fp = sum(counts.fp for counts in present)
    total_fn = sum(counts.fn for counts in present)
    return _OmniInteractPooledAggregate(
        total_tp,
        total_fp,
        total_fn,
        _ia_qtf1_from_counts(total_tp, total_fp, total_fn),
        sum(counts.num_prompts for counts in present),
        sum(counts.completed for counts in present),
        sum(counts.failed for counts in present),
    )


def _omniinteract_accuracy_baseline(params: Mapping[str, object], test_name: str) -> dict[str, object]:
    baseline: dict[str, object] = {}
    min_ia_qtf1 = params.get("omniinteract_min_ia_qtf1")
    if min_ia_qtf1 is not None:
        baseline["omniinteract_min_ia_qtf1"] = min_ia_qtf1
    aggregate = _aggregate_accuracy_params_for_test(test_name)
    aggregate_floor = aggregate.get(_OMNIINTERACT_AGGREGATE_MIN_IA_QTF1)
    if aggregate_floor is not None:
        baseline[_OMNIINTERACT_AGGREGATE_MIN_IA_QTF1] = aggregate_floor
    return baseline


def _maybe_write_omniinteract_aggregate_accuracy_result(
    result: Mapping[str, object],
    params: Mapping[str, object],
) -> Path | None:
    if not params.get("omniinteract_evaluate"):
        return None
    pooled = _pooled_omniinteract_aggregate(params)
    if pooled is None:
        return None
    from tests.e2e.accuracy.helpers import (
        _OMNIINTERACT_AGGREGATE_SUITE,
        _OMNIINTERACT_DATASET,
        _acc_result_filename,
        omniinteract_accuracy_result_dir,
        write_dfx_accuracy_result,
    )

    model_id = result.get("model_id") or "model"
    when = datetime.now()
    accuracy_path = omniinteract_accuracy_result_dir() / _acc_result_filename(
        str(model_id),
        _OMNIINTERACT_AGGREGATE_SUITE,
        when=when,
    )
    subsets = params.get(_OMNIINTERACT_AGGREGATE_SUBSETS)
    max_concurrency = result.get("max_concurrency")
    min_ia_qtf1 = params.get(_OMNIINTERACT_AGGREGATE_MIN_IA_QTF1)
    passed = not _is_finite_number(min_ia_qtf1) or pooled.ia_qtf1 >= float(min_ia_qtf1)
    write_dfx_accuracy_result(
        accuracy_path,
        test_name=str(result.get("test_name") or params.get(_OMNIINTERACT_AGGREGATE_GROUP) or ""),
        name="aggregate",
        model_id=str(model_id),
        dataset=_OMNIINTERACT_DATASET,
        dataset_path=str(params.get("dataset_path") or _OMNIINTERACT_DATASET),
        date=str(result.get("date") or when.strftime("%Y%m%d-%H%M%S")),
        hardware=str(result.get("Hardware") or ""),
        baseline={
            key: value
            for key, value in (
                ("omniinteract_min_ia_qtf1", params.get("omniinteract_min_ia_qtf1")),
                (_OMNIINTERACT_AGGREGATE_MIN_IA_QTF1, min_ia_qtf1),
            )
            if value is not None
        },
        branch=str(result.get("branch") or os.environ.get("BUILDKITE_BRANCH", "")),
        num_prompts=pooled.num_prompts,
        max_concurrency=max_concurrency if isinstance(max_concurrency, int) else None,
        benchmark_exit_code=0 if passed else 1,
        generation={
            "completed": pooled.completed,
            "failed": pooled.failed,
            "subsets": list(subsets) if isinstance(subsets, list | tuple) else [],
        },
        accuracy={
            "status": "ok" if passed else "failed",
            "IA_QTF1": pooled.ia_qtf1,
            "Global_TP": pooled.tp,
            "Global_FP": pooled.fp,
            "Global_FN": pooled.fn,
        },
    )
    print(f"Accuracy result saved to {accuracy_path}")
    return accuracy_path


def _pr_correction_accuracy_baseline(params: dict, hardware: str | None) -> dict | None:
    floor = params.get("duplex_eval_min_pr_mean_all_success", {}).get(hardware)
    if floor is None:
        return None
    if not _is_finite_number(floor) or not 0 < floor <= 1:
        raise ValueError(f"Invalid PR correction score floor for {hardware}: {floor!r}")
    return {"min_pr_mean_all_success": floor}


def _is_minicpmo_duplex_eval(result: dict, params: dict) -> bool:
    """True for MiniCPM-o Omni-DuplexEval nightly (native duplex).

    That path may finish a session with audio and an empty transcript, or
    text without PCM. Run-level ``required_duplex_metrics`` still require
    some client TTFT/TTFP samples for the batch.
    """
    blob = " ".join(
        str(value)
        for value in (
            result.get("test_name"),
            result.get("model_id"),
            params.get("test_name"),
            params.get("model"),
        )
        if value
    ).lower()
    compact = blob.replace("_", "-")
    return "minicpm-o" in compact or "minicpmo" in compact.replace("-", "")


def _assert_duplex_eval_result(result: dict, params: dict, num_prompt: int) -> None:
    summary = result["omni_duplex_eval"]
    sessions = result.get("duplex_session_metrics")
    assert isinstance(sessions, list) and len(sessions) == num_prompt, "Omni-DuplexEval session metrics are missing"
    if path := params.get("duplex_eval_accuracy_config"):
        from tests.e2e.accuracy.omni_duplex_eval.validation import (
            assert_accuracy_result,
            load_accuracy_config,
            select_duplex_eval_baseline,
        )

        # The accuracy suite scores collected output, including silence and
        # close-boundary responses. Preserve its eligibility policy; missing
        # client measurements and unfinished counts remain visible in artifacts.
        config = load_accuracy_config(path, params)
        selected = select_duplex_eval_baseline(
            config, result.get("Hardware"), required=params.get("duplex_eval_require_score_floors", False)
        )
        assert_accuracy_result(
            result,
            {**config, "baseline": selected},
            enforce_score_floors=bool(selected),
        )
        # Allow individual silent sessions, but fail a batch-wide audio outage
        # even when the text-only RTD/PR judge accepts the responses.
        audio_metrics = (session.get("client_ttfp_ms", {}) for session in sessions)
        assert any(metric.get("count", 0) > 0 and _is_finite_number(metric.get("mean")) for metric in audio_metrics), (
            "Omni-DuplexEval accuracy run has no measured client audio"
        )
        return
    assert summary.get("published_with_unfinished_responses") == 0, "Omni-DuplexEval responses are unfinished"
    if not _is_minicpmo_duplex_eval(result, params):
        for session in sessions:
            for name in ("client_ttft_ms", "client_ttfp_ms"):
                metric = session.get(name, {})
                assert metric.get("count", 0) > 0 and _is_finite_number(metric.get("mean")), (
                    f"Omni-DuplexEval session has no measured {name}"
                )
    if params.get("duplex_eval_evaluate"):
        accuracy = summary.get("accuracy")
        assert isinstance(accuracy, dict), "Omni-DuplexEval accuracy is missing"
        assert accuracy.get("status") == "completed", "Omni-DuplexEval accuracy did not complete"
        assert all(
            isinstance(accuracy.get(field), int) and not isinstance(accuracy[field], bool)
            for field in ("total", "evaluated", "failed", "skipped")
        ), "Omni-DuplexEval accuracy coverage is incomplete"
        assert (accuracy.get("total"), accuracy.get("evaluated"), accuracy.get("failed"), accuracy.get("skipped")) == (
            num_prompt,
            num_prompt,
            0,
            0,
        ), "Omni-DuplexEval accuracy coverage is incomplete"
        if params.get("duplex_eval_split") == "PR_correction":
            scores = accuracy.get("pr")
            assert isinstance(scores, dict) and scores.get("samples") == num_prompt, (
                "Omni-DuplexEval correction scores are incomplete"
            )
            score = scores.get("mean_all_success")
            assert _is_finite_number(score) and 0 <= score <= 1, "Omni-DuplexEval correction score is invalid"
            if baseline := _pr_correction_accuracy_baseline(params, result.get("Hardware")):
                minimum = baseline["min_pr_mean_all_success"]
                assert score >= minimum, f"PR correction mean_all_success {score} is below {minimum}"


def assert_result(
    result,
    params,
    num_prompt,
    *,
    check_baseline: bool = False,
    require_baseline: bool = False,
    baseline_tolerance: float = BASELINE_REGRESSION_TOLERANCE,
) -> None:
    if result["completed"] != num_prompt:
        first_error = next((error for error in result.get("errors", []) if error), "No per-request error recorded")
        raise AssertionError(
            f"Request failures exist: {result['completed']}/{num_prompt} completed. First request error: {first_error}"
        )
    if params.get("result_validation") is not None:
        errors = result.get("validation_errors")
        assert isinstance(errors, list), "Dataset validation diagnostics are missing"
        assert not errors, "\n".join(errors)
    if params.get("dataset_name") == "realtime-video":
        video = result.get("realtime_video")
        assert isinstance(video, dict) and video.get("passed") is True, "Realtime video measurement is incomplete"
        assert not video.get("finalization_errors"), "Realtime video finalization failed"
        sessions = video.get("sessions")
        assert isinstance(sessions, list) and len(sessions) == num_prompt, "Realtime video sessions are missing"
        warmups = video.get("warmups")
        assert isinstance(warmups, list) and len(warmups) == _resolve_num_warmups(params, default=2), (
            "Realtime video warmups are missing"
        )
        assert all(row.get("success") is True and not row.get("error") for row in [*sessions, *warmups]), (
            "Realtime video session or warmup failed"
        )
        for name in (
            "mean_e2el_ms",
            "request_throughput",
            "mean_video_ttfc_ms",
            "min_video_fps",
            "mean_video_steady_interval_ms",
            "p95_video_steady_interval_ms",
            "mean_video_rtf",
        ):
            value = result.get(name)
            assert _is_finite_number(value) and value >= 0, f"Realtime video has no valid {name} measurement"
    _assert_fixed_stage_workloads(result, params, num_prompt)
    from tests.helpers.assertions import assert_duplex_artifact_publication

    assert_duplex_artifact_publication(result, params, num_prompt)
    for metric in params.get("required_duplex_metrics", []):
        if metric == "unit_lag_s":
            retries = result.get("omni_duplex_eval", {}).get("duplex_retry_count")
            assert type(retries) is int and retries == 0, (
                "Native unit comparison requires zero retries; recovered attempts omit failed units"
            )
            lag = result.get(metric)
            assert isinstance(lag, dict), "Missing unit_lag_s in benchmark result"
            count = lag.get("count")
            expected = result.get("units_expected")
            missed = result.get("units_missed")
            assert isinstance(count, int) and not isinstance(count, bool) and count > 0, "No native unit receipts"
            assert isinstance(expected, int) and not isinstance(expected, bool) and expected >= count, (
                "Invalid unit coverage"
            )
            assert result.get("units_completed") == count, "Inconsistent native unit count"
            assert (
                isinstance(missed, int) and not isinstance(missed, bool) and expected - count <= missed <= expected
            ), "Invalid missed unit count"
            assert _is_finite_number(lag.get("p90")) and lag["p90"] >= 0, "Invalid unit_lag_s.p90"
            assert _is_finite_number(result.get("unit_miss_rate")) and math.isclose(
                result["unit_miss_rate"], missed / expected
            ), "Invalid unit_miss_rate"
            continue
        if metric == "real_time_factor":
            factor = result.get(metric)
            assert isinstance(factor, dict), "Missing real_time_factor in benchmark result"
            count = factor.get("count")
            assert isinstance(count, int) and not isinstance(count, bool) and count > 0, (
                "real_time_factor is not comparable: no measured replies with at least two PCM packets"
            )
            p90 = factor.get("p90")
            assert _is_finite_number(p90) and p90 >= 0, "Missing or invalid real_time_factor.p90"
            continue
        count = result.get(f"num_{metric}_samples")
        assert isinstance(count, int) and not isinstance(count, bool) and count > 0, f"No measured {metric} samples"
        for stat in ("mean", "median", "p99"):
            value = result.get(f"{stat}_{metric}")
            assert _is_finite_number(value) and value >= 0, f"Missing or invalid {stat} {metric}"
    if params.get("duplex_performance_only") or params.get("duplex_metric_aggregation") == "response":
        assert result.get("duplex_metric_aggregation") == "response", "Wrong duplex measurement unit"
        for metric in ("ttft", "audio_ttfp", "audio_rtf"):
            assert result.get(f"num_{metric}_samples", 0) > 0, f"No measured {metric} samples"
            suffix = "" if metric == "audio_rtf" else "_ms"
            for percentile in (50, 95):
                assert _is_finite_number(result.get(f"p{percentile}_{metric}{suffix}")), (
                    f"Missing or invalid P{percentile} {metric}"
                )
    hardware = result.get("Hardware")
    baseline_regression: PerformanceBaselineRegressionError | None = None
    if check_baseline or require_baseline:
        baseline = result.get("baseline")
        try:
            assert_baseline_within_tolerance(
                result,
                baseline if isinstance(baseline, dict) else None,
                hardware if isinstance(hardware, str) else None,
                tolerance=baseline_tolerance,
                required=require_baseline,
            )
        except PerformanceBaselineRegressionError as exc:
            baseline_regression = exc
    if params.get("duplex_performance_only"):
        if baseline_regression is not None:
            raise baseline_regression
        return
    if params.get("dataset_name") == "omni-duplex-eval":
        _assert_duplex_eval_result(result, params, num_prompt)
    if params.get("dataset_name") == "omniinteract":
        summary = result["omniinteract"]
        if params.get("omniinteract_evaluate"):
            accuracy = summary.get("accuracy")
            assert isinstance(accuracy, dict), "OmniInteract accuracy is missing"
            assert accuracy.get("status") == "ok", "OmniInteract accuracy did not complete"
            assert accuracy.get("failed") == 0, "OmniInteract accuracy reported failed cases"
            _assert_subset_evaluated(accuracy)
            if params.get("duplex_metric_aggregation") == "response":
                evaluated, skipped = accuracy.get("evaluated"), accuracy.get("skipped")
                assert (
                    accuracy.get("total") == num_prompt
                    and isinstance(evaluated, int)
                    and isinstance(skipped, int)
                    and not isinstance(skipped, bool)
                    and skipped >= 0
                    and evaluated + skipped == num_prompt
                ), "OmniInteract accuracy coverage is incomplete"
            acc_summary = accuracy.get("summary")
            assert isinstance(acc_summary, dict), "OmniInteract accuracy summary is missing"
            ia_qtf1 = acc_summary.get("IA_QTF1")
            assert _is_finite_number(ia_qtf1), "OmniInteract All Global IA-QTF1 is missing"
            min_ia_qtf1 = params.get("omniinteract_min_ia_qtf1")
            if min_ia_qtf1 is not None:
                assert _is_finite_number(min_ia_qtf1), "omniinteract_min_ia_qtf1 must be a finite number"
                assert float(ia_qtf1) >= float(min_ia_qtf1), (
                    f"OmniInteract All Global IA-QTF1 {ia_qtf1} is below {min_ia_qtf1}"
                )
            _maybe_assert_aggregate_ia_qtf1(params, acc_summary, result, num_prompt)
    # Dataset cases declare required metrics separately from the percentiles they report.
    if params.get("result_validation") is None and "tpot" in _selected_percentile_metrics(params):
        num_tpot_samples = result.get("num_tpot_samples")
        mean_tpot_ms = result.get("mean_tpot_ms")
        assert isinstance(num_tpot_samples, int) and not isinstance(num_tpot_samples, bool) and num_tpot_samples > 0, (
            "No measured tpot samples"
        )
        assert _is_finite_number(mean_tpot_ms) and mean_tpot_ms >= 0, "Missing or invalid mean_tpot_ms"
    _assert_chat_accuracy(result, params)
    baseline = params.get("baseline")
    hardware = result.get("Hardware")
    hardware_baseline = baseline.get(hardware) if isinstance(baseline, dict) and isinstance(hardware, str) else None
    if isinstance(hardware_baseline, dict) and "mean_tpot_ms" in hardware_baseline:
        num_tpot_samples = result.get("num_tpot_samples")
        mean_tpot_ms = result.get("mean_tpot_ms")
        assert isinstance(num_tpot_samples, int) and not isinstance(num_tpot_samples, bool) and num_tpot_samples > 0, (
            "TPOT baseline is configured, but no measurable TPOT samples were produced"
        )
        assert (
            isinstance(mean_tpot_ms, int | float) and not isinstance(mean_tpot_ms, bool) and math.isfinite(mean_tpot_ms)
        ), "TPOT baseline is configured, but mean_tpot_ms is not finite"
    expected_audio_turns = params.get("expected_duplex_audio_turns_per_session")
    if expected_audio_turns is not None:
        session_metrics = result.get("duplex_session_metrics")
        assert isinstance(session_metrics, list), "Duplex session metrics are missing"
        assert len(session_metrics) == num_prompt, (
            f"Expected {num_prompt} duplex session metric rows, got {len(session_metrics)}"
        )
        assert all(
            isinstance(metric, dict) and metric.get("audio_turn_count") == expected_audio_turns
            for metric in session_metrics
        ), f"Not every duplex session emitted {expected_audio_turns} audio turns"
    if baseline_regression is not None:
        raise baseline_regression


def _assert_sweep_result(
    result: dict[str, Any],
    params: dict[str, Any],
    num_prompt: int,
    pytestconfig: pytest.Config,
    *,
    context: str,
    baseline_regressions: list[str],
    baseline_tolerance: float = BASELINE_REGRESSION_TOLERANCE,
) -> PerformanceBaselineRegressionError | None:
    baseline_kwargs: dict[str, float] = {}
    if baseline_tolerance != BASELINE_REGRESSION_TOLERANCE:
        baseline_kwargs["baseline_tolerance"] = baseline_tolerance
    try:
        assert_result(
            result,
            params,
            num_prompt,
            check_baseline=pytestconfig.getoption("assert_baseline"),
            require_baseline=pytestconfig.getoption("require_baseline"),
            **baseline_kwargs,
        )
    except PerformanceBaselineRegressionError as exc:
        baseline_regressions.append(f"{context}\n{exc}")
        print(
            f"[baseline-check] DEFER {context}; continuing remaining sweeps to preserve diagnostic artifacts",
            flush=True,
        )
        return exc
    return None


def _baseline_confirmation_policy(
    params: Mapping[str, Any],
    result: Mapping[str, Any],
    regression: PerformanceBaselineRegressionError,
    *,
    sweep_index: int = 0,
    sweep_size: int = 1,
) -> tuple[frozenset[str], int, float] | None:
    """Return a confirmation policy for a pure threshold regression, if configured."""
    policies = params.get("baseline_confirmation")
    hardware = result.get("Hardware")
    if not isinstance(policies, dict) or not isinstance(hardware, str):
        return None
    policy = policies.get(hardware)
    if not isinstance(policy, dict):
        return None
    raw_metrics = policy.get("metrics")
    attempts = policy.get("attempts", 3)
    raw_tolerance = policy.get("tolerance", BASELINE_REGRESSION_TOLERANCE)
    assert isinstance(raw_metrics, list) and raw_metrics and all(isinstance(metric, str) for metric in raw_metrics), (
        f"baseline_confirmation[{hardware!r}].metrics must be a non-empty string list"
    )
    assert isinstance(attempts, int) and not isinstance(attempts, bool) and attempts >= 2, (
        f"baseline_confirmation[{hardware!r}].attempts must be an integer of at least 2"
    )
    tolerances = raw_tolerance if isinstance(raw_tolerance, list) else [raw_tolerance]
    assert not isinstance(raw_tolerance, list) or len(tolerances) == sweep_size, (
        f"baseline_confirmation[{hardware!r}].tolerance must contain one value per sweep point"
    )
    assert all(
        isinstance(tolerance, int | float)
        and not isinstance(tolerance, bool)
        and math.isfinite(tolerance)
        and tolerance >= 0
        for tolerance in tolerances
    ), f"baseline_confirmation[{hardware!r}].tolerance must be a non-negative finite number or list of them"
    tolerance = float(tolerances[sweep_index] if isinstance(raw_tolerance, list) else raw_tolerance)
    metrics = frozenset(raw_metrics)
    failed_metrics = regression.failed_metrics
    if not failed_metrics or failed_metrics != regression.threshold_metrics or not failed_metrics <= metrics:
        return None
    return metrics, attempts, tolerance


def _without_confirmed_baseline_metrics(result: Mapping[str, Any], metrics: frozenset[str]) -> dict[str, Any]:
    """Keep hard baseline checks active while confirmation-only metrics are repeated."""
    filtered = dict(result)
    baseline = result.get("baseline")
    hardware = result.get("Hardware")
    if not isinstance(baseline, dict) or not isinstance(hardware, str):
        return filtered
    bucket = baseline.get(hardware)
    if not isinstance(bucket, dict):
        return filtered
    filtered["baseline"] = {
        **baseline,
        hardware: {name: expected for name, expected in bucket.items() if name not in metrics},
    }
    return filtered


def _with_only_confirmed_baseline_metrics(result: Mapping[str, Any], metrics: frozenset[str]) -> dict[str, Any]:
    """Limit the final relaxed comparison to the metrics selected for confirmation."""
    filtered = dict(result)
    baseline = result.get("baseline")
    hardware = result.get("Hardware")
    if not isinstance(baseline, dict) or not isinstance(hardware, str):
        return filtered
    bucket = baseline.get(hardware)
    if not isinstance(bucket, dict):
        return filtered
    filtered["baseline"] = {
        **baseline,
        hardware: {name: expected for name, expected in bucket.items() if name in metrics},
    }
    return filtered


def _median_confirmation_result(results: Sequence[Mapping[str, Any]], metrics: frozenset[str]) -> dict[str, Any]:
    """Replace confirmation metrics with their median across repeated sweep runs."""
    assert len(results) >= 2
    confirmed = dict(results[0])
    for metric in sorted(metrics):
        values = [result.get(metric) for result in results]
        numeric_values = [
            float(value)
            for value in values
            if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
        ]
        if len(numeric_values) != len(values):
            confirmed[metric] = math.nan
            continue
        confirmed[metric] = statistics.median(numeric_values)
        print(
            f"[baseline-check] CONFIRM {metric}: values={values} median={confirmed[metric]}",
            flush=True,
        )
    return confirmed


def _confirmation_result_path(result: Mapping[str, object]) -> Path | None:
    value = getattr(result, "result_path", None)
    if isinstance(value, Path):
        return value
    if isinstance(value, str):
        return Path(value)
    # Unit-level test doubles may expose the path as private mapping metadata.
    value = result.get(BENCHMARK_RESULT_PATH_KEY)
    return Path(value) if isinstance(value, str) else None


def _persist_confirmation_result(
    results: Sequence[Mapping[str, object]],
    selected_result: Mapping[str, object],
    metrics: frozenset[str],
    *,
    configured_attempts: int,
    tolerance: float,
    status: str,
) -> None:
    """Replace repeated confirmation artifacts with one canonical result JSON."""
    paths = [_confirmation_result_path(result) for result in results]
    if not any(paths):
        # Unit-level runner fakes do not need to materialize benchmark JSON.
        return
    assert all(path is not None for path in paths), "every confirmation attempt must expose its result path"
    concrete_paths = [path for path in paths if path is not None]
    canonical_path = concrete_paths[0]
    persisted = {key: value for key, value in selected_result.items() if key != BENCHMARK_RESULT_PATH_KEY}
    metric_evidence = {}
    for metric in sorted(metrics):
        values = [result.get(metric) for result in results]
        numeric_values = [
            float(value)
            for value in values
            if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
        ]
        metric_evidence[metric] = {
            "values": values,
            "median": statistics.median(numeric_values) if len(numeric_values) == len(values) else None,
        }
    persisted["baseline_confirmation_result"] = {
        "status": status,
        "attempts_completed": len(results),
        "attempts_configured": configured_attempts,
        "tolerance": tolerance,
        "metrics": metric_evidence,
    }
    temporary_path = canonical_path.with_name(f".{canonical_path.name}.confirmation.tmp")
    with temporary_path.open("w", encoding="utf-8") as stream:
        json.dump(persisted, stream, ensure_ascii=False, indent=2)
    os.replace(temporary_path, canonical_path)
    for path in concrete_paths[1:]:
        path.unlink(missing_ok=True)
    print(
        f"[baseline-check] persisted {status} confirmation result to {canonical_path} "
        f"and removed {len(concrete_paths) - 1} retry artifact(s)",
        flush=True,
    )


def _assert_sweep_with_confirmation(
    result: dict[str, Any],
    assert_params: dict[str, Any],
    num_prompt: int,
    pytestconfig: pytest.Config,
    *,
    context: str,
    baseline_regressions: list[str],
    sweep_index: int,
    sweep_size: int,
    run_confirmation_attempt: Callable[[int], dict[str, Any]],
) -> None:
    """Apply the baseline gate and, when configured, confirm a noisy threshold regression."""
    initial_regressions: list[str] = []
    regression = _assert_sweep_result(
        result,
        assert_params,
        num_prompt,
        pytestconfig,
        context=context,
        baseline_regressions=initial_regressions,
    )
    if regression is None:
        return
    policy = _baseline_confirmation_policy(
        assert_params,
        result,
        regression,
        sweep_index=sweep_index,
        sweep_size=sweep_size,
    )
    if policy is None:
        baseline_regressions.extend(initial_regressions)
        return

    confirmation_metrics, attempts, confirmation_tolerance = policy
    confirmation_results = [result]
    last_result = result
    for attempt in range(2, attempts + 1):
        print(
            f"[baseline-check] RETRY confirmation attempt {attempt}/{attempts} for {context}",
            flush=True,
        )
        retry_result = run_confirmation_attempt(attempt)
        confirmation_results.append(retry_result)
        last_result = retry_result
        retry_regressions: list[str] = []
        retry_regression = _assert_sweep_result(
            _without_confirmed_baseline_metrics(retry_result, confirmation_metrics),
            assert_params,
            num_prompt,
            pytestconfig,
            context=f"{context} confirmation_attempt={attempt}",
            baseline_regressions=retry_regressions,
        )
        if retry_regression is not None:
            baseline_regressions.extend(retry_regressions)
            _persist_confirmation_result(
                confirmation_results,
                last_result,
                confirmation_metrics,
                configured_attempts=attempts,
                tolerance=confirmation_tolerance,
                status="aborted_hard_regression",
            )
            return

    confirmed_regressions: list[str] = []
    confirmed_result = _median_confirmation_result(confirmation_results, confirmation_metrics)
    confirmed_regression = _assert_sweep_result(
        _with_only_confirmed_baseline_metrics(confirmed_result, confirmation_metrics),
        assert_params,
        num_prompt,
        pytestconfig,
        context=f"{context} confirmed_median_of={attempts}",
        baseline_regressions=confirmed_regressions,
        baseline_tolerance=confirmation_tolerance,
    )
    if confirmed_regression is not None:
        baseline_regressions.extend(confirmed_regressions)
        confirmation_status = "failed"
    else:
        confirmation_status = "passed"
        print(
            f"[baseline-check] PASS confirmed median across {attempts} runs "
            f"at tolerance={confirmation_tolerance:.0%} for {context}",
            flush=True,
        )
    _persist_confirmation_result(
        confirmation_results,
        confirmed_result,
        confirmation_metrics,
        configured_attempts=attempts,
        tolerance=confirmation_tolerance,
        status=confirmation_status,
    )


@pytest.mark.benchmark
@pytest.mark.parametrize(
    "omni_server,benchmark_params",
    paired_benchmark_params,
    indirect=["omni_server", "benchmark_params"],
)
def test_performance_benchmark(omni_server, benchmark_params, pytestconfig: pytest.Config):
    test_name = benchmark_params["test_name"]
    params = dict(benchmark_params["params"])
    dataset_name = params.get("dataset_name", "")
    resource_label = get_runtime_resource_label()
    resource_label = params.pop("runtime_resource_aliases", {}).get(resource_label, resource_label)
    check_baseline = pytestconfig.getoption("assert_baseline")
    require_baseline = pytestconfig.getoption("require_baseline")
    result_transform: Callable[[dict[str, object], int], dict[str, object]] | None = None
    if params.get("result_validation") is not None:
        if params["result_validation"].get("smoke", False) and require_baseline:
            raise ValueError("Smoke cannot qualify a full-dataset performance baseline")

        def transform(result: dict[str, object], code: int) -> dict[str, object]:
            return annotate_dataset_result(
                result, code, params, check_baseline=check_baseline, require_baseline=require_baseline
            )

        result_transform = transform
    accuracy_baseline = None
    if path := params.get("duplex_eval_accuracy_config"):
        from tests.e2e.accuracy.omni_duplex_eval.validation import load_accuracy_config, select_duplex_eval_baseline

        params["duplex_eval_require_score_floors"] = params.get(
            "duplex_eval_require_score_floors", False
        ) or pytestconfig.getoption("require_duplex_eval_score_floors")
        accuracy_config = load_accuracy_config(path, params)
        accuracy_baseline = select_duplex_eval_baseline(
            accuracy_config, resource_label, required=params.get("duplex_eval_require_score_floors", False)
        )
    elif params.get("duplex_eval_split") == "PR_correction" and params.get("duplex_eval_evaluate"):
        accuracy_baseline = _pr_correction_accuracy_baseline(params, resource_label)
    elif params.get("omniinteract_evaluate"):
        accuracy_baseline = _omniinteract_accuracy_baseline(params, test_name)
    elif params.get(_MIN_DAILY_OMNI_ACCURACY) is not None or params.get(_SEED_TTS_WER_EVAL):
        accuracy_baseline = {
            key: value
            for key, value in (
                (_MIN_DAILY_OMNI_ACCURACY, params.get(_MIN_DAILY_OMNI_ACCURACY)),
                (_MAX_SEED_TTS_MEAN_WER, params.get(_MAX_SEED_TTS_MEAN_WER)),
                (_MIN_SEED_TTS_MEAN_SIM, params.get(_MIN_SEED_TTS_MEAN_SIM)),
                (_MIN_SEED_TTS_MEAN_UTMOS, params.get(_MIN_SEED_TTS_MEAN_UTMOS)),
            )
            if value is not None
        }
    for dataset_prefix in ("omniinteract", "duplex_eval"):
        if params.get(f"{dataset_prefix}_evaluate"):
            judge_base_url = getattr(omni_server, "judge_base_url", None)
            if not isinstance(judge_base_url, str) or not judge_base_url:
                raise ValueError(f"{dataset_prefix}_evaluate requires top-level judge_server_params to start a judge")
            params[f"{dataset_prefix}_judge_base_url"] = judge_base_url
    artifact_root: tempfile.TemporaryDirectory[str] | None = None
    if dataset_name == "omniinteract" and not params.get(_OMNIINTERACT_PERSIST_ARTIFACTS, True):
        artifact_root = tempfile.TemporaryDirectory(prefix="omniinteract-artifacts-")
        params["omniinteract_output_dir"] = artifact_root.name

    host = omni_server.host
    port = omni_server.port
    model = omni_server.model

    print(f"Running benchmark for model: {model}")
    print(f"Benchmark parameters: {benchmark_params}")
    baseline_regressions: list[str] = []

    provenance = None
    if SERVER_TYPE in SGLANG_SERVER_TYPES and CONFIG_FILE_PATH:
        from tests.dfx.perf.scripts.experiment_metadata import (
            comparison_provenance,
            configured_num_gpus,
            resolved_workload,
        )

        provenance = comparison_provenance(
            test_config=CONFIG_FILE_PATH,
            server_config=omni_server.config_path,
            server_revision=omni_server.server_revision,
            server_type=SERVER_TYPE,
        )
        provenance["num_gpus"] = configured_num_gpus(_config_for_test(test_name) or {})
        provenance["num_gpus_source"] = "test_config.hardware_marks.num_cards"

    record_fields = build_result_record_fields(_config_for_test(test_name) or {}, params)
    if record_fields.get("framework") == "sglang" and provenance is not None:
        record_fields["framework_version"] = provenance["server_revision"]
        if provenance.get("image_digest"):
            record_fields["framework_image_digest"] = provenance["image_digest"]
    if record_fields:
        previous_transform = result_transform

        def record_transform(result: dict[str, object], code: int) -> dict[str, object]:
            if previous_transform is not None:
                result = previous_transform(result, code)
            return apply_result_record_fields(result, record_fields)

        result_transform = record_transform

    def metadata_for_sweep(
        num_prompts: int, num_warmups: int, request_rate: float | str, max_concurrency: int | None = None
    ) -> dict[str, object] | None:
        if provenance is None:
            return None
        return {
            **provenance,
            "workload": resolved_workload(
                params,
                num_prompts=num_prompts,
                num_warmups=num_warmups,
                request_rate=request_rate,
                max_concurrency=max_concurrency,
            ),
        }

    def to_list(value, default=None):
        if value is None:
            return [] if default is None else [default]
        return [value] if not isinstance(value, (list, tuple)) else list(value)

    qps_list = to_list(params.get("request_rate"))
    num_prompt_list = to_list(params.get("num_prompts"))
    max_concurrency_list = to_list(params.get("max_concurrency"))

    max_len = max(len(qps_list), len(max_concurrency_list))
    if len(num_prompt_list) == 1 and max_len > 1:
        num_prompt_list = num_prompt_list * max_len
    elif max_len == 1 and len(num_prompt_list) > 1:
        if len(qps_list) == 1:
            qps_list = qps_list * len(num_prompt_list)
        if len(max_concurrency_list) == 1:
            max_concurrency_list = max_concurrency_list * len(num_prompt_list)
        max_len = max(len(qps_list), len(max_concurrency_list))
    elif len(num_prompt_list) != max_len and max_len > 0:
        raise ValueError("The number of prompts does not match the QPS or max_concurrency")

    args = ["--host", host, "--port", str(port)]
    if revision := params.get("seed_tts_revision"):
        from vllm_omni.transformers_utils.repo_utils import hf_api

        # Pass the pinned snapshot to the client while retaining its dataset ID in provenance.
        root = hf_api().snapshot_download(
            repo_id=params["dataset_path"],
            repo_type="dataset",
            revision=revision,
            allow_patterns=[f"{params['seed_tts_locale']}/**"],
        )
        args.extend(["--seed-tts-root", str(root)])

    exclude_keys = {
        "seed_tts_revision",
        "dataset_source",
        "result_validation",
        "result_metadata",
        "result_record",
        "benchmark_env",
        "request_rate",
        "baseline",
        "baseline_confirmation",
        "num_prompts",
        "max_concurrency",
        "num_warmups",
        "task",
        "enabled",
        "eval_phase",
        "trust_remote_code",
        "expected_duplex_audio_turns_per_session",
        "omniinteract_min_ia_qtf1",
        _OMNIINTERACT_AGGREGATE_MIN_IA_QTF1,
        _OMNIINTERACT_AGGREGATE_SUBSETS,
        _OMNIINTERACT_AGGREGATE_GROUP,
        _OMNIINTERACT_PERSIST_ARTIFACTS,
        "judge_server_params",
        "duplex_eval_accuracy_config",
        "duplex_eval_require_score_floors",
        "duplex_eval_score_floor_hardware",
        "duplex_eval_min_pr_mean_all_success",
        "duplex_performance_only",
        "required_duplex_metrics",
        _MIN_DAILY_OMNI_ACCURACY,
        _MAX_SEED_TTS_MEAN_WER,
        _MIN_SEED_TTS_MEAN_SIM,
        _MIN_SEED_TTS_MEAN_UTMOS,
        "require_speculative_stage",
        "name",
        "enable_negative_prompt",
        "random_request_config",
        "num_input_images",
        "warmup_requests",
        "warmup_concurrency",
        "warmup_num_inference_steps",
    }

    param_keys = {str(key).replace("-", "_") for key in params}
    if "model" not in param_keys:
        args.extend(["--model", str(model)])

    for key, value in params.items():
        if key in exclude_keys or value is None:
            continue
        if key in {"extra_body", "extra-body"} and value == {}:
            continue

        arg_name = f"--{key.replace('_', '-')}"

        if isinstance(value, bool) and value:
            args.append(arg_name)
        elif isinstance(value, dict):
            json_str = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            args.extend([arg_name, json_str])
        elif isinstance(value, (list, tuple)):
            args.extend([arg_name, *map(str, value)])
        elif not isinstance(value, bool):
            args.extend([arg_name, str(value)])

    for config in BENCHMARK_CONFIGS:
        if config.get("test_name") != test_name:
            continue
        server_params = config.get("server_params") or {}
        if server_params.get("trust_remote_code") or params.get("trust_remote_code"):
            args.append("--trust-remote-code")
        break

    try:
        # QPS / request-rate sweep
        for sweep_index, (qps, num_prompt) in enumerate(zip(qps_list, num_prompt_list)):
            args = args + ["--request-rate", str(qps), "--num-prompts", str(num_prompt)]
            num_warmups = _resolve_num_warmups(params, default=2, sweep_index=sweep_index, sweep_size=len(qps_list))
            result = run_benchmark(
                args=args,
                test_name=test_name,
                flow=qps,
                dataset_name=dataset_name,
                num_prompt=num_prompt,
                baseline_config=params.get("baseline"),
                sweep_index=sweep_index,
                random_input_len=params.get("random_input_len"),
                random_output_len=params.get("random_output_len"),
                resource_label=resource_label,
                num_warmups=num_warmups,
                benchmark_params_name=params.get("name") if isinstance(params.get("name"), str) else None,
                accuracy_baseline=accuracy_baseline,
                check_duplex_eval_exit_code=bool(params.get("duplex_eval_accuracy_config")),
                result_transform=result_transform,
                experiment_metadata=metadata_for_sweep(num_prompt, num_warmups, qps),
            )
            assert_params = {**params, "test_name": test_name, **_aggregate_accuracy_params_for_test(test_name)}
            try:
                _assert_sweep_with_confirmation(
                    result,
                    assert_params,
                    num_prompt,
                    pytestconfig,
                    context=f"request_rate={qps!r} num_prompts={num_prompt}",
                    baseline_regressions=baseline_regressions,
                    sweep_index=sweep_index,
                    sweep_size=len(qps_list),
                    run_confirmation_attempt=lambda attempt: run_benchmark(
                        args=args,
                        test_name=test_name,
                        flow=qps,
                        dataset_name=dataset_name,
                        num_prompt=num_prompt,
                        baseline_config=params.get("baseline"),
                        sweep_index=sweep_index,
                        random_input_len=params.get("random_input_len"),
                        random_output_len=params.get("random_output_len"),
                        resource_label=resource_label,
                        num_warmups=num_warmups,
                        benchmark_params_name=params.get("name") if isinstance(params.get("name"), str) else None,
                        result_filename_suffix=f"confirmation-{attempt}",
                        accuracy_baseline=accuracy_baseline,
                        check_duplex_eval_exit_code=bool(params.get("duplex_eval_accuracy_config")),
                        result_transform=result_transform,
                        experiment_metadata=metadata_for_sweep(num_prompt, num_warmups, qps),
                    ),
                )
            finally:
                _maybe_write_omniinteract_aggregate_accuracy_result(result, assert_params)

        # concurrency test
        for sweep_index, (concurrency, num_prompt) in enumerate(zip(max_concurrency_list, num_prompt_list)):
            args = args + [
                "--max-concurrency",
                str(concurrency),
                "--num-prompts",
                str(num_prompt),
                "--request-rate",
                "inf",
            ]
            num_warmups = _resolve_num_warmups(
                params,
                default=max(2, int(concurrency)),
                sweep_index=sweep_index,
                sweep_size=len(max_concurrency_list),
            )
            result = run_benchmark(
                args=args,
                test_name=test_name,
                flow=concurrency,
                dataset_name=dataset_name,
                num_prompt=num_prompt,
                baseline_config=params.get("baseline"),
                sweep_index=sweep_index,
                random_input_len=params.get("random_input_len"),
                random_output_len=params.get("random_output_len"),
                resource_label=resource_label,
                num_warmups=num_warmups,
                benchmark_params_name=params.get("name") if isinstance(params.get("name"), str) else None,
                accuracy_baseline=accuracy_baseline,
                check_duplex_eval_exit_code=bool(params.get("duplex_eval_accuracy_config")),
                result_transform=result_transform,
                experiment_metadata=metadata_for_sweep(num_prompt, num_warmups, "inf", concurrency),
            )
            assert_params = {**params, "test_name": test_name, **_aggregate_accuracy_params_for_test(test_name)}
            try:
                _assert_sweep_with_confirmation(
                    result,
                    assert_params,
                    num_prompt,
                    pytestconfig,
                    context=f"max_concurrency={concurrency!r} num_prompts={num_prompt}",
                    baseline_regressions=baseline_regressions,
                    sweep_index=sweep_index,
                    sweep_size=len(max_concurrency_list),
                    run_confirmation_attempt=lambda attempt: run_benchmark(
                        args=args,
                        test_name=test_name,
                        flow=concurrency,
                        dataset_name=dataset_name,
                        num_prompt=num_prompt,
                        baseline_config=params.get("baseline"),
                        sweep_index=sweep_index,
                        random_input_len=params.get("random_input_len"),
                        random_output_len=params.get("random_output_len"),
                        resource_label=resource_label,
                        num_warmups=num_warmups,
                        benchmark_params_name=params.get("name") if isinstance(params.get("name"), str) else None,
                        result_filename_suffix=f"confirmation-{attempt}",
                        accuracy_baseline=accuracy_baseline,
                        check_duplex_eval_exit_code=bool(params.get("duplex_eval_accuracy_config")),
                        result_transform=result_transform,
                        experiment_metadata=metadata_for_sweep(num_prompt, num_warmups, "inf", concurrency),
                    ),
                )
            finally:
                _maybe_write_omniinteract_aggregate_accuracy_result(result, assert_params)
        if baseline_regressions:
            raise PerformanceBaselineRegressionError(
                f"performance baseline regression across {len(baseline_regressions)} sweep(s); "
                "all configured sweeps completed:\n\n" + "\n\n".join(baseline_regressions)
            )
        if (stage_id := params.get("require_speculative_stage")) is not None:
            import httpx
            from prometheus_client.parser import text_string_to_metric_families

            response = httpx.get(f"http://{host}:{port}/metrics", timeout=10)
            response.raise_for_status()
            assert any(
                sample.name == "vllm:spec_decode_num_accepted_tokens_total"
                and sample.labels.get("stage") == str(stage_id)
                and sample.value > 0
                for family in text_string_to_metric_families(response.text)
                for sample in family.samples
            ), f"Stage {stage_id} accepted no speculative tokens"
    finally:
        if artifact_root is not None:
            artifact_root.cleanup()

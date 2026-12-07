# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Configuration compatibility and strict stage flags for MiniCPM-o 4.5."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

MINICPMO_NPU_AR_WORKER = "vllm_omni.platforms.npu.models.minicpmo_worker.MiniCPMONPUARWorker"
MINICPMO_NATIVE_ROPE_CONTEXT = 10240
DEFAULT_VISION_BATCH_SIZE = 16
THINKER_STARTUP_PREFIX = "minicpmo-thinker-startup-"
TALKER_STARTUP_PREFIX = "minicpmo-talker-startup-"


def resolve_vision_resampler_max_frames(extra: Mapping[str, Any], vision_batch_size: int, *, is_npu: bool) -> int:
    default = vision_batch_size if is_npu and vision_batch_size == DEFAULT_VISION_BATCH_SIZE else 0
    value = extra.get("vision_resampler_max_frames")
    if value is None:
        value = extra.get("minicpmo_resampler_max_frames")
    return default if value is None else int(value)


def stage_connector_extra(vllm_config: object) -> dict[str, Any]:
    """Read per-stage knobs from the selected connector's mapping or config.

    A stage without an incoming edge uses its outgoing connector's extra;
    an explicit input connector takes precedence (resolved by the engine).
    """
    model_config = getattr(vllm_config, "model_config", None)
    connector = getattr(model_config, "stage_connector_config", None)
    if isinstance(connector, Mapping):
        extra = connector.get("extra", connector)
    else:
        extra = getattr(connector, "extra", None)
    return dict(extra) if isinstance(extra, Mapping) else {}


def parse_bool_flag(value: Any, key: str) -> bool:
    """Parse a stage-config boolean strictly, so a typo fails at startup.

    ``bool("false")`` is ``True``, which would silently keep a feature on for a
    quoted YAML value or a JSON/CLI stage override -- exactly the case these
    switches exist to triage. Accepts bools, 0/1 and the ``"true"``/``"false"``/
    ``"1"``/``"0"`` strings; anything else raises.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        token = value.strip().lower()
        if token in ("true", "1"):
            return True
        if token in ("false", "0"):
            return False
    raise ValueError(f"{key} must be a boolean (true/false/1/0), got {value!r}")


def read_bool_flag(extra: Mapping[str, Any], key: str, default: bool) -> bool:
    """Read ``extra[key]`` strictly, keeping ``default`` when the key is unset.

    An absent or null value falls back to the default.
    """
    value = extra.get(key)
    if value is None:
        return default
    return parse_bool_flag(value, key)


@dataclass(frozen=True)
class NPUPrefillStartup:
    markers: dict[int, str]
    stage_overrides: dict[str, dict[str, Any]]


@contextmanager
def npu_prefill_startup_config(
    deploy_config: str | Path, engine_kwargs: Mapping[str, Any], *, shared_dir: str | None = None
) -> Iterator[NPUPrefillStartup | None]:
    """Pass server-local marker paths to the frontend and stage workers."""
    from vllm_omni.config.stage_config import _DEPLOY_DIR, resolve_deploy_yaml
    from vllm_omni.entrypoints.utils import parse_stage_overrides

    path = Path(deploy_config)
    if path.parent == Path(".") and not path.exists():
        path = _DEPLOY_DIR / path
    deploy = resolve_deploy_yaml(path)
    if deploy.get("pipeline") != "minicpmo_4_5":
        yield None
        return

    flag = "minicpmo_prefill_precapture"
    roles = {0: ("thinker", THINKER_STARTUP_PREFIX), 1: ("talker", TALKER_STARTUP_PREFIX)}
    enabled = [
        stage["stage_id"]
        for stage in deploy.get("platforms", {}).get("npu", {}).get("stages", ())
        if stage["stage_id"] in roles and read_bool_flag(stage.get("additional_config") or {}, flag, False)
    ]
    if not enabled:
        yield None
        return

    overrides = parse_stage_overrides(engine_kwargs.get("stage_overrides"), filter_deploy_fields=False) or {}
    global_options = engine_kwargs.get("additional_config") or {}
    markers = {}
    with ExitStack() as stack:
        directory = Path(shared_dir or stack.enter_context(TemporaryDirectory(prefix="minicpmo-prefill-")))
        for stage_id in enabled:
            stage_overrides = overrides.get(str(stage_id), {})
            options = stage_overrides.get("additional_config")
            if options is None:
                options = engine_kwargs.get(f"stage_{stage_id}_additional_config") or global_options
            if not read_bool_flag(options, flag, True):
                continue
            role, request_prefix = roles[stage_id]
            marker = markers[stage_id] = str(directory / f"minicpmo-prefill-{role}")
            overrides[str(stage_id)] = {
                **stage_overrides,
                "additional_config": {
                    **options,
                    "_prefill_startup": {"marker": marker, "request_prefix": request_prefix},
                },
            }
        yield NPUPrefillStartup(markers, overrides) if markers else None


# Legacy environment switches for the Token2Wav TensorRT path (#6232). Each one
# is honoured only while its stage key is unset, and warns once when read.
TOKEN2WAV_TRT_ENV = "MINICPMO_TOKEN2WAV_TRT"
TOKEN2WAV_TRT_DTYPE_ENV = "MINICPMO_TOKEN2WAV_TRT_DTYPE"
TOKEN2WAV_TRT_CACHE_ENV = "MINICPMO_TOKEN2WAV_TRT_CACHE"

_TRT_DTYPE_ALIASES = {"fp16": "fp16", "float16": "fp16", "fp32": "fp32", "float32": "fp32"}


@dataclass(frozen=True)
class Token2WavTrtConfig:
    """Resolved Token2Wav TensorRT settings.

    ``dtype`` is the canonical ``"fp16"`` or ``"fp32"``. ``cache_dir`` is
    ``None`` when neither the stage key nor the legacy env var sets it, so the
    engine builder keeps its own ``$HF_HOME`` default.
    """

    enabled: bool
    dtype: str
    cache_dir: str | None


def _legacy_env(name: str, key: str, *, used: bool) -> str | None:
    """Return a set legacy env var (``None`` if unset/empty) and warn once."""
    raw = os.environ.get(name, "")
    if not raw.strip():
        return None
    if used:
        logger.warning_once(
            f"{name} is deprecated and will be removed in a future release. Set the `{key}` stage config key instead."
        )
    else:
        logger.warning_once(
            f"{name} is deprecated and is ignored because the `{key}` stage config key is set. "
            f"Remove {name} from the environment."
        )
    return raw


def _parse_trt_dtype(value: Any, source: str) -> str:
    dtype = _TRT_DTYPE_ALIASES.get(value.strip().lower()) if isinstance(value, str) else None
    if dtype is None:
        raise ValueError(f"{source} must be one of fp16, float16, fp32 or float32, got {value!r}")
    return dtype


def _parse_trt_cache_dir(value: Any) -> str:
    if not isinstance(value, (str, os.PathLike)) or not os.fspath(value).strip():
        raise ValueError(f"token2wav_trt_cache_dir must be a non-empty path, got {value!r}")
    return os.fspath(value).strip()


def resolve_token2wav_trt_config(extra: Mapping[str, Any], *, cuda: bool) -> Token2WavTrtConfig:
    """Resolve the Token2Wav TensorRT settings from the stage config.

    An explicitly set stage key always wins, including ``token2wav_trt: false``,
    and is validated on every platform so a typo fails at startup.

    A legacy ``MINICPMO_TOKEN2WAV_TRT*`` env var applies only while its key is
    unset (missing or ``null``), and is read only where it would take effect:
    ``MINICPMO_TOKEN2WAV_TRT`` on CUDA (TensorRT is CUDA-only), and the dtype
    and cache variables only when full DiT TensorRT is enabled on CUDA. Reading
    is what logs the deprecation warning, so a deployment where the value is
    ignored gets no advice that would do nothing.
    """
    trt_value = extra.get("token2wav_trt")
    if trt_value is not None:
        enabled = parse_bool_flag(trt_value, "token2wav_trt")
        if cuda:
            _legacy_env(TOKEN2WAV_TRT_ENV, "token2wav_trt", used=False)
    else:
        # Keep the legacy contract: only exactly "1" turned the env switch on.
        enabled = cuda and _legacy_env(TOKEN2WAV_TRT_ENV, "token2wav_trt", used=True) == "1"

    dtype_value = extra.get("token2wav_trt_dtype")
    dtype = "fp16" if dtype_value is None else _parse_trt_dtype(dtype_value, "token2wav_trt_dtype")
    cache_value = extra.get("token2wav_trt_cache_dir")
    cache_dir = None if cache_value is None else _parse_trt_cache_dir(cache_value)

    if cuda and enabled:
        dtype_env = _legacy_env(TOKEN2WAV_TRT_DTYPE_ENV, "token2wav_trt_dtype", used=dtype_value is None)
        if dtype_value is None and dtype_env is not None:
            dtype = _parse_trt_dtype(dtype_env, TOKEN2WAV_TRT_DTYPE_ENV)
        cache_env = _legacy_env(TOKEN2WAV_TRT_CACHE_ENV, "token2wav_trt_cache_dir", used=cache_value is None)
        if cache_value is None and cache_env is not None:
            cache_dir = cache_env.strip()

    return Token2WavTrtConfig(enabled=enabled, dtype=dtype, cache_dir=cache_dir)


def patch_minicpmo_remote_config(config: object) -> None:
    """Fill config fields expected by the vLLM MiniCPM implementation."""
    seen: set[int] = set()

    def patch_cfg(cfg: object) -> None:
        if cfg is None or id(cfg) in seen:
            return
        seen.add(id(cfg))
        if getattr(cfg, "base_model_tp_plan", None) is None:
            setattr(cfg, "base_model_tp_plan", {})
        for value in getattr(cfg, "__dict__", {}).values():
            if value is cfg:
                continue
            if hasattr(value, "__dict__") and (
                value.__class__.__name__.endswith("Config")
                or hasattr(value, "model_type")
                or hasattr(value, "base_model_tp_plan")
            ):
                patch_cfg(value)

    patch_cfg(config)
    tts_config = getattr(config, "tts_config", None)
    if tts_config is None:
        return
    defaults = {
        "top_p": 0.8,
        "top_k": 100,
        "temperature": 0.8,
        "repetition_penalty": 1.05,
    }
    for name, value in defaults.items():
        if isinstance(tts_config, dict):
            tts_config.setdefault(name, value)
        elif not hasattr(tts_config, name):
            setattr(tts_config, name, value)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Collection, Mapping
from math import isfinite

from vllm.logger import init_logger

from vllm_omni.diffusion.attention.schedule import InvalidAttentionScheduleError
from vllm_omni.inputs.data import (
    DIFFUSION_QUALITY_LEVELS,
    OmniDiffusionSamplingParams,
    absorb_attention_schedule_extra_args,
)

logger = init_logger(__name__)

_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1

# Bounds shared with ImageGenerationRequest / VideoGenerationRequest, so the
# chat-completions diffusion path rejects the same out-of-range values.
_INT_FIELD_BOUNDS: dict[str, tuple[int, int]] = {
    "num_outputs_per_prompt": (1, 10),
    "num_inference_steps": (1, 200),
    "num_frames": (1, _INT64_MAX),
    "width": (1, _INT64_MAX),
    "height": (1, _INT64_MAX),
    "seed": (_INT64_MIN, _INT64_MAX),
}
_FLOAT_FIELD_BOUNDS: dict[str, tuple[float, float]] = {
    "guidance_scale": (0.0, 20.0),
    "true_cfg_scale": (0.0, 20.0),
    "guidance_scale_2": (0.0, 20.0),
}


def _short_repr(value: object) -> str:
    # A huge int from JSON must not blow up formatting the error itself.
    if isinstance(value, int) and value.bit_length() > 128:
        return "<integer out of range>"
    return repr(value)


def _validate_diffusion_field_bounds(args: Mapping[str, object]) -> None:
    for name, (low, high) in _INT_FIELD_BOUNDS.items():
        value = args.get(name)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be an integer between {low} and {high}, got {_short_repr(value)}")
        if isinstance(value, float) and not (isfinite(value) and value.is_integer()):
            raise ValueError(f"{name} must be an integer between {low} and {high}, got {_short_repr(value)}")
        if not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high}, got {_short_repr(value)}")
    for name, (low, high) in _FLOAT_FIELD_BOUNDS.items():
        value = args.get(name)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"{name} must be a number between {low} and {high}, got {_short_repr(value)}")
        if not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high}, got {_short_repr(value)}")


def _request_mapping(name: str, value: object | None) -> dict[str, object]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object.")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a JSON object with string keys.")
    return dict(value)


def normalize_diffusion_request_args(
    *,
    root: object | None = None,
    nested: object | None = None,
    explicit_root_args: object | None = None,
    serving_root_fields: Collection[str] = (),
    registered_extra_fields: Collection[str] = (),
    root_field_aliases: Mapping[str, str] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Validate request sources and project diffusion consumer arguments."""
    root_args = _request_mapping("request", root)
    root_args.update(_request_mapping("explicit_root_args", explicit_root_args))
    nested_args = _request_mapping("request.extra_body", nested)

    registered = set(registered_extra_fields)
    aliases = {alias: canonical for alias, canonical in (root_field_aliases or {}).items() if alias not in registered}
    serving_fields = set(serving_root_fields) | aliases.keys()
    declared_fields = registered - serving_fields
    consumer_fields = serving_fields | declared_fields

    root_declared = {key: root_args[key] for key in declared_fields if key in root_args}
    nested_declared = {key: nested_args[key] for key in declared_fields if key in nested_args}
    canonical = _request_mapping("extra_args", root_args.get("extra_args"))
    legacy = _request_mapping("extra_params", root_args.get("extra_params"))
    nested_canonical = _request_mapping("extra_body.extra_args", nested_args.get("extra_args"))
    nested_legacy = _request_mapping("extra_body.extra_params", nested_args.get("extra_params"))

    sources_by_key: dict[str, list[str]] = {}
    sources = (
        ((root_args.keys() & serving_fields) | root_declared.keys(), "request"),
        ((nested_args.keys() & serving_fields) | nested_declared.keys(), "request.extra_body"),
        (canonical, "request.extra_args"),
        (legacy, "request.extra_params"),
        (nested_canonical, "request.extra_body.extra_args"),
        (nested_legacy, "request.extra_body.extra_params"),
    )
    for keys, prefix in sources:
        for key in sorted(keys):
            sources_by_key.setdefault(aliases.get(key, key), []).append(f"{prefix}.{key}")

    conflicts = {key: list(dict.fromkeys(paths)) for key, paths in sources_by_key.items() if len(set(paths)) > 1}
    if conflicts:
        details = "; ".join(f'"{key}": {", ".join(conflicts[key])}' for key in sorted(conflicts))
        raise ValueError(f"Diffusion request parameters were provided more than once: {details}.")

    if root_args.get("extra_params") is not None or nested_args.get("extra_params") is not None:
        logger.warning_once(
            "extra_params is deprecated; use extra_args for model-specific diffusion request parameters."
        )

    # Duplicate request keys were rejected above, so ordering is not precedence.
    normalized_extra_args = {
        **nested_declared,
        **root_declared,
        **legacy,
        **nested_legacy,
        **canonical,
        **nested_canonical,
    }
    normalized_extra_args = {key: value for key, value in normalized_extra_args.items() if value is not None}

    request_args = {
        **{key: nested_args[key] for key in consumer_fields if key in nested_args},
        **{key: root_args[key] for key in consumer_fields if key in root_args},
    }
    for alias, canonical_name in aliases.items():
        if alias in request_args:
            request_args[canonical_name] = request_args.pop(alias)
    quality = request_args.get("quality")
    if quality is not None and quality not in DIFFUSION_QUALITY_LEVELS:
        raise ValueError(f"quality must be one of {list(DIFFUSION_QUALITY_LEVELS)}, got {quality!r}")
    # Common fields can also arrive via extra_args/extra_params, where they
    # land in normalized_extra_args instead of request_args; bound both.
    _validate_diffusion_field_bounds(request_args)
    _validate_diffusion_field_bounds(normalized_extra_args)
    return normalized_extra_args, request_args


def apply_normalized_diffusion_request_extra_args(
    sampling_params: OmniDiffusionSamplingParams,
    normalized_extra_args: Mapping[str, object],
) -> None:
    """Overlay request extras without discarding stage defaults.

    A request ``attention_schedule`` or ``attention_sigma_schedule`` moves onto its typed field and
    replaces a stage default there; an invalid one raises a 400 client error before dispatch.
    """
    if normalized_extra_args:
        sampling_params.extra_args = {
            **(sampling_params.extra_args or {}),
            **normalized_extra_args,
        }
    try:
        absorb_attention_schedule_extra_args(sampling_params, override=True)
    except (TypeError, ValueError) as exc:
        raise InvalidAttentionScheduleError(str(exc)) from exc

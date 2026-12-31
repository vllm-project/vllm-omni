# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-stage deployment configuration for independent external encoders (E-PD)."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

ALLOWED_MANAGED_ENCODER_CONFIG_KEYS = frozenset(
    {"max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization", "ec_transfer_config"}
)

_ALLOWED_EXTERNAL_ENCODER_KEYS = frozenset(
    {"enabled", "config", "endpoints", "prefetch", "prefetch_batch_tokens", "rpc_timeout_s", "defer_seconds"}
)

_MANAGED_CONFIG_KEY = "duplex_encoder_config"
_ENDPOINTS_KEY = "duplex_encoder_endpoints"
_SCALAR_ADDITIONAL_KEYS: tuple[tuple[str, str], ...] = (
    ("rpc_timeout_s", "duplex_encoder_rpc_timeout_s"),
    ("prefetch", "duplex_encoder_prefetch"),
    ("prefetch_batch_tokens", "duplex_encoder_prefetch_batch_tokens"),
    ("defer_seconds", "duplex_encoder_defer_seconds"),
)
_ALL_EXTERNAL_ENCODER_ADDITIONAL_KEYS = frozenset(
    {_MANAGED_CONFIG_KEY, _ENDPOINTS_KEY, *(target for _, target in _SCALAR_ADDITIONAL_KEYS)}
)


def validate_encoder_number(value: Any, *, field_name: str, allow_zero: bool = False) -> float:
    """Validate a finite positive (or non-negative) numeric encoder option."""
    if type(value) not in (int, float) or not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{field_name} must be a finite {qualifier} number")
    return float(value)


def validate_encoder_int(value: Any, *, field_name: str) -> int:
    """Validate a positive integer encoder option (rejecting booleans)."""
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    return value


def validate_managed_encoder_config(config: Any, *, field_name: str = _MANAGED_CONFIG_KEY) -> None:
    """Validate generic options for launching a managed V1 encoder process."""
    if not isinstance(config, dict):
        raise ValueError(f"{field_name} must be an object")
    if unknown := config.keys() - ALLOWED_MANAGED_ENCODER_CONFIG_KEYS:
        raise ValueError(f"Unsupported {field_name} options: {sorted(unknown)}")
    for option in ("max_num_seqs", "max_num_batched_tokens"):
        if option in config and (type(config[option]) is not int or config[option] <= 0):
            raise ValueError(f"{field_name}.{option} must be a positive integer")
    if "gpu_memory_utilization" in config:
        fraction = config["gpu_memory_utilization"]
        if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError(f"{field_name}.gpu_memory_utilization must be in (0, 1]")
    if "ec_transfer_config" in config and not isinstance(config["ec_transfer_config"], dict):
        raise ValueError(f"{field_name}.ec_transfer_config must be an object")


def validate_encoder_endpoints(endpoints: Any, *, field_name: str = _ENDPOINTS_KEY) -> tuple[str, ...]:
    """Validate a non-empty sequence of distinct absolute Unix socket paths."""
    if (
        not isinstance(endpoints, (list, tuple))
        or not endpoints
        or not all(isinstance(path, str) and path.startswith("/") for path in endpoints)
        or len(set(endpoints)) != len(endpoints)
    ):
        raise ValueError(f"{field_name} requires distinct absolute Unix socket paths")
    return tuple(endpoints)


@dataclass(frozen=True)
class ExternalEncoderConfig:
    """Per-stage deployment configuration for an independent external encoder (E-PD).

    Setting ``enabled: false`` keeps encoders inside the stage even when preset
    ``config`` or tuning defaults are declared in the deploy YAML, so operators
    can toggle E-PD by flipping ``enabled`` in YAML or ``--stage-overrides``.
    """

    enabled: bool = False
    config: dict[str, Any] | None = None
    endpoints: tuple[str, ...] | None = None
    prefetch: bool | None = None
    prefetch_batch_tokens: int | None = None
    rpc_timeout_s: float | None = None
    defer_seconds: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("external_encoder.enabled must be a boolean")
        if self.config is not None:
            if not isinstance(self.config, Mapping):
                raise ValueError("external_encoder.config must be an object")
            copied_config = copy.deepcopy(dict(self.config))
            validate_managed_encoder_config(copied_config, field_name="external_encoder.config")
            object.__setattr__(self, "config", copied_config)
        if self.endpoints is not None:
            validated_endpoints = validate_encoder_endpoints(self.endpoints, field_name="external_encoder.endpoints")
            object.__setattr__(self, "endpoints", validated_endpoints)
        if self.config is not None and self.endpoints is not None:
            raise ValueError("external_encoder cannot set both config and endpoints")
        if self.prefetch is not None and not isinstance(self.prefetch, bool):
            raise ValueError("external_encoder.prefetch must be a boolean")
        if self.prefetch_batch_tokens is not None:
            validate_encoder_int(self.prefetch_batch_tokens, field_name="external_encoder.prefetch_batch_tokens")
        if self.rpc_timeout_s is not None:
            timeout = validate_encoder_number(self.rpc_timeout_s, field_name="external_encoder.rpc_timeout_s")
            object.__setattr__(self, "rpc_timeout_s", timeout)
        if self.defer_seconds is not None:
            defer = validate_encoder_number(
                self.defer_seconds, field_name="external_encoder.defer_seconds", allow_zero=True
            )
            object.__setattr__(self, "defer_seconds", defer)

    def to_dict(self) -> dict[str, Any]:
        """Serialize back into a plain mapping suitable for overlay merging."""
        data: dict[str, Any] = {"enabled": self.enabled}
        if self.config is not None:
            data["config"] = copy.deepcopy(self.config)
        if self.endpoints is not None:
            data["endpoints"] = list(self.endpoints)
        if self.prefetch is not None:
            data["prefetch"] = self.prefetch
        if self.prefetch_batch_tokens is not None:
            data["prefetch_batch_tokens"] = self.prefetch_batch_tokens
        if self.rpc_timeout_s is not None:
            data["rpc_timeout_s"] = self.rpc_timeout_s
        if self.defer_seconds is not None:
            data["defer_seconds"] = self.defer_seconds
        return data

    def to_additional_config(self) -> dict[str, Any]:
        """Project an enabled config into stage ``additional_config`` keys."""
        if not self.enabled:
            return {}
        projected: dict[str, Any] = {}
        if self.endpoints is not None:
            projected[_ENDPOINTS_KEY] = list(self.endpoints)
        else:
            projected[_MANAGED_CONFIG_KEY] = copy.deepcopy(self.config) if self.config is not None else {}
        for attr, key in _SCALAR_ADDITIONAL_KEYS:
            value = getattr(self, attr)
            if value is not None:
                projected[key] = value
        return projected


def parse_external_encoder_config(value: object) -> ExternalEncoderConfig | None:
    """Parse and validate a stage's ``external_encoder`` YAML block."""
    if value is None:
        return None
    if isinstance(value, ExternalEncoderConfig):
        return value
    if not isinstance(value, Mapping):
        raise ValueError("external_encoder must be a mapping or null")
    if unknown := set(value) - _ALLOWED_EXTERNAL_ENCODER_KEYS:
        raise ValueError(f"Unsupported external_encoder options: {sorted(unknown)}")
    return ExternalEncoderConfig(**dict(value))


def _as_external_encoder_dict(value: object) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, ExternalEncoderConfig):
        return value.to_dict()
    if isinstance(value, Mapping):
        return copy.deepcopy(dict(value))
    raise ValueError("external_encoder must be a mapping or null")


def _merge_nested_config(base: dict[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in update.items():
        if isinstance(merged.get(key), dict) and isinstance(val, Mapping):
            merged[key] = _merge_nested_config(merged[key], val)
        else:
            merged[key] = copy.deepcopy(dict(val) if isinstance(val, Mapping) else val)
    return merged


def merge_external_encoder_dicts(base: object, overlay: object) -> dict[str, Any] | None:
    """Merge an ``external_encoder`` overlay onto a base definition.

    Switching modes in an overlay (e.g. setting ``endpoints`` on top of a base
    YAML that defines preset managed ``config``) automatically clears the
    inherited conflicting key unless the overlay explicitly sets both.
    """
    overlay_dict = _as_external_encoder_dict(overlay)
    if overlay_dict is None:
        return None
    base_dict = _as_external_encoder_dict(base)
    if base_dict is None:
        return overlay_dict

    merged = copy.deepcopy(base_dict)
    overlay_has_endpoints = "endpoints" in overlay_dict and overlay_dict["endpoints"] is not None
    overlay_has_config = "config" in overlay_dict and overlay_dict["config"] is not None
    if overlay_has_endpoints and "config" not in overlay_dict:
        merged.pop("config", None)
    if overlay_has_config and "endpoints" not in overlay_dict:
        merged.pop("endpoints", None)

    for key, val in overlay_dict.items():
        if key == "config":
            if val is None:
                merged["config"] = None
            elif isinstance(val, Mapping) and len(val) == 0:
                merged["config"] = {}
            elif isinstance(val, Mapping) and isinstance(merged.get("config"), dict):
                merged["config"] = _merge_nested_config(merged["config"], val)
            else:
                merged["config"] = copy.deepcopy(dict(val) if isinstance(val, Mapping) else val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def resolve_external_encoder_additional_config(
    additional_config: Mapping[str, Any] | None,
    *,
    base_external_encoder: object,
    override_external_encoder: object = None,
    has_override: bool = False,
    stage_id: int | None = None,
    is_diffusion: bool = False,
    explicit_additional_override: Mapping[str, Any] | None = None,
    had_additional_config: bool | None = None,
) -> dict[str, Any] | None:
    """Resolve YAML/CLI ``external_encoder`` into stage ``additional_config`` keys.

    Preserves backward compatibility with direct ``additional_config.duplex_encoder_*``
    overrides: when ``external_encoder.enabled`` is ``False`` from YAML, explicit
    legacy keys remain untouched; when ``external_encoder`` is enabled from YAML,
    explicit legacy keys win without creating ``config`` + ``endpoints`` conflicts.
    """
    merged_raw = (
        merge_external_encoder_dicts(base_external_encoder, override_external_encoder)
        if has_override
        else base_external_encoder
    )
    resolved = parse_external_encoder_config(merged_raw)
    if resolved is not None and resolved.enabled and is_diffusion:
        prefix = f"Stage {stage_id}: " if stage_id is not None else ""
        raise ValueError(f"{prefix}external_encoder is only supported on LLM stages")

    result: dict[str, Any] | None = copy.deepcopy(dict(additional_config)) if additional_config is not None else None
    explicit_additional = explicit_additional_override if isinstance(explicit_additional_override, Mapping) else {}

    if resolved is None or not resolved.enabled:
        if has_override and result is not None:
            for key in _ALL_EXTERNAL_ENCODER_ADDITIONAL_KEYS:
                if key not in explicit_additional:
                    result.pop(key, None)
            if not result and had_additional_config is False and not explicit_additional:
                return None
        return result

    projected = resolved.to_additional_config()
    if result is None:
        result = {}
    precedent: Mapping[str, Any] = explicit_additional if has_override else result
    if has_override:
        for key in (_MANAGED_CONFIG_KEY, _ENDPOINTS_KEY):
            if key not in precedent:
                result.pop(key, None)

    has_active_legacy_mode = precedent.get(_ENDPOINTS_KEY) is not None or precedent.get(_MANAGED_CONFIG_KEY) is not None
    if not has_active_legacy_mode:
        if _ENDPOINTS_KEY in projected:
            if _ENDPOINTS_KEY not in precedent:
                result[_ENDPOINTS_KEY] = projected[_ENDPOINTS_KEY]
        elif _MANAGED_CONFIG_KEY in projected:
            if _MANAGED_CONFIG_KEY not in precedent:
                result[_MANAGED_CONFIG_KEY] = projected[_MANAGED_CONFIG_KEY]

    for _, key in _SCALAR_ADDITIONAL_KEYS:
        if key in projected and key not in precedent:
            result[key] = projected[key]

    return result

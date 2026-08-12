# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field

from pydantic import BaseModel, Field, ValidationError
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.schedule import InvalidAttentionScheduleError
from vllm_omni.entrypoints.openai.protocol.images import _INT64_MAX, _INT64_MIN
from vllm_omni.entrypoints.openai.utils import get_stage_type
from vllm_omni.inputs.data import (
    DIFFUSION_QUALITY_LEVELS,
    OmniDiffusionSamplingParams,
    absorb_attention_schedule_extra_args,
)

logger = init_logger(__name__)

_EXTRA_ARG_CONTAINER_FIELDS = frozenset({"extra_args", "extra_params"})


@dataclass(frozen=True)
class DiffusionRequestOptionSpec:
    """Typed declaration for diffusion request-option routing."""

    serving_root_fields: frozenset[str] = field(default_factory=frozenset)
    registered_extra_fields: frozenset[str] = field(default_factory=frozenset)
    root_field_aliases: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_fields(
        cls,
        *,
        serving_root_fields: Collection[str],
        registered_extra_fields: Collection[str],
        root_field_aliases: Mapping[str, str] | None,
    ) -> DiffusionRequestOptionSpec:
        return cls(
            serving_root_fields=frozenset(serving_root_fields),
            registered_extra_fields=frozenset(registered_extra_fields),
            root_field_aliases=dict(root_field_aliases or {}),
        )


class _DiffusionRequestBounds(BaseModel):
    height: int | None = Field(default=None, ge=1, le=_INT64_MAX)
    width: int | None = Field(default=None, ge=1, le=_INT64_MAX)
    num_frames: int | None = Field(default=None, ge=1, le=_INT64_MAX)
    num_outputs_per_prompt: int = Field(default=1, ge=1, le=10)
    num_inference_steps: int | None = Field(default=None, ge=1, le=200)
    guidance_scale: float | None = Field(default=None, ge=0.0, le=20.0)
    guidance_scale_2: float | None = Field(default=None, ge=0.0, le=20.0)
    true_cfg_scale: float | None = Field(default=None, ge=0.0, le=20.0)
    seed: int | None = Field(default=None, ge=_INT64_MIN, le=_INT64_MAX)


def _bound(args: dict[str, object]) -> None:
    try:
        args.update(_DiffusionRequestBounds.model_validate(args).model_dump(exclude_unset=True))
    except ValidationError as exc:
        errors = "; ".join(f"{error['loc'][0]}: {error['msg']}" for error in exc.errors())
        raise ValueError(f"Invalid diffusion request parameters: {errors}.") from exc


def _request_mapping(name: str, value: object | None) -> dict[str, object]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object.")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a JSON object with string keys.")
    return dict(value)


def _warn_for_unknown_fields(
    args: Mapping[str, object],
    *,
    source: str,
    allowed_fields: Collection[str],
) -> None:
    allowed = set(allowed_fields) | _EXTRA_ARG_CONTAINER_FIELDS
    unknown = sorted(key for key in args if key not in allowed)
    if unknown:
        logger.warning_once(
            "Ignoring unrecognized diffusion request fields %s: %s.",
            source,
            ", ".join(unknown),
        )


def normalize_diffusion_request_args(
    *,
    root: object | None = None,
    nested: object | None = None,
    explicit_root_args: object | None = None,
    request_options: DiffusionRequestOptionSpec,
    warning_exempt_fields: Collection[str] = (),
) -> tuple[dict[str, object], dict[str, object]]:
    """Validate request sources and project diffusion consumer arguments.

    Args:
        root: Free-form (``model_extra``) request-root fields.
        nested: Request ``extra_body`` mapping.
        explicit_root_args: Pydantic fields explicitly set on the request.
        request_options: Typed declaration of routed request-option fields.
        warning_exempt_fields: Fields consumed outside the normalized routing
            (e.g. read directly from the raw request by the serving layer)
            that must not be reported as ignored when unrecognized.
    """
    serving_root_fields = request_options.serving_root_fields
    registered_extra_fields = request_options.registered_extra_fields
    root_field_aliases = request_options.root_field_aliases

    root_args = _request_mapping("request", root)
    explicit_root_args_mapping = _request_mapping("explicit_root_args", explicit_root_args)
    nested_args = _request_mapping("request.extra_body", nested)

    registered = set(registered_extra_fields)
    aliases = {alias: canonical for alias, canonical in root_field_aliases.items() if alias not in registered}
    serving_fields = set(serving_root_fields) | aliases.keys()
    declared_fields = registered - serving_fields
    consumer_fields = serving_fields | declared_fields

    # Warn about unrecognized fields from the free-form request sources only;
    # explicit pydantic fields (model, messages, etc.) are handled upstream.
    # Fields consumed directly by the serving layer (warning_exempt_fields)
    # are honored without routing, so they are allowed here as well.
    allowed_request_fields = consumer_fields | set(aliases.values()) | set(warning_exempt_fields)
    _warn_for_unknown_fields(
        root_args,
        source="request",
        allowed_fields=allowed_request_fields,
    )
    _warn_for_unknown_fields(
        nested_args,
        source="request.extra_body",
        allowed_fields=allowed_request_fields,
    )

    root_args.update(explicit_root_args_mapping)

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
    for args in (request_args, normalized_extra_args):
        _bound(args)
    return normalized_extra_args, request_args


def bound_diffusion_stage_args(stage_configs: Iterable[object], stage_args_list: object) -> None:
    for stage_config, stage_args in zip(stage_configs, stage_args_list if isinstance(stage_args_list, list) else ()):
        if get_stage_type(stage_config) == "diffusion" and isinstance(stage_args, dict):
            for args in (stage_args, stage_args.get("extra_args")):
                if isinstance(args, dict):
                    _bound(args)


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

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure offload documents, compatibility translation and component selection.

Frozen records cross worker boundaries; parsers raise ConfigError and selection
raises PlanningError. Configuration activation and execution belong to callers.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Literal, get_args

from vllm_omni.diffusion.offload_config import FrozenMapping, parse_diffusion_offload_config
from vllm_omni.diffusion.weight_management.errors import ConfigError, PlanningError

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.interfaces import ExecutionOffloadFacts

logger = logging.getLogger(__name__)
SP_SYNCED_CACHE_BACKENDS = frozenset({"tea_cache", "sea_cache"})

SELECTABLE_ROLES: tuple[str, ...] = ("dit", "text_encoder", "image_encoder", "audio_encoder", "vae")
ALL_ROLES: tuple[str, ...] = SELECTABLE_ROLES + ("other",)


class Mode(str, Enum):
    """Published offload granularities, independent of execution capability."""

    MODULE = "module"
    LAYER = "layer"


class WeightTransfer(str, Enum):
    """Published weight transports, independent of process groups."""

    RANK_LOCAL = "rank-local"
    ALLGATHER = "allgather"


class Preset(str, Enum):
    """Published preset choices."""

    NONE = "none"
    MODULE = "module"
    LAYERWISE = "layerwise"
    DISTRIBUTED_LAYERWISE = "distributed-layerwise"


@dataclass(frozen=True)
class ComponentSetting:
    """Complete settings for one component, without model or runtime state."""

    mode: Mode
    weight_transfer: WeightTransfer = WeightTransfer.RANK_LOCAL
    resident_layers: int = 0
    units: tuple[str, ...] = ()


@dataclass(frozen=True)
class Selector:
    """Role or exact-name selector; a null setting excludes its match."""

    key: str
    by: Literal["role", "name"]
    setting: ComponentSetting | None
    if_absent: Literal["error", "ignore"]
    if_no_blocks: Literal["error", "skip"]

    @property
    def uses_allgather(self) -> bool:
        """Excluded components never join a weight collective."""
        return self.setting is not None and self.setting.weight_transfer is WeightTransfer.ALLGATHER


@dataclass(frozen=True)
class HostPolicy:
    """Host registration controls; zero bytes means no configured limit."""

    pin_cpu_memory: bool
    registration_limit_bytes: int


@dataclass(frozen=True)
class PolicyOrigin:
    """Source metadata excluded from policy equality; canonical JSON is reusable."""

    kind: Literal["preset", "custom", "legacy"]
    preset: Preset | None
    legacy_fields: tuple[str, ...]
    canonical: str


@dataclass(frozen=True)
class OffloadPolicy:
    """Frozen policy transported independently of mutable configuration."""

    selectors: tuple[Selector, ...]
    host: HostPolicy
    origin: PolicyOrigin = field(compare=False)
    pending_resident_layers: int = 0

    def any_allgather(self) -> bool:
        """Return whether any included setting requests AllGather."""
        return any(s.uses_allgather for s in self.selectors)

    def resolve_for_model(self, model_class_name: str | None) -> OffloadPolicy:
        """Apply pending legacy counts only to declared resident-path models.

        Return a new policy with no pending state. Startup owns warning emission.
        """
        if not self.pending_resident_layers:
            return self
        selectors = tuple(
            replace(s, setting=replace(s.setting, resident_layers=self.pending_resident_layers))
            if s.key == "dit" and s.setting is not None and model_class_name in LEGACY_RESIDENT_DIT_MODELS
            else s
            for s in self.selectors
        )
        return replace(
            self,
            selectors=selectors,
            pending_resident_layers=0,
            origin=replace(self.origin, canonical=_canonical(selectors)),
        )

    def execution_facts(self) -> ExecutionOffloadFacts:
        """Return conservative engine facts without model, environment or logging."""
        from vllm_omni.diffusion.weight_management.interfaces import ExecutionOffloadFacts

        return ExecutionOffloadFacts(
            enabled=any(s.setting is not None for s in self.selectors),
            pin_memory=self.host.pin_cpu_memory,
            weight_collectives=self.any_allgather(),
            text_encoder_allgather=any(
                s.uses_allgather and (s.by == "name" or s.key == "text_encoder") for s in self.selectors
            ),
            whole_component_offload=any(
                s.setting is not None and s.setting.mode is Mode.MODULE for s in self.selectors
            ),
        )


@dataclass(frozen=True)
class ComponentRef:
    """Catalog facts sufficient for pure component selection."""

    name: str
    role: str
    hsdp_managed: bool


@dataclass(frozen=True)
class SelectedComponent:
    """Selected component with its complete winning setting."""

    name: str
    role: str
    key: str
    setting: ComponentSetting
    if_no_blocks: Literal["error", "skip"]


@dataclass(frozen=True)
class Selection:
    """Declaration-ordered matches and locally unmatched strict selectors."""

    selected: tuple[SelectedComponent, ...]
    resident_layers: Mapping[str, int]
    unmatched: tuple[str, ...]

    def __post_init__(self) -> None:
        """Own resident counts without retaining a caller's mutable mapping."""
        object.__setattr__(self, "resident_layers", FrozenMapping(self.resident_layers))


@dataclass(frozen=True)
class PolicyDocument:
    """Normalized strict selectors and reusable canonical JSON, without host state."""

    selectors: tuple[Selector, ...]
    canonical: str


def _canonical(selectors: tuple[Selector, ...]) -> str:
    """Serialize normalized selectors with every field and retained nulls."""
    return json.dumps(
        {
            "components": {
                s.key: None
                if s.setting is None
                else {
                    "mode": s.setting.mode.value,
                    "weight_transfer": s.setting.weight_transfer.value,
                    "resident_layers": s.setting.resident_layers,
                    "units": list(s.setting.units),
                }
                for s in selectors
            }
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _policy(
    selectors: Sequence[Selector],
    host: HostPolicy,
    *,
    kind: Literal["preset", "custom", "legacy"],
    preset: Preset | None = None,
    legacy_fields: tuple[str, ...] = (),
    pending_resident_layers: int = 0,
) -> OffloadPolicy | None:
    """Own ordered selectors and provenance; return None when nothing is selected."""
    ordered = tuple(sorted(selectors, key=lambda s: (s.by != "role", s.key)))
    if not any(s.setting is not None for s in ordered):
        return None
    return OffloadPolicy(
        ordered,
        host,
        PolicyOrigin(kind, preset, tuple(sorted(legacy_fields)), _canonical(ordered)),
        pending_resident_layers,
    )


def _setting(value: Mapping[object, object], key: str, default_mode: object) -> ComponentSetting:
    """Normalize one raw setting, raising ConfigError for P09–P18."""
    unknown = set(value) - {"mode", "weight_transfer", "resident_layers", "units"}
    if unknown:
        names = ", ".join(sorted(map(str, unknown)))
        raise ConfigError(
            f"unknown setting(s) {names} for components.{key}; "
            "choose from: mode, resident_layers, units, weight_transfer"
        )
    mode = value.get("mode", default_mode)
    if "mode" not in value and default_mode is None:
        raise ConfigError(f"components.{key} has no mode", fix=f"set components.{key}.mode or the top-level mode")
    if mode not in ("module", "layer"):
        raise ConfigError(f"components.{key}.mode must be one of: layer, module; got {mode!r}")
    transfer = value.get("weight_transfer", "rank-local")
    if transfer not in ("rank-local", "allgather"):
        raise ConfigError(f"components.{key}.weight_transfer must be one of: allgather, rank-local; got {transfer!r}")
    resident = value.get("resident_layers", 0)
    if type(resident) is not int or resident < 0:
        raise ConfigError(f"components.{key}.resident_layers must be a non-negative integer; got {resident!r}")
    units = value.get("units", [])
    if isinstance(units, str):
        units = [units]
    if not isinstance(units, list) or any(not isinstance(unit, str) or not unit for unit in units):
        raise ConfigError(f"components.{key}.units must be a non-empty string or a non-empty list of non-empty strings")
    if mode == "module" and transfer == "allgather":
        raise ConfigError(
            f"components.{key}: mode='module' cannot use weight_transfer='allgather'; "
            "AllGather is used only by streamed blocks",
            fix="use mode='layer', or weight_transfer='rank-local'",
        )
    if resident and transfer == "allgather":
        raise ConfigError(f"components.{key}: resident_layers={resident} requires weight_transfer='rank-local'")
    if (units or resident) and mode != "layer":
        field_name = "units" if units else "resident_layers"
        raise ConfigError(f"components.{key}: {field_name} requires mode='layer'")
    if units and resident:
        raise ConfigError(f"components.{key}: units cannot be combined with resident_layers")
    return ComponentSetting(Mode(mode), WeightTransfer(transfer), resident, tuple(dict.fromkeys(units)))


def parse_policy_document(value: object) -> PolicyDocument:
    """Parse JSON or a mapping into complete strict selectors; raise P04–P18 ConfigError.

    Empty units denotes no named groups so canonical default settings round-trip.
    No configuration, model, environment or implementation is consulted.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as exc:
            raise ConfigError(f"diffusion_offload_policy is not valid JSON: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ConfigError(f"diffusion_offload_policy must be a JSON object or a mapping, got {type(value).__name__}")
    unknown = set(value) - {"mode", "components"}
    if unknown:
        names = ", ".join(sorted(map(str, unknown)))
        raise ConfigError(f"unknown diffusion_offload_policy field(s): {names}; choose from: components, mode")
    components = value.get("components")
    if not isinstance(components, Mapping) or not components:
        raise ConfigError(
            "diffusion_offload_policy requires a non-empty 'components' mapping",
            fix="use --diffusion-offload none to disable offload",
        )
    if any(not isinstance(key, str) or not key for key in components):
        raise ConfigError("diffusion_offload_policy.components keys must be non-empty strings")
    if "other" in components:
        raise ConfigError(
            "role 'other' cannot be selected for offload; components with role other stay on the accelerator"
        )
    if "mode" in value and value["mode"] not in ("module", "layer"):
        raise ConfigError(f"diffusion_offload_policy.mode must be one of: layer, module; got {value['mode']!r}")
    selectors = []
    for key in sorted(components, key=lambda key: (key not in ALL_ROLES, key)):
        raw = components[key]
        if raw is not None and not isinstance(raw, Mapping):
            raise ConfigError(f"components.{key} must be a mapping or null, got {type(raw).__name__}")
        setting = None if raw is None else _setting(raw, key, value.get("mode"))
        selectors.append(Selector(key, "role" if key in ALL_ROLES else "name", setting, "error", "error"))
    ordered = tuple(selectors)
    return PolicyDocument(ordered, _canonical(ordered))


def merge_offload_pair(base: Mapping[str, object], overlay: Mapping[str, object]) -> dict[str, object]:
    """Merge sources atomically for the preset/custom pair, returning a new mapping.

    Null choices are unspecified. A non-null choice (including "none")
    replaces both lower choices. Both inputs are
    checked separately and raise ConfigError for a same-source pair; unrelated
    fields keep ordinary shallow-overlay semantics. Inputs are never mutated.
    """
    keys = ("diffusion_offload", "diffusion_offload_policy")
    for source in (base, overlay):
        if all(source.get(key) is not None for key in keys):
            raise ConfigError(
                "--diffusion-offload and --diffusion-offload-policy are mutually exclusive within one config source",
                fix="keep only one of them",
            )
    merged = dict(base)
    if any(overlay.get(key) is not None for key in keys):
        for key in keys:
            merged.pop(key, None)
    merged.update((key, value) for key, value in overlay.items() if key not in keys or value is not None)
    return merged


_MODULE_ROLES = ("dit", "image_encoder", "text_encoder")


def parse_policy_choice(preset: object, document: object, *, host: HostPolicy) -> OffloadPolicy | None:
    """Parse one source's exclusive preset/document, raising P02/P03 or document errors."""
    merge_offload_pair({}, {"diffusion_offload": preset, "diffusion_offload_policy": document})
    if document is not None:
        parsed = parse_policy_document(document)
        return _policy(parsed.selectors, host, kind="custom")
    if preset is None or preset == Preset.NONE:
        return None
    if preset not in tuple(Preset):
        raise ConfigError(
            f"unknown --diffusion-offload preset {preset!r}; "
            "choose from: none, module, layerwise, distributed-layerwise"
        )
    choice = Preset(preset)
    mode = Mode.MODULE if choice is Preset.MODULE else Mode.LAYER
    transfer = WeightTransfer.ALLGATHER if choice is Preset.DISTRIBUTED_LAYERWISE else WeightTransfer.RANK_LOCAL
    roles = _MODULE_ROLES if choice is Preset.MODULE else ("dit",)
    return _policy(
        tuple(Selector(role, "role", ComponentSetting(mode, transfer), "ignore", "error") for role in roles),
        host,
        kind="preset",
        preset=choice,
    )


def resolve_selection(
    policy: OffloadPolicy,
    refs: Sequence[ComponentRef],
    *,
    pipeline: str,
    data_parallel_size: int = 1,
    enable_prompt_embed_cache: bool = False,
) -> Selection:
    """Resolve complete name overrides, counts and local misses in declaration order.

    Raise L02–L05 PlanningError using explicit cache/DP facts; unmatched keys are
    returned for replica-wide L01 confirmation. No configuration is read.
    """
    roles = {s.key: s for s in policy.selectors if s.by == "role"}
    names = {s.key: s for s in policy.selectors if s.by == "name"}
    selected: list[SelectedComponent] = []
    for ref in refs:
        selector = names.get(ref.name)
        if selector is not None and ref.role == "other":
            raise PlanningError(
                f"component {ref.name!r} has role 'other' and cannot be selected by key {selector.key!r}"
            )
        if selector is None:
            selector = roles.get(ref.role)
        if selector is None or selector.setting is None:
            continue
        setting = selector.setting
        if ref.hsdp_managed:
            suggested = json.dumps({"components": {ref.name: {"mode": "layer", "weight_transfer": "allgather"}}})
            raise PlanningError(
                f"component {ref.name!r} is managed by HSDP and cannot be offloaded under --weight-backend unified",
                fix=f"either keep HSDP and remove {selector.key!r} from the offload policy, "
                f"or disable HSDP and use '{suggested}'",
            )
        if (
            selector.by == "name"
            and ref.role == "text_encoder"
            and setting.weight_transfer is WeightTransfer.ALLGATHER
            and data_parallel_size > 1
            and enable_prompt_embed_cache
        ):
            raise PlanningError(
                f"prompt embedding cache cannot be combined with text encoder component {ref.name!r} "
                f"weight_transfer='allgather' when data_parallel_size={data_parallel_size} > 1: "
                "rank-local cache hits would skip different encoder collectives",
                fix="use weight_transfer='rank-local' for the text encoder, or disable enable_prompt_embed_cache",
            )
        selected.append(SelectedComponent(ref.name, ref.role, selector.key, setting, selector.if_no_blocks))
    ref_names = {ref.name for ref in refs}
    ref_roles = {ref.role for ref in refs}
    unmatched = tuple(
        sorted(
            s.key
            for s in policy.selectors
            if s.if_absent == "error" and s.key not in (ref_roles if s.by == "role" else ref_names)
        )
    )
    resident_counts: dict[str, int] = {}
    for role in sorted({item.role for item in selected}):
        counted = [
            item
            for item in selected
            if item.role == role
            and item.setting.mode is Mode.LAYER
            and item.setting.weight_transfer is WeightTransfer.RANK_LOCAL
            and item.setting.resident_layers
        ]
        counts = sorted({item.setting.resident_layers for item in counted})
        if len(counts) > 1:
            keys = sorted({item.key for item in counted})
            raise PlanningError(
                f"role {role!r} has different resident_layers {counts} on keys {keys}; "
                "resident layers are counted per role",
                fix="give resident_layers once, on the role key",
            )
        if counts:
            resident_counts[role] = counts[0]
    return Selection(tuple(selected), resident_counts, unmatched)


LEGACY_RESIDENT_DIT_MODELS: frozenset[str] = frozenset(
    {
        "Magi2VideoPipeline",
        "MiniMaxH3Pipeline",
        "TaoMateH3Pipeline",
        "TaoMateR1Pipeline",
        "MiniMaxH3ModularPipeline",
        "MiniMaxH3ImagePipeline",
        "Kandinsky6TI2VAPipeline",
        "MOSSImagePipeline",
        "PAN2ModularPipeline",
    }
)


def parse_legacy_offload_config(value: object, *, host: HostPolicy) -> OffloadPolicy | None:
    """Translate the shared compact schema into strict unified role selectors."""
    try:
        parsed = parse_diffusion_offload_config(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(str(exc)) from exc
    if parsed is None:
        return None
    if parsed.pin_memory is not None:
        host = replace(host, pin_cpu_memory=parsed.pin_memory)
    mode = Mode(parsed.mode.value)
    selectors = []
    for role, options in parsed.layer_options.items():
        transfer = (
            WeightTransfer(options.weight_transfer.value) if options.weight_transfer else WeightTransfer.RANK_LOCAL
        )
        setting = ComponentSetting(mode, transfer, options.resident_layers)
        selectors.append(Selector(role, "role", setting, "error", "error"))
    return _policy(selectors, host, kind="legacy", legacy_fields=("diffusion_offload_config",))


def translate_legacy_flags(
    *,
    host: HostPolicy,
    enable_cpu_offload: bool = False,
    enable_layerwise_offload: bool = False,
    enable_distributed_layerwise_offload: bool = False,
    dlo_use_allgather: bool = True,
    dlo_resident_layers: int = 0,
) -> OffloadPolicy | None:
    """Translate old flags with DLO/layer/module priority and deferred resident counts.

    Raise ConfigError with old tuning diagnostics. Counts without distributed
    enablement are ignored; startup owns warnings and model-specific resolution.
    """
    if type(dlo_resident_layers) is not int or dlo_resident_layers < 0:
        raise ConfigError(f"dlo_resident_layers must be a non-negative integer, got {dlo_resident_layers!r}")
    if dlo_resident_layers and dlo_use_allgather:
        raise ConfigError(
            "dlo_resident_layers requires the DiT DLO transfer to be rank-local; set dlo_use_allgather=False"
        )
    fields = tuple(
        key
        for key, enabled in (
            ("enable_cpu_offload", enable_cpu_offload),
            ("enable_layerwise_offload", enable_layerwise_offload),
            ("enable_distributed_layerwise_offload", enable_distributed_layerwise_offload),
            ("dlo_use_allgather", not dlo_use_allgather),
            ("dlo_resident_layers", bool(dlo_resident_layers)),
        )
        if enabled
    )
    selectors: tuple[Selector, ...]
    if enable_distributed_layerwise_offload or enable_layerwise_offload:
        transfer = (
            WeightTransfer.ALLGATHER
            if enable_distributed_layerwise_offload and dlo_use_allgather
            else WeightTransfer.RANK_LOCAL
        )
        selectors = (
            Selector("dit", "role", ComponentSetting(Mode.LAYER, transfer), "ignore", "error"),
            Selector("text_encoder", "role", ComponentSetting(Mode.LAYER), "ignore", "skip"),
        )
    elif enable_cpu_offload:
        selectors = tuple(
            Selector(role, "role", ComponentSetting(Mode.MODULE), "ignore", "error") for role in _MODULE_ROLES
        )
    else:
        return None
    return _policy(
        selectors,
        host,
        kind="legacy",
        legacy_fields=fields,
        pending_resident_layers=dlo_resident_layers if enable_distributed_layerwise_offload else 0,
    )


def _value(config: object, name: str, default: object = None):
    """Read one field from a raw source or a configuration record."""
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


def registration_limit(value: object) -> float:
    """Validate the public GiB input, including numeric strings, with P24 text."""
    try:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError
        limit = float(value)
        if not math.isfinite(limit) or limit < 0:
            raise ValueError
    except (ValueError, OverflowError) as exc:
        raise ConfigError(f"host_registration_limit_gib must be a finite number >= 0; got {value!r}") from exc
    return limit


def reject_unified_only_fields(config: object) -> None:
    """Reject active unified controls in legacy while retaining the none spelling."""
    names = [name for name in ("diffusion_offload_policy", "max_lora_rank") if _value(config, name) is not None]
    if _value(config, "diffusion_offload") not in (None, "none"):
        names.insert(0, "diffusion_offload")
    if registration_limit(_value(config, "host_registration_limit_gib", 0) or 0) > 0:
        names.append("host_registration_limit_gib")
    if names:
        flag = names[0]
        raise ConfigError(
            f"{flag} requires --weight-backend unified",
            fix=f"pass --weight-backend unified, or remove {flag}",
        )


def check_migration(config: object) -> None:
    """Reject obsolete registration and HWR inputs before their legacy validators."""
    value = _value(config, "dlo_host_registration_limit_gib", 0)
    try:
        positive = float(value or 0) > 0
    except (ValueError, TypeError):
        positive = False
    if positive:
        error = ConfigError(
            "--dlo-host-registration-limit-gib is not used by --weight-backend unified",
            fix=f"use --diffusion-host-registration-limit-gib {value}",
        )
        error.stage_id = _value(config, "stage_id")
        raise error
    mode = _value(config, "host_weight_runtime_mode", "disabled")
    root = _value(config, "host_weight_runtime_root")
    if mode != "disabled" or root is not None:
        error = ConfigError(
            f"Host Weight Runtime options (host_weight_runtime_mode={mode!r}, host_weight_runtime_root={root!r}) "
            "are not used by --weight-backend unified; host weights are built from the checkpoint at "
            "every start and shared within one deployment automatically",
            fix="remove --host-weight-runtime-mode and --host-weight-runtime-root",
        )
        error.stage_id = _value(config, "stage_id")
        raise error


def _fold_environment(config: object) -> None:
    """Capture prompt-cache overrides once at terminal config construction."""
    value = os.environ.get("OMNI_DIFFUSION_PROMPT_EMBED_CACHE")
    if value is not None:
        normalized = value.strip().lower()
        if normalized not in {"1", "0", "true", "false", "yes", "no", "on", "off"}:
            raise ConfigError(
                f"OMNI_DIFFUSION_PROMPT_EMBED_CACHE={value!r} is not a boolean; "
                "use one of 1, 0, true, false, yes, no, on, off"
            )
        setattr(config, "enable_prompt_embed_cache", normalized in {"1", "true", "yes", "on"})
    value = os.environ.get("OMNI_DIFFUSION_PROMPT_EMBED_CACHE_SIZE")
    if value is not None:
        try:
            size = int(value)
            if size <= 0:
                raise ValueError
        except ValueError as exc:
            raise ConfigError(f"OMNI_DIFFUSION_PROMPT_EMBED_CACHE_SIZE={value!r} must be a positive integer") from exc
        setattr(config, "prompt_embed_cache_size", size)


def validate_lora_rank(value: object) -> None:
    """Validate an explicit public diffusion rank against vLLM's supported Literal."""
    if value is None:
        return
    from vllm.config.lora import MaxLoRARanks

    values = get_args(MaxLoRARanks)
    if type(value) is not int or value not in values:
        raise ConfigError(f"--diffusion-max-lora-rank must be one of {values}; got {value!r}")


def _parse_config(config: object) -> OffloadPolicy | None:
    """Parse and validate resolved fields without reading environment or logging."""
    check_migration(config)
    validate_lora_rank(_value(config, "max_lora_rank"))
    if _value(config, "enable_submodule_offload", False):
        raise ConfigError("unified does not yet support enable_submodule_offload", fix="use an explicit offload policy")
    cache_config = _value(config, "cache_config")
    if _value(cache_config, "minimax_h3_adaln_offload") is True:
        raise ConfigError(
            "cache_config.minimax_h3_adaln_offload=true is replaced by the offload policy "
            "under --weight-backend unified",
            fix='use --diffusion-offload-policy \'{"components": {"dit": {"mode": "layer", "units": "adaln"}}}\'',
        )
    limit_value = _value(config, "host_registration_limit_gib", 0)
    limit = registration_limit(limit_value)
    numerator, denominator = limit.as_integer_ratio()
    limit_bytes = numerator * (1 << 30) // denominator
    if limit > 0 and limit_bytes == 0:
        raise ConfigError("a positive host_registration_limit_gib must represent at least one byte")
    host = HostPolicy(_value(config, "pin_cpu_memory", True), limit_bytes)
    structured = parse_legacy_offload_config(_value(config, "diffusion_offload_config"), host=host)
    flags = translate_legacy_flags(
        host=host,
        enable_cpu_offload=_value(config, "enable_cpu_offload", False),
        enable_layerwise_offload=_value(config, "enable_layerwise_offload", False),
        enable_distributed_layerwise_offload=_value(config, "enable_distributed_layerwise_offload", False),
        dlo_use_allgather=_value(config, "dlo_use_allgather", True),
        dlo_resident_layers=_value(config, "dlo_resident_layers", 0),
    )
    if structured is not None:
        conflicts = []
        if _value(config, "dlo_use_allgather", True) is not True:
            conflicts.append("dlo_use_allgather")
        if _value(config, "dlo_resident_layers", 0):
            conflicts.append("dlo_resident_layers")
        if conflicts:
            raise ConfigError(
                "diffusion_offload_config cannot be combined with legacy DLO option(s): " + ", ".join(conflicts)
            )
        if flags is not None:
            old_setting = structured.selectors[0].setting
            flag_setting = flags.selectors[0].setting
            assert old_setting is not None and flag_setting is not None
            old_distributed = structured.any_allgather() or any(
                s.setting is not None and s.setting.resident_layers for s in structured.selectors
            )
            flag_distributed = _value(config, "enable_distributed_layerwise_offload", False)
            if old_setting.mode != flag_setting.mode or (
                old_setting.mode is Mode.LAYER and old_distributed != flag_distributed
            ):
                raise ConfigError("diffusion_offload_config cannot be combined with legacy enable_*_offload flags")
        if host.pin_cpu_memory is False and structured.host.pin_cpu_memory is True:
            raise ConfigError(
                "diffusion_offload_config.pin_memory=true conflicts with pin_cpu_memory=false",
                fix="remove pin_memory from --diffusion-offload-config and use --pin-cpu-memory or --no-pin-cpu-memory",
            )
        host = structured.host
    legacy = structured or flags
    preset = _value(config, "diffusion_offload")
    document = _value(config, "diffusion_offload_policy")
    policy = parse_policy_choice(preset, document, host=host)
    if preset is None and document is None:
        policy = legacy
    elif legacy is not None and (
        policy is None
        or policy.origin.canonical != legacy.origin.canonical
        or policy.pending_resident_layers != legacy.pending_resident_layers
    ):
        new_flag = "--diffusion-offload-policy" if document is not None else "--diffusion-offload"
        canonical = policy.origin.canonical if policy is not None else '{"components":{}}'
        raise ConfigError(
            f"legacy offload option(s) {', '.join(legacy.origin.legacy_fields)} translate to "
            f"{legacy.origin.canonical}, which conflicts with {new_flag}={canonical}",
            fix="remove the legacy option(s)",
        )
    if limit > 0 and (policy is None or not host.pin_cpu_memory):
        raise ConfigError(
            f"host_registration_limit_gib={limit_value} requires an offload policy and pin_cpu_memory=true"
        )
    if policy is None:
        return None
    parallel = _value(config, "parallel_config")
    dp = _value(parallel, "data_parallel_size", 1) or 1
    cfg = _value(parallel, "cfg_parallel_size", 1)
    sp = _value(parallel, "sequence_parallel_size", 1) or 1
    backend = _value(config, "cache_backend", "none")
    if policy.any_allgather() and backend not in (None, "none"):
        if dp > 1 or cfg > 1:
            raise ConfigError(
                f"cache acceleration (cache_backend={backend!r}) cannot be combined with weight_transfer='allgather' "
                f"when data_parallel_size={dp} or cfg_parallel_size={cfg} is greater than 1: ranks would skip "
                "different blocks and the AllGather order would diverge",
                fix="set --cache-backend none, or use weight_transfer='rank-local'",
            )
        if sp > 1 and backend not in SP_SYNCED_CACHE_BACKENDS:
            raise ConfigError(
                f"cache_backend={backend!r} does not synchronize block-skip decisions across the sequence-parallel "
                f"group (sequence_parallel_size={sp}) and cannot be combined with weight_transfer='allgather'",
                fix="use weight_transfer='rank-local', or a cache backend that synchronizes skips "
                "across the SP group: sea_cache, tea_cache",
            )
    if (
        dp > 1
        and _value(config, "enable_prompt_embed_cache", False)
        and any(s.by == "role" and s.key == "text_encoder" and s.uses_allgather for s in policy.selectors)
    ):
        raise ConfigError(
            "prompt embedding cache cannot be combined with text_encoder weight_transfer='allgather' when "
            f"data_parallel_size={dp} > 1: rank-local cache hits would skip different encoder collectives",
            fix="use weight_transfer='rank-local' for the text encoder, or disable enable_prompt_embed_cache",
        )
    return policy


def parse_unified_config(config: object) -> OffloadPolicy | None:
    """Fold environment, validate unified combinations and cache a frozen policy."""
    try:
        _fold_environment(config)
        policy = _parse_config(config)
    except ConfigError as exc:
        exc.stage_id = _value(config, "stage_id")
        raise
    setattr(config, "_offload_policy", policy)
    return policy


def cached_policy(config: object) -> OffloadPolicy | None:
    """Return or reconstruct cached policy without environment reads or logs."""
    try:
        return getattr(config, "_offload_policy")
    except AttributeError:
        policy = _parse_config(config)
        try:
            setattr(config, "_offload_policy", policy)
        except (AttributeError, TypeError):
            pass
        return policy


def check_late(config: object) -> None:
    """Reject pre-sharded HSDP features after explicit or detected quantization."""
    if _value(config, "hsdp_weight_load_strategy", "full") != "pre_sharded":
        return
    quant = _value(config, "quantization_config")
    feature = None
    if _value(config, "lora_path"):
        feature = "LoRA (lora_path)"
    elif _value(config, "max_lora_rank") is not None:
        feature = "dynamic LoRA (max_lora_rank)"
    elif quant is not None:
        method = quant.get("method", quant) if isinstance(quant, Mapping) else quant
        if not isinstance(method, str):
            method = method.get_name()
        feature = f"quantization ({method})"
    if feature is not None:
        exc = ConfigError(
            f"hsdp_weight_load_strategy='pre_sharded' does not support {feature}",
            fix="use --hsdp-weight-load-strategy full",
        )
        exc.stage_id = _value(config, "stage_id")
        raise exc


LEGACY_VAE_LIFECYCLE_MODELS = {
    "MiniMaxH3Pipeline": "recipes/MiniMaxAI/MiniMax-H3.md",
    "MiniMaxH3ModularPipeline": "recipes/MiniMaxAI/MiniMax-H3.md",
    "WanS2VPipeline": "recipes/Wan-AI/Wan2.2-S2V.md",
    "Magi2Pipeline": "recipes/SandAI/MAGI-2-preview/MAGI-2-preview-L20X.md",
    "JoyImageEditPipeline": "recipes/JD/JoyAI-Image-Edit.md",
    "LingBotVideoPipeline": "recipes/Robbyant/LingBot-Video.md",
}


def startup_policy(config: object, *, log: bool) -> OffloadPolicy | None:
    """Resolve model compatibility and emit startup-only policy and migration hints."""
    policy = cached_policy(config)
    model = _value(config, "model_class_name")
    resolved = policy.resolve_for_model(model) if policy is not None else None
    if not log:
        return resolved
    from vllm_omni.diffusion.weight_management.observability import log_event

    if resolved is not None:
        log_event(
            logger,
            "policy",
            kind=resolved.origin.kind,
            preset=resolved.origin.preset,
            legacy_fields=resolved.origin.legacy_fields,
            canonical=resolved.origin.canonical,
            pin_cpu_memory=resolved.host.pin_cpu_memory,
            registration_limit_bytes=resolved.host.registration_limit_bytes,
        )

    old_flags = (
        any(
            _value(config, name, False)
            for name in ("enable_cpu_offload", "enable_layerwise_offload", "enable_distributed_layerwise_offload")
        )
        or _value(config, "diffusion_offload_config") is not None
    )
    if resolved is not None and resolved.origin.kind != "legacy" and old_flags:
        logger.warning("legacy offload options duplicate the offload policy; remove the legacy option(s)")
    count = _value(config, "dlo_resident_layers", 0)
    if count and (
        not _value(config, "enable_distributed_layerwise_offload", False) or model not in LEGACY_RESIDENT_DIT_MODELS
    ):
        log_event(logger, "legacy_resident_ignored", level=logging.WARNING, model=model, resident_layers=count)

    if resolved is not None and resolved.origin.kind == "legacy" and model in LEGACY_VAE_LIFECYCLE_MODELS:
        suggested = _canonical(
            resolved.selectors + (Selector("vae", "role", ComponentSetting(Mode.MODULE), "error", "error"),)
        )
        log_event(
            logger,
            "legacy_vae_hint",
            level=logging.WARNING,
            model=model,
            recipe=LEGACY_VAE_LIFECYCLE_MODELS[model],
            suggested=suggested,
            reason=(
                "the legacy pipeline moves DiT or resident layers around VAE use; "
                "the recipe selects vae with a custom policy"
            ),
        )

    return resolved


def json_schema() -> dict[str, object]:
    """Return a fresh documentation schema including resolved-mode combinations.

    JSON Schema considers integral floats integers; runtime requires Python int
    counts. Empty units is accepted for canonical round-tripping. No dependency
    on a schema validator is required by the runtime parser.
    """
    properties = {
        "mode": {"enum": ["module", "layer"]},
        "weight_transfer": {"enum": ["rank-local", "allgather"], "default": "rank-local"},
        "resident_layers": {"type": "integer", "minimum": 0, "default": 0},
        "units": {
            "oneOf": [
                {"type": "string", "minLength": 1},
                {"type": "array", "items": {"type": "string", "minLength": 1}},
            ]
        },
    }
    definitions: dict[str, object] = {}
    for default_mode in (None, "module", "layer"):
        variants = []
        for mode in ("module", "layer"):
            variant: dict[str, object] = {
                "type": "object",
                "additionalProperties": False,
                "properties": {**properties, "mode": {"const": mode}},
            }
            if mode != default_mode:
                variant["required"] = ["mode"]
            if mode == "module":
                variant["properties"] = {
                    **properties,
                    "mode": {"const": mode},
                    "weight_transfer": {"const": "rank-local"},
                    "resident_layers": {"const": 0},
                    "units": {"type": "array", "maxItems": 0},
                }
            else:
                variant["allOf"] = [
                    {
                        "if": {
                            "required": ["weight_transfer"],
                            "properties": {"weight_transfer": {"const": "allgather"}},
                        },
                        "then": {"properties": {"resident_layers": {"const": 0}}},
                    },
                    {
                        "if": {"required": ["resident_layers"], "properties": {"resident_layers": {"minimum": 1}}},
                        "then": {"properties": {"units": {"type": "array", "maxItems": 0}}},
                    },
                ]
            variants.append(variant)
        definitions[default_mode or "setting"] = {"oneOf": [{"type": "null"}, *variants]}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://docs.vllm.ai/projects/vllm-omni/schemas/diffusion-offload-policy-v1.json",
        "title": "diffusion_offload_policy",
        "type": "object",
        "additionalProperties": False,
        "required": ["components"],
        "properties": {
            "mode": {"enum": ["module", "layer"]},
            "components": {
                "type": "object",
                "minProperties": 1,
                "propertyNames": {"type": "string", "minLength": 1, "not": {"const": "other"}},
            },
        },
        "$defs": definitions,
        "allOf": [
            {
                "if": {"required": ["mode"], "properties": {"mode": {"const": mode}}},
                "then": {"properties": {"components": {"additionalProperties": {"$ref": f"#/$defs/{mode}"}}}},
            }
            for mode in ("module", "layer")
        ]
        + [
            {
                "if": {"not": {"required": ["mode"]}},
                "then": {"properties": {"components": {"additionalProperties": {"$ref": "#/$defs/setting"}}}},
            }
        ],
    }

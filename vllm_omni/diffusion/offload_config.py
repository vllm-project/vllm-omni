# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared schema for the compact diffusion_offload_config option."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

DIT_COMPONENT = "dit"
TEXT_ENCODER_COMPONENT = "text_encoder"
OFFLOAD_COMPONENTS = frozenset({DIT_COMPONENT, TEXT_ENCODER_COMPONENT})
DEFAULT_OFFLOAD_COMPONENTS = frozenset({DIT_COMPONENT})

_KeyT = TypeVar("_KeyT")
_ValueT = TypeVar("_ValueT")


@dataclass(frozen=True, eq=False)
class FrozenMapping(Mapping[_KeyT, _ValueT]):
    """Small immutable mapping that remains safe to pickle between workers."""

    _items: tuple[tuple[_KeyT, _ValueT], ...]

    def __init__(self, value: Mapping[_KeyT, _ValueT]) -> None:
        object.__setattr__(self, "_items", tuple(value.items()))

    def __getitem__(self, key: _KeyT) -> _ValueT:
        for candidate, value in self._items:
            if candidate == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[_KeyT]:
        return (key for key, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)


class OffloadMode(str, Enum):
    """User-facing offload granularity."""

    MODULE = "module"
    LAYER = "layer"


class CheckpointReadBackend(str, Enum):
    """File access for checkpoint-backed distributed layerwise offload."""

    MMAP = "mmap"
    DIRECT_IO = "direct_io"


class DLOTransfer(str, Enum):
    """How one component's next block reaches the device."""

    ALLGATHER = "allgather"
    RANK_LOCAL = "rank-local"


@dataclass(frozen=True)
class LayerOffloadOptions:
    """Layer-mode settings for one selected diffusion component."""

    weight_transfer: DLOTransfer | None = None
    resident_layers: int = 0


@dataclass(frozen=True)
class ParsedDiffusionOffloadConfig:
    """Validated internal form of the raw public offload mapping."""

    mode: OffloadMode
    components: frozenset[str]
    layer_options: Mapping[str, LayerOffloadOptions]
    pin_memory: bool | None = None
    checkpoint_read_backend: CheckpointReadBackend | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "layer_options", FrozenMapping(self.layer_options))


_EnumT = TypeVar("_EnumT", bound=Enum)


def _parse_enum(value: Any, enum_type: type[_EnumT], label: str) -> _EnumT:
    if isinstance(value, enum_type):
        return value
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string, got {type(value).__name__}")
    try:
        return enum_type(value)
    except ValueError as exc:
        choices = ", ".join(item.value for item in enum_type)
        raise ValueError(f"Unknown {label} {value!r}; choose from: {choices}") from exc


def _validate_string_keys(value: Mapping[Any, Any], label: str) -> None:
    if any(not isinstance(key, str) for key in value):
        raise TypeError(f"{label} keys must be strings")


def _parse_layer_options(component: str, value: Any) -> LayerOffloadOptions:
    if not isinstance(value, Mapping):
        raise TypeError(
            f"diffusion_offload_config.layer_options[{component!r}] must be a mapping, got {type(value).__name__}"
        )
    _validate_string_keys(value, f"diffusion_offload_config.layer_options[{component!r}]")
    unknown = sorted(set(value) - {"weight_transfer", "resident_layers"})
    if unknown:
        raise ValueError(
            f"Unknown diffusion offload setting(s) for {component}: {', '.join(unknown)}; "
            "choose from: weight_transfer, resident_layers"
        )
    weight_transfer = (
        _parse_enum(value["weight_transfer"], DLOTransfer, "offload transfer") if "weight_transfer" in value else None
    )
    resident_layers = value.get("resident_layers", 0)

    if type(resident_layers) is not int or resident_layers < 0:
        raise ValueError(f"resident_layers for {component} must be a non-negative integer")
    if component != DIT_COMPONENT and resident_layers:
        raise ValueError("resident_layers currently supports only the 'dit' component")
    return LayerOffloadOptions(weight_transfer, resident_layers)


def parse_diffusion_offload_config(value: Any) -> ParsedDiffusionOffloadConfig | None:
    """Validate the compact ``diffusion_offload_config`` public API."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(f"diffusion_offload_config must be a mapping, got {type(value).__name__}")

    _validate_string_keys(value, "diffusion_offload_config")
    unknown = sorted(set(value) - {"mode", "components", "layer_options", "pin_memory", "checkpoint_read_backend"})
    if unknown:
        raise ValueError(
            f"Unknown diffusion_offload_config field(s): {', '.join(unknown)}; "
            "choose from: mode, components, layer_options, pin_memory, checkpoint_read_backend"
        )
    if "mode" not in value:
        raise ValueError("diffusion_offload_config requires 'mode'")
    if "components" not in value:
        raise ValueError("diffusion_offload_config requires 'components'")

    mode = _parse_enum(value["mode"], OffloadMode, "diffusion offload mode")
    components = parse_offload_components(value["components"])

    raw_layer_options = value.get("layer_options", {})
    if not isinstance(raw_layer_options, Mapping):
        raise TypeError("diffusion_offload_config.layer_options must be a mapping")
    _validate_string_keys(raw_layer_options, "diffusion_offload_config.layer_options")
    unselected_options = sorted(set(raw_layer_options) - components)
    if unselected_options:
        raise ValueError(
            "diffusion_offload_config.layer_options requires selecting the same component(s): "
            + ", ".join(unselected_options)
        )
    layer_options = {
        component: _parse_layer_options(component, raw_layer_options.get(component, {}))
        for component in sorted(components)
    }

    pin_memory = value.get("pin_memory")
    if pin_memory is not None and type(pin_memory) is not bool:
        raise TypeError("diffusion_offload_config.pin_memory must be a bool")

    checkpoint_read_backend = (
        _parse_enum(value["checkpoint_read_backend"], CheckpointReadBackend, "checkpoint_read_backend")
        if "checkpoint_read_backend" in value
        else None
    )
    if checkpoint_read_backend is not None and mode is not OffloadMode.LAYER:
        raise ValueError("checkpoint_read_backend requires mode='layer'")
    if checkpoint_read_backend is CheckpointReadBackend.DIRECT_IO and any(
        settings.weight_transfer is DLOTransfer.ALLGATHER for settings in layer_options.values()
    ):
        raise ValueError("checkpoint_read_backend='direct_io' requires rank-local weight transfers")

    if mode is OffloadMode.MODULE and raw_layer_options:
        raise ValueError(
            "diffusion_offload_config.layer_options requires mode='layer'; "
            f"configured for: {', '.join(sorted(raw_layer_options))}"
        )
    dit = layer_options.get(DIT_COMPONENT)
    if dit is not None and dit.resident_layers and dit.weight_transfer is DLOTransfer.ALLGATHER:
        raise ValueError("resident_layers requires dit.weight_transfer='rank-local'")

    return ParsedDiffusionOffloadConfig(
        mode=mode,
        components=components,
        layer_options=layer_options,
        pin_memory=pin_memory,
        checkpoint_read_backend=checkpoint_read_backend,
    )


def parse_offload_components(value: Collection[str]) -> frozenset[str]:
    """Validate an internal component collection."""
    if isinstance(value, (str, Mapping)) or not isinstance(value, Collection):
        raise TypeError("diffusion_offload_config.components must be a non-empty list of component names")
    if any(not isinstance(item, str) for item in value):
        raise TypeError("offload component entries must be strings")
    components = frozenset(value)
    if not components:
        raise ValueError("offload components must not be empty")
    unknown = sorted(components - OFFLOAD_COMPONENTS)
    if unknown:
        choices = ", ".join(sorted(OFFLOAD_COMPONENTS))
        raise ValueError(f"Unknown diffusion offload component(s): {', '.join(unknown)}; choose from: {choices}")
    return components

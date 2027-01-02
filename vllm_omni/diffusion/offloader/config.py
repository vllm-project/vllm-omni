# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Public diffusion CPU-offload configuration helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from vllm_omni.diffusion.offload_config import (
    DEFAULT_OFFLOAD_COMPONENTS,
    DIT_COMPONENT,
    OFFLOAD_COMPONENTS,
    TEXT_ENCODER_COMPONENT,
    CheckpointReadBackend,
    DLOTransfer,
    OffloadMode,
    ParsedDiffusionOffloadConfig,
    _parse_enum,
    _validate_string_keys,
    parse_diffusion_offload_config,
)
from vllm_omni.diffusion.offload_config import (
    FrozenMapping as _FrozenMapping,
)
from vllm_omni.diffusion.offload_config import (
    LayerOffloadOptions as LayerOffloadOptions,
)
from vllm_omni.diffusion.offload_config import (
    parse_offload_components as parse_offload_components,
)

from .offload_plan import BackingKind


class OffloadStrategy(str, Enum):
    """Resolved internal backend strategy."""

    NONE = "none"
    MODEL_LEVEL = "model_level"
    LAYER_WISE = "layer_wise"
    DISTRIBUTED_LAYER_WISE = "distributed_layer_wise"
    SUBMODULE = "submodule"


@dataclass(frozen=True)
class ResolvedOffload:
    """Canonical offload policy derived once from public or legacy inputs."""

    strategy: OffloadStrategy
    public: ParsedDiffusionOffloadConfig | None
    components: frozenset[str]
    transfers: Mapping[str, DLOTransfer]
    pin_memory: bool
    resident_layers: int
    checkpoint_read_backend: CheckpointReadBackend = CheckpointReadBackend.MMAP

    def __post_init__(self) -> None:
        object.__setattr__(self, "transfers", _FrozenMapping(self.transfers))

    def offloads(self, component: str) -> bool:
        return component in self.components

    def uses_allgather(self, component: str = DIT_COMPONENT) -> bool:
        try:
            return self.transfers[component] is DLOTransfer.ALLGATHER
        except KeyError as exc:
            raise ValueError(f"Unknown offload component {component!r}") from exc

    @property
    def any_allgather(self) -> bool:
        return self.strategy in (OffloadStrategy.DISTRIBUTED_LAYER_WISE, OffloadStrategy.SUBMODULE) and any(
            self.uses_allgather(component) for component in self.components
        )


_LEGACY_STRATEGY_FIELDS = {
    "enable_cpu_offload": OffloadStrategy.MODEL_LEVEL,
    "enable_layerwise_offload": OffloadStrategy.LAYER_WISE,
    "enable_distributed_layerwise_offload": OffloadStrategy.DISTRIBUTED_LAYER_WISE,
    "enable_submodule_offload": OffloadStrategy.SUBMODULE,
}
_LEGACY_STRATEGY_PRIORITY = (
    OffloadStrategy.SUBMODULE,
    OffloadStrategy.DISTRIBUTED_LAYER_WISE,
    OffloadStrategy.LAYER_WISE,
    OffloadStrategy.MODEL_LEVEL,
)


def _legacy_strategy(config: Any) -> OffloadStrategy:
    enabled = {strategy for field, strategy in _LEGACY_STRATEGY_FIELDS.items() if bool(getattr(config, field, False))}
    return next((strategy for strategy in _LEGACY_STRATEGY_PRIORITY if strategy in enabled), OffloadStrategy.NONE)


def _public_strategy(public: ParsedDiffusionOffloadConfig) -> OffloadStrategy:
    if public.mode is OffloadMode.MODULE:
        return OffloadStrategy.MODEL_LEVEL

    needs_distributed_backend = public.checkpoint_read_backend is not None or any(
        settings.weight_transfer is DLOTransfer.ALLGATHER or settings.resident_layers
        for settings in public.layer_options.values()
    )
    return OffloadStrategy.DISTRIBUTED_LAYER_WISE if needs_distributed_backend else OffloadStrategy.LAYER_WISE


def _validate_legacy_layer_options(config: Any, public: ParsedDiffusionOffloadConfig | None) -> None:
    """Reject ambiguous or invalid compatibility DLO tuning before loading."""
    resident_layers = getattr(config, "dlo_resident_layers", 0)
    if type(resident_layers) is not int or resident_layers < 0:
        raise ValueError(f"dlo_resident_layers must be a non-negative integer, got {resident_layers!r}")

    if public is not None:
        if host_weight_runtime_enabled(config):
            raise ValueError("diffusion_offload_config cannot be combined with Host Weight Runtime")
        conflicting_fields = []
        if getattr(config, "dlo_use_allgather", True) is not True:
            conflicting_fields.append("dlo_use_allgather")
        if resident_layers:
            conflicting_fields.append("dlo_resident_layers")
        if float(getattr(config, "dlo_host_registration_limit_gib", 0.0)) > 0:
            conflicting_fields.append("dlo_host_registration_limit_gib")
        if conflicting_fields:
            raise ValueError(
                "diffusion_offload_config cannot be combined with legacy DLO option(s): "
                + ", ".join(conflicting_fields)
            )
        return

    if resident_layers and bool(getattr(config, "dlo_use_allgather", True)):
        raise ValueError(
            "dlo_resident_layers requires the DiT DLO transfer to be rank-local; set dlo_use_allgather=False"
        )


def resolve_offload(config: Any) -> ResolvedOffload:
    """Resolve and cache the complete offload policy on its owning config."""
    from vllm_omni.diffusion.weight_management.startup import is_unified

    if is_unified(config):
        return ResolvedOffload(
            strategy=OffloadStrategy.NONE,
            public=None,
            components=DEFAULT_OFFLOAD_COMPONENTS,
            transfers={
                DIT_COMPONENT: DLOTransfer.ALLGATHER,
                TEXT_ENCODER_COMPONENT: DLOTransfer.RANK_LOCAL,
            },
            pin_memory=bool(getattr(config, "pin_cpu_memory", True)),
            resident_layers=0,
        )

    cached = getattr(config, "_resolved_diffusion_offload", None)
    if isinstance(cached, ResolvedOffload):
        return cached

    public = parse_diffusion_offload_config(getattr(config, "diffusion_offload_config", None))
    _validate_legacy_layer_options(config, public)
    legacy = _legacy_strategy(config)
    if public is None:
        transfers = {
            DIT_COMPONENT: (
                DLOTransfer.ALLGATHER if bool(getattr(config, "dlo_use_allgather", True)) else DLOTransfer.RANK_LOCAL
            ),
            TEXT_ENCODER_COMPONENT: DLOTransfer.RANK_LOCAL,
        }
        resolved = ResolvedOffload(
            strategy=legacy,
            public=None,
            components=DEFAULT_OFFLOAD_COMPONENTS,
            transfers=transfers,
            pin_memory=bool(getattr(config, "pin_cpu_memory", True)),
            resident_layers=int(getattr(config, "dlo_resident_layers", 0)),
        )
    else:
        strategy = _public_strategy(public)
        if legacy is not OffloadStrategy.NONE and legacy is not strategy:
            raise ValueError("diffusion_offload_config cannot be combined with legacy enable_*_offload flags")
        transfers = {component: DLOTransfer.RANK_LOCAL for component in OFFLOAD_COMPONENTS}
        for component, options in public.layer_options.items():
            transfers[component] = options.weight_transfer or DLOTransfer.RANK_LOCAL
        dit_options = public.layer_options.get(DIT_COMPONENT)
        resolved = ResolvedOffload(
            strategy=strategy,
            public=public,
            components=public.components,
            transfers=transfers,
            pin_memory=(
                public.pin_memory if public.pin_memory is not None else bool(getattr(config, "pin_cpu_memory", True))
            ),
            resident_layers=0 if dit_options is None else dit_options.resident_layers,
        )

    parallel_config = getattr(config, "parallel_config", None)
    data_parallel_size = int(getattr(parallel_config, "data_parallel_size", 1))
    requested_backend = public.checkpoint_read_backend if public is not None else None
    single_gpu = getattr(config, "num_gpus", None) in (None, 1) and all(
        getattr(parallel_config, name, 1) in (None, 1)
        for name in (
            "world_size",
            "pipeline_parallel_size",
            "data_parallel_size",
            "tensor_parallel_size",
            "sequence_parallel_size",
            "cfg_parallel_size",
            "text_encoder_tp_size",
            "vae_patch_parallel_size",
        )
    )
    direct_io_supported = (
        resolved.strategy is OffloadStrategy.DISTRIBUTED_LAYER_WISE
        and not resolved.any_allgather
        and single_gpu
        and not getattr(parallel_config, "use_hsdp", False)
        and not host_weight_runtime_enabled(config)
        and not getattr(config, "dlo_host_registration_limit_gib", 0)
    )
    if requested_backend is CheckpointReadBackend.DIRECT_IO and not direct_io_supported:
        raise ValueError(
            "checkpoint_read_backend='direct_io' requires single-GPU rank-local DLO without HSDP or Host Weight Runtime"
        )
    if direct_io_supported and requested_backend is not CheckpointReadBackend.MMAP:
        resolved = replace(resolved, checkpoint_read_backend=CheckpointReadBackend.DIRECT_IO)
    cache_backend = getattr(config, "cache_backend", None)
    if data_parallel_size > 1 and resolved.any_allgather and cache_backend not in (None, "none"):
        raise ValueError(
            "Diffusion cache acceleration cannot be combined with DLO AllGather "
            "across data-parallel ranks because rank-local cache decisions can skip "
            "different weight collectives. Disable cache_backend or use rank-local transfer."
        )
    if (
        data_parallel_size > 1
        and bool(getattr(config, "enable_prompt_embed_cache", False))
        and resolved.offloads(TEXT_ENCODER_COMPONENT)
        and resolved.uses_allgather(TEXT_ENCODER_COMPONENT)
    ):
        raise ValueError(
            "Prompt embedding cache cannot be combined with text_encoder AllGather "
            "across data-parallel ranks: rank-local cache hits would skip different "
            "encoder collectives. Use text_encoder weight_transfer='rank-local' or "
            "disable enable_prompt_embed_cache."
        )

    # Actual runtime configs are immutable after construction. Keeping the
    # derived object off the public dataclass fields also keeps projections and
    # serialization transport-safe while making hot-path accessors constant-time.
    try:
        setattr(config, "_resolved_diffusion_offload", resolved)
    except (AttributeError, TypeError):
        pass
    return resolved


def resolve_offload_strategy(config: Any) -> OffloadStrategy:
    """Resolve the compact config or compatibility boolean entry points."""
    return resolve_offload(config).strategy


def offload_enabled(config: Any) -> bool:
    """Return whether any CPU-offload policy is active."""
    return resolve_offload(config).strategy is not OffloadStrategy.NONE


def host_weight_runtime_enabled(config: object) -> bool:
    """Return whether Host Weight Runtime is requested, even in preferred mode."""
    return getattr(config, "host_weight_runtime_mode", "disabled") != "disabled"


def offload_streams_blocks(config: Any) -> bool:
    """Return whether an active policy streams weights block by block."""
    return resolve_offload(config).strategy in (
        OffloadStrategy.LAYER_WISE,
        OffloadStrategy.DISTRIBUTED_LAYER_WISE,
        OffloadStrategy.SUBMODULE,
    )


def materialize_legacy_offload_flags(config: Any) -> OffloadStrategy:
    """Keep existing strategy readers working after resolving the compact API."""
    from vllm_omni.diffusion.weight_management.startup import is_unified

    if is_unified(config):
        return OffloadStrategy.NONE
    resolved = resolve_offload(config)
    for field, field_strategy in _LEGACY_STRATEGY_FIELDS.items():
        setattr(config, field, resolved.strategy is field_strategy)
    setattr(config, "pin_cpu_memory", resolved.pin_memory)
    return resolved.strategy


def parse_dlo_transfer(value: Mapping[str, str | DLOTransfer]) -> dict[str, DLOTransfer]:
    """Resolve an internal per-component transfer mapping."""
    if not isinstance(value, Mapping):
        raise TypeError(f"offload transfers must be a mapping, got {type(value).__name__}")
    _validate_string_keys(value, "offload transfers")
    missing = sorted(OFFLOAD_COMPONENTS - set(value))
    if missing:
        raise ValueError("offload transfers require every component; missing: " + ", ".join(missing))
    resolved: dict[str, DLOTransfer] = {}
    for component, raw_transfer in value.items():
        if component not in OFFLOAD_COMPONENTS:
            choices = ", ".join(sorted(OFFLOAD_COMPONENTS))
            raise ValueError(f"Unknown offload transfer component {component!r}; choose from: {choices}")
        resolved[component] = _parse_enum(raw_transfer, DLOTransfer, "offload transfer")
    return resolved


def component_uses_allgather(config: Any, component: str = DIT_COMPONENT) -> bool:
    """Return whether one selected component uses AllGather transport."""
    resolved = resolve_offload(config)
    if not resolved.offloads(component):
        raise ValueError(f"Offload component {component!r} is not selected")
    return resolved.uses_allgather(component)


def selected_offload_components(config: Any) -> frozenset[str]:
    """Resolve selected components while preserving legacy topology defaults."""
    return resolve_offload(config).components


def should_offload_component(config: Any, component: str) -> bool:
    """Return whether an active layer policy selects ``component``."""
    if component not in OFFLOAD_COMPONENTS:
        raise ValueError(f"Unknown offload component: {component}")
    resolved = resolve_offload(config)
    if resolved.strategy not in {
        OffloadStrategy.LAYER_WISE,
        OffloadStrategy.DISTRIBUTED_LAYER_WISE,
        OffloadStrategy.SUBMODULE,
    }:
        return False
    return resolved.offloads(component)


def any_selected_component_uses_allgather(config: Any) -> bool:
    """Return whether an enabled layer backend requires weight collectives."""
    return resolve_offload(config).any_allgather


def validate_disk_backing(
    *,
    backing: BackingKind,
    one_shot: bool,
    use_hsdp: bool,
    dp_size: int,
    uses_allgather: bool,
) -> str | None:
    """Return a fail-closed reason when a disk-streaming backing cannot be served.

    HSDP needs the ordinary loader, and a component the loader will not plan
    from the checkpoint must not keep its mmap declaration. Planning is per
    component, with two conditions for an encoder: the encoder's own transfer
    must be rank-local (checked here), and the loader's ``dit_mmap_ready`` gate
    must allow the plan, which requires the DiT transfer to be rank-local or
    the DLO group to be a single rank. A ``None`` result therefore means the
    declaration is servable, not that the loader will plan it: with a
    multi-rank AllGather DiT the encoder silently stays on the ordinary loader.
    The loader-side preflight in ``build_checkpoint_mmap_plan`` separately
    rejects TP>1 and online quantization, so those constraints do not surface
    here.

    ``DISK`` is a reserved declaration kind in this release: no backend can
    serve it yet, so it always reports a reason and callers degrade to
    ``PINNED``. ``one_shot`` is kept for that future disk-streaming backend;
    it does not affect validation today.
    """
    if backing not in (BackingKind.CHECKPOINT_MMAP, BackingKind.DISK):
        return None
    if backing is BackingKind.DISK:
        return "DISK backing is reserved and not servable in this release"
    if use_hsdp:
        return "HSDP requires the ordinary loader"
    if dp_size > 1 and uses_allgather:
        return "disk backing requires rank-local transfer"
    return None

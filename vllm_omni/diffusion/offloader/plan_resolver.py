# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One topology resolver shared by every diffusion offload backend.

Model topology is declared through several mechanisms that grew independently:
:class:`~vllm_omni.diffusion.models.interface.SupportsComponentDiscovery` class
variables, the pipeline-level :class:`OffloadPlan`, per-DiT
``_layerwise_offload_blocks_attrs``, and a leaf-name rule for encoders. This
module runs them in one defined order and returns one backend-neutral artifact.

The resolver is pure: it moves no tensor, installs no hook, writes no module
attribute, and touches no process group. Everything it can reject is rejected
here, so plan-dependent failures happen before a backend mutates the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from operator import attrgetter
from typing import TYPE_CHECKING

from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.models.interface import SupportsComponentDiscovery

from .block_discovery import get_blocks_from_dit
from .component_utils import get_encoder_block_groups, validate_on_demand_component
from .config import DIT_COMPONENT, TEXT_ENCODER_COMPONENT, OffloadStrategy, validate_disk_backing
from .module_collector import ModuleDiscovery
from .offload_plan import BackingKind, OffloadPlan, get_offload_plan
from .tensor_utils import OffloadTensorInventory

if TYPE_CHECKING:
    from .base import OffloadConfig

logger = init_logger(__name__)


@dataclass(frozen=True)
class BlockStack:
    """One ring of repeated blocks that a backend streams together.

    ``attrs`` names the owner attributes that contributed blocks; backends use
    it to skip those children when they place the non-streamed remainder. It is
    filled for DiT stacks only — encoder stacks are hooked as whole stacks and
    their remainder is placed by tensor identity.
    """

    blocks: tuple[nn.Module, ...]
    attrs: tuple[str, ...] = ()
    resident_head: int = 0
    streamed_indices: tuple[int, ...] | None = None

    @property
    def resident(self) -> tuple[nn.Module, ...]:
        """Blocks that stay on the device, normally a leading prefix."""
        if self.streamed_indices is not None:
            streamed = set(self.streamed_indices)
            return tuple(block for i, block in enumerate(self.blocks) if i not in streamed)
        return self.blocks[: self.resident_head]

    @property
    def streaming(self) -> tuple[nn.Module, ...]:
        """Blocks a hook ring transfers on demand, in original execution order."""
        if self.streamed_indices is not None:
            return tuple(self.blocks[i] for i in self.streamed_indices)
        return self.blocks[self.resident_head :]


@dataclass(frozen=True)
class ResolvedComponent:
    """One pipeline component with its resolved, validated offload topology.

    ``selected`` means the active selector covers this component. ``on_demand``
    means the pipeline owns its residency through ``load_to_device`` /
    ``offload_to_cpu``; a VAE staged by a legacy model plan is ``on_demand``
    without being selectable through the public component grammar.
    """

    path: str
    module: nn.Module
    selected: bool
    stacks: tuple[BlockStack, ...] = ()
    on_demand: bool = False
    # Submodules of a DiT that are large enough to own their residency instead
    # of staying resident with the rest of its non-block state.
    children: tuple[ResolvedComponent, ...] = ()
    # Whether the component runs one forward per prompt and may therefore read
    # its weights as a single sequential stream.
    one_shot: bool = False
    # The resolved host-backing kind. Any disk-streaming request the resolver
    # cannot serve fails closed to PINNED with ``backing_fallback_reason`` set.
    backing: BackingKind = BackingKind.PINNED
    backing_fallback_reason: str | None = None


@dataclass(frozen=True)
class ResolvedOffloadPlan:
    """Backend-neutral topology for one pipeline under one offload config."""

    dits: tuple[ResolvedComponent, ...]
    encoders: tuple[ResolvedComponent, ...]
    vaes: tuple[ResolvedComponent, ...]
    residents: tuple[ResolvedComponent, ...]
    tensor_inventory: OffloadTensorInventory = OffloadTensorInventory()
    retain_resident_storage: bool = False
    pack_rank_local_bf16: bool = False
    # Ordinary layerwise offload turns a legacy selection it cannot serve into
    # a complete no-op, placement included. Distributed layerwise offload warns
    # and keeps preparing its other components instead, so this stays scoped to
    # the strategy that honors it.
    skip_reason: str | None = None
    immutable_modules: tuple[nn.Module, ...] = ()
    mutable_buffer_modules: tuple[nn.Module, ...] = ()
    mmap_cache_bytes: int = 0

    @property
    def components(self) -> tuple[ResolvedComponent, ...]:
        return self.dits + self.encoders + self.vaes + self.residents


# A DiT submodule this large owns its residency even when no plan declares it.
_NESTED_OFFLOAD_THRESHOLD_MB = 1024
_NESTED_BLOCK_ATTRS = ("layers", "blocks", "h", "model.layers")


@cache
def _warn_nested_block_scan(module_class: str, attr: str) -> None:
    """Warn once per class that a nested block list was found by guessing."""
    logger.warning(
        "%s block list was discovered as %r by scanning well-known attribute names. "
        "Declare it in OffloadPlan.offload_submodules; the attribute scan is deprecated.",
        module_class,
        attr,
    )


@cache
def _warn_legacy_discovery(pipeline_class: str) -> None:
    """Warn once per pipeline class that component discovery guessed.

    The key is the fully qualified class name so two same-named pipeline
    classes in different modules each get their own warning.
    """
    logger.warning(
        "%s does not declare SupportsComponentDiscovery; offload components were "
        "discovered by scanning well-known attribute names. Declare _dit_modules, "
        "_encoder_modules, and _vae_modules; the attribute scan is deprecated.",
        pipeline_class,
    )


def _warn_backing_fallback(path: str, requested: BackingKind, reason: str) -> None:
    """Explain a component whose disk-streaming backing degraded to PINNED.

    The resolver runs once per backend enable, so this is not memoized: a
    process-global cache would also silence the warning for a later pipeline
    that hits the same declaration.
    """
    logger.warning(
        "Component %r requested %r backing but it cannot be served (%s); falling back to PINNED.",
        path,
        requested.value,
        reason,
    )


def _resolve_component_backing(
    *,
    component_type: str,
    path: str,
    declaration: OffloadPlan | None,
    config: OffloadConfig,
    default_backing: BackingKind,
    selected: bool = True,
) -> tuple[bool, BackingKind, str | None]:
    """Resolve a component's one-shot flag and host backing, failing closed.

    The declaration supplies the requested backing; any request the resolver
    can see as unservable (HSDP, reserved DISK, or a multi-rank AllGather
    encoder the loader will not plan) degrades to ``PINNED`` here, before a
    backend touches the mmap path. TP>1 and online quantization are loader-side
    preflights and are not visible at resolution time. ``selected`` only gates
    the fallback warning: a component the config never offloads still resolves
    the same values, but its incompatibility is not actionable, so it is not
    logged.
    """
    one_shot = declaration is not None and path in declaration.one_shot_component_paths
    requested = declaration.component_backing.get(path, default_backing) if declaration is not None else default_backing
    # The loader plans every selected DiT from the checkpoint, and AllGather
    # only changes how each rank stages its shard, so a DiT keeps its mmap
    # backing under a multi-rank AllGather. An encoder joins the plan only when
    # its own transfer is rank-local, so that case must degrade here.
    uses_allgather = (
        component_type is TEXT_ENCODER_COMPONENT
        and config.strategy is OffloadStrategy.DISTRIBUTED_LAYER_WISE
        and config.uses_allgather(component_type)
    )
    fallback_reason = validate_disk_backing(
        backing=requested,
        one_shot=one_shot,
        use_hsdp=config.use_hsdp,
        dp_size=config.dp_size,
        uses_allgather=uses_allgather,
    )
    if fallback_reason is not None:
        if selected:
            _warn_backing_fallback(path, requested, fallback_reason)
        return one_shot, BackingKind.PINNED, fallback_reason
    return one_shot, requested, None


def _nested_block_stack(module: nn.Module, declared_attr: str | None) -> BlockStack | None:
    """Resolve one DiT submodule's own block ring, if it has one."""
    candidates = (declared_attr,) if declared_attr is not None else _NESTED_BLOCK_ATTRS
    for attr in candidates:
        try:
            blocks = attrgetter(attr)(module)
        except AttributeError:
            continue
        if isinstance(blocks, nn.ModuleList) and len(blocks) > 1:
            if declared_attr is None:
                _warn_nested_block_scan(type(module).__name__, attr)
            return BlockStack(attrs=(attr,), blocks=tuple(blocks))
    if declared_attr is not None:
        logger.warning(
            "OffloadPlan declared block attr %r for submodule %s but it is not a streamable block list",
            declared_attr,
            type(module).__name__,
        )
    return None


def _resolve_dit_children(
    dit_module: nn.Module,
    dit_path: str,
    stack: BlockStack,
    declaration: OffloadPlan | None,
    dit_module_ids: set[int],
    *,
    one_shot: bool,
    backing: BackingKind,
    backing_fallback_reason: str | None,
) -> tuple[ResolvedComponent, ...]:
    """Resolve the DiT submodules that own their residency.

    A submodule qualifies when the model declares it or when it is large enough
    that keeping it resident would defeat streaming. Submodules that are
    themselves discovered DiTs are left to their own component. Children mirror
    the parent's backing and fallback reason: they stream through the same
    transport, so a degraded parent must not look like an unserved child.
    """
    children: list[ResolvedComponent] = []
    block_ids = {id(block) for block in stack.blocks}
    for name, module in dit_module.named_children():
        if name in stack.attrs:
            continue
        declared_attr = None if declaration is None else declaration.offload_submodules.get(name)
        # A boundary wrapper may alias the parent's streamed blocks (for
        # example MOSSImage.denoise_body). Those blocks already have an owner;
        # another hook ring would replace their host masters with placeholders.
        if declared_attr is None and any(id(child) in block_ids for child in module.modules()):
            continue
        if declared_attr is None and _module_size_mb(module) <= _NESTED_OFFLOAD_THRESHOLD_MB:
            continue
        path = f"{dit_path}.{name}"
        if id(module) in dit_module_ids:
            # Its own component owns this submodule; the parent must not place it.
            children.append(
                ResolvedComponent(
                    path=path,
                    module=module,
                    selected=False,
                    one_shot=one_shot,
                    backing=backing,
                    backing_fallback_reason=backing_fallback_reason,
                )
            )
            continue
        nested_stack = _nested_block_stack(module, declared_attr)
        if nested_stack is None:
            # Without its own ring the submodule needs the pipeline lifecycle.
            validate_on_demand_component(module, path)
        children.append(
            ResolvedComponent(
                path=path,
                module=module,
                selected=True,
                stacks=() if nested_stack is None else (nested_stack,),
                on_demand=nested_stack is None,
                one_shot=one_shot,
                backing=backing,
                backing_fallback_reason=backing_fallback_reason,
            )
        )
    return tuple(children)


def _module_size_mb(module: nn.Module) -> float:
    """Expected parameter bytes in MiB, including not-yet-loaded meta tensors.

    Resolution precedes mmap materialization, so residency must depend on the
    tensor metadata rather than whether the loader has allocated storage yet.
    """
    return sum(parameter.nelement() * parameter.element_size() for parameter in module.parameters()) / 1048576


def _resolve_dit_stacks(
    module: nn.Module,
    path: str,
    declaration: OffloadPlan | None,
    config: OffloadConfig,
    *,
    explicit: bool,
) -> tuple[BlockStack, ...]:
    """Resolve one DiT's streamed blocks and its device-resident head."""
    planned_attrs = None if declaration is None else declaration.block_attrs.get(path)
    attrs, blocks = get_blocks_from_dit(
        module,
        planned_attrs,
        unwrap_cached_blocks=config.strategy is OffloadStrategy.SUBMODULE,
    )
    if not blocks:
        if explicit:
            raise ValueError(f"Selected DiT {path!r} has no streamable layerwise-offload blocks")
        logger.warning(
            "Target layers (blocks) not found. Skipping offloading on %s (%s)",
            path,
            type(module).__name__,
        )
        return ()

    distributed = config.strategy in (OffloadStrategy.DISTRIBUTED_LAYER_WISE, OffloadStrategy.SUBMODULE)
    resident_head = 0
    if (
        distributed
        and config.dlo_resident_layers
        and declaration is not None
        and path in declaration.resident_dit_paths
    ):
        resident_head = min(config.dlo_resident_layers, len(blocks))

    if declaration is not None and path in declaration.streamed_dit_indices:
        indices = declaration.streamed_dit_indices[path]
        if (
            config.strategy is not OffloadStrategy.DISTRIBUTED_LAYER_WISE
            or config.uses_allgather(DIT_COMPONENT)
            or not config.pin_cpu_memory
            or not declaration.retain_resident_storage
            or path not in declaration.immutable_component_paths
            or resident_head <= 0
        ):
            raise ValueError(f"Explicit streamed indices for {path!r} need pinned immutable rank-local DLO residency")
        if (
            not isinstance(indices, tuple)
            or len(indices) < 2
            or len(indices) + resident_head != len(blocks)
            or any(type(i) is not int or not 0 <= i < len(blocks) for i in indices)
            or tuple(sorted(set(indices))) != indices
            or len({id(block) for block in blocks}) != len(blocks)
        ):
            raise ValueError(f"Invalid streamed block indices for {path!r}: {indices}")
        return (BlockStack(blocks=tuple(blocks), attrs=tuple(attrs), streamed_indices=indices),)

    if len(blocks) - resident_head == 1:
        if explicit and distributed:
            raise ValueError(
                f"Selected DiT {path!r} leaves only one streaming block after "
                f"resident_layers={resident_head}; choose a resident count that "
                "leaves zero or at least two streaming blocks"
            )
        if explicit:
            raise ValueError(f"Selected DiT {path!r} requires at least two streamable layerwise-offload blocks")
        if distributed:
            # One streamed block cannot form a prefetch ring; keeping it
            # resident preserves the model instead of skipping placement.
            logger.warning(
                "#Streaming target layers (blocks) <= 1. Keeping the final block resident on %s (%s)",
                path,
                type(module).__name__,
            )
            resident_head = len(blocks)
        else:
            logger.warning(
                "#Target layers (blocks) <= 1. Skipping offloading on %s (%s)",
                path,
                type(module).__name__,
            )
            return ()

    return (BlockStack(blocks=tuple(blocks), attrs=tuple(attrs), resident_head=resident_head),)


def _resolve_encoder_stacks(
    module: nn.Module,
    path: str,
    declaration: OffloadPlan | None,
    config: OffloadConfig,
    *,
    explicit: bool,
) -> tuple[BlockStack, ...]:
    """Resolve one encoder's streamable stacks and check transfer safety."""
    if declaration is None:
        return ()

    group_size = 1
    if config.strategy in (OffloadStrategy.DISTRIBUTED_LAYER_WISE, OffloadStrategy.SUBMODULE) and config.uses_allgather(
        TEXT_ENCODER_COMPONENT
    ):
        group_size = config.dp_size
    if group_size > 1 and path not in declaration.encoder_dlo_weight_replication:
        # Every rank must reject an unsafe group, including ranks whose local
        # encoder is an unloaded stub, so the check precedes block discovery.
        raise ValueError(
            f"Text encoder {path!r} cannot use DLO AllGather across the DiT offload group: "
            "its loader-produced weights are not declared replicated across that group. "
            "Set layer_options.text_encoder.weight_transfer='rank-local' in diffusion_offload_config "
            "for encoder-TP or rank-specific layouts."
        )

    groups = get_encoder_block_groups(module, path, declaration, strict=explicit or group_size > 1)
    return tuple(BlockStack(blocks=tuple(blocks)) for blocks in groups)


def resolve_offload_plan(pipeline: nn.Module, config: OffloadConfig) -> ResolvedOffloadPlan:
    """Resolve and validate one pipeline's offload topology.

    Raises ``ValueError`` for every topology that the requested configuration
    cannot serve, before the caller places a module or installs a hook.
    """
    modules = ModuleDiscovery.discover(pipeline)
    declaration = get_offload_plan(pipeline)
    if not isinstance(pipeline, SupportsComponentDiscovery) and (modules.dits or modules.encoders or modules.vaes):
        pipeline_class = type(pipeline)
        _warn_legacy_discovery(f"{pipeline_class.__module__}.{pipeline_class.__qualname__}")

    explicit = config.components is not None
    layerwise = config.strategy in (
        OffloadStrategy.LAYER_WISE,
        OffloadStrategy.DISTRIBUTED_LAYER_WISE,
        OffloadStrategy.SUBMODULE,
    )
    dit_selected = config.offloads(DIT_COMPONENT)

    if explicit:
        if config.strategy is OffloadStrategy.MODEL_LEVEL:
            # Model-level offload swaps the DiT against an encoder stage, so
            # both sides must exist regardless of which side was selected.
            if not modules.dits:
                raise ValueError("Component-selective model offload requires a DiT/transformer module")
            if not modules.encoders:
                raise ValueError("Component-selective model offload requires an encoder execution stage")
        elif dit_selected and not modules.dits:
            raise ValueError("No DiT/transformer modules found for selected DiT offload")
        if config.offloads(TEXT_ENCODER_COMPONENT) and not any(
            config.offloads_encoder(path, declaration) for path in modules.encoder_names
        ):
            raise ValueError("No text encoder modules found for selected text_encoder offload")

    if (
        config.strategy in (OffloadStrategy.DISTRIBUTED_LAYER_WISE, OffloadStrategy.SUBMODULE)
        and config.dlo_resident_layers
    ):
        resident_paths = frozenset() if declaration is None else declaration.resident_dit_paths
        if not resident_paths.intersection(modules.dit_names):
            message = (
                f"resident_layers={config.dlo_resident_layers} was requested, but this model declares "
                "no matching resident_dit_paths"
            )
            if explicit:
                raise ValueError(message)
            logger.warning("%s; all blocks will be streamed.", message)

    dits: list[ResolvedComponent] = []
    encoders: list[ResolvedComponent] = []
    vaes: list[ResolvedComponent] = []
    residents: list[ResolvedComponent] = []

    dit_module_ids = {id(module) for module in modules.dits}
    for path, module in zip(modules.dit_names, modules.dits):
        one_shot, backing, backing_fallback_reason = _resolve_component_backing(
            component_type=DIT_COMPONENT,
            path=path,
            declaration=declaration,
            config=config,
            default_backing=BackingKind.CHECKPOINT_MMAP,
            selected=dit_selected,
        )
        stacks: tuple[BlockStack, ...] = ()
        children: tuple[ResolvedComponent, ...] = ()
        if dit_selected and layerwise:
            stacks = _resolve_dit_stacks(module, path, declaration, config, explicit=explicit)
            # Only distributed layerwise offload streams or stages submodules;
            # the ordinary backend keeps all non-block state resident.
            if stacks and config.strategy in (OffloadStrategy.DISTRIBUTED_LAYER_WISE, OffloadStrategy.SUBMODULE):
                children = _resolve_dit_children(
                    module,
                    path,
                    stacks[0],
                    declaration,
                    dit_module_ids,
                    one_shot=one_shot,
                    backing=backing,
                    backing_fallback_reason=backing_fallback_reason,
                )
        dits.append(
            ResolvedComponent(
                path=path,
                module=module,
                selected=dit_selected,
                stacks=stacks,
                children=children,
                one_shot=one_shot,
                backing=backing,
                backing_fallback_reason=backing_fallback_reason,
            )
        )

    for path, module in zip(modules.encoder_names, modules.encoders):
        selected = config.should_offload_encoder(path, declaration)
        # Staged residency belongs to the layer backends; model-level offload
        # swaps whole modules through its own hooks.
        on_demand = bool(
            selected and layerwise and declaration is not None and path in declaration.on_demand_component_paths
        )
        if on_demand:
            validate_on_demand_component(module, path)
        stacks = ()
        if selected and layerwise:
            stacks = _resolve_encoder_stacks(module, path, declaration, config, explicit=explicit)
            if on_demand and not stacks and config.uses_allgather(TEXT_ENCODER_COMPONENT):
                raise ValueError(
                    f"Text encoder {path!r} cannot use AllGather without a model-declared streamable block plan"
                )
            if explicit and not (stacks or on_demand):
                raise ValueError(
                    f"Selected text encoder {path!r} requires a model-declared streamable or on-demand plan"
                )
        one_shot, backing, backing_fallback_reason = _resolve_component_backing(
            component_type=TEXT_ENCODER_COMPONENT,
            path=path,
            declaration=declaration,
            config=config,
            default_backing=BackingKind.PINNED,
            selected=selected,
        )
        encoders.append(
            ResolvedComponent(
                path=path,
                module=module,
                selected=selected,
                stacks=stacks,
                on_demand=on_demand,
                one_shot=one_shot,
                backing=backing,
                backing_fallback_reason=backing_fallback_reason,
            )
        )

    for path, module in zip(modules.vae_names, modules.vaes):
        # VAEs are not part of the public selector. A model plan may still own
        # their residency, which the compatibility topology preserves.
        legacy_staged = (
            layerwise and not explicit and declaration is not None and path in declaration.on_demand_component_paths
        )
        if legacy_staged:
            validate_on_demand_component(module, path)
        vaes.append(ResolvedComponent(path=path, module=module, selected=False, on_demand=legacy_staged))

    for path, module in zip(modules.resident_names, modules.resident_modules):
        residents.append(ResolvedComponent(path=path, module=module, selected=False))

    independent: frozenset[str] = frozenset()
    if declaration is not None:
        independent = declaration.independently_managed_submodules
    if independent:
        if (
            config.strategy is not OffloadStrategy.DISTRIBUTED_LAYER_WISE
            or config.uses_allgather(DIT_COMPONENT)
            or config.use_hsdp
        ):
            raise ValueError("Independent roots require rank-local DLO, no HSDP")
        selected_dits = [component.path for component in dits if component.selected]
        block_ids: set[int] = set()
        pending = list(dits)
        while pending:
            component = pending.pop()
            pending.extend(component.children)
            for stack in component.stacks:
                block_ids.update(map(id, stack.blocks))
        for path in independent:
            if not any(path.startswith(parent + ".") for parent in selected_dits):
                raise ValueError(f"Independent root outside selected DiT: {path!r}")
            try:
                root = pipeline.get_submodule(path)
            except AttributeError as exc:
                raise ValueError(f"Independent root not found: {path!r}") from exc
            if any(id(child) in block_ids for child in root.modules()):
                raise ValueError("A whole block cannot be independently managed")
    inventory = OffloadTensorInventory.resolve(pipeline, independent)
    if declaration is not None and declaration.streamed_dit_indices:
        owners = {dit.path for dit in dits if any(stack.streamed_indices is not None for stack in dit.stacks)}
        if set(declaration.streamed_dit_indices) != owners:
            raise ValueError("Explicit streamed block indices must target selected DiT stacks")
    if declaration is not None and declaration.mmap_cache_bytes:
        streamed = {dit.path for dit in dits if any(stack.streaming for stack in dit.stacks)}
        if (
            not streamed
            or not streamed.issubset(declaration.immutable_component_paths)
            or config.strategy is not OffloadStrategy.DISTRIBUTED_LAYER_WISE
            or config.uses_allgather(DIT_COMPONENT)
            or not config.pin_cpu_memory
            or config.use_hsdp
        ):
            raise ValueError("DiT checkpoint cache requires pinned immutable rank-local streamed blocks")
    retain = declaration is not None and declaration.retain_resident_storage
    if retain and config.dlo_resident_layers <= 0:
        raise ValueError("Retained cores need positive residency")
    if retain and not independent:
        paths = {dit.path for dit in dits if any(stack.resident for stack in dit.stacks)}
        if (
            not paths
            or declaration is None
            or not paths.issubset(declaration.immutable_component_paths)
            or config.strategy is not OffloadStrategy.DISTRIBUTED_LAYER_WISE
            or config.uses_allgather(DIT_COMPONENT)
            or config.use_hsdp
        ):
            raise ValueError("Retained blocks require immutable rank-local DiT weights")
    pack_bf16 = declaration is not None and declaration.pack_rank_local_bf16
    if pack_bf16 and (
        config.strategy is not OffloadStrategy.DISTRIBUTED_LAYER_WISE
        or not config.pin_cpu_memory
        or any(config.uses_allgather(kind) for kind in (DIT_COMPONENT, TEXT_ENCODER_COMPONENT))
    ):
        raise ValueError("Packed BF16 weights require pinned rank-local DLO")
    immutable_modules: tuple[nn.Module, ...] = ()
    mutable_buffer_modules: tuple[nn.Module, ...] = ()
    if config.strategy is OffloadStrategy.MODEL_LEVEL and declaration is not None and config.pin_cpu_memory:
        immutable_modules = tuple(
            component.module
            for component in (*dits, *encoders)
            if component.selected and component.path in declaration.immutable_component_paths
        )
        mutable_buffer_modules = tuple(
            component.module
            for component in encoders
            if component.module in immutable_modules and component.path in declaration.mutable_buffer_paths
        )
    resolved = ResolvedOffloadPlan(
        immutable_modules=immutable_modules,
        mutable_buffer_modules=mutable_buffer_modules,
        dits=tuple(dits),
        encoders=tuple(encoders),
        vaes=tuple(vaes),
        residents=tuple(residents),
        tensor_inventory=inventory,
        retain_resident_storage=retain,
        pack_rank_local_bf16=pack_bf16,
        mmap_cache_bytes=declaration.mmap_cache_bytes if declaration is not None else 0,
        skip_reason=(
            "No DiT/transformer modules found for selected DiT layerwise offload"
            if config.strategy is OffloadStrategy.LAYER_WISE and dit_selected and not dits
            else None
        ),
    )
    _validate_unique_ownership(resolved)
    return resolved


def _validate_unique_ownership(resolved: ResolvedOffloadPlan) -> None:
    """Reject overlapping whole-module placement and block ownership."""
    component_placement_paths = {component.path for component in resolved.encoders + resolved.vaes + resolved.residents}
    component_placement_paths.update(component.path for component in resolved.dits if not component.selected)
    owner_by_block: dict[int, str] = {}
    pending = list(reversed(resolved.components))
    while pending:
        component = pending.pop()
        pending.extend(reversed(component.children))
        if (
            component.path in component_placement_paths or (component.selected and not component.stacks)
        ) and resolved.tensor_inventory.contains_independent(component.module):
            raise ValueError(f"Independent roots conflict with whole-module placement of {component.path!r}")
        for block in (block for stack in component.stacks for block in stack.blocks):
            owner = owner_by_block.setdefault(id(block), component.path)
            if owner != component.path:
                raise ValueError(
                    f"Offload block is claimed by both {owner!r} and {component.path!r}; "
                    "declare one owner for each block list"
                )


__all__ = [
    "BlockStack",
    "ResolvedComponent",
    "ResolvedOffloadPlan",
    "resolve_offload_plan",
]

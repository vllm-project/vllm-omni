# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Cross-card expert weights for multi-head MoE models.

Heads are partitioned into ``head_group_size`` groups; within one group the
expert weights are position-sharded across ``cards_per_group`` cards (the cut
may cross head boundaries) and rebuilt every layer by an intra-group weight
allgather on a dedicated stream.  Tokens are exchanged inside each row
(one card per head group) so every rank computes its token shard against the
group's unsharded weights.

The runtime is hook-driven (``ModelHook`` / ``HookRegistry``): the containing
transformer block issues the allgather in ``pre_forward`` and the MoE module
binds the unsharded weights, swaps tokens in, computes, then restores the
shard references and swaps tokens back.  Model forward code is untouched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from vllm.logger import init_logger

from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook
from vllm_omni.diffusion.offloader.block_discovery import get_blocks_from_dit
from vllm_omni.diffusion.offloader.tensor_utils import set_tensor_storage
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

SHARDED_MOE_PARAMETER_NAMES = (
    "gate",
    "W_gate",
    "W_up",
    "W_down",
    "router.expert_bias",
    "router.expert_bias_ema",
)

_HOOK_NAME_LAYER = "mh_moe_head_group_gather"
_HOOK_NAME_MOE = "mh_moe_head_group_weights"

_MAX_SUGGESTED_WORLD_SIZE = 64


@dataclass(frozen=True)
class MoEParallelGroup:
    """Minimal process-group surface consumed by multi-head MoE forwards."""

    group: dist.ProcessGroup | None
    world_size: int
    rank: int
    replicated_sequence: bool = False


# Process-lifetime deployment state, set once by the pipeline before model
# construction and read by MoE module constructors (same pattern as
# parallel_state._TP / _SP).
_head_group_layout: MHMoEHeadGroupLayout | None = None
_moe_ep_group: MoEParallelGroup | None = None
_head_group_processes: HeadGroupProcesses | None = None


def set_head_group_context(layout: MHMoEHeadGroupLayout, moe_ep_group: MoEParallelGroup) -> None:
    """Set the cross-card expert deployment state (called once by the pipeline)."""
    global _head_group_layout, _moe_ep_group
    _head_group_layout = layout
    _moe_ep_group = moe_ep_group


def get_head_group_layout() -> MHMoEHeadGroupLayout | None:
    """Return the active cross-card layout, or None for the native path."""
    return _head_group_layout


def get_moe_ep_group() -> MoEParallelGroup | None:
    """Return the token-exchange group for cross-card MoE modules."""
    return _moe_ep_group


def get_head_group_processes() -> HeadGroupProcesses | None:
    """Return the process groups created by prepare_cross_card_context."""
    return _head_group_processes


@dataclass(frozen=True)
class MHMoEHeadGroupLayout:
    """Resolved cross-card expert layout for one multi-head MoE model.

    ``rank % head_group_size`` selects the head group and ``rank //
    head_group_size`` the position inside it.  Gather groups (one per head
    group) take ranks by stride so the token-exchange rows stay contiguous,
    matching fullmesh domains built from consecutive ranks.
    """

    num_moe_heads: int
    experts_per_head: int
    world_size: int
    head_group_size: int
    cards_per_group: int
    heads_per_group: int
    experts_per_card: int

    @property
    def experts_per_group(self) -> int:
        return self.heads_per_group * self.experts_per_head

    def head_group_of_rank(self, rank: int) -> int:
        return rank % self.head_group_size

    def position_of_rank(self, rank: int) -> int:
        return rank // self.head_group_size

    def head_range(self, head_group: int) -> tuple[int, int]:
        start = head_group * self.heads_per_group
        return start, start + self.heads_per_group

    def expert_range(self, rank: int) -> tuple[int, int]:
        """Range of expert indices (in the group's flat numbering) stored on ``rank``."""
        start = self.position_of_rank(rank) * self.experts_per_card
        return start, start + self.experts_per_card

    def gather_group_ranks(self, head_group: int) -> tuple[int, ...]:
        return tuple(range(head_group, self.world_size, self.head_group_size))

    def exchange_group_ranks(self, position: int) -> tuple[int, ...]:
        start = position * self.head_group_size
        return tuple(range(start, start + self.head_group_size))


def _candidate_head_group_sizes(num_moe_heads: int, world_size: int) -> list[int]:
    limit = math.gcd(num_moe_heads, world_size)
    return sorted(
        (size for size in range(1, limit + 1) if limit % size == 0),
        reverse=True,
    )


def _layout_failure_reasons(
    num_moe_heads: int,
    experts_per_head: int,
    world_size: int,
    head_group_size: int,
    kernel_group_limit: int | None,
    cards_per_domain: int | None,
) -> list[str]:
    head_group_count = head_group_size
    heads_per_group, remainder = divmod(num_moe_heads, head_group_count)
    reasons: list[str] = []
    if remainder:
        reasons.append(f"head_group_size {head_group_count} does not divide num_moe_heads {num_moe_heads}")
        return reasons
    if world_size % head_group_count:
        reasons.append(f"head_group_size {head_group_count} does not divide world_size {world_size}")
        return reasons
    cards_per_group = world_size // head_group_count
    experts_per_group = heads_per_group * experts_per_head
    if experts_per_group % cards_per_group:
        reasons.append(f"expert count {experts_per_group} does not split across {cards_per_group} cards per group")
    if kernel_group_limit is not None and experts_per_group > kernel_group_limit:
        reasons.append(f"expert count {experts_per_group} exceeds the kernel group limit {kernel_group_limit}")
    if cards_per_domain is not None and head_group_count > cards_per_domain:
        reasons.append(f"token-exchange row of {head_group_count} cards does not fit a {cards_per_domain}-card domain")
    return reasons


def resolve_layout(
    num_moe_heads: int,
    experts_per_head: int,
    world_size: int,
    head_group_size: int,
    *,
    kernel_group_limit: int | None = None,
    cards_per_domain: int | None = None,
) -> MHMoEHeadGroupLayout:
    """Validate an explicit head-group count and return the resolved layout.

    ``head_group_size`` must be a positive integer chosen by the deployer.
    When invalid, the error lists every valid cross-card value so the deployer
    can immediately pick a working alternative.
    """
    if num_moe_heads <= 0 or experts_per_head <= 0 or world_size <= 0:
        raise ValueError(
            f"num_moe_heads={num_moe_heads}, experts_per_head={experts_per_head}, "
            f"world_size={world_size} must all be positive"
        )
    if head_group_size < 1:
        raise ValueError(
            f"head_group_size must be >= 1 (got {head_group_size}); use 0 in the config to disable cross-card experts"
        )

    all_candidates = _candidate_head_group_sizes(num_moe_heads, world_size)
    valid = [
        G
        for G in all_candidates
        if not _layout_failure_reasons(
            num_moe_heads, experts_per_head, world_size, G, kernel_group_limit, cards_per_domain
        )
    ]

    reasons = _layout_failure_reasons(
        num_moe_heads, experts_per_head, world_size, head_group_size, kernel_group_limit, cards_per_domain
    )
    if reasons:
        raise ValueError(
            f"mh_moe_num_head_groups={head_group_size} is invalid for "
            f"num_moe_heads={num_moe_heads}, experts_per_head={experts_per_head}, "
            f"world_size={world_size}. Reason: {'; '.join(reasons)}. "
            f"Valid values: {valid}"
        )

    heads_per_group = num_moe_heads // head_group_size
    logger.info(
        "Cross-card experts: resolved layout (head_group_size=%d, cards_per_group=%d, "
        "heads_per_group=%d, experts_per_group=%d, experts_per_card=%d, world_size=%d)",
        head_group_size,
        world_size // head_group_size,
        heads_per_group,
        heads_per_group * experts_per_head,
        heads_per_group * experts_per_head // (world_size // head_group_size),
        world_size,
    )
    return MHMoEHeadGroupLayout(
        num_moe_heads=num_moe_heads,
        experts_per_head=experts_per_head,
        world_size=world_size,
        head_group_size=head_group_size,
        cards_per_group=world_size // head_group_size,
        heads_per_group=heads_per_group,
        experts_per_card=heads_per_group * experts_per_head // (world_size // head_group_size),
    )


@dataclass(frozen=True)
class HeadGroupProcesses:
    """This rank's gather (column) and token-exchange (row) process groups."""

    gather_group: dist.ProcessGroup | None
    exchange_group: dist.ProcessGroup | None


def create_head_group_processes(
    layout: MHMoEHeadGroupLayout, sp_group_ranks: list[int] | None = None
) -> HeadGroupProcesses:
    """Create this rank's gather (column) and token-exchange (row) groups.

    ``sp_group_ranks`` are the global ranks of this rank's sequence-parallel
    group, in SP order; grid position ``p`` maps to ``sp_group_ranks[p]``.
    Without it the grid spans the plain global world (single-group setups
    and tests).
    """
    if layout.world_size == 1 or not dist.is_available() or not dist.is_initialized():
        return HeadGroupProcesses(gather_group=None, exchange_group=None)

    def global_ranks(grid_ranks: tuple[int, ...]) -> list[int]:
        if sp_group_ranks is None:
            return list(grid_ranks)
        return [sp_group_ranks[rank] for rank in grid_ranks]

    rank = dist.get_rank()
    if sp_group_ranks is not None:
        if rank not in sp_group_ranks:
            raise ValueError(f"Global rank {rank} is not in its SP group ranks {sp_group_ranks}")
        grid_rank = sp_group_ranks.index(rank)
    else:
        grid_rank = rank
    head_group = layout.head_group_of_rank(grid_rank)
    position = layout.position_of_rank(grid_rank)

    gather_group = None
    for candidate in range(layout.head_group_size):
        group = dist.new_group(ranks=global_ranks(layout.gather_group_ranks(candidate)))
        if candidate == head_group:
            gather_group = group
    exchange_group = None
    for candidate in range(layout.cards_per_group):
        group = dist.new_group(ranks=global_ranks(layout.exchange_group_ranks(candidate)))
        if candidate == position:
            exchange_group = group
    logger.info(
        "Cross-card experts: created process groups (rank=%d, head_group=%d, position=%d, "
        "gather_group=%s, exchange_group=%s)",
        rank,
        head_group,
        position,
        layout.gather_group_ranks(head_group),
        layout.exchange_group_ranks(position),
    )
    return HeadGroupProcesses(gather_group=gather_group, exchange_group=exchange_group)


def _resolve_parameter(module: nn.Module, name: str) -> nn.Parameter:
    target: nn.Module = module
    parts = name.split(".")
    for part in parts[:-1]:
        target = getattr(target, part)
    return getattr(target, parts[-1])


def is_moe_module(module: nn.Module) -> bool:
    """Multi-head MoE signature shared by MAGI-2 and adapted models."""
    try:
        return all(isinstance(_resolve_parameter(module, name), torch.Tensor) for name in SHARDED_MOE_PARAMETER_NAMES)
    except AttributeError:
        return False


@dataclass
class GatherSlot:
    """Shared unsharded-weights buffer; reused by every MoE layer in turn."""

    buffers: dict[str, torch.Tensor]
    state: str = "free"
    bound_module: nn.Module | None = None
    done_event: Any | None = None

    def transition(self, expected: str, new_state: str) -> None:
        if self.state != expected:
            raise RuntimeError(f"GatherSlot state must be {expected!r} to move to {new_state!r}, got {self.state!r}")
        self.state = new_state


class _LayerGatherHook(ModelHook):
    _HOOK_NAME = _HOOK_NAME_LAYER

    def __init__(self, scheduler: GatherScheduler, moe_module: nn.Module) -> None:
        self._scheduler = scheduler
        self._moe_module = moe_module

    def pre_forward(self, module: nn.Module, *args: Any, **kwargs: Any) -> tuple[tuple, dict]:
        self._scheduler.issue_gather(self._moe_module)
        return args, kwargs


class _MoEGatherHook(ModelHook):
    _HOOK_NAME = _HOOK_NAME_MOE

    def __init__(self, scheduler: GatherScheduler) -> None:
        self._scheduler = scheduler

    def pre_forward(self, module: nn.Module, *args: Any, **kwargs: Any) -> tuple[tuple, dict]:
        # The forward's built-in ep_dispatch (with the exchange group as
        # ep_group) handles the token exchange; this hook only binds weights.
        self._scheduler.bind_weights(module)
        return args, kwargs

    def post_forward(self, module: nn.Module, output: Any) -> Any:
        self._scheduler.restore_weights(module)
        return output


class GatherScheduler:
    """Issues per-layer weight allgathers and swaps tokens around MoE calls.

    Registration order inside one ``HookRegistry`` is alphabetical, so both
    hook names sort after the offload hooks (``distributed_layerwise_offload``)
    and observe weights the offloader has just bound for this layer.
    """

    def __init__(
        self,
        layout: MHMoEHeadGroupLayout,
        processes: HeadGroupProcesses,
        *,
        comm_stream: Any | None = None,
    ) -> None:
        if layout.cards_per_group <= 1:
            raise ValueError(f"cross-card experts require cards_per_group > 1; got layout {layout}")
        if layout.world_size > 1 and processes.gather_group is None:
            raise ValueError("cross-card experts require initialized gather process groups")
        self.layout = layout
        self.gather_group = processes.gather_group
        self.comm_stream = comm_stream or current_omni_platform.Stream()
        self.slot: GatherSlot | None = None
        self._expected_parameters: dict[str, tuple[tuple[int, ...], torch.dtype]] | None = None
        self._current_refs: dict[str, torch.Tensor] | None = None
        self._moe_modules: list[nn.Module] = []

    def install(
        self, model: nn.Module, block_attrs: tuple[str, ...] | None = None
    ) -> list[tuple[nn.Module, nn.Module]]:
        """Discover MoE blocks and attach the gather hooks.

        Returns the ``(block, moe_module)`` pairs the hooks were bound to.
        """
        _, blocks = get_blocks_from_dit(model, block_attrs)
        installed: list[tuple[nn.Module, nn.Module]] = []
        for block in blocks:
            moe_modules = [child for child in block.modules() if is_moe_module(child)]
            if len(moe_modules) > 1:
                raise ValueError(
                    f"Block {type(block).__name__} contains {len(moe_modules)} multi-head MoE modules; "
                    "cross-card experts support exactly one per block"
                )
            if not moe_modules:
                continue
            moe_module = moe_modules[0]
            self._record_parameter_shapes(moe_module)
            HookRegistry.get_or_create(block).register_hook(_HOOK_NAME_LAYER, _LayerGatherHook(self, moe_module))
            HookRegistry.get_or_create(moe_module).register_hook(_HOOK_NAME_MOE, _MoEGatherHook(self))
            self._moe_modules.append(moe_module)
            installed.append((block, moe_module))
        if not installed:
            raise ValueError(
                f"No blocks with a multi-head MoE signature {SHARDED_MOE_PARAMETER_NAMES} "
                f"were found on {type(model).__name__}"
            )
        logger.info(
            "Cross-card experts: GatherScheduler installed on %d MoE blocks of %s",
            len(installed),
            type(model).__name__,
        )
        return installed

    def remove(self, installed: list[tuple[nn.Module, nn.Module]]) -> None:
        for block, _ in installed:
            HookRegistry.get_or_create(block).remove_hook(_HOOK_NAME_LAYER)
        for _, moe_module in installed:
            HookRegistry.get_or_create(moe_module).remove_hook(_HOOK_NAME_MOE)

    def _record_parameter_shapes(self, moe_module: nn.Module) -> None:
        """Compare every MoE layer against the first one. Only shapes are
        known before weight loading, so the shared slot is allocated lazily
        at the first gather on the loaded device."""
        shapes = {
            name: (
                (self.layout.experts_per_group, *_resolve_parameter(moe_module, name).shape[1:]),
                _resolve_parameter(moe_module, name).dtype,
            )
            for name in SHARDED_MOE_PARAMETER_NAMES
        }
        if self._expected_parameters is None:
            self._expected_parameters = shapes
            return
        if self._expected_parameters != shapes:
            raise ValueError(
                f"MoE parameter shapes or dtypes differ between blocks; "
                f"expected {self._expected_parameters}, got {shapes}"
            )

    def _ensure_slot(self, moe_module: nn.Module) -> GatherSlot:
        if self.slot is None:
            if self._expected_parameters is None:
                raise RuntimeError(
                    f"GatherScheduler has no slot; install() was not run before {type(moe_module).__name__} forward"
                )
            device = _resolve_parameter(moe_module, SHARDED_MOE_PARAMETER_NAMES[0]).device
            self.slot = GatherSlot(
                buffers={
                    name: torch.empty(shape, dtype=dtype, device=device)
                    for name, (shape, dtype) in self._expected_parameters.items()
                }
            )
            total_bytes = sum(
                tensor.numel() * tensor.element_size() for tensor in self.slot.buffers.values()
            )
            logger.info(
                "Cross-card experts: allocated shared gather slot on %s (%d parameters, %.2f GiB)",
                device,
                len(self.slot.buffers),
                total_bytes / 1024**3,
            )
        return self.slot

    @torch.compiler.disable
    def issue_gather(self, moe_module: nn.Module) -> None:
        slot = self._ensure_slot(moe_module)
        if slot.state != "free":
            # An aborted forward left the bound module's parameters on the
            # slot; restore the *bound* module (not the current one).
            self._restore_current_refs(slot)
            logger.warning(
                "MoE module %s was left in gather slot state %r by an aborted forward; "
                "restored shard references and reissued",
                type(slot.bound_module).__name__ if slot.bound_module is not None else "unknown",
                slot.state,
            )
        slot.state = "gathering"
        slot.bound_module = moe_module
        self.comm_stream.wait_stream(current_omni_platform.current_stream())
        with current_omni_platform.stream(self.comm_stream):
            for name in SHARDED_MOE_PARAMETER_NAMES:
                parameter = _resolve_parameter(moe_module, name)
                shard = parameter.data if parameter.data.is_contiguous() else parameter.data.contiguous()
                dist.all_gather_into_tensor(slot.buffers[name], shard, group=self.gather_group)
            slot.done_event = current_omni_platform.Event()
            slot.done_event.record(self.comm_stream)
        slot.state = "ready"
        logger.debug(
            "Cross-card experts: issued weight gather for %s on the comm stream",
            type(moe_module).__name__,
        )

    def _restore_current_refs(self, slot: GatherSlot) -> None:
        """Restore the bound module's shard references and release the slot."""
        if self._current_refs is not None and slot.bound_module is not None:
            for name in SHARDED_MOE_PARAMETER_NAMES:
                set_tensor_storage(_resolve_parameter(slot.bound_module, name), self._current_refs[name])
        self._current_refs = None
        slot.state = "free"
        slot.bound_module = None

    @torch.compiler.disable
    def bind_weights(self, moe_module: nn.Module) -> None:
        """Wait for the gather to complete and bind the unsharded weights."""
        slot = self._ensure_slot(moe_module)
        current_omni_platform.current_stream().wait_event(slot.done_event)
        slot.transition("ready", "in_use")

        refs: dict[str, torch.Tensor] = {}
        for name in SHARDED_MOE_PARAMETER_NAMES:
            parameter = _resolve_parameter(moe_module, name)
            refs[name] = parameter.data
            set_tensor_storage(parameter, slot.buffers[name])
        self._current_refs = refs
        logger.debug(
            "Cross-card experts: bound unsharded weights to %s",
            type(moe_module).__name__,
        )

    @torch.compiler.disable
    def restore_weights(self, moe_module: nn.Module) -> None:
        """Restore the shard references and release the slot."""
        self._restore_current_refs(self._ensure_slot(moe_module))
        logger.debug(
            "Cross-card experts: restored shard references on %s",
            type(moe_module).__name__,
        )


def prepare_cross_card_context(od_config: Any, num_moe_heads: int, experts_per_head: int) -> None:
    """Call before model construction: validate and set the deployment state.

    Does nothing when mh_moe_num_head_groups is 0 (native path). When set,
    validates the topology (TP=1, DP=1, no HSDP, SP>1), resolves the layout
    for the deployer-chosen group count, creates the gather and exchange
    process groups, and sets the module-level state that MoE constructors
    read to pick cross-card parameter shapes.

    When the chosen group count degenerates to cards_per_group=1 (equivalent
    to the native head-EP path), the function logs an info message and falls
    back to native without raising.
    """
    global _head_group_processes
    num_groups = int(getattr(od_config, "mh_moe_num_head_groups", 0) or 0)
    if num_groups <= 0:
        return

    parallel = od_config.parallel_config
    tp_size = int(getattr(parallel, "tensor_parallel_size", 1) or 1)
    dp_size = int(getattr(parallel, "data_parallel_size", 1) or 1)
    sp_size = int(getattr(parallel, "sequence_parallel_size", 1) or 1)
    if tp_size > 1:
        raise ValueError("cross-card experts require tensor_parallel_size=1; the head grid shares the SP axis")
    if dp_size > 1:
        raise ValueError("cross-card experts require data_parallel_size=1")
    if getattr(parallel, "use_hsdp", False):
        raise ValueError("cross-card experts and HSDP are alternative transformer memory modes")
    if sp_size <= 1:
        raise ValueError("cross-card experts require sequence_parallel_size > 1")

    layout = resolve_layout(num_moe_heads, experts_per_head, sp_size, num_groups)

    if layout.cards_per_group <= 1:
        logger.info(
            "mh_moe_num_head_groups=%d gives cards_per_group=1; "
            "falling back to the native head-EP path (no gather overhead).",
            num_groups,
        )
        return

    sp_group_ranks = None
    try:
        from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

        group = get_sp_group().device_group
        if group is not None:
            sp_group_ranks = list(dist.get_process_group_ranks(group))
    except (AssertionError, RuntimeError):
        pass

    _head_group_processes = create_head_group_processes(layout, sp_group_ranks)
    exchange_rank = dist.get_rank(_head_group_processes.exchange_group)
    moe_ep_group = MoEParallelGroup(
        group=_head_group_processes.exchange_group,
        world_size=layout.head_group_size,
        rank=exchange_rank,
    )
    set_head_group_context(layout, moe_ep_group)


def enable_cross_card_experts(od_config: Any, model: nn.Module) -> None:
    """Call after model construction: install the gather scheduler hooks.

    Does nothing when mh_moe_num_head_groups is 0 or the context was not set
    (native fallback). Reads the module-level state set by
    prepare_cross_card_context and installs GatherScheduler hooks on the
    model's MoE blocks.
    """
    if int(getattr(od_config, "mh_moe_num_head_groups", 0) or 0) <= 0:
        return
    layout = get_head_group_layout()
    processes = get_head_group_processes()
    if layout is None or processes is None:
        return  # prepare_cross_card_context fell back to the native path
    GatherScheduler(layout, processes).install(model)


__all__ = [
    "GatherScheduler",
    "GatherSlot",
    "HeadGroupProcesses",
    "MHMoEHeadGroupLayout",
    "MoEParallelGroup",
    "SHARDED_MOE_PARAMETER_NAMES",
    "create_head_group_processes",
    "enable_cross_card_experts",
    "get_head_group_layout",
    "get_head_group_processes",
    "get_moe_ep_group",
    "is_moe_module",
    "prepare_cross_card_context",
    "resolve_layout",
    "set_head_group_context",
]

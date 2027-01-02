# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HookRegistry ring/use/trigger hooks with reversible per-module ownership."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from functools import partial
from operator import attrgetter
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook

from ..errors import CommitError, RuntimeFault
from .plan import PlacementPlan, Trigger, UnitKind

if TYPE_CHECKING:
    from .runtime import UnifiedOffloadRuntime


class _ComponentHook(ModelHook):
    """Record hook-only component use without moving its permanent weights."""

    def __init__(self, runtime: UnifiedOffloadRuntime, component: str, path: str) -> None:
        """Retain only a weak runtime reference plus diagnostic metadata."""
        self._runtime = weakref.ref(runtime)
        self.component = component
        self.path = path

    def owner(self) -> UnifiedOffloadRuntime:
        """Reject a stale hook instead of executing without its lifetime owner."""
        runtime = self._runtime()
        if runtime is None:
            raise RuntimeFault("managed hook has no live runtime", component=self.component, where=self.path)
        return runtime

    @torch.compiler.disable
    def pre_forward(self, module: nn.Module, *args: Any, **kwargs: Any) -> tuple[tuple, dict]:
        """Yield other components before permanent component code runs."""
        self.owner().use_component(self.component, self.path)
        return args, kwargs


class _UseHook(_ComponentHook):
    """Balance managed Unit entry on normal returns and registry exceptional exits."""

    def __init__(
        self, runtime: UnifiedOffloadRuntime, unit_id: str, component: str, path: str, *, host_embedding: bool = False
    ) -> None:
        """Bind one canonical Unit without replacing any existing cache forward."""
        super().__init__(runtime, component, path)
        self.unit_id = unit_id
        self.host_embedding = host_embedding

    @torch.compiler.disable
    def pre_forward(self, module: nn.Module, *args: Any, **kwargs: Any) -> tuple[tuple, dict]:
        """Load the Unit before any cache or model hook reads its tensors."""
        if self.host_embedding and args:
            kwargs["embedding_rows"] = self.owner().enter_unit(self.unit_id, self.path, embedding_ids=args[0])
        else:
            self.owner().enter_unit(self.unit_id, self.path)
        return args, kwargs

    @torch.compiler.disable
    def post_forward(self, module: nn.Module, output: Any) -> Any:
        """Release this invocation's depth while retaining idle device storage."""
        self.owner().exit_unit(self.unit_id)
        return output

    @torch.compiler.disable
    def on_forward_error(self, module: nn.Module, error: BaseException) -> None:
        """Balance entry even when another pre/forward/post hook raises."""
        self.owner().exit_unit(self.unit_id)


def install_hooks(
    model: nn.Module, plan: PlacementPlan, runtime: UnifiedOffloadRuntime, restores: list[Callable[[], None]]
) -> None:
    """Resolve/deduplicate targets before registering owned reversible hooks."""
    targets: dict[int, tuple[nn.Module, str, ModelHook, str]] = {}
    for unit in plan.units.values():
        for path in unit.hook_targets:
            module = attrgetter(path)(model) if path else model
            if not isinstance(module, nn.Module):
                raise CommitError("Unit hook target is not a module", component=unit.component, where=path)
            existing = targets.get(id(module))
            if existing is not None and existing[3] != unit.unit_id:
                raise CommitError("module belongs to multiple transfer Units", component=unit.component, where=path)
            if existing is None:
                name = "_weight_offload_ring" if unit.trigger is Trigger.RING else "_weight_offload_use"
                embedding = (
                    unit.kind is UnitKind.REMAINDER
                    and unit.tensors == (f"{path}.weight",)
                    and getattr(module, "supports_host_embedding", False) is True
                )
                use_hook = _UseHook(runtime, unit.unit_id, unit.component, path, host_embedding=embedding)
                targets[id(module)] = (module, name, use_hook, unit.unit_id)
    for component in sorted(plan.triggers):
        for path in plan._catalog.entries[component].roots:
            module = attrgetter(path)(model) if path else model
            if not isinstance(module, nn.Module):
                raise CommitError("trigger hook target is not a module", component=component, where=path)
            if id(module) in targets:
                raise CommitError("trigger overlaps a transfer Unit", component=component, where=path)
            targets[id(module)] = (
                module,
                "_weight_offload_trigger",
                _ComponentHook(runtime, component, path),
                component,
            )
    for module, name, hook, _ in targets.values():
        registry = HookRegistry.get_or_create(module)
        if registry.get_hook(name) is not None:
            raise CommitError("managed hook is already installed", where=name)
        restores.append(partial(registry.remove_hook, name))
        registry.register_hook(name, hook)

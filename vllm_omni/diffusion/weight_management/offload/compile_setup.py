# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Catalog-owned compilation setup and ledger-owned residency registration."""

from __future__ import annotations

import logging
from functools import partial
from operator import attrgetter
from typing import Any

from torch import nn

from vllm_omni.diffusion.compile import (
    _regionally_compile_unified,
    clear_component_residency,
    register_component_residency,
    resolve_compile_mode,
)

from ..components import (
    ComponentCatalog,
    component_paths,
    fully_resident,
    pipeline_of,
    repeated_block_paths,
)
from ..interfaces import OffloadRuntime, StartupContext
from ..startup import ResourceKind, ResourceLedger
from .discovery import _expand_containers

logger = logging.getLogger(__name__)


def register_residency(catalog: ComponentCatalog, ledger: ResourceLedger) -> None:
    """Register final root facts and tensor-bearing blocks with explicit hook cleanup."""
    pipeline = pipeline_of(catalog)
    for component in catalog.declaration_order:
        entry = catalog.entries[component]
        paths = () if entry.hsdp_managed else repeated_block_paths(pipeline, component, legacy=lambda: ())
        blocks = tuple(
            block
            for path, container in _expand_containers(catalog, component, paths)
            for name, block in container.named_children()
            if any(
                0 not in tensor.shape and alias.startswith(f"{path}.{name}." if path else f"{name}.")
                for tensor in entry.tensors
                for alias in (tensor.name, *tensor.aliases)
            )
        )
        resident = fully_resident(pipeline, component, legacy=lambda: entry.fully_resident is True)
        for path in entry.roots:
            root = attrgetter(path)(pipeline) if path else pipeline
            descendants = set(root.modules())
            extra = () if entry.hsdp_managed else getattr(root, "_omni_compile_only_blocks", ())
            register_component_residency(
                root,
                component=component,
                fully_resident=resident,
                blocks=tuple(block for block in (*blocks, *extra) if block in descendants),
            )
            cleanup = partial(clear_component_residency, root)
            ledger.register(cleanup, ResourceKind.HOOKS, cleanup)


def setup_compile(ctx: StartupContext, model: nn.Module, catalog: ComponentCatalog, runtime: OffloadRuntime) -> None:
    """Run pipeline setup in runtime scopes, or compile each catalog DiT atomically."""
    setup = getattr(model, "setup_compile", None)
    if callable(setup):
        with runtime.grad_mode(), runtime.execution():
            setup()
        return
    components: dict[str, list[nn.Module]] = {}
    for path in component_paths(model, "dit", legacy=lambda: ()):
        components.setdefault(catalog.module_owner(path), []).append(attrgetter(path)(model) if path else model)
    for component, roots in components.items():
        previous = [(root, "_compiled_call_impl" in vars(root), root._compiled_call_impl) for root in roots]
        try:
            kwargs: dict[str, Any] = {"dynamic": ctx.od_config.diffusion_compile_dynamic}
            if ctx.od_config.diffusion_use_graph or any(
                getattr(root, "enable_cuda_graph_decode", False) for root in roots
            ):
                kwargs["options"] = {"triton.cudagraphs": False, "triton.cudagraph_trees": False}
            for root in roots:
                options = getattr(root, "inductor_compile_options", None)
                if options:
                    kwargs["options"] = {**options, **kwargs.get("options", {})}
            if ctx.od_config.diffusion_compile_granularity == "full":
                for root in roots:
                    resolved, _ = resolve_compile_mode((root,), kwargs)
                    root.compile(**resolved)
            else:
                _regionally_compile_unified(roots, **kwargs)
        except Exception as exc:
            for root, had_override, compiled in previous:
                if had_override:
                    root._compiled_call_impl = compiled
                else:
                    root.__dict__.pop("_compiled_call_impl", None)
            logger.warning(
                "torch.compile setup for component %s failed; continuing without compilation: %s", component, exc
            )

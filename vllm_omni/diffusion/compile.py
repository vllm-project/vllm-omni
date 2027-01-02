# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Legacy regional compilation and unified residency-aware compute helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import wraps
from typing import Any
from weakref import ReferenceType, WeakKeyDictionary, ref

import torch
import torch.nn as nn
from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass(frozen=True)
class _ComponentResidency:
    """Committed component facts without retaining roots or repeated blocks."""

    component: str
    fully_resident: bool
    blocks: tuple[ReferenceType[nn.Module], ...]


_component_residency: WeakKeyDictionary[nn.Module, _ComponentResidency] = WeakKeyDictionary()


def register_component_residency(
    root: nn.Module, *, component: str, fully_resident: bool, blocks: Sequence[nn.Module]
) -> None:
    """Register one committed root and weak references to its catalog blocks."""
    _component_residency[root] = _ComponentResidency(component, fully_resident, tuple(ref(block) for block in blocks))


def clear_component_residency(root: nn.Module) -> None:
    """Remove a committed root during local hook cleanup."""
    _component_residency.pop(root, None)


def _involved_components(modules: Sequence[nn.Module]) -> tuple[tuple[nn.Module, _ComponentResidency], ...]:
    """Resolve related roots and reject compilation before residency registration."""
    from vllm_omni.diffusion.weight_management.errors import LifecycleError

    if not _component_residency:
        raise LifecycleError("compilation requires committed component residency")
    requested = set(modules)
    descendants = {child for module in modules for child in module.modules()}
    return tuple(
        (root, record)
        for root, record in tuple(_component_residency.items())
        if root in descendants or any(child in requested for child in root.modules())
    )


def resolve_compile_mode(
    modules: Sequence[nn.Module], compile_kwargs: Mapping[str, Any]
) -> tuple[dict[str, Any], str | None]:
    """Disable graph modes for any related nonresident component, preserving other options."""
    from vllm_omni.diffusion.weight_management.components import using_unified_weights

    resolved = dict(compile_kwargs)
    if not using_unified_weights():
        return resolved, None
    involved = _involved_components(modules)
    options = dict(resolved.get("options") or {})
    original = str(resolved.get("mode") or "default")
    graphs = (
        original in ("reduce-overhead", "max-autotune")
        or options.get("triton.cudagraphs")
        or options.get("triton.cudagraph_trees")
    )
    if not graphs or all(record.fully_resident for _, record in involved):
        return resolved, None
    resolved.pop("mode", None)
    resolved["options"] = {**options, "triton.cudagraphs": False, "triton.cudagraph_trees": False}
    from vllm_omni.diffusion.weight_management.observability import log_event

    emitted = set()
    for _, record in involved:
        if not record.fully_resident and record.component not in emitted:
            emitted.add(record.component)
            log_event(
                logger,
                "fully_resident",
                component=record.component,
                value=False,
                compile_mode="default",
                downgraded_from=original,
            )
    return resolved, original


def _install_compiled_forward(module: nn.Module, original: Any, compiled: Any) -> None:
    """Publish compiled compute while preserving dispatch and matching hook references."""
    if original is None:
        module.forward = compiled
        return
    module._omni_original_forward = compiled
    registry = getattr(module, "_hook_registry", None)
    for hook in getattr(registry, "_hooks", {}).values():
        fn_ref = getattr(hook, "fn_ref", None)
        if fn_ref is not None and fn_ref.original_forward is original:
            fn_ref.original_forward = compiled


def _regionally_compile_unified(models: Sequence[nn.Module], *compile_args: Any, **compile_kwargs: Any) -> None:
    """Compile all recorded subtree blocks before activating any component forward."""
    involved = _involved_components(models)
    descendants = {child for model in models for child in model.modules()}
    targets = dict.fromkeys(
        block
        for _, record in involved
        for reference in record.blocks
        if (block := reference()) is not None and block in descendants
    )
    if not targets:
        logger.warning("Regional compilation skipped because no catalog repeated blocks are found in the model.")
        return
    resolved, _ = resolve_compile_mode(models, compile_kwargs)
    compiled_forwards = []
    for module in targets:
        original = getattr(module, "_omni_original_forward", None)
        forward = original if original is not None else module.forward
        compiled_forwards.append((module, original, torch.compile(forward, *compile_args, **resolved)))
    for module, original, compiled in compiled_forwards:
        _install_compiled_forward(module, original, compiled)
    logger.info("Regional compilation applied to %d catalog block(s).", len(compiled_forwards))


def compile_module_forward(module: nn.Module, **compile_kwargs: Any) -> nn.Module:
    """Compile module compute immediately, keeping unified hook dispatch outside the graph."""
    from vllm_omni.diffusion.weight_management.components import using_unified_weights

    if not using_unified_weights():
        module.forward = torch.compile(module.forward, **compile_kwargs)
        return module
    resolved, _ = resolve_compile_mode((module,), compile_kwargs)
    original = getattr(module, "_omni_original_forward", None)
    compiled = torch.compile(original if original is not None else module.forward, **resolved)
    _install_compiled_forward(module, original, compiled)
    return module


def compile_callable(
    fn: Callable[..., Any], *, reads: Sequence[nn.Module], **compile_kwargs: Any
) -> Callable[..., Any]:
    """Defer unified compilation until the first postcommit call; compile legacy eagerly."""
    from vllm_omni.diffusion.weight_management.components import using_unified_weights

    if not using_unified_weights():
        return torch.compile(fn, **compile_kwargs)
    reads = tuple(reads)
    compiled: Callable[..., Any] | None = None

    @wraps(fn)
    def invoke(*args: Any, **kwargs: Any) -> Any:
        """Resolve committed read residency once before compiling and invoking compute."""
        nonlocal compiled
        if compiled is None:
            _involved_components(reads)
            resolved, _ = resolve_compile_mode(reads, compile_kwargs)
            compiled = torch.compile(fn, **resolved)
        return compiled(*args, **kwargs)

    return invoke


def _matches_repeated_block(
    name: str,
    module: nn.Module,
    repeated_blocks: list[str],
    repeated_block_attrs: list[str],
) -> bool:
    class_name = module.__class__.__name__
    if class_name in repeated_blocks:
        return True

    for attr in ("_fsdp_wrapped_module", "module", "_orig_mod"):
        wrapped = getattr(module, attr, None)
        if wrapped is not None and wrapped.__class__.__name__ in repeated_blocks:
            return True

    parts = name.split(".")
    return len(parts) >= 2 and parts[-2] in repeated_block_attrs and parts[-1].isdigit()


_ABSENT = object()


def capture_regional_forward_state(model: nn.Module):
    repeated_blocks = getattr(model, "_repeated_blocks", None)
    if not repeated_blocks:
        return None
    repeated_block_attrs = getattr(model, "_layerwise_offload_blocks_attrs", [])
    state = []
    for name, submod in model.named_modules():
        if _matches_repeated_block(name, submod, repeated_blocks, repeated_block_attrs):
            entry = [
                submod,
                vars(submod).get("forward", _ABSENT),
                vars(submod).get("_omni_original_forward", _ABSENT),
                [],
            ]
            registry = getattr(submod, "_hook_registry", None)
            hook_names = tuple(sorted(getattr(registry, "_hooks", ()))) if registry is not None else ()
            if registry is not None:
                for hook_name in hook_names:
                    fn_ref = getattr(registry._hooks[hook_name], "fn_ref", None)
                    if fn_ref is not None:
                        entry[3].append((fn_ref, getattr(fn_ref, "original_forward", _ABSENT)))
            entry.extend((registry, hook_names))
            state.append(entry)
    return state


def validate_regional_forward_state(previous, current) -> None:
    if previous is None:
        return
    if current is None:
        raise RuntimeError("Regional forward modules changed")
    current_by_module = {id(entry[0]): entry for entry in current}
    if len(current_by_module) != len(current) or len(current) != len(previous):
        raise RuntimeError("Regional forward modules changed")
    for submod, _forward, _original, hooks, registry, hook_names in previous:
        current_entry = current_by_module.get(id(submod))
        if current_entry is None:
            raise RuntimeError("Regional forward modules changed")
        if current_entry[4] is not registry or current_entry[5] != hook_names:
            raise RuntimeError("Regional forward hook topology changed")
        current_hooks = current_entry[3]
        if sorted(id(fn_ref) for fn_ref, _ in current_hooks) != sorted(id(fn_ref) for fn_ref, _ in hooks):
            raise RuntimeError("Regional forward hook references changed")


def restore_regional_forward_state(state) -> None:
    if state is None:
        return
    for submod, forward, original, hooks, _registry, _hook_names in state:
        for key, value in (("forward", forward), ("_omni_original_forward", original)):
            if value is _ABSENT:
                vars(submod).pop(key, None)
            else:
                vars(submod)[key] = value
        for fn_ref, value in hooks:
            if value is _ABSENT:
                if hasattr(fn_ref, "original_forward"):
                    del fn_ref.original_forward
            else:
                fn_ref.original_forward = value


def regionally_compile(
    model: nn.Module,
    *compile_args: Any,
    **compile_kwargs: Any,
) -> nn.Module:
    """
    Apply regional compilation to a PyTorch model.

    Args:
        model: The PyTorch model instance to compile
        *compile_args: Positional arguments forwarded to torch.compile
        **compile_kwargs: Keyword arguments forwarded to torch.compile

    Returns:
        The same model instance (modified in-place)
    """
    from vllm_omni.diffusion.weight_management.components import using_unified_weights

    if using_unified_weights():
        _regionally_compile_unified((model,), *compile_args, **compile_kwargs)
        return model

    # Get the list of repeated blocks from the model
    repeated_blocks = getattr(model, "_repeated_blocks", None)

    if not repeated_blocks:
        logger.warning("Regional compilation skipped because the model does not define `_repeated_blocks`.")
        return model

    repeated_block_attrs = getattr(model, "_layerwise_offload_blocks_attrs", [])

    # Build all compiled callables before mutating the model. This keeps setup
    # failures atomic: callers can safely continue with the uncompiled model if
    # torch.compile raises synchronously for any repeated block.
    # Keep the pre-hook callable separately.  DLO and the ordinary layerwise
    # offloader install a HookRegistry wrapper in ``module.forward``.  That
    # wrapper performs stream/event synchronization and storage rebinding, so
    # compiling it pulls offload control flow into the graph.  Compile the
    # original block compute instead and leave the wrapper outside the graph.
    compiled_forwards: list[tuple[nn.Module, Any | None, Any]] = []
    for name, submod in model.named_modules():
        if _matches_repeated_block(name, submod, repeated_blocks, repeated_block_attrs):
            # Compile the block compute while keeping nn.Module.__call__ hooks
            # outside the compiled graph. If a HookRegistry is already
            # installed, ``submod.forward`` is the hook dispatcher and the
            # original callable is stored in ``_omni_original_forward``.
            # NOTE: anything that wraps this callable must stay
            # signature-transparent — cache-dit's BlockAdapter matches blocks
            # by inspecting forward's parameter names and return annotation,
            # which torch.compile preserves.
            original_forward = getattr(submod, "_omni_original_forward", None)
            forward_to_compile = original_forward if original_forward is not None else submod.forward
            compiled_forwards.append(
                (
                    submod,
                    original_forward,
                    torch.compile(forward_to_compile, *compile_args, **compile_kwargs),
                )
            )

    if not compiled_forwards:
        logger.warning(f"Regional compilation skipped because {repeated_blocks} classes are not found in the model.")
    else:
        for submod, original_forward, compiled_forward in compiled_forwards:
            if original_forward is None:
                submod.forward = compiled_forward
                continue

            # Keep HookRegistry's dispatcher as ``forward`` and replace only
            # the callable it dispatches to.  Hooks such as MagCache retain a
            # reference to the original callable as well, so update those
            # references when they still point at the pre-compile function.
            submod._omni_original_forward = compiled_forward
            registry = getattr(submod, "_hook_registry", None)
            for hook in getattr(registry, "_hooks", {}).values():
                fn_ref = getattr(hook, "fn_ref", None)
                if fn_ref is not None and fn_ref.original_forward is original_forward:
                    fn_ref.original_forward = compiled_forward
        logger.info(
            "Regional compilation applied to %d module(s) for repeated blocks %s.",
            len(compiled_forwards),
            repeated_blocks,
        )

    return model

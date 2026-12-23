# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from typing import Any

import torch
import torch.nn as nn
from vllm.logger import init_logger

logger = init_logger(__name__)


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


def _with_platform_inductor_options(compile_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Merge the platform's inductor options under the caller's ``options``."""
    from vllm_omni.platforms import current_omni_platform

    platform_options = current_omni_platform.get_inductor_compile_options()
    if not platform_options:
        return compile_kwargs
    # torch.compile rejects mode= together with options=; leave those callers alone.
    if compile_kwargs.get("mode") is not None or compile_kwargs.get("backend", "inductor") != "inductor":
        return compile_kwargs
    return {**compile_kwargs, "options": {**platform_options, **(compile_kwargs.get("options") or {})}}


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
    # Get the list of repeated blocks from the model
    repeated_blocks = getattr(model, "_repeated_blocks", None)

    if not repeated_blocks:
        logger.warning("Regional compilation skipped because the model does not define `_repeated_blocks`.")
        return model

    repeated_block_attrs = getattr(model, "_layerwise_offload_blocks_attrs", [])
    compile_kwargs = _with_platform_inductor_options(compile_kwargs)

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

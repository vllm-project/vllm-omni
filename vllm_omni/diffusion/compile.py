# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal, Protocol, TypeVar, cast

import torch
import torch.nn as nn
from vllm.logger import init_logger

logger = init_logger(__name__)

_CompiledCallable = TypeVar("_CompiledCallable")

CompilerBackendName = Literal["torch", "magi", "none"]
CudaGraphModeName = Literal["NONE", "PIECEWISE", "FULL"]
OffloadPolicyName = Literal["BASE", "COST_EFFECTIVE", "HEURISTIC"]
InductorBackendName = Literal["inductor", "eager"]

_COMPILATION_CONFIG_KEYS = frozenset(
    {"backend", "graph_mode", "cudagraph_mode", "aot", "whole_block", "cache_root_dir", "inductor_backend"}
)
_OFFLOAD_CONFIG_KEYS = frozenset({"enabled", "resident_ratio", "policy", "keep_on_device_mib"})
_VALID_COMPILER_BACKENDS = frozenset({"torch", "magi", "none"})
_VALID_CUDAGRAPH_MODES = frozenset({"NONE", "PIECEWISE", "FULL"})
_VALID_OFFLOAD_POLICIES = frozenset({"BASE", "COST_EFFECTIVE", "HEURISTIC"})
_VALID_INDUCTOR_BACKENDS = frozenset({"inductor", "eager"})


class DiffusionCompilerBackend(Protocol):
    """Backend contract used by diffusion model orchestration.

    The contract is intentionally narrower than vLLM's graph-level compiler
    manager. A diffusion backend compiles modules or callables owned by a
    pipeline and can invalidate captures for one pipeline scope.
    """

    def compile_module(
        self,
        module: nn.Module,
        *,
        name: str,
        config: Any,
    ) -> nn.Module:
        """Compile a module while preserving the caller's module contract."""
        ...

    def compile_callable(
        self,
        fn: Callable[..., _CompiledCallable],
        *,
        name: str,
        config: Any,
    ) -> Callable[..., _CompiledCallable]:
        """Compile a callable used by a diffusion pipeline boundary."""
        ...

    def invalidate_graphs(self, scope: object | None = None) -> None:
        """Invalidate captures owned by a pipeline or transformer scope."""
        ...


@dataclass(frozen=True)
class DiffusionCompilationConfig:
    """Typed values from ``additional_config.diffusion.compilation``."""

    backend: CompilerBackendName | None = None
    graph_mode: CudaGraphModeName | None = None
    aot: bool | None = None
    whole_block: bool | None = None
    cache_root_dir: str | None = None
    inductor_backend: InductorBackendName | None = None

    @property
    def cudagraph_mode(self) -> CudaGraphModeName | None:
        """Return the deprecated CUDA-specific spelling for old callers."""

        return self.graph_mode


@dataclass(frozen=True)
class DiffusionOffloadConfig:
    """Typed values from ``additional_config.diffusion.offload``."""

    enabled: bool | None = None
    resident_ratio: float | None = None
    policy: OffloadPolicyName | None = None
    keep_on_device_mib: int | None = None


@dataclass(frozen=True)
class DiffusionCompileConfig:
    """Typed compiler and weight-offload configuration for a diffusion stage."""

    compilation: DiffusionCompilationConfig | None = None
    offload: DiffusionOffloadConfig | None = None


def _require_mapping(value: object, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping, got {type(value).__name__}")
    return value


_MISSING = object()


def _read_config_value(source: object, name: str) -> object:
    if isinstance(source, Mapping):
        return source.get(name, _MISSING)
    return getattr(source, name, _MISSING)


def resolve_diffusion_additional_config(source: object | None) -> Mapping[str, Any] | None:
    """Resolve the merged diffusion config from runtime or stage-shaped objects.

    Runtime pipelines receive an ``OmniDiffusionConfig`` with a direct
    ``additional_config`` field.  Configuration and adapter tests often hold
    the same payload under ``stage.engine_extras`` or ``engine_args`` before
    that projection occurs.  Keeping this lookup in the shared contract makes
    both representations follow the same parser and validation path.
    """

    if source is None:
        return None

    pending: list[object] = [source]
    seen: set[int] = set()
    for _ in range(3):
        next_pending: list[object] = []
        for current in pending:
            identity = id(current)
            if identity in seen:
                continue
            seen.add(identity)

            additional_config = _read_config_value(current, "additional_config")
            if additional_config is not _MISSING and additional_config is not None:
                return _require_mapping(additional_config, "additional_config")

            for name in ("stage", "engine_extras", "engine_args"):
                nested = _read_config_value(current, name)
                if nested is not _MISSING and nested is not None:
                    next_pending.append(nested)
        pending = next_pending
        if not pending:
            break
    return None


def _validate_keys(values: Mapping[str, Any], allowed: frozenset[str], path: str) -> None:
    unknown = sorted(set(values) - allowed)
    if unknown:
        names = ", ".join(f"{path}.{name}" for name in unknown)
        raise ValueError(f"Unknown diffusion compiler config key(s): {names}")


def _optional_bool(value: object, path: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise TypeError(f"{path} must be a boolean, got {type(value).__name__}")
    return value


def _optional_choice(value: object, path: str, valid: frozenset[str], *, upper: bool) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{path} must be a string, got {type(value).__name__}")
    resolved = value.upper() if upper else value.lower()
    if resolved not in valid:
        raise ValueError(f"{path} must be one of {sorted(valid)}, got {value!r}")
    return resolved


def _optional_string(value: object, path: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{path} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{path} must be a non-empty string")
    return value


def _optional_ratio(value: object, path: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{path} must be a number in [0.0, 1.0], got {type(value).__name__}")
    resolved = float(value)
    if not isfinite(resolved) or not 0.0 <= resolved <= 1.0:
        raise ValueError(f"{path} must be a finite number in [0.0, 1.0], got {value!r}")
    return resolved


def _optional_nonnegative_int(value: object, path: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{path} must be a non-negative integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{path} must be non-negative, got {value}")
    return value


def parse_diffusion_compile_config(
    additional_config: Mapping[str, Any] | None,
    *,
    path: str = "additional_config",
    allow_model_extensions: bool = False,
) -> DiffusionCompileConfig:
    """Parse nested compiler config after all deploy layers are merged."""

    if additional_config is None:
        return DiffusionCompileConfig()
    root = _require_mapping(additional_config, path)
    diffusion = root.get("diffusion")
    if diffusion is None:
        return DiffusionCompileConfig()
    diffusion_values = _require_mapping(diffusion, f"{path}.diffusion")
    # The shared contract owns only these two namespaces. Sibling keys are
    # reserved for model-specific diffusion configuration and must survive
    # projection without being rejected by an unrelated compiler parser.
    if not allow_model_extensions:
        _validate_keys(diffusion_values, frozenset({"compilation", "offload"}), f"{path}.diffusion")
    compiler_values = {key: value for key, value in diffusion_values.items() if key in {"compilation", "offload"}}

    compilation_values = compiler_values.get("compilation")
    compilation = None
    if compilation_values is not None:
        values = _require_mapping(compilation_values, f"{path}.diffusion.compilation")
        _validate_keys(values, _COMPILATION_CONFIG_KEYS, f"{path}.diffusion.compilation")
        if "graph_mode" in values and "cudagraph_mode" in values:
            raise ValueError(
                f"{path}.diffusion.compilation accepts either 'graph_mode' or its deprecated "
                "'cudagraph_mode' alias, not both"
            )
        graph_mode_key = "graph_mode" if "graph_mode" in values else "cudagraph_mode"
        compilation = DiffusionCompilationConfig(
            backend=cast(
                CompilerBackendName | None,
                _optional_choice(
                    values.get("backend"),
                    f"{path}.diffusion.compilation.backend",
                    _VALID_COMPILER_BACKENDS,
                    upper=False,
                ),
            ),
            graph_mode=cast(
                CudaGraphModeName | None,
                _optional_choice(
                    values.get(graph_mode_key),
                    f"{path}.diffusion.compilation.{graph_mode_key}",
                    _VALID_CUDAGRAPH_MODES,
                    upper=True,
                ),
            ),
            aot=_optional_bool(values.get("aot"), f"{path}.diffusion.compilation.aot"),
            whole_block=_optional_bool(values.get("whole_block"), f"{path}.diffusion.compilation.whole_block"),
            cache_root_dir=_optional_string(
                values.get("cache_root_dir"), f"{path}.diffusion.compilation.cache_root_dir"
            ),
            inductor_backend=cast(
                InductorBackendName | None,
                _optional_choice(
                    values.get("inductor_backend"),
                    f"{path}.diffusion.compilation.inductor_backend",
                    _VALID_INDUCTOR_BACKENDS,
                    upper=False,
                ),
            ),
        )

    offload_values = compiler_values.get("offload")
    offload = None
    if offload_values is not None:
        values = _require_mapping(offload_values, f"{path}.diffusion.offload")
        _validate_keys(values, _OFFLOAD_CONFIG_KEYS, f"{path}.diffusion.offload")
        offload = DiffusionOffloadConfig(
            enabled=_optional_bool(values.get("enabled"), f"{path}.diffusion.offload.enabled"),
            resident_ratio=_optional_ratio(values.get("resident_ratio"), f"{path}.diffusion.offload.resident_ratio"),
            policy=cast(
                OffloadPolicyName | None,
                _optional_choice(
                    values.get("policy"), f"{path}.diffusion.offload.policy", _VALID_OFFLOAD_POLICIES, upper=True
                ),
            ),
            keep_on_device_mib=_optional_nonnegative_int(
                values.get("keep_on_device_mib"), f"{path}.diffusion.offload.keep_on_device_mib"
            ),
        )

    config = DiffusionCompileConfig(compilation=compilation, offload=offload)
    if compilation is not None and compilation.whole_block is True:
        if compilation.backend is not None and compilation.backend != "magi":
            raise ValueError(
                f"{path}.diffusion.compilation.whole_block=True requires "
                f"{path}.diffusion.compilation.backend='magi', got {compilation.backend!r}"
            )
        if offload is not None and offload.enabled is True:
            raise ValueError(
                f"{path}.diffusion.compilation.whole_block=True cannot be combined with "
                f"{path}.diffusion.offload.enabled=True"
            )
    if offload is not None and offload.enabled is True:
        if compilation is not None and compilation.backend is not None and compilation.backend != "magi":
            raise ValueError(
                f"{path}.diffusion.offload.enabled=True requires "
                f"{path}.diffusion.compilation.backend='magi', got {compilation.backend!r}"
            )
    return config


def validate_diffusion_compile_compatibility(
    config: DiffusionCompileConfig,
    *,
    resolved_backend: str,
    resolved_offload_enabled: bool,
    path: str = "additional_config.diffusion",
) -> None:
    """Reject compiler combinations that are invalid after legacy fallback resolution.

    Parsing validates values present in the nested mapping. The MAGI-2 adapter
    calls this function after deprecated flat keys and environment variables
    have supplied any missing values, so a request cannot be silently ignored
    because its backend or offload setting came from a lower-precedence source.
    """

    compilation = config.compilation
    if compilation is not None and compilation.whole_block is True:
        if resolved_backend != "magi":
            raise ValueError(
                f"{path}.compilation.whole_block=True requires the resolved compiler backend 'magi', "
                f"got {resolved_backend!r}"
            )
        if resolved_offload_enabled:
            raise ValueError(
                f"{path}.compilation.whole_block=True cannot be combined with resolved offload.enabled=True"
            )
    if resolved_offload_enabled and resolved_backend != "magi":
        raise ValueError(
            f"{path}.offload.enabled=True requires the resolved compiler backend 'magi', got {resolved_backend!r}"
        )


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

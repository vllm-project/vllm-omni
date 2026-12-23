# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal, Protocol, TypeVar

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
    {"backend", "cudagraph_mode", "aot", "whole_block", "cache_root_dir", "inductor_backend"}
)
_OFFLOAD_CONFIG_KEYS = frozenset({"enabled", "resident_ratio", "policy", "keep_on_device_mib"})
_VALID_COMPILER_BACKENDS = frozenset({"torch", "magi", "none"})
_VALID_CUDAGRAPH_MODES = frozenset({"NONE", "PIECEWISE", "FULL"})
_VALID_OFFLOAD_POLICIES = frozenset({"BASE", "COST_EFFECTIVE", "HEURISTIC"})
_VALID_INDUCTOR_BACKENDS = frozenset({"inductor", "eager"})


@dataclass(frozen=True)
class DiffusionCompilationConfig:
    """Typed values from ``additional_config.diffusion.compilation``."""

    backend: CompilerBackendName | None = None
    cudagraph_mode: CudaGraphModeName | None = None
    aot: bool | None = None
    whole_block: bool | None = None
    cache_root_dir: str | None = None
    inductor_backend: InductorBackendName | None = None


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
) -> DiffusionCompileConfig:
    """Parse nested compiler config after all deploy layers are merged."""

    if additional_config is None:
        return DiffusionCompileConfig()
    root = _require_mapping(additional_config, path)
    diffusion = root.get("diffusion")
    if diffusion is None:
        return DiffusionCompileConfig()
    diffusion_values = _require_mapping(diffusion, f"{path}.diffusion")
    _validate_keys(diffusion_values, frozenset({"compilation", "offload"}), f"{path}.diffusion")

    compilation_values = diffusion_values.get("compilation")
    compilation = None
    if compilation_values is not None:
        values = _require_mapping(compilation_values, f"{path}.diffusion.compilation")
        _validate_keys(values, _COMPILATION_CONFIG_KEYS, f"{path}.diffusion.compilation")
        compilation = DiffusionCompilationConfig(
            backend=_optional_choice(
                values.get("backend"), f"{path}.diffusion.compilation.backend", _VALID_COMPILER_BACKENDS, upper=False
            ),
            cudagraph_mode=_optional_choice(
                values.get("cudagraph_mode"),
                f"{path}.diffusion.compilation.cudagraph_mode",
                _VALID_CUDAGRAPH_MODES,
                upper=True,
            ),
            aot=_optional_bool(values.get("aot"), f"{path}.diffusion.compilation.aot"),
            whole_block=_optional_bool(values.get("whole_block"), f"{path}.diffusion.compilation.whole_block"),
            cache_root_dir=_optional_string(
                values.get("cache_root_dir"), f"{path}.diffusion.compilation.cache_root_dir"
            ),
            inductor_backend=_optional_choice(
                values.get("inductor_backend"),
                f"{path}.diffusion.compilation.inductor_backend",
                _VALID_INDUCTOR_BACKENDS,
                upper=False,
            ),
        )

    offload_values = diffusion_values.get("offload")
    offload = None
    if offload_values is not None:
        values = _require_mapping(offload_values, f"{path}.diffusion.offload")
        _validate_keys(values, _OFFLOAD_CONFIG_KEYS, f"{path}.diffusion.offload")
        offload = DiffusionOffloadConfig(
            enabled=_optional_bool(values.get("enabled"), f"{path}.diffusion.offload.enabled"),
            resident_ratio=_optional_ratio(values.get("resident_ratio"), f"{path}.diffusion.offload.resident_ratio"),
            policy=_optional_choice(
                values.get("policy"), f"{path}.diffusion.offload.policy", _VALID_OFFLOAD_POLICIES, upper=True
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


class DiffusionCompilerBackend(Protocol):
    """Backend contract used by diffusion model orchestration.

    This is intentionally narrower than vLLM's graph-level compiler manager.
    Diffusion backends compile modules or callables owned by a model pipeline,
    and may invalidate captures for one pipeline scope when model state moves.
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

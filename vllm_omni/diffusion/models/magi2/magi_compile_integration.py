# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MagiCompiler regional/whole-block compilation and CPU weight offload integration for MAGI-2."""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import logging
import math
import os
import sys
import types
from collections.abc import Callable, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import torch
import torch.nn as nn

from vllm_omni.diffusion.compile import DiffusionCompileConfig, parse_diffusion_compile_config
from vllm_omni.platforms import current_omni_platform

from .attention import VarlenHandler
from .magi_compile_boundaries import (
    ATTEND_BOUNDARY_OP,
    MAGI2_SPLITTING_OPS,
    MOE_BOUNDARY_OP,
    MOE_RESIDENT_BOUNDARY_OP,
    LightweightModalityDispatcher,
    bind_block_exec_context,
    install_layer_boundary_ops,
)

if TYPE_CHECKING:
    from .common_layers import ModalityDispatcher
    from .modeling_magi2 import Magi2PreviewTransformer, Magi2TransformerBlock, Magi2TransformerLayer

logger = logging.getLogger(__name__)

CompilerBackendName = Literal["torch", "magi", "none"]
CudaGraphModeName = Literal["NONE", "PIECEWISE", "FULL"]
OffloadPolicyName = Literal["BASE", "COST_EFFECTIVE", "HEURISTIC"]
InductorBackendName = Literal["inductor", "eager"]

_VALID_BACKENDS: frozenset[str] = frozenset({"torch", "magi", "none"})
_VALID_CUDAGRAPH_MODES: frozenset[str] = frozenset({"NONE", "PIECEWISE", "FULL"})
_VALID_OFFLOAD_POLICIES: frozenset[str] = frozenset({"BASE", "COST_EFFECTIVE", "HEURISTIC"})
_VALID_INDUCTOR_BACKENDS: frozenset[str] = frozenset({"inductor", "eager"})


@dataclass(frozen=True)
class Magi2CompilerSettings:
    """Resolved compiler and offload configuration for MAGI-2 Preview."""

    backend: CompilerBackendName = "torch"
    cudagraph_mode: CudaGraphModeName = "NONE"
    aot: bool = False
    cpu_offload: bool = False
    resident_ratio: float = 0.3
    offload_policy: OffloadPolicyName = "COST_EFFECTIVE"
    keep_on_device_mib: int = 0
    cache_root_dir: str | None = None
    inductor_backend: InductorBackendName | None = None


def _lookup_config_value(od_config: object | None, key: str, env_key: str) -> tuple[object, bool]:
    if od_config is not None:
        for attr in ("custom_pipeline_args", "additional_config"):
            mapping = getattr(od_config, attr, None) or {}
            if isinstance(mapping, Mapping) and key in mapping and mapping[key] is not None:
                return mapping[key], True
    if env_key in os.environ and os.environ[env_key] != "":
        return os.environ[env_key], True
    return None, False


def _nested_config(od_config: object | None) -> DiffusionCompileConfig:
    """Parse the canonical nested config after deploy and CLI layers merge."""

    additional_config = None if od_config is None else getattr(od_config, "additional_config", None)
    return parse_diffusion_compile_config(additional_config)


def _nested_or_legacy(
    nested_value: object | None,
    od_config: object | None,
    key: str,
    env_key: str,
) -> tuple[object, bool, bool]:
    """Resolve a nested value before flat and environment fallbacks."""

    if nested_value is not None:
        return nested_value, True, True
    value, explicit = _lookup_config_value(od_config, key, env_key)
    return value, explicit, False


def _parse_bool(value: object, *, default: bool, name: str) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {value!r}")


def _parse_choice(value: object, *, default: str, valid: frozenset[str], upper: bool, name: str) -> str:
    resolved = default if value is None else (str(value).strip().upper() if upper else str(value).strip().lower())
    if resolved not in valid:
        raise ValueError(f"Unsupported {name}={value!r}; choose from {sorted(valid)}.")
    return resolved


def resolve_magi2_compiler_settings(od_config: object | None = None) -> Magi2CompilerSettings:
    """Resolve MAGI-2 compiler backend and MagiCompiler knobs from config or environment."""

    nested = _nested_config(od_config)
    compilation = nested.compilation
    offload = nested.offload
    raw_backend, backend_explicit, backend_from_nested = _nested_or_legacy(
        None if compilation is None else compilation.backend,
        od_config,
        "magi2_compiler_backend",
        "MAGI2_COMPILER_BACKEND",
    )
    backend_str = _parse_choice(
        raw_backend, default="torch", valid=_VALID_BACKENDS, upper=False, name="MAGI2_COMPILER_BACKEND"
    )
    raw_cg, _, _ = _nested_or_legacy(
        None if compilation is None else compilation.cudagraph_mode,
        od_config,
        "magi2_magi_cudagraph",
        "MAGI2_MAGI_CUDAGRAPH",
    )
    if raw_cg is None:
        raw_cg = os.environ.get("MAGI2_MAGI_CUDAGRAPH_MODE")
    cudagraph_str = _parse_choice(
        raw_cg, default="NONE", valid=_VALID_CUDAGRAPH_MODES, upper=True, name="MAGI2_MAGI_CUDAGRAPH"
    )
    raw_aot, _, _ = _nested_or_legacy(
        None if compilation is None else compilation.aot,
        od_config,
        "magi2_magi_aot",
        "MAGI2_MAGI_AOT",
    )
    aot = _parse_bool(raw_aot, default=False, name="MAGI2_MAGI_AOT")
    raw_offload, _, offload_from_nested = _nested_or_legacy(
        None if offload is None else offload.enabled,
        od_config,
        "magi2_magi_cpu_offload",
        "MAGI2_MAGI_CPU_OFFLOAD",
    )
    cpu_offload = _parse_bool(raw_offload, default=False, name="MAGI2_MAGI_CPU_OFFLOAD")

    raw_ratio, _, _ = _nested_or_legacy(
        None if offload is None else offload.resident_ratio,
        od_config,
        "magi2_magi_resident_ratio",
        "MAGI2_MAGI_RESIDENT_RATIO",
    )
    try:
        resident_ratio = 0.3 if raw_ratio is None else float(str(raw_ratio))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MAGI2_MAGI_RESIDENT_RATIO must be a float in [0.0, 1.0], got {raw_ratio!r}") from exc
    if not math.isfinite(resident_ratio) or not (0.0 <= resident_ratio <= 1.0):
        raise ValueError(f"MAGI2_MAGI_RESIDENT_RATIO must be in [0.0, 1.0], got {resident_ratio!r}")

    raw_policy, _, _ = _nested_or_legacy(
        None if offload is None else offload.policy,
        od_config,
        "magi2_magi_offload_policy",
        "MAGI2_MAGI_OFFLOAD_POLICY",
    )
    policy_str = _parse_choice(
        raw_policy,
        default="COST_EFFECTIVE",
        valid=_VALID_OFFLOAD_POLICIES,
        upper=True,
        name="MAGI2_MAGI_OFFLOAD_POLICY",
    )

    raw_keep_mib, _, _ = _nested_or_legacy(
        None if offload is None else offload.keep_on_device_mib,
        od_config,
        "magi2_magi_keep_on_device_mib",
        "MAGI2_MAGI_KEEP_ON_DEVICE_MIB",
    )
    try:
        keep_on_device_mib = 0 if raw_keep_mib is None else int(str(raw_keep_mib))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MAGI2_MAGI_KEEP_ON_DEVICE_MIB must be a non-negative integer, got {raw_keep_mib!r}") from exc
    if keep_on_device_mib < 0:
        raise ValueError(f"MAGI2_MAGI_KEEP_ON_DEVICE_MIB must be non-negative, got {keep_on_device_mib!r}")

    raw_cache_dir, _, _ = _nested_or_legacy(
        None if compilation is None else compilation.cache_root_dir,
        od_config,
        "magi2_magi_cache_dir",
        "MAGI_COMPILE_CACHE_ROOT_DIR",
    )
    cache_root_dir = None if raw_cache_dir is None else str(raw_cache_dir)

    raw_ind_backend, _, _ = _nested_or_legacy(
        None if compilation is None else compilation.inductor_backend,
        od_config,
        "magi2_magi_inductor_backend",
        "MAGI_COMPILE_BACKEND",
    )
    inductor_backend: InductorBackendName | None = None
    if raw_ind_backend is not None:
        inductor_backend = cast(
            InductorBackendName,
            _parse_choice(
                raw_ind_backend,
                default="inductor",
                valid=_VALID_INDUCTOR_BACKENDS,
                upper=False,
                name="MAGI_COMPILE_BACKEND",
            ),
        )

    if cpu_offload:
        if not backend_explicit:
            backend_str = "magi"
        elif backend_str != "magi":
            if offload_from_nested or backend_from_nested:
                raise ValueError(
                    "additional_config.diffusion.offload.enabled=True requires "
                    f"additional_config.diffusion.compilation.backend='magi', got {backend_str!r}."
                )
            raise ValueError(f"MAGI2_MAGI_CPU_OFFLOAD=1 requires MAGI2_COMPILER_BACKEND='magi', got {backend_str!r}.")
        if od_config is not None and bool(getattr(od_config, "enforce_eager", False)):
            raise ValueError("MAGI2_MAGI_CPU_OFFLOAD=1 cannot be combined with enforce_eager=True.")


    return Magi2CompilerSettings(
        backend=cast(CompilerBackendName, backend_str),
        cudagraph_mode=cast(CudaGraphModeName, cudagraph_str),
        aot=aot,
        cpu_offload=cpu_offload,
        resident_ratio=resident_ratio,
        offload_policy=cast(OffloadPolicyName, policy_str),
        keep_on_device_mib=keep_on_device_mib,
        cache_root_dir=cache_root_dir,
        inductor_backend=inductor_backend,
    )


def ensure_magi2_compiler_available(settings: Magi2CompilerSettings) -> None:
    """Validate that ``magi_compiler`` is importable when *settings* requires it."""

    if settings.backend == "magi" or settings.cpu_offload:
        _import_magi_compiler()


def is_magi2_cpu_offload_enabled(od_config: object | None = None) -> bool:
    """Return whether MagiCompiler CPU weight offload is enabled."""

    return resolve_magi2_compiler_settings(od_config).cpu_offload


def is_magi2_whole_block_enabled(
    settings: Magi2CompilerSettings,
    od_config: object | None = None,
) -> bool:
    """Return whether whole-block piecewise MagiCompiler compilation is enabled."""

    if settings.backend != "magi" or settings.cpu_offload:
        return False
    nested = _nested_config(od_config)
    if nested.compilation is not None and nested.compilation.whole_block is not None:
        return nested.compilation.whole_block
    whole_block_raw, _ = _lookup_config_value(od_config, "magi2_magi_whole_block", "MAGI2_MAGI_WHOLE_BLOCK")
    return _parse_bool(
        whole_block_raw,
        default=(settings.cudagraph_mode != "NONE"),
        name="MAGI2_MAGI_WHOLE_BLOCK",
    )


def _ensure_optional_graphviz_stub() -> None:
    if "graphviz" in sys.modules or importlib.util.find_spec("graphviz") is not None:
        return
    if _parse_bool(os.environ.get("MAGI_ENABLE_FX_GRAPH_VIZ"), default=False, name="MAGI_ENABLE_FX_GRAPH_VIZ"):
        return
    stub = types.ModuleType("graphviz")

    class _MissingDigraph:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            raise ModuleNotFoundError("Install 'graphviz' to enable MAGI_ENABLE_FX_GRAPH_VIZ graph rendering.")

    stub.Digraph = _MissingDigraph  # type: ignore[attr-defined]
    sys.modules["graphviz"] = stub


def _import_magi_compiler() -> tuple[object, object, object, object, object, object]:
    _ensure_optional_graphviz_stub()
    try:
        from magi_compiler import magi_compile  # noqa: PLC0415
        from magi_compiler.config import (  # noqa: PLC0415
            CompileConfig,
            CompileMode,
            CudaGraphMode,
            OffloadConfig,
            OffloadPolicy,
        )
    except (ImportError, ModuleNotFoundError) as exc:
        raise ImportError(
            "MagiCompiler is required when MAGI2_COMPILER_BACKEND='magi' or MAGI2_MAGI_CPU_OFFLOAD=1, "
            "but package 'magi_compiler' could not be imported."
        ) from exc
    return magi_compile, CompileConfig, CompileMode, CudaGraphMode, OffloadConfig, OffloadPolicy


def _make_model_tag(base_tag: str) -> Callable[[object], str]:
    """Return a deterministic tag for production and a unique suffix when multiple models coexist."""

    def _resolve(compile_obj: object) -> str:
        from magi_compiler._api import _TAG_OWNERS  # noqa: PLC0415

        owner = _TAG_OWNERS.get(base_tag)
        if owner is None or owner is compile_obj:
            return base_tag
        suffix = 1
        while True:
            candidate = f"{base_tag}_{suffix}"
            cand_owner = _TAG_OWNERS.get(candidate)
            if cand_owner is None or cand_owner is compile_obj:
                return candidate
            suffix += 1

    return _resolve


def _make_config_patch(
    settings: Magi2CompilerSettings,
    *,
    enable_cpu_offload: bool,
    with_splitting_ops: bool,
    allow_cudagraph: bool = True,
) -> Callable[[object], object]:
    _, _, CompileMode, CudaGraphMode, OffloadConfig, OffloadPolicy = _import_magi_compiler()

    def _patch(conf: object) -> object:
        conf_obj = conf
        setattr(conf_obj, "compile_mode", getattr(CompileMode, "MAGI_COMPILE"))
        if settings.inductor_backend is not None:
            setattr(conf_obj, "backend", settings.inductor_backend)
        setattr(conf_obj, "aot", settings.aot)
        cg_enum = CudaGraphMode  # type: ignore[assignment]
        if not allow_cudagraph:
            setattr(conf_obj, "cudagraph_mode", getattr(cg_enum, "NONE"))
        elif enable_cpu_offload and settings.cudagraph_mode != "NONE":
            logger.warning(
                "Disabling cudagraph_mode=%s on CPU-offloaded MAGI-2 block; OffloadExecutor streams weights per step.",
                settings.cudagraph_mode,
            )
            setattr(conf_obj, "cudagraph_mode", getattr(cg_enum, "NONE"))
        else:
            setattr(conf_obj, "cudagraph_mode", cg_enum[settings.cudagraph_mode])  # type: ignore[index]
        if settings.cache_root_dir is not None:
            setattr(conf_obj, "cache_root_dir", settings.cache_root_dir)
        if with_splitting_ops:
            splitting = list(getattr(conf_obj, "splitting_ops", None) or [])
            for op_name in MAGI2_SPLITTING_OPS:
                if op_name not in splitting:
                    splitting.append(op_name)
            setattr(conf_obj, "splitting_ops", splitting)
        if enable_cpu_offload:
            offload_cls = OffloadConfig  # type: ignore[assignment]
            policy_enum = OffloadPolicy  # type: ignore[assignment]
            setattr(
                conf_obj,
                "offload_config",
                offload_cls(  # type: ignore[operator]
                    model_cpu_offload=True,
                    gpu_resident_weight_ratio=settings.resident_ratio,
                    offload_policy=policy_enum[settings.offload_policy],  # type: ignore[index]
                    offload_keep_on_device_mib=settings.keep_on_device_mib,
                ),
            )
        else:
            current_offload = getattr(conf_obj, "offload_config")
            setattr(conf_obj, "offload_config", current_offload.model_copy(update={"model_cpu_offload": False}))
        return conf_obj

    return _patch


_GRAPH_OWNER: ContextVar[nn.Module | None] = ContextVar("magi2_graph_owner", default=None)


def _scope_block_graphs(block: Magi2TransformerBlock) -> None:
    """Scope parameter-dependent captures to this block, including its regional calls."""
    forward = block.forward

    def _forward(
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
        cp_split_sizes: list[int] | torch.Tensor,
    ) -> torch.Tensor:
        token = _GRAPH_OWNER.set(block)
        try:
            return forward(hidden_states, rope, varlen_handler, modality_dispatcher, cp_split_sizes)
        finally:
            _GRAPH_OWNER.reset(token)

    block.forward = _forward  # type: ignore[method-assign]


def invalidate_magi2_graphs(transformer: Magi2PreviewTransformer) -> None:
    """Drop this model's captures, including any compiler-specific fast replay entries."""
    block = getattr(transformer, "block", None)
    if block is not None:
        block.__dict__.pop("_magi2_graph_manager", None)


def _ensure_dynamo_autocast_constant_fold() -> None:
    with suppress(ImportError, ModuleNotFoundError, AttributeError, TypeError):
        import torch._dynamo.variables.torch as dynamo_torch_vars  # noqa: PLC0415
        from torch_musa.core.amp.common import _torch_is_autocast_enabled  # noqa: PLC0415

        if isinstance(dynamo_torch_vars.constant_fold_functions, dict):
            dynamo_torch_vars.constant_fold_functions[_torch_is_autocast_enabled] = None
    with suppress(ImportError, ModuleNotFoundError, AttributeError, TypeError):
        import torch._inductor as inductor_pkg  # noqa: PLC0415
        from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: PLC0415
        from torch.utils._python_dispatch import _get_current_dispatch_mode_stack  # noqa: PLC0415

        orig_sc = inductor_pkg.standalone_compile
        if not getattr(orig_sc, "_magi2_fake_mode_guarded", False):

            def _guarded_standalone_compile(gm, example_inputs, *, dynamic_shapes="from_example_inputs", options=None):
                if dynamic_shapes == "from_example_inputs":
                    ctx = torch._guards.TracingContext.try_get()
                    if ctx is not None and ctx.fake_mode is not None:
                        if any(isinstance(m, FakeTensorMode) for m in _get_current_dispatch_mode_stack()):
                            dynamic_shapes = "from_tracing_context"
                return orig_sc(gm, example_inputs, dynamic_shapes=dynamic_shapes, options=options)

            setattr(_guarded_standalone_compile, "_magi2_fake_mode_guarded", True)
            inductor_pkg.standalone_compile = _guarded_standalone_compile

    with suppress(ImportError, ModuleNotFoundError, AttributeError, TypeError):
        import magi_compiler.magi_backend.cuda_graph_mgr as cg_mgr  # noqa: PLC0415

        mgr_cls = cg_mgr.CudaGraphMgr
        if not getattr(mgr_cls, "_magi2_strided_alloc_patched", False):
            orig_run = mgr_cls.run
            orig_expand = mgr_cls.get_expanded_static_tensors
            orig_empty_like = torch.empty_like

            def _preserve_stride_empty_like(t, *args, **kwargs):
                if "memory_format" not in kwargs and isinstance(t, torch.Tensor) and not t.is_contiguous():
                    return torch.empty_strided(
                        t.shape,
                        t.stride(),
                        dtype=kwargs.get("dtype", t.dtype),
                        layout=kwargs.get("layout", t.layout),
                        device=kwargs.get("device", t.device),
                        requires_grad=kwargs.get("requires_grad", False),
                    )
                return orig_empty_like(t, *args, **kwargs)

            def _strided_get_expanded_static_tensors(self, static_tensors, new_tensors):
                expanded = []
                for static_t, new_t in zip(static_tensors, new_tensors):
                    if static_t.ndim != new_t.ndim:
                        return orig_expand(self, static_tensors, new_tensors)
                    new_shape = tuple(max(s, n) for s, n in zip(static_t.shape, new_t.shape))
                    target_stride = new_t.stride() if not new_t.is_contiguous() else static_t.stride()
                    if static_t.shape == new_shape and static_t.stride() == target_stride:
                        expanded.append(static_t)
                    elif not new_t.is_contiguous() or not static_t.is_contiguous():
                        expanded.append(
                            torch.empty_strided(
                                new_shape,
                                target_stride,
                                dtype=static_t.dtype,
                                layout=static_t.layout,
                                device=static_t.device,
                            )
                        )
                    else:
                        expanded.append(torch.empty(new_shape, dtype=static_t.dtype, device=static_t.device))
                return expanded

            def _patched_run(self, func, *args, **kwargs):
                manager = self
                owner = _GRAPH_OWNER.get()
                if owner is not None:
                    manager = getattr(owner, "_magi2_graph_manager", None)
                    if manager is None:
                        manager = mgr_cls()
                        manager.graph_mem_pool = torch.get_device_module(
                            current_omni_platform.device_type
                        ).graph_pool_handle()
                        owner._magi2_graph_manager = manager
                torch.empty_like = _preserve_stride_empty_like
                try:
                    return orig_run(manager, func, *args, **kwargs)
                finally:
                    torch.empty_like = orig_empty_like

            mgr_cls.get_expanded_static_tensors = _strided_get_expanded_static_tensors
            mgr_cls.run = _patched_run
            setattr(mgr_cls, "_magi2_strided_alloc_patched", True)


def _configure_emulate_precision_casts(options: Mapping[str, object] | None) -> None:
    import torch._inductor.config as inductor_config  # noqa: PLC0415

    _ensure_dynamo_autocast_constant_fold()
    if options and options.get("emulate_precision_casts"):
        inductor_config.emulate_precision_casts = True
    if (
        current_omni_platform.device_type == "musa"
        and current_omni_platform.is_available()
        and "MAGI_MUSA_POINTWISE_AUTOTUNE" not in os.environ
    ):
        os.environ["MAGI_MUSA_POINTWISE_AUTOTUNE"] = "1"
        inductor_config.triton.autotune_pointwise = True
        with suppress(ImportError, ModuleNotFoundError, AttributeError):
            from magi_compiler.platforms import get_current_platform  # noqa: PLC0415

            plat = get_current_platform()
            if plat.is_musa():
                plat.runtime_pointwise_autotune = True


class _RegionModule(nn.Module):
    """Thin ``nn.Module`` carrier so MagiCompiler marks owner parameters static."""

    def __init__(self, owner: nn.Module, orig_fn: Callable[..., object]) -> None:
        super().__init__()
        self.owner = owner
        self._forward_impl = orig_fn


def _make_region_module(
    owner: nn.Module,
    orig_fn: Callable[..., object],
    forward_impl: Callable[..., object],
) -> nn.Module:
    class _BoundRegion(_RegionModule):
        pass

    _BoundRegion.forward = forward_impl  # type: ignore[method-assign]
    return _BoundRegion(owner, orig_fn)


def _select_dynamic_dims(named_tensors: Mapping[str, torch.Tensor]) -> dict[str, int] | None:
    dims = {name: 0 for name, tensor in named_tensors.items() if tensor.ndim >= 1 and tensor.shape[0] >= 2}
    return dims if dims else None


def _dispatcher_tensor_map(dispatcher: ModalityDispatcher) -> dict[str, torch.Tensor]:
    return {
        "modality_dispatcher.modality_mapping": dispatcher.modality_mapping,
        "modality_dispatcher.permute_mapping": dispatcher.permute_mapping,
        "modality_dispatcher.inv_permute_mapping": dispatcher.inv_permute_mapping,
        "modality_dispatcher.permuted_modality_mapping": dispatcher.permuted_modality_mapping,
    }


@contextmanager
def _scoped_magi_topology_key(suffix: str | None):
    if not suffix:
        yield
        return
    prev = os.environ.get("MAGI_COMPILE_TOPOLOGY_KEY")
    combined = f"{prev}__{suffix}" if prev else suffix
    os.environ["MAGI_COMPILE_TOPOLOGY_KEY"] = combined
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("MAGI_COMPILE_TOPOLOGY_KEY", None)
        else:
            os.environ["MAGI_COMPILE_TOPOLOGY_KEY"] = prev


def _shape_topology_suffix(tensors: Mapping[str, torch.Tensor]) -> str:
    raw = "_".join(f"{k}:{tuple(t.shape)}" for k, t in sorted(tensors.items()))
    return "st_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _wrap_lazy_region(
    region: nn.Module,
    *,
    tag_name: str,
    config_patch: Callable[[object], object],
    fallback_fn: Callable[..., object],
    extract_dyn_tensors: Callable[..., Mapping[str, torch.Tensor]],
    flatten_args: Callable[..., tuple[object, ...]] | None = None,
    repack_output: Callable[[object], object] | None = None,
    dynamic: bool = True,
) -> Callable[..., object]:
    magi_compile_fn, *_ = _import_magi_compiler()
    magi_compile = cast(Callable[..., Callable[..., object]], magi_compile_fn)
    tag_fn = _make_model_tag(tag_name)
    holder: list[Callable[..., object]] = []
    cached_topo_key: tuple[tuple[str, tuple[int, ...], torch.dtype], ...] | None = None
    cached_topo_suffix: str | None = None

    def _invoker(*args: object) -> object:
        nonlocal cached_topo_key, cached_topo_suffix
        dyn_tensors = extract_dyn_tensors(*args)
        if any(t.ndim >= 1 and t.shape[0] == 0 for t in dyn_tensors.values()):
            return fallback_fn(*args)
        if not holder:
            dyn_dims: Mapping[str, int | list[int]] | None
            if dynamic:
                dyn_dims = _select_dynamic_dims(dyn_tensors)
                if dyn_dims is None:
                    return fallback_fn(*args)
            else:
                dyn_dims = {name: [] for name in dyn_tensors}
            holder.append(magi_compile(region, model_tag=tag_fn, dynamic_arg_dims=dyn_dims, config_patch=config_patch))
        call_args = flatten_args(*args) if flatten_args is not None else args
        if dynamic:
            topo_suffix = None
        else:
            shape_key = tuple((k, tuple(int(s) for s in t.shape), t.dtype) for k, t in dyn_tensors.items())
            if shape_key == cached_topo_key and cached_topo_suffix is not None:
                topo_suffix = cached_topo_suffix
            else:
                topo_suffix = _shape_topology_suffix(dyn_tensors)
                cached_topo_key = shape_key
                cached_topo_suffix = topo_suffix
        with _scoped_magi_topology_key(topo_suffix):
            result = holder[0](*call_args)
        return repack_output(result) if repack_output is not None else result

    return _invoker


def _wrap_pre_adapter_region(pre_adapter: nn.Module, settings: Magi2CompilerSettings, *, dynamic: bool = True) -> None:
    orig = pre_adapter.forward
    patch = _make_config_patch(settings, enable_cpu_offload=False, with_splitting_ops=False, allow_cudagraph=False)

    def _fwd(self: _RegionModule, packed: torch.Tensor, v_idx: torch.Tensor, a_idx: torch.Tensor, t_idx: torch.Tensor):
        return self._forward_impl(packed, v_idx, a_idx, t_idx)

    pre_adapter.forward = _wrap_lazy_region(  # type: ignore[method-assign]
        _make_region_module(pre_adapter, orig, _fwd),
        tag_name="magi2_pre_adapter",
        config_patch=patch,
        fallback_fn=orig,
        extract_dyn_tensors=lambda p, v, a, t: {"packed": p, "v_idx": v, "a_idx": a, "t_idx": t},
        dynamic=dynamic,
    )


def _wrap_post_adapter_region(
    post_adapter: nn.Module, settings: Magi2CompilerSettings, *, dynamic: bool = True
) -> None:
    orig = post_adapter.forward
    patch = _make_config_patch(settings, enable_cpu_offload=False, with_splitting_ops=False, allow_cudagraph=False)

    def _fwd(self: _RegionModule, hidden_states: torch.Tensor, v_idx: torch.Tensor, a_idx: torch.Tensor):
        return self._forward_impl(hidden_states, v_idx, a_idx)

    post_adapter.forward = _wrap_lazy_region(  # type: ignore[method-assign]
        _make_region_module(post_adapter, orig, _fwd),
        tag_name="magi2_post_adapter",
        config_patch=patch,
        fallback_fn=orig,
        extract_dyn_tensors=lambda h, v, a: {"hidden_states": h, "v_idx": v, "a_idx": a},
        dynamic=dynamic,
    )


def _unpack_attn_in(
    self: _RegionModule,
    hidden_states: torch.Tensor,
    rope: torch.Tensor,
    modality_dispatcher: ModalityDispatcher,
):
    res_tuple = cast(
        tuple[
            torch.Tensor,
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        self._forward_impl(hidden_states, rope, modality_dispatcher),
    )
    s, (pre, post, res), q, k, v, g = res_tuple
    return s, pre, post, res, q, k, v, g


def _unpack_dense_out(
    self: _RegionModule,
    streams: torch.Tensor,
    attention: torch.Tensor,
    gates: torch.Tensor,
    pre_l: torch.Tensor,
    post_l: torch.Tensor,
    res_l: torch.Tensor,
    modality_dispatcher: ModalityDispatcher,
):
    return self._forward_impl(streams, attention, gates, (pre_l, post_l, res_l), modality_dispatcher)


def _unpack_moe_in(
    self: _RegionModule,
    streams: torch.Tensor,
    attention: torch.Tensor,
    gates: torch.Tensor,
    pre_l: torch.Tensor,
    post_l: torch.Tensor,
    res_l: torch.Tensor,
    modality_dispatcher: ModalityDispatcher,
):
    res_tuple = cast(
        tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor],
        self._forward_impl(streams, attention, gates, (pre_l, post_l, res_l), modality_dispatcher),
    )
    s_out, (m_pre, m_post, m_res), norm, routed = res_tuple
    return s_out, m_pre, m_post, m_res, norm, routed


def _unpack_moe_out(
    self: _RegionModule,
    streams: torch.Tensor,
    pre_l: torch.Tensor,
    post_l: torch.Tensor,
    res_l: torch.Tensor,
    normalized: torch.Tensor,
    routed: torch.Tensor,
    modality_dispatcher: ModalityDispatcher,
):
    return self._forward_impl(streams, (pre_l, post_l, res_l), normalized, routed, modality_dispatcher)


def _dyn_post_attn(
    s: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    al: tuple[torch.Tensor, ...],
    d: ModalityDispatcher,
) -> dict[str, torch.Tensor]:
    return {
        "streams": s,
        "attention": a,
        "gates": g,
        "pre_l": al[0],
        "post_l": al[1],
        "res_l": al[2],
        **_dispatcher_tensor_map(d),
    }


def _repack_attn_in(out: object) -> tuple[object, ...]:
    items = cast(tuple[object, ...], out)
    return (items[0], (items[1], items[2], items[3]), items[4], items[5], items[6], items[7])


def _repack_moe_in(out: object) -> tuple[object, ...]:
    items = cast(tuple[object, ...], out)
    return (items[0], (items[1], items[2], items[3]), items[4], items[5])


RegionSpec = tuple[
    Callable[..., object],
    Callable[..., Mapping[str, torch.Tensor]],
    Callable[..., tuple[object, ...]] | None,
    Callable[[object], object] | None,
]

_LAYER_REGION_SPECS: dict[str, RegionSpec] = {
    "_attention_input": (
        _unpack_attn_in,
        lambda h, r, d: {"hidden_states": h, "rope": r, **_dispatcher_tensor_map(d)},
        None,
        _repack_attn_in,
    ),
    "_dense_output": (
        _unpack_dense_out,
        _dyn_post_attn,
        lambda s, a, g, al, d: (s, a, g, al[0], al[1], al[2], d),
        None,
    ),
    "_moe_input": (
        _unpack_moe_in,
        _dyn_post_attn,
        lambda s, a, g, al, d: (s, a, g, al[0], al[1], al[2], d),
        _repack_moe_in,
    ),
    "_moe_output": (
        _unpack_moe_out,
        lambda s, ml, n, r, d: {
            "streams": s,
            "pre_l": ml[0],
            "post_l": ml[1],
            "res_l": ml[2],
            "normalized": n,
            "routed": r,
            **_dispatcher_tensor_map(d),
        },
        lambda s, ml, n, r, d: (s, ml[0], ml[1], ml[2], n, r, d),
        None,
    ),
}


def _compile_layer_regions(
    layer: Magi2TransformerLayer,
    layer_index: int,
    settings: Magi2CompilerSettings,
    *,
    dynamic: bool = True,
) -> None:
    patch = _make_config_patch(settings, enable_cpu_offload=False, with_splitting_ops=False)
    for method_name in layer.region_methods:
        orig = getattr(layer, method_name)
        fwd_fn, extract_fn, flatten_fn, repack_fn = _LAYER_REGION_SPECS[method_name]
        wrapped = _wrap_lazy_region(
            _make_region_module(layer, orig, fwd_fn),
            tag_name=f"magi2_layer_{layer_index}_{method_name.lstrip('_')}",
            config_patch=patch,
            fallback_fn=orig,
            extract_dyn_tensors=extract_fn,
            flatten_args=flatten_fn,
            repack_output=repack_fn,
            dynamic=dynamic,
        )
        setattr(layer, method_name, wrapped)


def _probe_is_host_to_accelerator_move(fn: Callable[[torch.Tensor], object]) -> bool:
    try:
        probe = torch.empty(0, dtype=torch.float32, device="cpu")
        moved = fn(probe)
    except (RuntimeError, TypeError, ValueError, AttributeError):
        return False
    return isinstance(moved, torch.Tensor) and moved.dtype == probe.dtype and moved.device.type != "cpu"


def install_magi2_preload_cpu_guard(transformer: Magi2PreviewTransformer) -> None:
    """Keep ``transformer.block`` on CPU during pre-load ``.to(device)`` calls."""

    block = transformer.block
    if getattr(block, "_magi2_preload_guard_installed", False):
        return
    orig_class_apply = type(block)._apply

    def _guarded_apply(self: nn.Module, fn: Callable[[torch.Tensor], object], recurse: bool = True):
        if _probe_is_host_to_accelerator_move(fn):
            return self
        return orig_class_apply(self, fn, recurse=recurse)  # type: ignore[arg-type]

    block._apply = _guarded_apply.__get__(block, type(block))  # type: ignore[method-assign]
    block._magi2_preload_guard_installed = True  # type: ignore[attr-defined]


def _remove_preload_cpu_guard(block: nn.Module) -> None:
    if getattr(block, "_magi2_preload_guard_installed", False):
        block.__dict__.pop("_apply", None)
        block.__dict__.pop("_magi2_preload_guard_installed", None)


def _count_prefix_resident_layers(layers: nn.ModuleList, keep_on_device_mib: int) -> int:
    if keep_on_device_mib <= 0:
        return 0
    budget_bytes = keep_on_device_mib * 1024 * 1024
    count = 0
    for layer in layers:
        seen: set[int] = set()
        nbytes = 0
        for tensor in itertools.chain(layer.parameters(), layer.buffers()):
            if tensor is not None and id(tensor) not in seen:
                seen.add(id(tensor))
                nbytes += tensor.numel() * tensor.element_size()
        if nbytes > budget_bytes:
            break
        budget_bytes -= nbytes
        count += 1
    return count


def _patch_apply_recurse_kwarg(cls: type[nn.Module]) -> None:
    magi_apply = cls._apply

    def _compat_apply(self: nn.Module, fn: Callable[[torch.Tensor], object], recurse: bool = True):
        del recurse
        return magi_apply(self, fn)  # type: ignore[call-arg, arg-type]

    cls._apply = _compat_apply  # type: ignore[method-assign]


def _build_offloaded_layer_slice(
    layers: list[nn.Module],
    settings: Magi2CompilerSettings,
    *,
    permute_io: bool,
    enable_cpu_offload: bool = True,
    dynamic: bool = True,
) -> nn.Module:
    magi_compile_fn, *_ = _import_magi_compiler()
    magi_compile = cast(Callable[..., Callable[[type[nn.Module]], type[nn.Module]]], magi_compile_fn)
    use_static_topology = not dynamic and not enable_cpu_offload
    dyn_dims: dict[str, int | list[int]] = (
        {"hidden_states": []}
        if use_static_topology
        else {
            "hidden_states": 0,
            "rope": 0,
            "permute_mapping": 0,
            "inv_permute_mapping": 0,
            "permuted_modality_mapping": 0,
            "cu_seqlens_q": 0,
            "cu_seqlens_k": 0,
        }
    )
    config_patch = _make_config_patch(settings, enable_cpu_offload=enable_cpu_offload, with_splitting_ops=True)
    tag_fn = _make_model_tag("magi2_offload_block" if permute_io else "magi2_offload_layer_slice")

    @magi_compile(
        model_tag=tag_fn,
        dynamic_arg_dims=dyn_dims,
        config_patch=config_patch,
        method_name="_compiled_forward",
    )
    class _OffloadedLayerSlice(nn.Module):
        def __init__(self, slice_layers: list[nn.Module]) -> None:
            super().__init__()
            self.layers = nn.ModuleList(slice_layers)

        def _compiled_forward(
            self,
            hidden_states: torch.Tensor,
            rope: torch.Tensor,
            permute_mapping: torch.Tensor,
            inv_permute_mapping: torch.Tensor,
            permuted_modality_mapping: torch.Tensor,
            group_size: torch.Tensor,
            cu_seqlens_q: torch.Tensor,
            cu_seqlens_k: torch.Tensor,
            max_seqlen_q: int,
            max_seqlen_k: int,
            group_size_cpu: list[int],
            num_modalities: int,
        ) -> torch.Tensor:
            light = LightweightModalityDispatcher(
                permute_mapping,
                inv_permute_mapping,
                group_size_cpu,
                num_modalities,
                group_size=group_size,
                permuted_modality_mapping=permuted_modality_mapping,
            )
            varlen = VarlenHandler(
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
            )
            if permute_io:
                hidden_states = light.permute(hidden_states)
            for layer in self.layers:
                hidden_states = layer(hidden_states, rope, varlen, light, None)  # type: ignore[arg-type]
            return light.inverse_permute(hidden_states) if permute_io else hidden_states

        def forward(
            self,
            hidden_states: torch.Tensor,
            rope: torch.Tensor,
            varlen_handler: VarlenHandler,
            modality_dispatcher: ModalityDispatcher,
            cp_split_sizes: list[int] | torch.Tensor,
        ) -> torch.Tensor:
            groups = list(modality_dispatcher.group_size_cpu)
            seq_tokens = int(hidden_states.shape[0])
            cu_q, cu_k, max_q, max_k = varlen_handler.resolved(seq_tokens, seq_tokens)
            if cu_q.device != hidden_states.device or cu_q.dtype != torch.int32:
                cu_q = cu_q.to(device=hidden_states.device, dtype=torch.int32).contiguous()
            if cu_k is varlen_handler.cu_seqlens_q:
                cu_k = cu_q
            elif cu_k.device != hidden_states.device or cu_k.dtype != torch.int32:
                cu_k = cu_k.to(device=hidden_states.device, dtype=torch.int32).contiguous()
            resolved_varlen = VarlenHandler(
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=max_q,
                max_seqlen_k=max_k,
            )
            topo_suffix = f"s{seq_tokens}_g{'_'.join(map(str, groups))}" if use_static_topology else None
            with bind_block_exec_context(resolved_varlen, cp_split_sizes), _scoped_magi_topology_key(topo_suffix):
                return self._compiled_forward(
                    hidden_states,
                    rope,
                    modality_dispatcher.permute_mapping,
                    modality_dispatcher.inv_permute_mapping,
                    modality_dispatcher.permuted_modality_mapping,
                    modality_dispatcher.group_size,
                    cu_q,
                    cu_k,
                    int(max_q),
                    int(max_k),
                    groups,
                    int(modality_dispatcher.num_modalities),
                )

    if enable_cpu_offload:
        _patch_apply_recurse_kwarg(_OffloadedLayerSlice)
    return _OffloadedLayerSlice(layers)


def _install_offloaded_block_layers(
    block: Magi2TransformerBlock,
    resident_count: int,
    settings: Magi2CompilerSettings,
) -> None:
    resident_layers = list(block.layers[:resident_count])
    offloaded_layers = list(block.layers[resident_count:])
    permute_inside_slice = resident_count == 0
    for idx, layer in enumerate(resident_layers):
        _compile_layer_regions(layer, idx, settings)
    for layer in offloaded_layers:
        install_layer_boundary_ops(layer)

    offloaded_slice = _build_offloaded_layer_slice(
        offloaded_layers, settings, permute_io=permute_inside_slice, enable_cpu_offload=True
    )
    object.__setattr__(block, "_magi2_offloaded_slice", offloaded_slice)

    def _split_apply(self: Magi2TransformerBlock, fn: Callable[[torch.Tensor], object], recurse: bool = True):
        if not recurse:
            return self
        for layer in resident_layers:
            layer._apply(fn, recurse=True)  # type: ignore[arg-type]
        offloaded_slice._apply(fn)  # type: ignore[arg-type]
        if getattr(offloaded_slice, "_magi_offloaded_once", False):
            object.__setattr__(self, "_magi_offloaded_once", True)
        return self

    def _split_forward(
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
        cp_split_sizes: list[int] | torch.Tensor,
    ) -> torch.Tensor:
        if permute_inside_slice:
            return offloaded_slice(hidden_states, rope, varlen_handler, modality_dispatcher, cp_split_sizes)
        hidden_states = modality_dispatcher.permute(hidden_states)
        for layer in resident_layers:
            hidden_states = layer(hidden_states, rope, varlen_handler, modality_dispatcher, cp_split_sizes)
        hidden_states = offloaded_slice(hidden_states, rope, varlen_handler, modality_dispatcher, cp_split_sizes)
        return modality_dispatcher.inverse_permute(hidden_states)

    block._apply = _split_apply.__get__(block, type(block))  # type: ignore[method-assign]
    block.forward = _split_forward  # type: ignore[method-assign]


def _compile_magi2_cpu_offload(
    transformer: Magi2PreviewTransformer,
    settings: Magi2CompilerSettings,
    *,
    target_device: str | torch.device | None = None,
) -> None:
    block = transformer.block
    if getattr(block, "_magi2_cpu_offload_compiled", False):
        if target_device is not None:
            transformer.to(target_device)
        return

    inferred_device = target_device
    if inferred_device is None:
        first_param = next(transformer.parameters(), None)
        if first_param is not None and first_param.device.type != "cpu":
            inferred_device = first_param.device

    _wrap_pre_adapter_region(transformer.pre_adapter, settings)
    _wrap_post_adapter_region(transformer.post_adapter, settings)

    resident_count = _count_prefix_resident_layers(block.layers, settings.keep_on_device_mib)
    _remove_preload_cpu_guard(block)
    if resident_count >= len(block.layers):
        for idx, layer in enumerate(block.layers):
            _compile_layer_regions(layer, idx, settings)
    else:
        _install_offloaded_block_layers(block, resident_count, settings)

    if inferred_device is not None:
        transformer.to(inferred_device)
    block._magi2_cpu_offload_compiled = True  # type: ignore[attr-defined]


def maybe_compile_magi2_transformer(
    transformer: Magi2PreviewTransformer,
    *,
    settings: Magi2CompilerSettings | None = None,
    od_config: object | None = None,
    target_device: str | torch.device | None = None,
    dynamic: bool = True,
    options: Mapping[str, object] | None = None,
) -> bool:
    """Apply ``none`` or ``magi`` compilation when configured; return ``False`` for ``torch``."""

    resolved = settings or resolve_magi2_compiler_settings(od_config)
    if resolved.backend == "torch" and not resolved.cpu_offload:
        return False
    if resolved.backend == "none":
        logger.info("MAGI-2 compiler backend set to 'none'; running transformer in eager mode.")
        return True

    _configure_emulate_precision_casts(options)
    if resolved.cpu_offload:
        logger.info(
            "Compiling MAGI-2 Preview with MagiCompiler CPU offload "
            "(policy=%s, resident_ratio=%.2f, keep_on_device_mib=%d, aot=%s).",
            resolved.offload_policy,
            resolved.resident_ratio,
            resolved.keep_on_device_mib,
            resolved.aot,
        )
        _compile_magi2_cpu_offload(transformer, resolved, target_device=target_device)
        return True

    whole_block_mode = is_magi2_whole_block_enabled(resolved, od_config)
    if whole_block_mode:
        logger.info(
            "Compiling MAGI-2 Preview whole-block piecewise graph with MagiCompiler "
            "(cudagraph_mode=%s, aot=%s, dynamic=%s).",
            resolved.cudagraph_mode,
            resolved.aot,
            dynamic,
        )
        whole_block = _build_offloaded_layer_slice(
            list(transformer.block.layers),
            resolved,
            permute_io=True,
            enable_cpu_offload=False,
            dynamic=dynamic,
        )
        _wrap_pre_adapter_region(transformer.pre_adapter, resolved, dynamic=dynamic)
        _wrap_post_adapter_region(transformer.post_adapter, resolved, dynamic=dynamic)
        for module in transformer.block.modules():
            prepare_fn = getattr(module, "prepare_bf16_weights", None)
            if callable(prepare_fn):
                prepare_fn()
        for layer in transformer.block.layers:
            install_layer_boundary_ops(layer, pass_moe_weights=False)
        object.__setattr__(transformer.block, "_magi2_whole_block", whole_block)
        transformer.block.forward = whole_block.forward  # type: ignore[method-assign]
    else:
        logger.info(
            "Compiling MAGI-2 Preview regions with MagiCompiler (cudagraph_mode=%s, aot=%s, dynamic=%s).",
            resolved.cudagraph_mode,
            resolved.aot,
            dynamic,
        )
        _wrap_pre_adapter_region(transformer.pre_adapter, resolved, dynamic=dynamic)
        _wrap_post_adapter_region(transformer.post_adapter, resolved, dynamic=dynamic)
        for layer_index, layer in enumerate(transformer.block.layers):
            _compile_layer_regions(layer, layer_index, resolved, dynamic=dynamic)
    if resolved.cudagraph_mode != "NONE":
        _scope_block_graphs(transformer.block)
    return True


__all__ = [
    "ATTEND_BOUNDARY_OP",
    "MOE_BOUNDARY_OP",
    "MOE_RESIDENT_BOUNDARY_OP",
    "Magi2CompilerSettings",
    "ensure_magi2_compiler_available",
    "install_magi2_preload_cpu_guard",
    "invalidate_magi2_graphs",
    "is_magi2_cpu_offload_enabled",
    "is_magi2_whole_block_enabled",
    "maybe_compile_magi2_transformer",
    "resolve_magi2_compiler_settings",
]

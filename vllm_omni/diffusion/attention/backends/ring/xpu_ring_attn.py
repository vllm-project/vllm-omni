# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Intel XPU Ring SP dispatch through DeepSymm."""

from __future__ import annotations

import importlib
import math
import sys
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast

import torch

_DEEPSYMM_RING_MODULE = "deep_symm.ring_attn"
_DEEPSYMM_NATIVE_RING_SYMBOLS = ("ring_attn_ipc_get_handle", "ring_attn_ipc_p2p_copy_wait")
_VALID_QK_ROTATIONS = ("auto", "rh128", "none")
_VALID_SAGE_V3_RING_VARIANTS = ("hybrid", "pure", "phhybrid")
_VALID_PHYBRID_MAIN_HEAD_METHODS = ("fp8", "v3_pure", "v3_hybrid")
_VALID_PHYBRID_OUTLIER_MODES = ("k",)
_VALID_PHYBRID_FALLBACK_BACKENDS = ("bf16", "mxfp8")
_VALID_FALLBACK_QK_ROTATIONS = ("rh128", "none")
_PREPARED_MX_RING_PRECISIONS = ("mxfp8", "fp8_mixed", "fp8_mixed_hmt", "mxfp4", "mxfp4_hmt")
_RING_PRECISIONS = ("bf16", *_PREPARED_MX_RING_PRECISIONS, "phhybrid")

DeepsymmRingForward = Callable[..., Any]

_RING_PROCESS_GROUPS: dict[int, object] = {}


@dataclass(frozen=True, slots=True)
class DeepsymmRingConfig:
    precision: str
    smooth_v: bool = True
    qk_rotation: str = "auto"
    rotation_seed: int = 42
    outlier_heads: int = 1
    main_head_method: str = "fp8"
    outlier_mode: str = "k"
    fallback_backend: str = "bf16"
    fallback_qk_rotation: str = "rh128"
    fallback_smooth_v: bool = True
    fallback_rotation_seed: int = 42
    hmt: bool = False


def is_xpu_ring_tensor(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "xpu"


def is_xe3p_xpu_ring() -> bool:
    """Return whether the active platform is an Intel Xe3P device."""
    try:
        from vllm_omni.platforms import current_omni_platform
    except Exception:
        return False
    is_xpu = getattr(current_omni_platform, "is_xpu", None)
    is_xe3p = getattr(current_omni_platform, "is_xe3p", None)
    return bool(callable(is_xpu) and is_xpu() and callable(is_xe3p) and is_xe3p())


def register_ring_process_group(process_group: object | None) -> int:
    """Register a process group for custom-op lookup and return its process-local key."""
    if process_group is None:
        return -1
    key = id(process_group)
    try:
        _RING_PROCESS_GROUPS[key] = weakref.ref(process_group)
    except TypeError:
        _RING_PROCESS_GROUPS[key] = process_group
    return key


def _resolve_ring_process_group(process_group_key: int) -> object | None:
    if process_group_key < 0:
        return None
    entry = _RING_PROCESS_GROUPS.get(process_group_key)
    if entry is None:
        raise RuntimeError("DeepSymm ring process group is not registered in this worker.")
    if isinstance(entry, weakref.ReferenceType):
        process_group = entry()
        if process_group is None:
            _RING_PROCESS_GROUPS.pop(process_group_key, None)
            raise RuntimeError("DeepSymm ring process group is no longer alive.")
        return process_group
    return entry


def _normalize_sage_v3_ring_variant(variant: object) -> str:
    if not isinstance(variant, str) or variant.lower() not in _VALID_SAGE_V3_RING_VARIANTS:
        raise ValueError(
            f"SAGE_ATTN_3 ring: unsupported sage_variant={variant!r}; "
            f"Ring SP supports only {list(_VALID_SAGE_V3_RING_VARIANTS)}."
        )
    return variant.lower()


def _sage_attn3_ring_precision(variant: str, hmt: bool) -> str:
    if variant == "pure":
        return "mxfp4_hmt" if hmt else "mxfp4"
    if variant == "phhybrid":
        return "phhybrid"
    return "fp8_mixed_hmt" if hmt else "fp8_mixed"


def _phhybrid_fallback_qk_rotation(qk_rotation: object) -> str:
    """Map SageAttention Q/K rotation to DeepSymm's phhybrid fallback rotation (D=128)."""
    if not isinstance(qk_rotation, str) or qk_rotation.lower() not in _VALID_QK_ROTATIONS:
        raise ValueError(
            "SAGE_ATTN_3 phhybrid ring: unsupported sage_qk_rotation="
            f"{qk_rotation!r}; use one of {list(_VALID_QK_ROTATIONS)}."
        )
    rotation = qk_rotation.lower()
    return "rh128" if rotation == "auto" else rotation


def resolve_deepsymm_precision(
    backend_pref: str | None,
    *,
    hmt: bool = False,
    variant: str = "hybrid",
) -> str:
    """Map an attention backend preference to a DeepSymm ring precision."""
    if backend_pref is None:
        return "bf16"
    backend = backend_pref.lower()
    if backend == "sage_attn":
        return "mxfp8"
    if backend == "sage_attn_3":
        if not isinstance(hmt, bool):
            raise ValueError(f"SAGE_ATTN_3 ring: sage_hmt must be a boolean, got {hmt!r}.")
        return _sage_attn3_ring_precision(_normalize_sage_v3_ring_variant(variant), hmt)
    return "bf16"


def _sage_spec_defaults(attn_spec: object | None) -> tuple[str, bool, int]:
    sage_spec = getattr(attn_spec, "sage", attn_spec)
    if sage_spec is None:
        return "auto", True, 42
    return (
        cast(str, getattr(sage_spec, "qk_rotation", "auto")),
        cast(bool, getattr(sage_spec, "smooth_v", True)),
        cast(int, getattr(sage_spec, "rotation_seed", 42)),
    )


def _sage_v3_spec_defaults(attn_spec: object | None) -> tuple[str, bool]:
    sage_spec = getattr(attn_spec, "sage", attn_spec)
    if sage_spec is None:
        return "hybrid", False
    return (
        cast(str, getattr(sage_spec, "variant", "hybrid")),
        cast(bool, getattr(sage_spec, "hmt", False)),
    )


def _sage_phhybrid_spec_defaults(attn_spec: object | None) -> dict[str, Any]:
    sage_spec = getattr(attn_spec, "sage", attn_spec)
    if sage_spec is None:
        return {}
    return {
        "outlier_heads": getattr(sage_spec, "outlier_heads", 1),
        "main_head_method": getattr(sage_spec, "main_head_method", "fp8"),
        "outlier_mode": getattr(sage_spec, "outlier_mode", "k"),
        "fallback_backend": getattr(sage_spec, "fallback_backend", "bf16"),
        "qk_rotation": getattr(sage_spec, "qk_rotation", "auto"),
        "smooth_v": getattr(sage_spec, "smooth_v", True),
        "rotation_seed": getattr(sage_spec, "rotation_seed", 42),
        "bf16_scores": getattr(sage_spec, "bf16_scores", False),
    }


def _resolve_phhybrid_ring_config(
    kwargs: Mapping[str, Any],
    attn_spec: object | None,
    *,
    hmt: bool,
) -> DeepsymmRingConfig:
    defaults = _sage_phhybrid_spec_defaults(attn_spec)
    bf16_scores = kwargs.get("sage_bf16_scores", defaults.get("bf16_scores", False))
    if not isinstance(bf16_scores, bool):
        raise ValueError(f"SAGE_ATTN_3 phhybrid ring: sage_bf16_scores must be a boolean; got {bf16_scores!r}.")

    outlier_heads = kwargs.get("sage_outlier_heads", defaults.get("outlier_heads", 1))
    if isinstance(outlier_heads, bool) or not isinstance(outlier_heads, int) or outlier_heads < 0:
        raise ValueError(
            f"SAGE_ATTN_3 phhybrid ring: sage_outlier_heads must be a non-negative integer; got {outlier_heads!r}."
        )

    main_head_method = kwargs.get("sage_main_head_method", defaults.get("main_head_method", "fp8"))
    if not isinstance(main_head_method, str) or main_head_method.lower() not in _VALID_PHYBRID_MAIN_HEAD_METHODS:
        raise ValueError(
            "SAGE_ATTN_3 phhybrid ring: sage_main_head_method must be one of "
            f"{list(_VALID_PHYBRID_MAIN_HEAD_METHODS)}; got {main_head_method!r}."
        )

    outlier_mode = kwargs.get("sage_outlier_mode", defaults.get("outlier_mode", "k"))
    if not isinstance(outlier_mode, str) or outlier_mode.lower() not in _VALID_PHYBRID_OUTLIER_MODES:
        raise ValueError(
            "SAGE_ATTN_3 phhybrid ring: sage_outlier_mode must be 'k' "
            f"(K-amax is the only supported selector); got {outlier_mode!r}."
        )

    fallback_backend = kwargs.get("sage_fallback_backend", defaults.get("fallback_backend", "bf16"))
    if not isinstance(fallback_backend, str) or fallback_backend.lower() not in _VALID_PHYBRID_FALLBACK_BACKENDS:
        raise ValueError(
            "SAGE_ATTN_3 phhybrid ring: sage_fallback_backend must be one of "
            f"{list(_VALID_PHYBRID_FALLBACK_BACKENDS)}; got {fallback_backend!r}."
        )

    qk_rotation = kwargs.get("sage_qk_rotation", defaults.get("qk_rotation", "auto"))
    fallback_qk_rotation = _phhybrid_fallback_qk_rotation(qk_rotation)

    fallback_smooth_v = kwargs.get("sage_smooth_v", defaults.get("smooth_v", True))
    if not isinstance(fallback_smooth_v, bool):
        raise ValueError(f"SAGE_ATTN_3 phhybrid ring: sage_smooth_v must be a boolean; got {fallback_smooth_v!r}.")

    fallback_rotation_seed = kwargs.get("sage_rotation_seed", defaults.get("rotation_seed", 42))
    if isinstance(fallback_rotation_seed, bool) or not isinstance(fallback_rotation_seed, int):
        raise ValueError(
            f"SAGE_ATTN_3 phhybrid ring: sage_rotation_seed must be an integer; got {fallback_rotation_seed!r}."
        )

    return DeepsymmRingConfig(
        precision="phhybrid",
        outlier_heads=outlier_heads,
        main_head_method=main_head_method.lower(),
        outlier_mode=outlier_mode.lower(),
        fallback_backend=fallback_backend.lower(),
        fallback_qk_rotation=fallback_qk_rotation,
        fallback_smooth_v=fallback_smooth_v,
        fallback_rotation_seed=fallback_rotation_seed,
        hmt=hmt,
    )


def resolve_deepsymm_ring_config(
    backend_pref: str | None,
    backend_kwargs: Mapping[str, Any] | None = None,
    attn_spec: object | None = None,
) -> DeepsymmRingConfig:
    """Map the selected backend and per-layer Sage options to DeepSymm ring options.

    DeepSymm's ``ring_attn_ipc_forward`` does not accept a ``bf16_scores`` argument,
    so pure-MXFP4 and per-head hybrid Ring SP use DeepSymm's native score formats.
    """
    backend = backend_pref.lower() if backend_pref is not None else None
    if backend == "sage_attn_3":
        default_variant, default_hmt = _sage_v3_spec_defaults(attn_spec)
        kwargs = dict(backend_kwargs or {})
        variant = _normalize_sage_v3_ring_variant(kwargs.get("sage_variant", default_variant))
        hmt = kwargs.get("sage_hmt", default_hmt)
        if not isinstance(hmt, bool):
            raise ValueError(f"SAGE_ATTN_3 ring: sage_hmt must be a boolean, got {hmt!r}.")
        if "sage_bf16_scores" in kwargs and not isinstance(kwargs["sage_bf16_scores"], bool):
            raise ValueError(
                f"SAGE_ATTN_3 ring: sage_bf16_scores must be a boolean, got {kwargs['sage_bf16_scores']!r}."
            )
        if variant == "phhybrid":
            return _resolve_phhybrid_ring_config(kwargs, attn_spec, hmt=hmt)
        return DeepsymmRingConfig(precision=_sage_attn3_ring_precision(variant, hmt))

    precision = resolve_deepsymm_precision(backend)
    if precision != "mxfp8":
        return DeepsymmRingConfig(precision=precision)

    default_rotation, default_smooth_v, default_seed = _sage_spec_defaults(attn_spec)
    kwargs = dict(backend_kwargs or {})
    qk_rotation = kwargs.get("sage_qk_rotation", default_rotation)
    smooth_v = kwargs.get("sage_smooth_v", default_smooth_v)
    rotation_seed = kwargs.get("sage_rotation_seed", default_seed)

    if not isinstance(qk_rotation, str) or qk_rotation.lower() not in _VALID_QK_ROTATIONS:
        raise ValueError(
            f"SAGE_ATTN ring: unsupported qk_rotation={qk_rotation!r}; use one of {list(_VALID_QK_ROTATIONS)}."
        )
    if not isinstance(smooth_v, bool):
        raise ValueError(f"SAGE_ATTN ring: smooth_v must be a boolean, got {smooth_v!r}.")
    if isinstance(rotation_seed, bool) or not isinstance(rotation_seed, int):
        raise ValueError(f"SAGE_ATTN ring: rotation_seed must be an integer, got {rotation_seed!r}.")
    return DeepsymmRingConfig(
        precision="mxfp8",
        smooth_v=smooth_v,
        qk_rotation=qk_rotation.lower(),
        rotation_seed=rotation_seed,
    )


def _import_deepsymm_ring_module() -> tuple[object | None, str | None]:
    try:
        parent = importlib.import_module("deep_symm")
    except (ImportError, OSError):
        return None, (
            "DeepSymm (deep_symm) is required for XPU Ring SP attention. Install DeepSymm "
            "(https://github.com/intel/DeepSymm) with ring attention enabled, or use TORCH_SDPA."
        )
    ring_module = getattr(parent, "ring_attn", None)
    if ring_module is None:
        try:
            ring_module = importlib.import_module(_DEEPSYMM_RING_MODULE)
        except (ImportError, OSError):
            return None, (
                "The installed deep_symm package does not expose deep_symm.ring_attn. "
                "Rebuild DeepSymm with ring attention enabled."
            )
    return ring_module, None


def probe_deepsymm_ring_api() -> tuple[DeepsymmRingForward | None, str | None]:
    """Return DeepSymm's public ring forward callable and a clear error when unavailable."""
    ring_module, error = _import_deepsymm_ring_module()
    if ring_module is None:
        return None, error
    forward = getattr(ring_module, "ring_attn_ipc_forward", None)
    if not callable(forward):
        return None, (
            "The installed deep_symm.ring_attn module does not expose ring_attn_ipc_forward. "
            "Rebuild DeepSymm with ring attention enabled."
        )
    try:
        native_module = importlib.import_module("deep_symm._C")
    except (ImportError, OSError):
        return None, (
            "The installed deep_symm package does not expose its native _C extension. "
            "Rebuild DeepSymm with ring attention enabled."
        )
    missing_symbols = [symbol for symbol in _DEEPSYMM_NATIVE_RING_SYMBOLS if not hasattr(native_module, symbol)]
    if missing_symbols:
        return None, (
            "DeepSymm was built without ring-attention kernels "
            f"(missing {', '.join(missing_symbols)}). Rebuild with DEEPSYMM_ENABLE_RING_ATTN=1."
        )
    return cast(DeepsymmRingForward, forward), None


@torch.compiler.assume_constant_result
def deepsymm_ring_api_status() -> tuple[bool, str | None]:
    """Keep the optional-package probe outside Dynamo tracing under fullgraph compile."""
    forward, error = probe_deepsymm_ring_api()
    return forward is not None, error


def require_deepsymm_ring_forward() -> DeepsymmRingForward:
    forward, error = probe_deepsymm_ring_api()
    if forward is None:
        raise ImportError(error or "DeepSymm ring attention is unavailable.")
    return forward


def clear_deepsymm_ring_cache_if_imported() -> bool:
    """Clear DeepSymm IPC caches on every rank only when its ring module is already imported."""
    ring_module: object | None = sys.modules.get(_DEEPSYMM_RING_MODULE)
    if ring_module is None:
        parent = sys.modules.get("deep_symm")
        if parent is not None:
            ring_module = getattr(parent, "ring_attn", None)
    if ring_module is None:
        return False
    clear_cache = getattr(ring_module, "ring_attn_ipc_clear_cache", None)
    if not callable(clear_cache):
        return False
    cast(Callable[[], None], clear_cache)()
    return True


def derive_valid_kv_lens(
    valid_kv_length: int | None,
    local_kv_len: int,
    ring_world_size: int,
) -> list[int] | None:
    """Derive per-rank valid K/V prefix lengths from a global prefix length."""
    if valid_kv_length is None:
        return None
    if isinstance(valid_kv_length, bool) or not isinstance(valid_kv_length, int):
        raise ValueError("valid_kv_length must be a Python integer")
    if local_kv_len <= 0 or ring_world_size <= 0:
        raise ValueError("local_kv_len and ring_world_size must be positive")
    total_length = local_kv_len * ring_world_size
    if not 0 < valid_kv_length <= total_length:
        raise ValueError(
            "valid_kv_length must be within the global ring K/V sequence, "
            f"got {valid_kv_length} for length {total_length}"
        )
    return [max(0, min(local_kv_len, valid_kv_length - rank * local_kv_len)) for rank in range(ring_world_size)]


def _phhybrid_config_support_error(
    *,
    num_heads: int,
    outlier_heads: int,
    main_head_method: str,
    outlier_mode: str,
    fallback_backend: str,
    fallback_qk_rotation: str,
    fallback_rotation_seed: int,
    fallback_smooth_v: bool,
    hmt: bool,
) -> str | None:
    if isinstance(outlier_heads, bool) or not isinstance(outlier_heads, int) or not 0 <= outlier_heads < num_heads:
        return (
            "phhybrid requires outlier_heads in [0, num_heads); "
            f"got outlier_heads={outlier_heads!r} for {num_heads} heads"
        )
    if not isinstance(main_head_method, str) or main_head_method.lower() not in _VALID_PHYBRID_MAIN_HEAD_METHODS:
        return (
            "phhybrid main_head_method must be one of "
            f"{list(_VALID_PHYBRID_MAIN_HEAD_METHODS)}, got {main_head_method!r}"
        )
    if not isinstance(outlier_mode, str) or outlier_mode.lower() not in _VALID_PHYBRID_OUTLIER_MODES:
        return f"phhybrid supports outlier_mode='k' only, got {outlier_mode!r}"
    if not isinstance(fallback_backend, str) or fallback_backend.lower() not in _VALID_PHYBRID_FALLBACK_BACKENDS:
        return (
            "phhybrid fallback_backend must be one of "
            f"{list(_VALID_PHYBRID_FALLBACK_BACKENDS)}, got {fallback_backend!r}"
        )
    if not isinstance(fallback_qk_rotation, str) or fallback_qk_rotation.lower() not in _VALID_FALLBACK_QK_ROTATIONS:
        return (
            "phhybrid fallback_qk_rotation must be one of "
            f"{list(_VALID_FALLBACK_QK_ROTATIONS)}, got {fallback_qk_rotation!r}"
        )
    if isinstance(fallback_rotation_seed, bool) or not isinstance(fallback_rotation_seed, int):
        return f"phhybrid fallback_rotation_seed must be an integer, got {fallback_rotation_seed!r}"
    if not isinstance(fallback_smooth_v, bool):
        return f"phhybrid fallback_smooth_v must be a boolean, got {fallback_smooth_v!r}"
    if not isinstance(hmt, bool):
        return f"phhybrid hmt must be a boolean, got {hmt!r}"
    return None


def deepsymm_support_error(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    joint_key: torch.Tensor | None,
    joint_value: torch.Tensor | None,
    valid_kv_length: int | None,
    ring_rank: int,
    ring_world_size: int,
    precision: str,
    softmax_scale: float | None,
    causal: bool,
    joint_strategy: str,
    joint_sharded: bool,
    has_attn_mask: bool = False,
    has_joint_attn_mask: bool = False,
    outlier_heads: int = 1,
    main_head_method: str = "fp8",
    outlier_mode: str = "k",
    fallback_backend: str = "bf16",
    fallback_qk_rotation: str = "rh128",
    fallback_rotation_seed: int = 42,
    fallback_smooth_v: bool = True,
    hmt: bool = False,
) -> str | None:
    """Return why DeepSymm cannot run these inputs, or None when they are supported."""
    if precision not in _RING_PRECISIONS:
        return f"unsupported precision {precision!r}"
    if causal:
        return "DeepSymm XPU ring attention is non-causal"
    if has_attn_mask or has_joint_attn_mask:
        return "attention masks are not supported"
    if any(tensor.ndim != 4 for tensor in (query, key, value)):
        return "Q, K, and V must be rank-4 [B, S, H, D]"
    if not is_xpu_ring_tensor(query):
        return "DeepSymm requires XPU tensors"
    if key.device != query.device or value.device != query.device:
        return "Q, K, and V must be on the same XPU device"
    if query.dtype != key.dtype or query.dtype != value.dtype:
        return "Q, K, and V dtypes must match"
    if query.dtype != torch.bfloat16:
        return f"DeepSymm requires bfloat16 Q/K/V inputs, got {query.dtype}"
    if query.requires_grad or key.requires_grad or value.requires_grad:
        return "DeepSymm ring attention is inference-only"
    if query.shape[0] != key.shape[0] or query.shape[0] != value.shape[0]:
        return "Q, K, and V batch dimensions must match"
    if key.shape[1] != value.shape[1]:
        return "K and V sequence lengths must match"
    if key.shape[2] != value.shape[2] or key.shape[3] != value.shape[3]:
        return "K and V head counts and head dimensions must match"
    if key.shape[3] != query.shape[3]:
        return "Q and K/V head dimensions must match"
    if key.shape[2] <= 0 or query.shape[2] % key.shape[2] != 0:
        return "Q heads must be divisible by KV heads"
    if query.shape[1] <= 0 or key.shape[1] <= 0 or query.shape[2] <= 0 or query.shape[3] <= 0:
        return "Q, K, and V sequence, head, and head-dimension sizes must be positive"
    if ring_world_size <= 0 or not 0 <= ring_rank < ring_world_size:
        return f"invalid ring topology rank={ring_rank}, world={ring_world_size}"

    head_dim = query.shape[3]
    if precision == "phhybrid":
        if query.shape[0] != 1:
            return "phhybrid requires batch size 1"
        if query.shape[2] != key.shape[2]:
            return "phhybrid requires MHA (number of Q heads must equal KV heads)"
        if head_dim != 128:
            return f"phhybrid requires head_dim=128, got {head_dim}"
    elif precision in _PREPARED_MX_RING_PRECISIONS:
        if query.shape[0] != 1:
            return f"{precision} requires batch size 1"
        if query.shape[2] != key.shape[2]:
            return f"{precision} requires MHA (number of Q heads must equal KV heads)"
        if head_dim != 128:
            return f"{precision} requires head_dim=128, got {head_dim}"
    elif head_dim not in (64, 128):
        return f"bf16 supports head_dim 64 or 128, got {head_dim}"

    if softmax_scale is not None:
        expected_scale = head_dim**-0.5
        if not math.isclose(softmax_scale, expected_scale, rel_tol=1e-6):
            return "only the default softmax scale (head_dim ** -0.5) is supported"

    if (joint_key is None) != (joint_value is None):
        return "joint_key and joint_value must be provided together"
    if (
        joint_key is not None
        and joint_value is not None
        and joint_key.ndim == 4
        and joint_value.ndim == 4
        and joint_key.shape == joint_value.shape
        and joint_key.shape[1] == 0
    ):
        joint_key = None
        joint_value = None

    if joint_key is not None and joint_value is not None:
        if joint_strategy != "front":
            return f"only joint_strategy='front' is supported, got {joint_strategy!r}"
        if joint_sharded:
            return "joint_sharded joint K/V is not supported; joint tensors must be replicated"
        if joint_key.ndim != 4 or joint_value.ndim != 4:
            return "joint_key and joint_value must be rank-4 [B, S, H, D]"
        if joint_key.device != key.device or joint_value.device != key.device:
            return "joint K/V must be on the same XPU device as image K/V"
        if joint_key.dtype != key.dtype or joint_value.dtype != key.dtype:
            return "joint K/V must match the image K/V dtype"
        if joint_key.shape != joint_value.shape:
            return "joint_key and joint_value shapes must match"
        if (
            joint_key.shape[0] != key.shape[0]
            or joint_key.shape[2] != key.shape[2]
            or joint_key.shape[3] != key.shape[3]
        ):
            return "joint K/V batch, head count, and head dimension must match image K/V"
        expected_q_len = key.shape[1] + joint_key.shape[1]
        if query.shape[1] != expected_q_len:
            return (
                "joint-prefix folding requires local Q length to equal local image K/V "
                f"length plus joint length (L + joint_len = {expected_q_len}), got {query.shape[1]}"
            )
    elif query.shape[1] != key.shape[1]:
        return (
            "DeepSymm XPU ring attention requires local Q and K/V lengths to match "
            f"(got Q={query.shape[1]}, K/V={key.shape[1]})"
        )

    if precision == "phhybrid":
        config_error = _phhybrid_config_support_error(
            num_heads=query.shape[2],
            outlier_heads=outlier_heads,
            main_head_method=main_head_method,
            outlier_mode=outlier_mode,
            fallback_backend=fallback_backend,
            fallback_qk_rotation=fallback_qk_rotation,
            fallback_rotation_seed=fallback_rotation_seed,
            fallback_smooth_v=fallback_smooth_v,
            hmt=hmt,
        )
        if config_error is not None:
            return config_error
        effective_kv_len = key.shape[1] + (joint_key.shape[1] if joint_key is not None else 0)
        if query.shape[1] != effective_kv_len:
            return (
                "phhybrid ring attention supports self-attention only "
                f"(Sq must equal Skv; got Q={query.shape[1]}, K/V={effective_kv_len})"
            )

    try:
        derive_valid_kv_lens(valid_kv_length, key.shape[1], ring_world_size)
    except ValueError as exc:
        return str(exc)
    return None


def fold_front_joint_kv(
    *,
    key: torch.Tensor,
    value: torch.Tensor,
    query_len: int,
    joint_key: torch.Tensor | None,
    joint_value: torch.Tensor | None,
    joint_strategy: str,
    valid_kv_length: int | None,
    ring_rank: int,
    ring_world_size: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int] | None]:
    """Fold replicated front joint K/V into ring rank 0's padded K/V block once."""
    if (joint_key is None) != (joint_value is None):
        raise ValueError("joint_key and joint_value must be provided together")
    if joint_key is None or joint_value is None:
        return key, value, derive_valid_kv_lens(valid_kv_length, key.shape[1], ring_world_size)
    if joint_strategy != "front":
        raise ValueError(f"DeepSymm ring attention only supports joint_strategy='front', got {joint_strategy!r}")
    if joint_key.shape != joint_value.shape:
        raise ValueError("joint_key and joint_value shapes must match")
    if joint_key.ndim != 4 or key.ndim != 4:
        raise ValueError("joint_key, joint_value, key, and value must be rank-4 [B, S, H, D]")
    if joint_key.device != key.device or joint_value.device != key.device:
        raise ValueError("joint K/V must be on the same device as image K/V")
    if joint_key.dtype != key.dtype or joint_value.dtype != key.dtype:
        raise ValueError("joint K/V must match the image K/V dtype")
    if key.shape != value.shape:
        raise ValueError("key and value shapes must match")
    if joint_key.shape[0] != key.shape[0] or joint_key.shape[2] != key.shape[2] or joint_key.shape[3] != key.shape[3]:
        raise ValueError("joint K/V batch, head count, and head dimension must match image K/V")
    if ring_world_size <= 0 or not 0 <= ring_rank < ring_world_size:
        raise ValueError(f"invalid ring topology rank={ring_rank}, world={ring_world_size}")

    joint_len = joint_key.shape[1]
    if joint_len == 0:
        return key, value, derive_valid_kv_lens(valid_kv_length, key.shape[1], ring_world_size)
    image_len = key.shape[1]
    if query_len != image_len + joint_len:
        raise ValueError(
            "joint-prefix folding requires local Q length (L + joint_len) to equal "
            f"{image_len + joint_len}, got {query_len}"
        )

    image_valid_lens = derive_valid_kv_lens(valid_kv_length, image_len, ring_world_size)
    if image_valid_lens is None:
        image_valid_lens = [image_len] * ring_world_size
    if image_valid_lens[0] + joint_len > query_len:
        raise ValueError("joint K/V do not fit inside the padded local K/V block")

    padded_key = key.new_zeros((key.shape[0], query_len, key.shape[2], key.shape[3]))
    padded_value = value.new_zeros((value.shape[0], query_len, value.shape[2], value.shape[3]))
    local_valid = image_valid_lens[ring_rank]
    if local_valid:
        padded_key[:, :local_valid].copy_(key[:, :local_valid])
        padded_value[:, :local_valid].copy_(value[:, :local_valid])

    valid_kv_lens = list(image_valid_lens)
    valid_kv_lens[0] = image_valid_lens[0] + joint_len
    if ring_rank == 0:
        joint_start = image_valid_lens[0]
        joint_end = joint_start + joint_len
        padded_key[:, joint_start:joint_end].copy_(joint_key)
        padded_value[:, joint_start:joint_end].copy_(joint_value)
    return padded_key, padded_value, valid_kv_lens


def run_deepsymm_ring_attention(
    *,
    forward: DeepsymmRingForward,
    process_group: object | None,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    joint_key: torch.Tensor | None = None,
    joint_value: torch.Tensor | None = None,
    valid_kv_length: int | None = None,
    ring_rank: int = 0,
    ring_world_size: int = 1,
    precision: str = "bf16",
    softmax_scale: float | None = None,
    joint_strategy: str = "front",
    joint_sharded: bool = False,
    smooth_v: bool = True,
    qk_rotation: str = "auto",
    rotation_seed: int = 42,
    has_attn_mask: bool = False,
    has_joint_attn_mask: bool = False,
    outlier_heads: int = 1,
    main_head_method: str = "fp8",
    outlier_mode: str = "k",
    fallback_backend: str = "bf16",
    fallback_qk_rotation: str = "rh128",
    fallback_rotation_seed: int = 42,
    fallback_smooth_v: bool = True,
    hmt: bool = False,
) -> torch.Tensor:
    """Validate inputs, fold joint K/V, and call DeepSymm's unified ring forward."""
    if (
        joint_key is not None
        and joint_value is not None
        and joint_key.ndim == 4
        and joint_value.ndim == 4
        and joint_key.shape == joint_value.shape
        and joint_key.shape[1] == 0
    ):
        joint_key = None
        joint_value = None
    support_error = deepsymm_support_error(
        query=query,
        key=key,
        value=value,
        joint_key=joint_key,
        joint_value=joint_value,
        valid_kv_length=valid_kv_length,
        ring_rank=ring_rank,
        ring_world_size=ring_world_size,
        precision=precision,
        softmax_scale=softmax_scale,
        causal=False,
        joint_strategy=joint_strategy,
        joint_sharded=joint_sharded,
        has_attn_mask=has_attn_mask,
        has_joint_attn_mask=has_joint_attn_mask,
        outlier_heads=outlier_heads,
        main_head_method=main_head_method,
        outlier_mode=outlier_mode,
        fallback_backend=fallback_backend,
        fallback_qk_rotation=fallback_qk_rotation,
        fallback_rotation_seed=fallback_rotation_seed,
        fallback_smooth_v=fallback_smooth_v,
        hmt=hmt,
    )
    if support_error is not None:
        raise ValueError(f"DeepSymm XPU ring attention input is unsupported: {support_error}")

    ring_key, ring_value, valid_kv_lens = fold_front_joint_kv(
        key=key,
        value=value,
        query_len=query.shape[1],
        joint_key=joint_key,
        joint_value=joint_value,
        joint_strategy=joint_strategy,
        valid_kv_length=valid_kv_length,
        ring_rank=ring_rank,
        ring_world_size=ring_world_size,
    )
    call_kwargs: dict[str, Any] = {
        "process_group": process_group,
        "q": query.contiguous(),
        "k": ring_key.contiguous(),
        "v": ring_value.contiguous(),
        "softmax_scale": softmax_scale,
        "causal": False,
        "joint_strategy": "front",
        "valid_kv_lens": valid_kv_lens,
        "precision": precision,
        "return_softmax_lse": False,
    }
    if precision == "mxfp8":
        call_kwargs.update(
            smooth_v=smooth_v,
            qk_rotation=qk_rotation,
            rotation_seed=rotation_seed,
        )
    elif precision == "phhybrid":
        call_kwargs.update(
            outlier_heads=outlier_heads,
            main_head_method=main_head_method.lower(),
            fp8_scale_mode="per_head",
            outlier_mode="k",
            fallback_backend=fallback_backend.lower(),
            fallback_qk_rotation=fallback_qk_rotation.lower(),
            fallback_rotation_seed=fallback_rotation_seed,
            fallback_smooth_v=fallback_smooth_v,
            hmt=hmt,
        )
    output = forward(**call_kwargs)
    if isinstance(output, tuple):
        output = output[0]
    if not isinstance(output, torch.Tensor):
        raise TypeError("deep_symm.ring_attn.ring_attn_ipc_forward must return a torch.Tensor")
    return output.contiguous()


if not hasattr(torch.ops.vllm_omni, "xpu_deepsymm_ring_attention"):

    @torch.library.custom_op("vllm_omni::xpu_deepsymm_ring_attention", mutates_args=())
    def _xpu_deepsymm_ring_attention_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        joint_key: torch.Tensor | None,
        joint_value: torch.Tensor | None,
        valid_kv_length: int | None,
        process_group_key: int,
        ring_rank: int,
        ring_world_size: int,
        precision: str,
        softmax_scale: float,
        joint_strategy: str,
        joint_sharded: bool,
        smooth_v: bool,
        qk_rotation: str,
        rotation_seed: int,
        outlier_heads: int,
        main_head_method: str,
        outlier_mode: str,
        fallback_backend: str,
        fallback_qk_rotation: str,
        fallback_rotation_seed: int,
        fallback_smooth_v: bool,
        hmt: bool,
    ) -> torch.Tensor:
        # Keep DeepSymm's IPC runtime, IPC cache, and host control plane outside Dynamo tracing.
        forward = require_deepsymm_ring_forward()
        process_group = _resolve_ring_process_group(process_group_key)
        return run_deepsymm_ring_attention(
            forward=forward,
            process_group=process_group,
            query=query,
            key=key,
            value=value,
            joint_key=joint_key,
            joint_value=joint_value,
            valid_kv_length=valid_kv_length,
            ring_rank=ring_rank,
            ring_world_size=ring_world_size,
            precision=precision,
            softmax_scale=softmax_scale,
            joint_strategy=joint_strategy,
            joint_sharded=joint_sharded,
            smooth_v=smooth_v,
            qk_rotation=qk_rotation,
            rotation_seed=rotation_seed,
            outlier_heads=outlier_heads,
            main_head_method=main_head_method,
            outlier_mode=outlier_mode,
            fallback_backend=fallback_backend,
            fallback_qk_rotation=fallback_qk_rotation,
            fallback_rotation_seed=fallback_rotation_seed,
            fallback_smooth_v=fallback_smooth_v,
            hmt=hmt,
        )

    @_xpu_deepsymm_ring_attention_op.register_fake
    def _xpu_deepsymm_ring_attention_fake(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        joint_key: torch.Tensor | None,
        joint_value: torch.Tensor | None,
        valid_kv_length: int | None,
        process_group_key: int,
        ring_rank: int,
        ring_world_size: int,
        precision: str,
        softmax_scale: float,
        joint_strategy: str,
        joint_sharded: bool,
        smooth_v: bool,
        qk_rotation: str,
        rotation_seed: int,
        outlier_heads: int,
        main_head_method: str,
        outlier_mode: str,
        fallback_backend: str,
        fallback_qk_rotation: str,
        fallback_rotation_seed: int,
        fallback_smooth_v: bool,
        hmt: bool,
    ) -> torch.Tensor:
        del key, value, joint_key, joint_value, valid_kv_length, process_group_key
        del ring_rank, ring_world_size, precision, softmax_scale, joint_strategy
        del joint_sharded, smooth_v, qk_rotation, rotation_seed
        del outlier_heads, main_head_method, outlier_mode, fallback_backend
        del fallback_qk_rotation, fallback_rotation_seed, fallback_smooth_v, hmt
        return torch.empty(query.shape, dtype=query.dtype, device=query.device)


_xpu_deepsymm_ring_attention = torch.ops.vllm_omni.xpu_deepsymm_ring_attention


def dispatch_deepsymm_ring_attention(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    joint_key: torch.Tensor | None,
    joint_value: torch.Tensor | None,
    valid_kv_length: int | None,
    process_group_key: int,
    ring_rank: int,
    ring_world_size: int,
    precision: str,
    softmax_scale: float,
    joint_strategy: str,
    joint_sharded: bool,
    smooth_v: bool,
    qk_rotation: str,
    rotation_seed: int,
    outlier_heads: int = 1,
    main_head_method: str = "fp8",
    outlier_mode: str = "k",
    fallback_backend: str = "bf16",
    fallback_qk_rotation: str = "rh128",
    fallback_rotation_seed: int = 42,
    fallback_smooth_v: bool = True,
    hmt: bool = False,
) -> torch.Tensor:
    return _xpu_deepsymm_ring_attention(
        query,
        key,
        value,
        joint_key,
        joint_value,
        valid_kv_length,
        process_group_key,
        ring_rank,
        ring_world_size,
        precision,
        softmax_scale,
        joint_strategy,
        joint_sharded,
        smooth_v,
        qk_rotation,
        rotation_seed,
        outlier_heads,
        main_head_method,
        outlier_mode,
        fallback_backend,
        fallback_qk_rotation,
        fallback_rotation_seed,
        fallback_smooth_v,
        hmt,
    )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import importlib
import math
from collections.abc import Callable
from dataclasses import replace

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
)
from vllm_omni.diffusion.attention.capabilities import (
    CapabilityResult,
    CompilationMode,
    ExecutionContext,
    ExecutionPathResult,
    MaskMode,
    PackingMode,
    ParallelStrategy,
)
from vllm_omni.diffusion.attention.contracts import MethodCapabilities
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

_XPU_DEEPKLOX_SAGE_V3_HEAD_SIZES = {
    "hybrid": (128, 256),
    "pure": (128,),
    "phhybrid": (128,),
}
_XPU_DEEPKLOX_SAGE_V3_DTYPE = torch.bfloat16
_XPU_DEEPKLOX_SAGE_V3_SYMBOLS = {
    "hybrid": "sageattn_v3_hybrid",
    "pure": "sageattn_v3",
    "phhybrid": "sageattn_phhybrid",
}
_XPU_DEEPKLOX_SAGE_V3_LABELS = {
    "hybrid": "SageAttention V3 Hybrid",
    "pure": "SageAttention V3 pure-MXFP4",
    "phhybrid": "SageAttention V3 per-head hybrid",
}
_XPU_DEEPKLOX_SAGE_V3_KERNEL_VARIANTS = {
    "hybrid": "deepklox_sage_v3_hybrid_xe3p",
    "pure": "deepklox_sage_v3_pure_xe3p",
    "phhybrid": "deepklox_sage_v3_phhybrid_xe3p",
}
_VALID_XPU_SAGE_V3_VARIANTS = ("hybrid", "pure", "phhybrid")
_XPU_DEEPKLOX_SAGE_V3_PHYBRID_MAX_HEADS = 128
_VALID_XPU_SAGE_V3_PHYBRID_MAIN_HEAD_METHODS = ("fp8", "v3_pure", "v3_hybrid")
_VALID_XPU_SAGE_V3_PHYBRID_OUTLIER_MODES = ("k", "q", "qk", "q+k")
_VALID_XPU_SAGE_V3_PHYBRID_FALLBACK_BACKENDS = ("bf16", "mxfp8")
_VALID_XPU_SAGE_V3_QK_ROTATIONS = ("auto", "rh128", "none")

xpu_deepklox_sageattn_v3_hybrid: Callable[..., torch.Tensor] | None = None
xpu_deepklox_sageattn_v3_pure: Callable[..., torch.Tensor] | None = None
xpu_deepklox_sageattn_v3_phhybrid: Callable[..., torch.Tensor] | None = None


def _is_xpu_xe3p_device(device: torch.device | None = None) -> bool:
    if not current_omni_platform.is_xpu():
        return False
    is_xe3p_fn = getattr(current_omni_platform, "is_xe3p", None)
    if not callable(is_xe3p_fn):
        return False
    device_id = device.index if device is not None and device.type == "xpu" else None
    return bool(is_xe3p_fn(device_id))


def _probe_xpu_deepklox_v3(variant: str) -> Callable[..., torch.Tensor] | None:
    symbol = _XPU_DEEPKLOX_SAGE_V3_SYMBOLS.get(variant)
    if symbol is None:
        return None
    try:
        import deepklox as deepklox_mod
    except ImportError:
        return None
    kernel = getattr(deepklox_mod, symbol, None)
    if not callable(kernel) or not hasattr(getattr(deepklox_mod, "_C", None), symbol):
        return None
    return kernel


if current_omni_platform.is_xpu() and _is_xpu_xe3p_device():
    xpu_deepklox_sageattn_v3_hybrid = _probe_xpu_deepklox_v3("hybrid")
    xpu_deepklox_sageattn_v3_pure = _probe_xpu_deepklox_v3("pure")
    xpu_deepklox_sageattn_v3_phhybrid = _probe_xpu_deepklox_v3("phhybrid")
    if (
        xpu_deepklox_sageattn_v3_hybrid is None
        and xpu_deepklox_sageattn_v3_pure is None
        and xpu_deepklox_sageattn_v3_phhybrid is None
    ):
        logger.warning(
            "XPU SageAttention on Xe3P (DeepKLOX SageAttention V3) is not available. "
            "Install DeepKLOX (https://github.com/intel/DeepKLOX) with a V3 variant enabled."
        )


def _xpu_deepklox_v3_kernel(variant: str) -> Callable[..., torch.Tensor] | None:
    if variant == "hybrid":
        return xpu_deepklox_sageattn_v3_hybrid
    if variant == "pure":
        return xpu_deepklox_sageattn_v3_pure
    if variant == "phhybrid":
        return xpu_deepklox_sageattn_v3_phhybrid
    return None


def _xpu_deepklox_v3_missing_error(variant: str) -> ImportError:
    symbol = _XPU_DEEPKLOX_SAGE_V3_SYMBOLS[variant]
    label = _XPU_DEEPKLOX_SAGE_V3_LABELS[variant]
    if variant == "phhybrid":
        return ImportError(
            f"SAGE_ATTN_3 with sage_variant={variant!r} on Xe3P requires DeepKLOX {label} ({symbol}). "
            "Rebuild DeepKLOX (https://github.com/intel/DeepKLOX) with DEEPKLOX_ENABLED_KERNELS=sageattn "
            "and DEEPKLOX_SAGEATTN_PHYBRID=1, plus the required SageAttention V2 "
            "(DEEPKLOX_SAGEATTN_V2=1, DEEPKLOX_SAGEATTN_V2_BACKENDS=mxfp8, "
            "DEEPKLOX_SAGEATTN_V2_HEAD_DIMS=128, DEEPKLOX_SAGEATTN_DTYPES=bf16) and/or V3 "
            "(DEEPKLOX_SAGEATTN_V3=1 or DEEPKLOX_SAGEATTN_V3_HYBRID=1) main-head dependencies. "
            "Alternatively select a different variant or backend."
        )
    return ImportError(
        f"SAGE_ATTN_3 with sage_variant={variant!r} on Xe3P requires DeepKLOX {label} ({symbol}). "
        "Install DeepKLOX (https://github.com/intel/DeepKLOX) with that V3 variant enabled, "
        "or select a different variant or backend."
    )


# Wrapping sageattn3_blackwell as a torch.library custom op keeps it opaque to
# torch.compile. Otherwise Dynamo graph-breaks on the raw pybind11 kernel and
# Inductor fails scheduling with KeyError: 'op5'. The hasattr guard keeps this
# idempotent across test re-imports that pop the module from sys.modules.
if not hasattr(torch.ops.vllm_omni, "sageattn3_blackwell"):

    @torch.library.custom_op("vllm_omni::sageattn3_blackwell", mutates_args=())
    def _sageattn3_blackwell_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        is_causal: bool,
    ) -> torch.Tensor:
        from sageattn3 import sageattn3_blackwell as _kernel

        # Sage3 centers K in place. Own that storage to honor mutates_args=(),
        # including when the caller aliases Q, K, and V.
        return _kernel(query, key.clone(), value, is_causal=is_causal).contiguous()

    @_sageattn3_blackwell_op.register_fake
    def _(query, key, value, is_causal):
        return torch.empty(query.shape, dtype=query.dtype, device=query.device)


_sageattn3_blackwell_op = torch.ops.vllm_omni.sageattn3_blackwell


def _is_v3_aligned(tensor: torch.Tensor) -> bool:
    """Return whether a BF16 NHD view meets DeepKLOX V3 row alignment."""
    if tensor.stride(-1) != 1 or tensor.data_ptr() % 8 != 0:
        return False
    element_size = tensor.element_size()
    for dim in range(tensor.ndim - 1):
        if tensor.shape[dim] > 1 and (tensor.stride(dim) * element_size) % 8 != 0:
            return False
    return True


def _ensure_v3_aligned_nhd(tensor: torch.Tensor) -> torch.Tensor:
    """Return an NHD view with contiguous head elements and 8-byte-aligned rows.

    DeepKLOX V3 variants accept non-canonical pitches when every row starts on
    an 8-byte boundary, so aligned transposed or sliced views pass through
    without copying.
    """
    if _is_v3_aligned(tensor):
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def _is_v3_packed_nhd(tensor: torch.Tensor, alignment: int) -> bool:
    """Return whether a 4D NHD tensor has exact packed strides and alignment."""
    if tensor.ndim != 4 or tensor.data_ptr() % alignment != 0:
        return False
    _, seq_len, num_heads, head_dim = tensor.shape
    expected_strides = (seq_len * num_heads * head_dim, num_heads * head_dim, head_dim, 1)
    return tuple(tensor.stride()) == expected_strides


def _ensure_v3_packed_nhd(tensor: torch.Tensor, alignment: int) -> torch.Tensor:
    """Return a tensor with DeepKLOX phhybrid's exact packed NHD strides.

    ``contiguous()`` can preserve non-canonical strides on size-1 dimensions,
    so allocate a fresh contiguous buffer whenever the exact stride or
    alignment contract is not already met.
    """
    if _is_v3_packed_nhd(tensor, alignment):
        return tensor
    packed = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    packed.copy_(tensor)
    return packed


if not hasattr(torch.ops.vllm_omni, "xpu_deepklox_sage_v3_hybrid"):

    @torch.library.custom_op("vllm_omni::xpu_deepklox_sage_v3_hybrid", mutates_args=())
    def _xpu_deepklox_sage_v3_hybrid_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        valid_kv_len: int,
        hmt: bool,
    ) -> torch.Tensor:
        from deepklox import sageattn_v3_hybrid as kernel

        q = _ensure_v3_aligned_nhd(query)
        k = _ensure_v3_aligned_nhd(key)
        v = _ensure_v3_aligned_nhd(value)
        output = kernel(
            q,
            k,
            v,
            tensor_layout="NHD",
            return_lse=False,
            valid_kv_len=None if valid_kv_len < 0 else valid_kv_len,
            hmt=hmt,
        )
        return output.to(torch.bfloat16).contiguous()

    @_xpu_deepklox_sage_v3_hybrid_op.register_fake
    def _(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        valid_kv_len: int,
        hmt: bool,
    ) -> torch.Tensor:
        del key, value, valid_kv_len, hmt
        return torch.empty(query.shape, dtype=torch.bfloat16, device=query.device)


_xpu_deepklox_sage_v3_hybrid_op = torch.ops.vllm_omni.xpu_deepklox_sage_v3_hybrid


if not hasattr(torch.ops.vllm_omni, "xpu_deepklox_sage_v3_pure_attention"):

    @torch.library.custom_op("vllm_omni::xpu_deepklox_sage_v3_pure_attention", mutates_args=())
    def _xpu_deepklox_sage_v3_pure_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        hmt: bool,
        bf16_scores: bool,
    ) -> torch.Tensor:
        from deepklox import sageattn_v3 as kernel

        q = _ensure_v3_aligned_nhd(query)
        k = _ensure_v3_aligned_nhd(key)
        v = _ensure_v3_aligned_nhd(value)
        output = kernel(
            q,
            k,
            v,
            tensor_layout="NHD",
            return_lse=False,
            hmt=hmt,
            bf16_scores=bf16_scores,
        )
        return output.to(torch.bfloat16).contiguous()

    @_xpu_deepklox_sage_v3_pure_op.register_fake
    def _(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        hmt: bool,
        bf16_scores: bool,
    ) -> torch.Tensor:
        del key, value, hmt, bf16_scores
        return torch.empty(query.shape, dtype=torch.bfloat16, device=query.device)


_xpu_deepklox_sage_v3_pure_op = torch.ops.vllm_omni.xpu_deepklox_sage_v3_pure_attention


if not hasattr(torch.ops.vllm_omni, "xpu_deepklox_sage_v3_phhybrid_attention"):

    @torch.library.custom_op("vllm_omni::xpu_deepklox_sage_v3_phhybrid_attention", mutates_args=())
    def _xpu_deepklox_sage_v3_phhybrid_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        outlier_heads: int,
        main_head_method: str,
        hmt: bool,
        outlier_mode: str,
        fallback_backend: str,
        fallback_qk_rotation: str,
        fallback_rotation_seed: int,
        fallback_smooth_v: bool,
        bf16_scores: bool,
    ) -> torch.Tensor:
        from deepklox import sageattn_phhybrid as kernel

        alignment = 64 if hmt else 16
        q = _ensure_v3_packed_nhd(query, alignment)
        k = _ensure_v3_packed_nhd(key, alignment)
        v = _ensure_v3_packed_nhd(value, alignment)
        output = kernel(
            q,
            k,
            v,
            tensor_layout="NHD",
            outlier_heads=outlier_heads,
            main_head_method=main_head_method,
            hmt=hmt,
            outlier_mode=outlier_mode,
            fallback_backend=fallback_backend,
            fallback_qk_rotation=fallback_qk_rotation,
            fallback_rotation_seed=fallback_rotation_seed,
            fallback_smooth_v=fallback_smooth_v,
            bf16_scores=bf16_scores,
        )
        return output.to(torch.bfloat16).contiguous()

    @_xpu_deepklox_sage_v3_phhybrid_op.register_fake
    def _(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        outlier_heads: int,
        main_head_method: str,
        hmt: bool,
        outlier_mode: str,
        fallback_backend: str,
        fallback_qk_rotation: str,
        fallback_rotation_seed: int,
        fallback_smooth_v: bool,
        bf16_scores: bool,
    ) -> torch.Tensor:
        del (
            key,
            value,
            outlier_heads,
            main_head_method,
            hmt,
            outlier_mode,
            fallback_backend,
            fallback_qk_rotation,
            fallback_rotation_seed,
            fallback_smooth_v,
            bf16_scores,
        )
        return torch.empty(query.shape, dtype=torch.bfloat16, device=query.device)


_xpu_deepklox_sage_v3_phhybrid_op = torch.ops.vllm_omni.xpu_deepklox_sage_v3_phhybrid_attention


def _sage3_kernel_variant(query: torch.Tensor) -> str | None:
    if query.device.type != "cuda" or not current_omni_platform.is_cuda():
        return None
    capability = current_omni_platform.get_device_capability(query.device.index)
    if capability is None:
        return None
    return f"sage3_sm{capability[0]}{capability[1]}"


def _sage3_xpu_kernel_variant(query: torch.Tensor, variant: str = "hybrid") -> str | None:
    if query.device.type != "xpu" or not _is_xpu_xe3p_device(query.device):
        return None
    return _XPU_DEEPKLOX_SAGE_V3_KERNEL_VARIANTS.get(variant)


def _validate_sage3_metadata(attn_metadata: AttentionMetadata | None) -> None:
    if attn_metadata is not None and attn_metadata.attn_mask is not None:
        raise ValueError("SAGE_ATTN_3 does not support attn_mask. Select a mask-capable backend.")


def _valid_kv_prefix_length(attn_metadata: AttentionMetadata | None, kv_len: int, causal: bool) -> int | None:
    """Return the valid K/V prefix length, or None when all K/V rows are valid."""
    valid_kv_length = attn_metadata.extra.get("valid_kv_length") if attn_metadata is not None else None
    if valid_kv_length is None:
        return None
    if isinstance(valid_kv_length, bool) or not isinstance(valid_kv_length, int):
        raise ValueError("valid_kv_length must be a Python integer")
    if not 0 < valid_kv_length <= kv_len:
        raise ValueError(f"valid_kv_length must be within the K/V sequence, got {valid_kv_length} for length {kv_len}")
    if valid_kv_length == kv_len:
        return None
    if causal:
        raise ValueError("SAGE_ATTN_3 does not support valid_kv_length with causal attention")
    return valid_kv_length


def _slice_valid_kv_prefix(
    key: torch.Tensor,
    value: torch.Tensor,
    attn_metadata: AttentionMetadata | None,
    causal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    keep = _valid_kv_prefix_length(attn_metadata, key.shape[1], causal)
    if keep is None:
        return key, value
    return key[:, :keep], value[:, :keep]


def _xpu_phhybrid_fallback_qk_rotation(qk_rotation: str, head_size: int) -> str:
    if qk_rotation == "auto":
        return "rh128" if head_size == 128 else "none"
    return qk_rotation


class SageAttention3Backend(AttentionBackend):
    strategy_capabilities = MethodCapabilities(local_execution=True)
    accept_output_buffer: bool = True
    supports_prefix_kv_slicing: bool = True
    supported_platforms = ("cuda", "xpu")

    @classmethod
    def resolve_capabilities(cls, context: ExecutionContext) -> ExecutionPathResult:
        return ExecutionPathResult.unmigrated(cls.get_name(), replace(context, kernel_variant=None), path="unverified")

    @classmethod
    def validate_available(cls) -> None:
        if current_omni_platform.is_xpu():
            is_xe3p_fn = getattr(current_omni_platform, "is_xe3p", None)
            if callable(is_xe3p_fn) and not is_xe3p_fn():
                raise ValueError("SAGE_ATTN_3 on Intel XPU requires an Xe3P device.")
            if (
                _probe_xpu_deepklox_v3("hybrid") is None
                and _probe_xpu_deepklox_v3("pure") is None
                and _probe_xpu_deepklox_v3("phhybrid") is None
            ):
                raise ImportError(
                    "SAGE_ATTN_3 on Intel XPU (Xe3P) requires DeepKLOX with at least one SageAttention V3 "
                    "entry point (sageattn_v3_hybrid, sageattn_v3, or sageattn_phhybrid) enabled. Install DeepKLOX "
                    "(https://github.com/intel/DeepKLOX) or select a different backend."
                )
            return
        if current_omni_platform.is_cuda():
            try:
                importlib.import_module("sageattn3")
            except ImportError as exc:
                raise ImportError(
                    "SAGE_ATTN_3 requires sageattn3. Install `sageattn3` from "
                    "https://github.com/thu-ml/SageAttention/tree/main/sageattention3_blackwell"
                ) from exc

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [64, 128, 256]

    @staticmethod
    def get_name() -> str:
        return "SAGE_ATTN_3"

    @staticmethod
    def get_impl_cls() -> type["SageAttention3Impl"]:
        return SageAttention3Impl


class SageAttention3Impl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        backend_kwargs: dict | None = None,
        **extra_impl_args,
    ) -> None:
        self.causal = causal
        self.head_size = head_size
        self.softmax_scale = softmax_scale
        self.dropout = extra_impl_args.get("dropout_p", 0.0)
        self._xpu_is_xe3p = _is_xpu_xe3p_device()
        expected_scale = head_size**-0.5
        if not math.isclose(softmax_scale, expected_scale, rel_tol=1e-6):
            raise ValueError(
                "SAGE_ATTN_3 does not expose a custom softmax scale; "
                f"expected {expected_scale} for head_size={head_size}, got {softmax_scale}."
            )

        kwargs = dict(backend_kwargs or {})
        variant = kwargs.pop("sage_variant", "hybrid")
        if not isinstance(variant, str) or variant.lower() not in _VALID_XPU_SAGE_V3_VARIANTS:
            raise ValueError(
                f"SAGE_ATTN_3: unsupported sage_variant={variant!r}; "
                f"supported variants: {list(_VALID_XPU_SAGE_V3_VARIANTS)}."
            )
        self.variant = variant.lower()

        hmt = kwargs.pop("sage_hmt", False)
        if not isinstance(hmt, bool):
            raise ValueError(f"SAGE_ATTN_3: sage_hmt must be a boolean, got {hmt!r}.")
        self.hmt = hmt

        bf16_scores = kwargs.pop("sage_bf16_scores", False)
        if not isinstance(bf16_scores, bool):
            raise ValueError(f"SAGE_ATTN_3: sage_bf16_scores must be a boolean, got {bf16_scores!r}.")
        self.bf16_scores = bf16_scores

        qk_rotation = kwargs.pop("sage_qk_rotation", "auto")
        if not isinstance(qk_rotation, str) or qk_rotation.lower() not in _VALID_XPU_SAGE_V3_QK_ROTATIONS:
            raise ValueError(
                f"SAGE_ATTN_3: sage_qk_rotation must be one of {list(_VALID_XPU_SAGE_V3_QK_ROTATIONS)}, "
                f"got {qk_rotation!r}."
            )
        self.qk_rotation = qk_rotation.lower()

        smooth_v = kwargs.pop("sage_smooth_v", True)
        if not isinstance(smooth_v, bool):
            raise ValueError(f"SAGE_ATTN_3: sage_smooth_v must be a boolean, got {smooth_v!r}.")
        self.smooth_v = smooth_v

        rotation_seed = kwargs.pop("sage_rotation_seed", 42)
        if isinstance(rotation_seed, bool) or not isinstance(rotation_seed, int):
            raise ValueError(f"SAGE_ATTN_3: sage_rotation_seed must be an integer, got {rotation_seed!r}.")
        self.rotation_seed = rotation_seed

        outlier_heads = kwargs.pop("sage_outlier_heads", 1)
        if isinstance(outlier_heads, bool) or not isinstance(outlier_heads, int) or outlier_heads < 0:
            raise ValueError(f"SAGE_ATTN_3: sage_outlier_heads must be a non-negative integer, got {outlier_heads!r}.")
        self.outlier_heads = outlier_heads

        main_head_method = kwargs.pop("sage_main_head_method", "fp8")
        if (
            not isinstance(main_head_method, str)
            or main_head_method.lower() not in _VALID_XPU_SAGE_V3_PHYBRID_MAIN_HEAD_METHODS
        ):
            raise ValueError(
                "SAGE_ATTN_3: sage_main_head_method must be one of "
                f"{list(_VALID_XPU_SAGE_V3_PHYBRID_MAIN_HEAD_METHODS)}, got {main_head_method!r}."
            )
        self.main_head_method = main_head_method.lower()

        outlier_mode = kwargs.pop("sage_outlier_mode", "k")
        if not isinstance(outlier_mode, str) or outlier_mode.lower() not in _VALID_XPU_SAGE_V3_PHYBRID_OUTLIER_MODES:
            raise ValueError(
                "SAGE_ATTN_3: sage_outlier_mode must be one of "
                f"{list(_VALID_XPU_SAGE_V3_PHYBRID_OUTLIER_MODES)}, got {outlier_mode!r}."
            )
        self.outlier_mode = outlier_mode.lower()

        fallback_backend = kwargs.pop("sage_fallback_backend", "bf16")
        if (
            not isinstance(fallback_backend, str)
            or fallback_backend.lower() not in _VALID_XPU_SAGE_V3_PHYBRID_FALLBACK_BACKENDS
        ):
            raise ValueError(
                "SAGE_ATTN_3: sage_fallback_backend must be one of "
                f"{list(_VALID_XPU_SAGE_V3_PHYBRID_FALLBACK_BACKENDS)}, got {fallback_backend!r}."
            )
        self.fallback_backend = fallback_backend.lower()

        if self._xpu_is_xe3p:
            supported_head_sizes = _XPU_DEEPKLOX_SAGE_V3_HEAD_SIZES[self.variant]
            if head_size not in supported_head_sizes:
                raise ValueError(
                    f"SAGE_ATTN_3 with sage_variant={self.variant!r} on Xe3P supports head dimensions "
                    f"{list(supported_head_sizes)}, got {head_size}."
                )
            if _xpu_deepklox_v3_kernel(self.variant) is None:
                raise _xpu_deepklox_v3_missing_error(self.variant)

        if kwargs:
            logger.warning("SageAttention3Impl ignoring backend_kwargs: %s", sorted(kwargs.keys()))

    def _should_use_xpu_deepklox(self, query: torch.Tensor) -> bool:
        return self._xpu_is_xe3p and query.device.type == "xpu"

    def _resolve_xpu_execution_path(
        self,
        context: ExecutionContext,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
        result: ExecutionPathResult,
    ) -> ExecutionPathResult:
        del value
        expected_kernel_variant = _XPU_DEEPKLOX_SAGE_V3_KERNEL_VARIANTS[self.variant]
        kernel_variant = _sage3_xpu_kernel_variant(query, self.variant)
        if kernel_variant != expected_kernel_variant:
            return result
        extra = attn_metadata.extra if attn_metadata is not None else {}
        packed = any(name in extra for name in ("cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k"))
        if attn_metadata is not None and attn_metadata.packed_padding is not None:
            packing_mode = PackingMode.PACKED_PADDING
        else:
            packing_mode = PackingMode.MULTI_DOCUMENT if packed else PackingMode.NONE
        resolved_context = replace(
            context,
            kernel_variant=kernel_variant,
            dtype=str(query.dtype).removeprefix("torch."),
            causal=self.causal,
            mask_mode=MaskMode.NONE,
            packing_mode=packing_mode,
            piecewise=attn_metadata is not None and attn_metadata.full_attn_spans is not None,
            kv_cache_dtype=extra.get("kv_cache_dtype"),
        )
        result = ExecutionPathResult.unmigrated("SAGE_ATTN_3", resolved_context, path="sage3_dense")
        if _xpu_deepklox_v3_kernel(self.variant) is None:
            return replace(
                result,
                support=CapabilityResult.unsupported(str(_xpu_deepklox_v3_missing_error(self.variant))),
            )
        supported_head_sizes = _XPU_DEEPKLOX_SAGE_V3_HEAD_SIZES[self.variant]
        keep = _valid_kv_prefix_length(attn_metadata, key.shape[1], self.causal)
        effective_kv_len = key.shape[1] if keep is None else keep
        if query.dtype != _XPU_DEEPKLOX_SAGE_V3_DTYPE:
            reason = "Q, K, and V must be bfloat16."
        elif query.shape[0] != 1:
            reason = "batch size must be 1."
        elif query.shape[-1] not in supported_head_sizes:
            reason = f"head dimension must be one of {list(supported_head_sizes)}."
        elif self.causal:
            reason = "does not support causal attention."
        elif self.variant == "phhybrid" and query.shape[2] > _XPU_DEEPKLOX_SAGE_V3_PHYBRID_MAX_HEADS:
            reason = f"phhybrid supports at most {_XPU_DEEPKLOX_SAGE_V3_PHYBRID_MAX_HEADS} heads, got {query.shape[2]}."
        elif self.variant == "phhybrid" and self.outlier_heads >= query.shape[2]:
            reason = (
                f"phhybrid requires outlier_heads < num_heads, got outlier_heads={self.outlier_heads} "
                f"for {query.shape[2]} heads."
            )
        elif self.variant == "phhybrid" and self.fallback_backend == "mxfp8" and query.shape[1] != effective_kv_len:
            reason = (
                "phhybrid with fallback_backend='mxfp8' requires self-attention (Sq == Skv); "
                "rectangular attention is supported only with fallback_backend='bf16'."
            )
        else:
            reason = None
        if reason is not None:
            return replace(
                result,
                support=CapabilityResult.unsupported(
                    "SAGE_ATTN_3: " + reason + " Select compatible inputs or another backend."
                ),
            )
        if (
            resolved_context.packing_mode is not PackingMode.NONE
            or resolved_context.piecewise
            or resolved_context.paged_kv
            or resolved_context.kv_cache_dtype not in (None, "auto", "float")
            or resolved_context.parallel_strategy is not ParallelStrategy.NONE
            or resolved_context.outer_boundaries
        ):
            label = _XPU_DEEPKLOX_SAGE_V3_LABELS[self.variant]
            return replace(
                result,
                support=CapabilityResult.unmigrated(
                    f"Only dense BF16 {label} on Xe3P without packed, parallel, or outer boundaries is migrated."
                ),
            )
        return replace(result, support=CapabilityResult.supported(), compilation_mode=CompilationMode.CUSTOM_OP)

    def resolve_execution_path(
        self,
        context: ExecutionContext,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
    ) -> ExecutionPathResult:
        extra = attn_metadata.extra if attn_metadata is not None else {}
        packed = any(name in extra for name in ("cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k"))
        if attn_metadata is not None and attn_metadata.packed_padding is not None:
            packing_mode = PackingMode.PACKED_PADDING
        else:
            packing_mode = PackingMode.MULTI_DOCUMENT if packed else PackingMode.NONE
        context = replace(
            context,
            kernel_variant=_sage3_kernel_variant(query),
            dtype=str(query.dtype).removeprefix("torch."),
            causal=self.causal,
            mask_mode=MaskMode.NONE,
            packing_mode=packing_mode,
            piecewise=attn_metadata is not None and attn_metadata.full_attn_spans is not None,
            kv_cache_dtype=extra.get("kv_cache_dtype"),
        )
        result = ExecutionPathResult.unmigrated("SAGE_ATTN_3", context, path="sage3_dense")
        if attn_metadata is not None and attn_metadata.attn_mask is not None:
            return replace(result, support=CapabilityResult.unsupported("SAGE_ATTN_3: attn_mask is not supported"))
        if any(t.ndim != 4 for t in (query, key, value)):
            reason = "Q, K, and V must have rank 4."
        elif query.dtype != key.dtype or query.dtype != value.dtype:
            reason = "Q, K, and V dtypes must match."
        elif query.device != key.device or query.device != value.device:
            reason = "Q, K, and V devices must match."
        elif key.shape != value.shape or query.shape[0] != key.shape[0] or query.shape[-1] != key.shape[-1]:
            reason = "K/V shapes, Q/K batch sizes, and Q/K head dimensions must match."
        elif any(size == 0 for t in (query, key, value) for size in t.shape):
            reason = "Q, K, and V dimensions must be nonzero."
        elif query.shape[2] != key.shape[2]:
            reason = (
                "does not support GQA/MQA "
                f"(q_heads={query.shape[2]}, kv_heads={key.shape[2]}). Select a GQA-capable backend."
            )
        elif not math.isclose(self.softmax_scale, query.shape[-1] ** -0.5, rel_tol=1e-6):
            reason = f"softmax_scale {self.softmax_scale} does not match head dim {query.shape[-1]}."
        elif self.dropout != 0.0:
            reason = f"does not support dropout (dropout_p={self.dropout})."
        else:
            reason = None
        if reason:
            return replace(result, support=CapabilityResult.unsupported("SAGE_ATTN_3: " + reason))
        try:
            _valid_kv_prefix_length(attn_metadata, key.shape[1], self.causal)
        except ValueError as exc:
            return replace(result, support=CapabilityResult.unsupported(f"SAGE_ATTN_3: {exc}"))
        if context.platform == "xpu":
            return self._resolve_xpu_execution_path(context, query, key, value, attn_metadata, result)
        if (
            context.platform != "cuda"
            or context.kernel_variant != "sage3_sm120"
            or context.dtype not in ("float16", "bfloat16")
            or context.packing_mode is not PackingMode.NONE
            or context.piecewise
            or context.paged_kv
            or context.kv_cache_dtype not in (None, "auto", "float")
            or context.parallel_strategy is not ParallelStrategy.NONE
            or context.outer_boundaries
        ):
            return result
        # D=256 can dispatch to SDPA; only the tested FP4 paths are verified.
        if (
            query.shape[-1] not in (64, 128)
            or any(t.stride(-1) != 1 for t in (query, key, value))
            or (self.causal and query.shape[1] != key.shape[1])
        ):
            return result
        return replace(result, support=CapabilityResult.supported(), compilation_mode=CompilationMode.CUSTOM_OP)

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        _validate_sage3_metadata(attn_metadata)
        if self.dropout != 0.0:
            raise ValueError(f"SAGE_ATTN_3: does not support dropout (dropout_p={self.dropout}).")
        # The constructor validates scale against head_size. An integer shape
        # guard preserves that contract under dynamic fullgraph compilation.
        if query.shape[-1] != self.head_size:
            raise ValueError(
                f"SAGE_ATTN_3: softmax_scale {self.softmax_scale} does not match head dim {query.shape[-1]}."
            )
        key, value = _slice_valid_kv_prefix(key, value, attn_metadata, self.causal)
        query = query.transpose(1, 2).contiguous()
        key = key.transpose(1, 2).contiguous()
        value = value.transpose(1, 2).contiguous()

        if key.shape[1] != query.shape[1]:
            if query.shape[1] % key.shape[1] != 0:
                raise ValueError(
                    "GQA/MQA requires query heads to be a multiple of KV heads, "
                    f"got q_heads={query.shape[1]} and kv_heads={key.shape[1]}"
                )
            raise NotImplementedError(
                "SAGE_ATTN_3 was explicitly selected but does not support GQA/MQA "
                f"(q_heads={query.shape[1]}, kv_heads={key.shape[1]}). Select a GQA-capable backend."
            )

        output = _sageattn3_blackwell_op(query, key, value, self.causal)

        return output.transpose(1, 2).contiguous()

    def forward_xpu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        _validate_sage3_metadata(attn_metadata)
        if self.dropout != 0.0:
            raise ValueError(f"SAGE_ATTN_3: does not support dropout (dropout_p={self.dropout}).")
        if query.shape[-1] != self.head_size:
            raise ValueError(
                f"SAGE_ATTN_3: softmax_scale {self.softmax_scale} does not match head dim {query.shape[-1]}."
            )
        if not self._should_use_xpu_deepklox(query):
            raise NotImplementedError(
                "SAGE_ATTN_3 on Intel XPU requires an Xe3P device; Xe2/BMG and non-XPU devices are not supported."
            )
        if _xpu_deepklox_v3_kernel(self.variant) is None:
            raise _xpu_deepklox_v3_missing_error(self.variant)
        if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
            raise ValueError("SAGE_ATTN_3 on Xe3P requires rank-4 Q, K, and V tensors.")
        if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
            raise ValueError("SAGE_ATTN_3 on Xe3P requires bfloat16 Q, K, and V inputs.")
        if query.device != key.device or query.device != value.device:
            raise ValueError("SAGE_ATTN_3 on Xe3P requires Q, K, and V on the same device.")
        if query.shape[0] != 1 or key.shape[0] != 1:
            raise ValueError(
                f"SAGE_ATTN_3 on Xe3P requires batch size 1, got Q batch={query.shape[0]} and K/V batch={key.shape[0]}."
            )
        if key.shape != value.shape or query.shape[-1] != key.shape[-1]:
            raise ValueError("SAGE_ATTN_3 on Xe3P requires matching K/V shapes and Q/K head dimensions.")
        if query.shape[2] != key.shape[2]:
            raise NotImplementedError(
                f"SAGE_ATTN_3 on Xe3P does not support GQA/MQA (q_heads={query.shape[2]}, kv_heads={key.shape[2]})."
            )
        supported_head_sizes = _XPU_DEEPKLOX_SAGE_V3_HEAD_SIZES[self.variant]
        if query.shape[-1] not in supported_head_sizes:
            raise ValueError(
                f"SAGE_ATTN_3 on Xe3P with sage_variant={self.variant!r} supports head dimensions "
                f"{list(supported_head_sizes)}, got {query.shape[-1]}."
            )
        if self.causal:
            raise ValueError("SAGE_ATTN_3 on Xe3P does not support causal attention.")
        if query.shape[1] == 0 or query.shape[2] == 0 or key.shape[1] == 0:
            raise ValueError("SAGE_ATTN_3 on Xe3P requires nonzero Q, K, and V dimensions.")
        if self.variant == "phhybrid":
            if query.shape[2] > _XPU_DEEPKLOX_SAGE_V3_PHYBRID_MAX_HEADS:
                raise ValueError(
                    f"SAGE_ATTN_3 phhybrid supports at most {_XPU_DEEPKLOX_SAGE_V3_PHYBRID_MAX_HEADS} heads, "
                    f"got {query.shape[2]}."
                )
            if self.outlier_heads >= query.shape[2]:
                raise ValueError(
                    f"SAGE_ATTN_3 phhybrid requires outlier_heads < num_heads, got outlier_heads="
                    f"{self.outlier_heads} for {query.shape[2]} heads."
                )
            key, value = _slice_valid_kv_prefix(key, value, attn_metadata, self.causal)
            if self.fallback_backend == "mxfp8" and query.shape[1] != key.shape[1]:
                raise ValueError(
                    "SAGE_ATTN_3 phhybrid with fallback_backend='mxfp8' requires self-attention "
                    "(Sq == Skv); rectangular attention is supported only with fallback_backend='bf16'."
                )
            return _xpu_deepklox_sage_v3_phhybrid_op(
                query,
                key,
                value,
                self.outlier_heads,
                self.main_head_method,
                self.hmt,
                self.outlier_mode,
                self.fallback_backend,
                _xpu_phhybrid_fallback_qk_rotation(self.qk_rotation, self.head_size),
                self.rotation_seed,
                self.smooth_v,
                self.bf16_scores,
            )
        if self.variant == "pure":
            key, value = _slice_valid_kv_prefix(key, value, attn_metadata, self.causal)
            return _xpu_deepklox_sage_v3_pure_op(query, key, value, self.hmt, self.bf16_scores)
        valid_kv_len = _valid_kv_prefix_length(attn_metadata, key.shape[1], self.causal)
        return _xpu_deepklox_sage_v3_hybrid_op(
            query,
            key,
            value,
            -1 if valid_kv_len is None else valid_kv_len,
            self.hmt,
        )

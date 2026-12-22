# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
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
from vllm_omni.platforms.xpu import utils as xpu_utils

logger = init_logger(__name__)

_SAGE_ATTN_TENSOR_LAYOUT = os.environ.get("SAGE_ATTN_TENSOR_LAYOUT", "NHD").upper()
assert _SAGE_ATTN_TENSOR_LAYOUT in ("NHD", "HND"), (
    f"SAGE_ATTN_TENSOR_LAYOUT must be 'NHD' or 'HND', got '{_SAGE_ATTN_TENSOR_LAYOUT}'"
)

sageattn: Callable[..., torch.Tensor] | None = None

# deepklox SageAttention precision (e.g. "auto", "mxfp8"); ignored by the ARK fallback.
_SAGE_ATTN_PRECISION = os.environ.get("SAGE_ATTN_PRECISION", "auto").lower()
_xpu_deepklox_sageattn: Callable[..., torch.Tensor] | None = None

if current_omni_platform.is_xpu():
    try:
        from deepklox.sageattn_interface import sageattn as _deepklox_sageattn

        _xpu_deepklox_sageattn = _deepklox_sageattn
    except ImportError:
        _xpu_deepklox_sageattn = None
    try:
        import inspect

        try:
            # auto-round-lib <= 0.14: singleton class
            from auto_round_kernel import ARK

            xpu_sageattn = ARK().sagev1
        except ImportError:
            # auto-round-lib >= 0.15: ARK removed, kernels are module-level
            import auto_round_kernel as _ark_mod

            if getattr(_ark_mod, "xpu_lib", None) is None:
                raise ImportError("auto_round_kernel XPU extension failed to load")
            xpu_sageattn = _ark_mod.sagev1
        _sagev1_params = inspect.signature(xpu_sageattn).parameters
        _sagev1_has_tensor_layout = "tensor_layout" in _sagev1_params
        _sagev1_scale_param = "sm_scale" if "sm_scale" in _sagev1_params else "scale"
    except ImportError:
        if _xpu_deepklox_sageattn is None:
            logger.warning(
                "XPU SageAttention is not available. Install deepklox or auto-round-lib for XPU sage attention support."
            )
        xpu_sageattn = None
        _sagev1_has_tensor_layout = False
        _sagev1_scale_param = "scale"
else:
    try:
        from sageattention import sageattn as _sageattn

        sageattn = _sageattn
    except ImportError:
        logger.warning(
            "SageAttentionBackend is not available. You may install sage-attention"
            " by pip install git+https://github.com/thu-ml/SageAttention.git"
        )
        sageattn = None

if not hasattr(torch.ops.vllm_omni, "sage_attention"):

    @torch.library.custom_op("vllm_omni::sage_attention", mutates_args=())
    def _sage_attention_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        is_causal: bool,
        sm_scale: float,
    ) -> torch.Tensor:
        # Keep architecture detection, quantization, and raw CUDA extension
        # calls outside Dynamo tracing, including under fullgraph=True.
        from sageattention import sageattn as kernel

        output = kernel(query, key, value, tensor_layout="NHD", is_causal=is_causal, sm_scale=sm_scale)
        # Sage can return a slice of a padded head dimension. Normalize its
        # strides to match the fake implementation on every kernel path.
        return output.contiguous()

    @_sage_attention_op.register_fake
    def _(query, key, value, is_causal, sm_scale):
        return torch.empty(query.shape, dtype=query.dtype, device=query.device)


_sage_attention_op = torch.ops.vllm_omni.sage_attention

if not hasattr(torch.ops.vllm_omni, "deepklox_sageattn"):

    @torch.library.custom_op("vllm_omni::deepklox_sageattn", mutates_args=())
    def _deepklox_sageattn_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        is_causal: bool,
        sm_scale: float,
        precision: str,
    ) -> torch.Tensor:
        # deepklox's quantization calls .item(); traced inline it breaks the compiled graph.
        from deepklox.sageattn_interface import sageattn as kernel

        output = kernel(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            tensor_layout="NHD",
            is_causal=is_causal,
            sm_scale=sm_scale,
            precision=precision,
        )
        return output.contiguous()

    @_deepklox_sageattn_op.register_fake
    def _(query, key, value, is_causal, sm_scale, precision):
        return torch.empty(query.shape, dtype=query.dtype, device=query.device)


_deepklox_sageattn_op = torch.ops.vllm_omni.deepklox_sageattn


def _validate_sage_metadata(attn_metadata: AttentionMetadata | None) -> None:
    if attn_metadata is not None and attn_metadata.attn_mask is not None:
        raise ValueError("SAGE_ATTN does not support attn_mask. Select a mask-capable backend.")


def _valid_kv_prefix_length(attn_metadata: AttentionMetadata | None, kv_len: int, causal: bool) -> int | None:
    """Return the K/V prefix to keep for ``valid_kv_length``, or None to keep all rows.

    Keeping a contiguous valid K/V prefix is equivalent to masking the padded
    tail keys, so models need not build a padding mask that Sage cannot consume.
    """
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
        # Sage's causal alignment for unequal Q/K lengths is not validated.
        raise ValueError("SAGE_ATTN does not support valid_kv_length with causal attention")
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


def _sage_cuda_kernel_variant(query: torch.Tensor) -> str | None:
    # Resolution is eager; never move this architecture query inside forward.
    if query.device.type != "cuda" or not current_omni_platform.is_cuda():
        return None
    capability = current_omni_platform.get_device_capability(query.device.index)
    if capability is None:
        return None
    return f"sage_sm{capability[0]}{capability[1]}"


class SageAttentionBackend(AttentionBackend):
    strategy_capabilities = MethodCapabilities(local_execution=True)
    accept_output_buffer: bool = True
    # Contiguous K/V tail padding is sliced away (see _slice_valid_kv_prefix).
    supports_prefix_kv_slicing: bool = True

    @classmethod
    def resolve_capabilities(cls, context: ExecutionContext) -> ExecutionPathResult:
        # The CUDA dispatcher chooses its kernel from the input device.
        return ExecutionPathResult.unmigrated(
            cls.get_name(), replace(context, kernel_variant=None), path="uninitialized"
        )

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [32, 64, 96, 128, 160, 192, 224, 256]

    @staticmethod
    def get_name() -> str:
        return "SAGE_ATTN"

    @staticmethod
    def get_impl_cls() -> type["SageAttentionImpl"]:
        return SageAttentionImpl


class SageAttentionImpl(AttentionImpl):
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
        self.softmax_scale = softmax_scale
        self.dropout = extra_impl_args.get("dropout_p", 0.0)
        # deepklox's SageAttention kernels target Intel Xe3P; Xe2 and older keep auto-round-lib.
        self._use_deepklox = _xpu_deepklox_sageattn is not None and xpu_utils.is_xe3p()
        if self._use_deepklox:
            logger.info_once("XPU SageAttention: using the deepklox kernel (precision=%s).", _SAGE_ATTN_PRECISION)
        if backend_kwargs:
            logger.warning("SageAttentionImpl ignoring backend_kwargs: %s", list(backend_kwargs.keys()))

    def resolve_execution_path(
        self,
        context: ExecutionContext,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
    ) -> ExecutionPathResult:
        result = ExecutionPathResult.unmigrated("SAGE_ATTN", replace(context, kernel_variant=None), path="unverified")
        if attn_metadata is not None and attn_metadata.attn_mask is not None:
            return replace(result, support=CapabilityResult.unsupported("SAGE_ATTN: attn_mask is not supported"))
        try:
            _valid_kv_prefix_length(attn_metadata, key.shape[1], self.causal)
        except ValueError as exc:
            return replace(result, support=CapabilityResult.unsupported(f"SAGE_ATTN: {exc}"))
        if self.dropout != 0.0:
            return replace(
                result,
                support=CapabilityResult.unsupported(
                    f"SAGE_ATTN: does not support dropout (dropout_p={self.dropout})."
                ),
            )
        # XPU's deepklox and ARK routes are separate and have not been migrated.
        if context.platform != "cuda":
            return result
        extra = attn_metadata.extra if attn_metadata is not None else {}
        packed = any(name in extra for name in ("cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k"))
        if attn_metadata is not None and attn_metadata.packed_padding is not None:
            packing_mode = PackingMode.PACKED_PADDING
        else:
            packing_mode = PackingMode.MULTI_DOCUMENT if packed else PackingMode.NONE
        context = replace(
            context,
            kernel_variant=_sage_cuda_kernel_variant(query),
            dtype=str(query.dtype).removeprefix("torch."),
            causal=self.causal,
            mask_mode=MaskMode.NONE,
            packing_mode=packing_mode,
            piecewise=attn_metadata is not None and attn_metadata.full_attn_spans is not None,
            kv_cache_dtype=extra.get("kv_cache_dtype"),
        )
        result = ExecutionPathResult.unmigrated("SAGE_ATTN", context, path="sage_dense")
        if sageattn is None:
            return replace(
                result,
                support=CapabilityResult.unsupported(
                    "SAGE_ATTN requires sageattention; install it or select another backend."
                ),
            )
        if any(t.ndim != 4 for t in (query, key, value)):
            reason = "Q, K, and V must have rank 4 (batch, sequence, heads, head dimension)."
        elif query.dtype != key.dtype or query.dtype != value.dtype:
            reason = "Q, K, and V dtypes must match."
        elif query.device != key.device or query.device != value.device:
            reason = "Q, K, and V devices must match."
        elif key.shape != value.shape or query.shape[0] != key.shape[0] or query.shape[-1] != key.shape[-1]:
            reason = "K/V shapes, Q/K batch sizes, and Q/K head dimensions must match."
        elif any(size == 0 for t in (query, key, value) for size in t.shape):
            reason = "Q, K, and V dimensions must be nonzero."
        else:
            reason = None
        if reason:
            return replace(
                result,
                support=CapabilityResult.unsupported(
                    "SAGE_ATTN: " + reason + " Select compatible inputs or another backend."
                ),
            )
        if (
            context.kernel_variant != "sage_sm90"
            or context.dtype not in ("float16", "bfloat16")
            or context.packing_mode is not PackingMode.NONE
            or context.piecewise
            or context.paged_kv
            or context.kv_cache_dtype not in (None, "auto", "float")
            or context.parallel_strategy is not ParallelStrategy.NONE
            or context.outer_boundaries
        ):
            return replace(
                result,
                support=CapabilityResult.unmigrated(
                    "Only dense FP16/BF16 SageAttention on SM90 without packed, parallel, "
                    "or outer boundaries is migrated."
                ),
            )
        # These are the validated paths, not an exhaustive kernel support table.
        if (
            query.shape[-1] not in (32, 64, 96, 128)
            or any(t.stride(-1) != 1 for t in (query, key, value))
            or query.shape[2] != key.shape[2]
            or (self.causal and query.shape[1] != key.shape[1])
        ):
            return replace(
                result,
                support=CapabilityResult.unmigrated(
                    "Validated Sage paths use head sizes 32/64/96/128 with contiguous head elements, "
                    "equal head counts, and equal Q/K lengths if causal."
                ),
            )
        return replace(result, support=CapabilityResult.supported(), compilation_mode=CompilationMode.CUSTOM_OP)

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        _validate_sage_metadata(attn_metadata)
        if self.dropout != 0.0:
            raise ValueError(f"SAGE_ATTN: does not support dropout (dropout_p={self.dropout}).")
        if sageattn is None:
            raise ImportError(
                "SAGE_ATTN requires sageattention. Install with: "
                "pip install git+https://github.com/thu-ml/SageAttention.git"
            )
        key, value = _slice_valid_kv_prefix(key, value, attn_metadata, self.causal)
        output = _sage_attention_op(
            query,
            key,
            value,
            self.causal,
            self.softmax_scale,
        )
        return output

    def forward_xpu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        _validate_sage_metadata(attn_metadata)
        if self.dropout != 0.0:
            raise ValueError(f"SAGE_ATTN: does not support dropout (dropout_p={self.dropout}).")
        key, value = _slice_valid_kv_prefix(key, value, attn_metadata, self.causal)
        if self._use_deepklox:
            return _deepklox_sageattn_op(query, key, value, self.causal, self.softmax_scale, _SAGE_ATTN_PRECISION)
        if xpu_sageattn is None:
            raise ImportError(
                "XPU SageAttention requires auto-round-lib (pip install auto-round-lib), or deepklox on Intel Xe3P."
            )
        orig_dtype = query.dtype
        q = query.to(torch.float16) if orig_dtype != torch.float16 else query
        k = key.to(torch.float16) if orig_dtype != torch.float16 else key
        v = value.to(torch.float16) if orig_dtype != torch.float16 else value

        if _sagev1_has_tensor_layout:
            if _SAGE_ATTN_TENSOR_LAYOUT == "HND":
                q = q.transpose(1, 2).contiguous()
                k = k.transpose(1, 2).contiguous()
                v = v.transpose(1, 2).contiguous()
            output = xpu_sageattn(
                q,
                k,
                v,
                tensor_layout=_SAGE_ATTN_TENSOR_LAYOUT,
                is_causal=self.causal,
                **{_sagev1_scale_param: self.softmax_scale},
            )
            if _SAGE_ATTN_TENSOR_LAYOUT == "HND":
                output = output.transpose(1, 2).contiguous()
        else:
            # No tensor_layout support: kernel expects HND [B, H, S, D]
            q = q.transpose(1, 2).contiguous()
            k = k.transpose(1, 2).contiguous()
            v = v.transpose(1, 2).contiguous()
            output = xpu_sageattn(
                q,
                k,
                v,
                is_causal=self.causal,
                **{_sagev1_scale_param: self.softmax_scale},
            )
            output = output.transpose(1, 2).contiguous()

        if orig_dtype != torch.float16:
            output = output.to(orig_dtype)
        return output

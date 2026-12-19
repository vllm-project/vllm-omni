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

logger = init_logger(__name__)

_SAGE_ATTN_TENSOR_LAYOUT = os.environ.get("SAGE_ATTN_TENSOR_LAYOUT", "NHD").upper()
assert _SAGE_ATTN_TENSOR_LAYOUT in ("NHD", "HND"), (
    f"SAGE_ATTN_TENSOR_LAYOUT must be 'NHD' or 'HND', got '{_SAGE_ATTN_TENSOR_LAYOUT}'"
)

_XPU_DEEPKLOX_SAGE_V2_HEAD_SIZES = (64, 128, 256)
_XPU_DEEPKLOX_SAGE_V2_DTYPES = (torch.float16, torch.bfloat16)
_XPU_DEEPKLOX_SAGE_V2_KERNEL_VARIANT = "deepklox_sage_v2_mxfp8_xe3p"
_VALID_QK_ROTATIONS = ("auto", "rh128", "none")

sageattn: Callable[..., torch.Tensor] | None = None
xpu_deepklox_sageattn: Callable[..., torch.Tensor] | None = None
xpu_sageattn: Callable[..., torch.Tensor] | None = None
_sagev1_has_tensor_layout = False
_sagev1_scale_param = "scale"


def _is_xpu_xe3p_device(device: torch.device | None = None) -> bool:
    if not current_omni_platform.is_xpu():
        return False
    is_xe3p_fn = getattr(current_omni_platform, "is_xe3p", None)
    if not callable(is_xe3p_fn):
        return False
    device_id = device.index if device is not None and device.type == "xpu" else None
    return bool(is_xe3p_fn(device_id))


if current_omni_platform.is_xpu():
    if _is_xpu_xe3p_device():
        try:
            import deepklox as _deepklox_mod

            if callable(getattr(_deepklox_mod, "sageattn", None)) and hasattr(
                getattr(_deepklox_mod, "_C", None), "sageattn_v2"
            ):
                xpu_deepklox_sageattn = _deepklox_mod.sageattn
        except ImportError:
            xpu_deepklox_sageattn = None
        if xpu_deepklox_sageattn is None:
            logger.warning(
                "XPU SageAttention on Xe3P (DeepKLOX sageattn_v2) is not available. "
                "Install DeepKLOX (https://github.com/intel/DeepKLOX) for Xe3P MXFP8 support."
            )
    else:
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
            if xpu_sageattn is None:
                raise ImportError("auto_round_kernel sagev1 is unavailable")
            _sagev1_params = inspect.signature(xpu_sageattn).parameters
            _sagev1_has_tensor_layout = "tensor_layout" in _sagev1_params
            _sagev1_scale_param = "sm_scale" if "sm_scale" in _sagev1_params else "scale"
        except ImportError:
            xpu_sageattn = None
            _sagev1_has_tensor_layout = False
            _sagev1_scale_param = "scale"
            logger.warning(
                "XPU SageAttention (auto_round_kernel sagev1) is not available. "
                "Install auto-round-lib for XPU sage attention support."
            )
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


def _ensure_canonical_nhd(tensor: torch.Tensor) -> torch.Tensor:
    """Return a tensor with exact canonical NHD strides ``(S*H*D, H*D, D, 1)``.

    For ``B == 1``, sliced views (such as ``valid_kv_length`` prefix slices)
    still report ``is_contiguous() == True`` while retaining their parent
    batch stride; DeepKLOX validates exact packed strides.
    """
    _, seq_len, num_heads, head_dim = tensor.shape
    expected_stride = (seq_len * num_heads * head_dim, num_heads * head_dim, head_dim, 1)
    if tensor.stride() == expected_stride:
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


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

if not hasattr(torch.ops.vllm_omni, "xpu_deepklox_sage_attention"):

    @torch.library.custom_op("vllm_omni::xpu_deepklox_sage_attention", mutates_args=())
    def _xpu_deepklox_sage_attention_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        is_causal: bool,
        sm_scale: float,
        smooth_v: bool,
        qk_rotation: str,
        rotation_seed: int,
    ) -> torch.Tensor:
        # Keep Xe3P architecture checks, MXFP8 quantization, and DeepKLOX C++
        # dispatch outside Dynamo tracing, including under fullgraph=True.
        from deepklox import sageattn as kernel

        q = _ensure_canonical_nhd(query)
        k = _ensure_canonical_nhd(key)
        v = _ensure_canonical_nhd(value)
        output = kernel(
            q,
            k,
            v,
            tensor_layout="NHD",
            is_causal=is_causal,
            sm_scale=sm_scale,
            smooth_k=False,
            precision="mxfp8",
            return_lse=False,
            smooth_v=smooth_v,
            qk_rotation=qk_rotation,
            rotation_seed=rotation_seed,
        )
        return output.contiguous()

    @_xpu_deepklox_sage_attention_op.register_fake
    def _(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        is_causal: bool,
        sm_scale: float,
        smooth_v: bool,
        qk_rotation: str,
        rotation_seed: int,
    ) -> torch.Tensor:
        del key, value, is_causal, sm_scale, smooth_v, qk_rotation, rotation_seed
        return torch.empty(query.shape, dtype=query.dtype, device=query.device)


_xpu_deepklox_sage_attention_op = torch.ops.vllm_omni.xpu_deepklox_sage_attention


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


def _sage_xpu_kernel_variant(query: torch.Tensor) -> str | None:
    # Resolution is eager; never move this architecture query inside forward.
    if query.device.type != "xpu" or not _is_xpu_xe3p_device(query.device):
        return None
    return _XPU_DEEPKLOX_SAGE_V2_KERNEL_VARIANT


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
        self.head_size = head_size
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.dropout = extra_impl_args.get("dropout_p", 0.0)
        # Cache Xe3P detection once at init so forward_xpu stays free of
        # device capability queries under torch.compile(fullgraph=True).
        self._xpu_is_xe3p = _is_xpu_xe3p_device()

        kwargs = dict(backend_kwargs or {})
        qk_rotation = kwargs.pop("sage_qk_rotation", "auto")
        if not isinstance(qk_rotation, str) or qk_rotation.lower() not in _VALID_QK_ROTATIONS:
            raise ValueError(
                f"SAGE_ATTN: unsupported sage_qk_rotation={qk_rotation!r}; use one of {list(_VALID_QK_ROTATIONS)}."
            )
        self.qk_rotation = qk_rotation.lower()
        if self.qk_rotation == "rh128" and head_size > 0 and head_size != 128:
            raise ValueError(f"SAGE_ATTN: qk_rotation='rh128' requires head_size=128, got {head_size}.")

        smooth_v = kwargs.pop("sage_smooth_v", True)
        if not isinstance(smooth_v, bool):
            raise ValueError(f"SAGE_ATTN: sage_smooth_v must be a boolean, got {smooth_v!r}.")
        self.smooth_v = smooth_v

        rotation_seed = kwargs.pop("sage_rotation_seed", 42)
        if isinstance(rotation_seed, bool) or not isinstance(rotation_seed, int):
            raise ValueError(f"SAGE_ATTN: sage_rotation_seed must be an integer, got {rotation_seed!r}.")
        self.rotation_seed = rotation_seed

        if kwargs:
            logger.warning("SageAttentionImpl ignoring backend_kwargs: %s", sorted(kwargs.keys()))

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
        # Only Xe3P DeepKLOX V2 MXFP8 is migrated; Xe2/BMG ARK stays unmigrated.
        kernel_variant = _sage_xpu_kernel_variant(query)
        if kernel_variant != _XPU_DEEPKLOX_SAGE_V2_KERNEL_VARIANT:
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
        result = ExecutionPathResult.unmigrated("SAGE_ATTN", resolved_context, path="sage_dense")
        if xpu_deepklox_sageattn is None:
            return replace(
                result,
                support=CapabilityResult.unsupported(
                    "SAGE_ATTN on Xe3P requires deepklox with SageAttention V2 enabled; "
                    "install it or select another backend."
                ),
            )
        if any(t.ndim != 4 for t in (query, key, value)):
            reason = "Q, K, and V must have rank 4 (batch, sequence, heads, head dimension)."
        elif query.dtype not in _XPU_DEEPKLOX_SAGE_V2_DTYPES:
            reason = "Q, K, and V must be float16 or bfloat16."
        elif query.dtype != key.dtype or query.dtype != value.dtype:
            reason = "Q, K, and V dtypes must match."
        elif query.device != key.device or query.device != value.device:
            reason = "Q, K, and V devices must match."
        elif key.shape != value.shape or query.shape[0] != key.shape[0] or query.shape[-1] != key.shape[-1]:
            reason = "K/V shapes, Q/K batch sizes, and Q/K head dimensions must match."
        elif any(size == 0 for t in (query, key, value) for size in t.shape):
            reason = "Q, K, and V dimensions must be nonzero."
        elif query.shape[-1] not in _XPU_DEEPKLOX_SAGE_V2_HEAD_SIZES:
            reason = f"head dimension must be one of {list(_XPU_DEEPKLOX_SAGE_V2_HEAD_SIZES)}."
        elif key.shape[2] <= 0 or query.shape[2] % key.shape[2] != 0:
            reason = "query heads must be a multiple of KV heads."
        elif self.qk_rotation == "rh128" and query.shape[-1] != 128:
            reason = f"qk_rotation='rh128' requires head_dim=128, got {query.shape[-1]}."
        else:
            reason = None
        if reason is not None:
            return replace(
                result,
                support=CapabilityResult.unsupported(
                    "SAGE_ATTN: " + reason + " Select compatible inputs or another backend."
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
            return replace(
                result,
                support=CapabilityResult.unmigrated(
                    "Only dense FP16/BF16 SageAttention V2 MXFP8 on Xe3P without packed, "
                    "parallel, or outer boundaries is migrated."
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
        if context.platform == "xpu":
            return self._resolve_xpu_execution_path(context, query, key, value, attn_metadata, result)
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

        if self._should_use_xpu_deepklox(query):
            if xpu_deepklox_sageattn is None:
                raise ImportError(
                    "XPU SageAttention on Xe3P requires DeepKLOX (https://github.com/intel/DeepKLOX) "
                    "with SageAttention V2 enabled."
                )
            if query.dtype not in _XPU_DEEPKLOX_SAGE_V2_DTYPES:
                raise ValueError(f"SAGE_ATTN on Xe3P requires float16 or bfloat16 inputs, got {query.dtype}.")
            if key.dtype != query.dtype or value.dtype != query.dtype:
                raise ValueError("SAGE_ATTN on Xe3P requires Q, K, and V to have matching dtypes.")
            if query.shape[-1] not in _XPU_DEEPKLOX_SAGE_V2_HEAD_SIZES:
                raise ValueError(
                    f"SAGE_ATTN on Xe3P supports head sizes {list(_XPU_DEEPKLOX_SAGE_V2_HEAD_SIZES)}, "
                    f"got {query.shape[-1]}."
                )
            if key.shape[2] <= 0 or query.shape[2] % key.shape[2] != 0:
                raise ValueError(
                    "SAGE_ATTN on Xe3P requires query heads to be a multiple of KV heads, "
                    f"got q_heads={query.shape[2]} and kv_heads={key.shape[2]}."
                )
            if self.qk_rotation == "rh128" and query.shape[-1] != 128:
                raise ValueError(f"SAGE_ATTN: qk_rotation='rh128' requires head_dim=128, got {query.shape[-1]}.")
            return _xpu_deepklox_sage_attention_op(
                query,
                key,
                value,
                self.causal,
                self.softmax_scale,
                self.smooth_v,
                self.qk_rotation,
                self.rotation_seed,
            )

        if xpu_sageattn is None:
            raise ImportError("XPU SageAttention requires auto-round-lib. Install with: pip install auto-round-lib")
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

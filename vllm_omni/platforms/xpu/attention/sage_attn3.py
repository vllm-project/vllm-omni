# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""``SAGE_ATTN_3`` on Intel XPU: deepklox SageAttention V3 (Xe3P), with a flash-attention fallback.

``XPUOmniPlatform.get_attn_backend_impl_path`` maps the ``SAGE_ATTN_3`` backend name to
``XPUSageAttention3Backend``; the generic ``SageAttention3Backend`` (CUDA ``sageattn3``) is unchanged.
"""

import atexit
import inspect
import logging
import math
import sys
from dataclasses import replace

import torch
import torch.nn.functional as F
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
)
from vllm_omni.diffusion.attention.capabilities import (
    CapabilityResult,
    ExecutionContext,
    ExecutionPathResult,
    MaskMode,
    PackingMode,
)
from vllm_omni.platforms.xpu import utils as xpu_utils
from vllm_omni.platforms.xpu.attention.precision import forced_blocks, sage_attn_precision

logger = init_logger(__name__)

# SAGE_ATTN_PRECISION (precision.py) picks the kernel: hybrid (default: MXFP4 QK^T + MXFP8 PV), or pure
# (the pure-MXFP4 sageattn_v3, D=128) for mxfp4; and the precision of the forced blocks.
_SAGE_ATTN3_PRECISION = sage_attn_precision()
_SAGE_ATTN3_XPU_KERNEL = _SAGE_ATTN3_PRECISION.sage_attn3_kernel
try:
    if _SAGE_ATTN3_XPU_KERNEL == "pure":
        from deepklox.sageattn_interface import sageattn_v3 as sageattn_v3_hybrid
    else:
        from deepklox.sageattn_interface import sageattn_v3_hybrid
    logger.info("SageAttention3 XPU kernel: %s (SAGE_ATTN_PRECISION)", _SAGE_ATTN3_XPU_KERNEL)
except ImportError:
    sageattn_v3_hybrid = None
    logger.warning(
        "DeepKLOX SageAttention V3 Hybrid is not available on XPU; "
        "SAGE_ATTN_3 will fall back to flash attention. Install `deepklox` "
        "with SageAttention V3 support."
    )


def _pure_takes_short_kv() -> bool:
    """Whether the deepklox pure-MXFP4 ``sageattn_v3`` accepts K/V shorter than Q.

    Newer deepklox builds let the K/V length differ from Q's (K and V must still match each other),
    and say so by giving ``sageattn_v3_prequant_accumulate`` a ``kv_seq_len`` argument. The older pure
    kernel raised "requires identical [B,H,S,D] shapes", so there is no way to mask a padded K/V suffix.
    """
    try:
        from deepklox.sageattn_interface import sageattn_v3_prequant_accumulate
    except ImportError:
        return False
    return "kv_seq_len" in inspect.signature(sageattn_v3_prequant_accumulate).parameters


# Padded packed sequences (MiniMax-H3) hand the backend extra["valid_kv_length"] instead of an attn_mask it
# cannot take, and the backend advertises prefix-KV slicing. Two ways to honour it:
# - hybrid: deepklox builds whose ``sageattn_v3_hybrid`` takes ``valid_kv_len`` mask a K/V suffix in the kernel;
# - pure: the kernel has no mask argument but takes K/V shorter than Q, so the valid prefix is passed instead.
_V3_VALID_KV_IN_KERNEL = (
    sageattn_v3_hybrid is not None and "valid_kv_len" in inspect.signature(sageattn_v3_hybrid).parameters
)
_V3_PURE_SLICED_KV = sageattn_v3_hybrid is not None and _SAGE_ATTN3_XPU_KERNEL == "pure" and _pure_takes_short_kv()
_V3_HYBRID_VALID_KV = _V3_VALID_KV_IN_KERNEL or _V3_PURE_SLICED_KV

_SAGE_ATTN3_FORCE_SDPA_BLOCKS = forced_blocks()
# Fallback/kernel call counters and the non-finite output check: only with debug logging
# (VLLM_LOGGING_LEVEL=DEBUG), reported at exit with logger.debug.
_SAGE_ATTN3_DEBUG = logger.isEnabledFor(logging.DEBUG)
# The non-finite output check syncs the device on every call, so it is a debug-only aid as well.
_SAGE_ATTN3_CHECK_FINITE = _SAGE_ATTN3_DEBUG
# Forced self-attention blocks run at the forced-block precision of SAGE_ATTN_PRECISION: "mxfp8"
# (SageAttention V2 MXFP8) or "bf16" (FLASH_ATTN). Cross-attention and safety fallbacks always
# prefer flash, then SDPA.
_SAGE_ATTN3_FORCED_MXFP8 = _SAGE_ATTN3_PRECISION.forced_blocks == "mxfp8"

if _SAGE_ATTN3_FORCE_SDPA_BLOCKS:
    logger.info(
        "SageAttention3 XPU: transformer blocks %s run at %s (SAGE_ATTN_FORCE_SDPA_BLOCKS)",
        sorted(_SAGE_ATTN3_FORCE_SDPA_BLOCKS),
        "SageAttention V2 MXFP8" if _SAGE_ATTN3_FORCED_MXFP8 else "BF16 flash attention",
    )

_V3_HYBRID_HEAD_SIZE = 128
_V3_HYBRID_BATCH = 1


def _xpu_flash_serves_masks() -> bool:
    """Whether FLASH_ATTN can serve this backend's masked and piecewise calls on XPU.

    The V3 kernel takes no mask, so on XPU SAGE_ATTN_3 names FLASH_ATTN as its mask
    fallback (``get_mask_fallback_backend``) and the Attention layer sends every
    ``attn_mask`` / ``full_attn_spans`` call there: what DIFFUSION_ATTENTION_BACKEND=
    FLASH_ATTN computes for the same layer, piecewise spans and key padding included.
    Not without a flash kernel: the backend then keeps refusing masks.
    """
    try:
        from vllm_omni.diffusion.attention.backends.utils.fa import HAS_FLASH_ATTN
    except ImportError:
        return False
    return bool(HAS_FLASH_ATTN)


_XPU_FLASH_SERVES_MASKS = _xpu_flash_serves_masks()
# Cleared the first time the kernel rejects K/V longer than Q (older deepklox builds
# required identical [B,H,S,D] shapes); cached-prefix calls then go to flash.
_xpu_v3_longer_kv_ok = True

_sage_attn3_call_counts = {
    # Why a call did not reach the V3 kernel.
    "sage": 0,
    "forced_sdpa": 0,
    "cross_sdpa": 0,
    "sdpa_fallback": 0,
    "nonfinite_sdpa": 0,
    # Which reference implementation served those calls. The four keys above keep
    # their historical names -- they answer "which branch declined the kernel", not
    # "what ran" -- so existing log parsers keep working now that the reference path
    # is flash attention rather than torch SDPA.
    "fallback_flash": 0,
    "fallback_sdpa": 0,
    # Appended after the historical keys so positional log parsers keep working:
    # the subset of "sage" calls whose K/V was a cached prefix plus the query's own
    # tokens (seq_kv > seq_q, extra["cached_prefix_kv"]).
    "sage_cached_prefix": 0,
    "fallback_mxfp8": 0,
}


def get_sage_attn3_call_counts() -> dict[str, int]:
    """Snapshot of the SAGE_ATTN_3 XPU dispatch counters."""
    return dict(_sage_attn3_call_counts)


def reset_sage_attn3_call_counts() -> None:
    for key in _sage_attn3_call_counts:
        _sage_attn3_call_counts[key] = 0


def _sage_attn3_record(kind: str) -> None:
    if _SAGE_ATTN3_DEBUG:
        _sage_attn3_call_counts[kind] += 1


def _sage_attn3_report_call_counts() -> None:
    if _SAGE_ATTN3_DEBUG:
        logger.debug(
            "Sage attention V3 call counts: "
            f"sage={_sage_attn3_call_counts['sage']}, "
            f"forced_sdpa={_sage_attn3_call_counts['forced_sdpa']}, "
            f"cross_sdpa={_sage_attn3_call_counts['cross_sdpa']}, "
            f"sdpa_fallback={_sage_attn3_call_counts['sdpa_fallback']}, "
            f"nonfinite_sdpa={_sage_attn3_call_counts['nonfinite_sdpa']}, "
            f"fallback_flash={_sage_attn3_call_counts['fallback_flash']}, "
            f"fallback_sdpa={_sage_attn3_call_counts['fallback_sdpa']}, "
            f"sage_cached_prefix={_sage_attn3_call_counts['sage_cached_prefix']}, "
            f"fallback_mxfp8={_sage_attn3_call_counts['fallback_mxfp8']}"
        )


atexit.register(_sage_attn3_report_call_counts)


def _try_extract_layer_index(prefix: str) -> int | None:
    if not prefix:
        return None
    try:
        from vllm.model_executor.models.utils import extract_layer_index

        return extract_layer_index(prefix)
    except (AssertionError, ValueError, ImportError):
        return None


_xpu_v3_hybrid_available = sageattn_v3_hybrid is not None
_xpu_warned_once: dict[str, bool] = {}


def _xpu_v3_hybrid_kernel_ready() -> bool:
    """Report whether the platform-selected DeepKLOX kernel is available."""
    return _xpu_v3_hybrid_available


def _xpu_warn_once(key: str, message: str) -> None:
    if not _xpu_warned_once.get(key):
        logger.warning(message)
        _xpu_warned_once[key] = True


def _require_deepklox_pure_owner() -> None:
    """Import rule: deep_symm only for ring attention, deepklox everywhere else. Both libraries carry the
    pure-MXFP4 Sage V3 kernel names (SYCL keeps one kernel per name, the library loaded last wins), so in a
    process that has loaded deep_symm a deepklox pure launch would fail with
    UR_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX. Raise a clear error instead; one dict lookup per call."""
    if "deep_symm._C" in sys.modules or "deep_symm_cpp" in sys.modules:
        raise RuntimeError(
            "SAGE_ATTN_3 pure (SAGE_ATTN_PRECISION=mxfp4) outside ring attention in a process that has loaded "
            "deep_symm: deep_symm and deepklox carry the same pure-MXFP4 kernel names and deep_symm, loaded "
            "last, owns them, so the deepklox launch would fail (UR_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX). "
            "Run this layer on the ring, or use SAGE_ATTN_PRECISION=mxfp_hybrid."
        )


def _xpu_v3_hybrid_kernel_call(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, valid_kv_len: int | None = None
) -> torch.Tensor:
    """Run the DeepKLOX Sage V3 kernel (hybrid, or pure for SAGE_ATTN_PRECISION=mxfp4) on NHD BF16 tensors."""
    assert sageattn_v3_hybrid is not None
    if _SAGE_ATTN3_XPU_KERNEL == "pure":
        _require_deepklox_pure_owner()
    if valid_kv_len is None:
        return sageattn_v3_hybrid(query, key, value, tensor_layout="NHD")
    if _V3_PURE_SLICED_KV:
        # No mask argument: attend to the valid K/V prefix only (the masked suffix never takes part in the softmax).
        return sageattn_v3_hybrid(query, key[:, :valid_kv_len], value[:, :valid_kv_len], tensor_layout="NHD")
    return sageattn_v3_hybrid(query, key, value, tensor_layout="NHD", valid_kv_len=valid_kv_len)


def _forced_mxfp8_sageattn(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, sm_scale: float
) -> torch.Tensor:
    """SageAttention V2 MXFP8 (deepklox) on packed NHD BF16 Q/K/V, for the SAGE_ATTN_FORCE_SDPA_BLOCKS blocks."""
    try:
        from deepklox import sageattn
    except ImportError as error:
        raise RuntimeError(
            "SAGE_ATTN_PRECISION forced blocks at mxfp8 require deepklox.sageattn with SageAttention V2 support"
        ) from error
    # Explicit precision/rotation make missing V2 or device support fatal
    # in DeepKLOX, never a silent downgrade to its V1/FP8 path.
    return sageattn(
        query,
        key,
        value,
        tensor_layout="NHD",
        precision="mxfp8",
        is_causal=False,
        sm_scale=sm_scale,
        smooth_k=False,
        smooth_v=True,
        qk_rotation="rh128",
        rotation_seed=42,
        return_lse=False,
    )


if not hasattr(torch.ops.vllm_omni, "sage_attn3_forced_mxfp8"):

    @torch.library.custom_op("vllm_omni::sage_attn3_forced_mxfp8", mutates_args=())
    def _forced_mxfp8_custom_op(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, sm_scale: float
    ) -> torch.Tensor:
        # deepklox's quantization calls .item(); traced inline it breaks the compiled block.
        return _forced_mxfp8_sageattn(query, key, value, sm_scale).contiguous()

    @_forced_mxfp8_custom_op.register_fake
    def _(query, key, value, sm_scale):
        return torch.empty(query.shape, dtype=query.dtype, device=query.device)


def _make_xpu_flash_fallback(**impl_kwargs) -> AttentionImpl | None:
    """Build a FlashAttentionImpl to serve the calls the V3 kernel cannot take.

    Flash attention is preferred over torch SDPA for fallback calls because SDPA is
    much slower at long diffusion sequences and requires layout transposes, while
    FlashAttentionImpl already consumes the NHD layout.

    Delegating to FlashAttentionImpl rather than calling flash_attn_varlen_func here
    keeps one implementation of the varlen plumbing, the attention-mask handling and
    the FP8 K/V path, so the forced blocks compute what DIFFUSION_ATTENTION_BACKEND=
    FLASH_ATTN would have computed for the same layer.

    Returns None when no flash kernel is installed -- in which case the caller keeps
    using torch SDPA.
    """
    try:
        from vllm_omni.diffusion.attention.backends.utils.fa import HAS_FLASH_ATTN

        if not HAS_FLASH_ATTN:
            return None
        from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
    except ImportError as error:
        _xpu_warn_once(
            "flash_import",
            "SageAttention3 XPU could not import the flash-attention fallback "
            f"({error}); non-kernel calls will use torch SDPA instead.",
        )
        return None
    return FlashAttentionImpl(**impl_kwargs)


class XPUSageAttention3Backend(AttentionBackend):
    accept_output_buffer: bool = True
    supports_prefix_kv_slicing: bool = _V3_HYBRID_VALID_KV
    # The Attention layer serves masked / piecewise calls through FLASH_ATTN.
    supports_piecewise_spans: bool = _XPU_FLASH_SERVES_MASKS

    @classmethod
    def get_mask_fallback_backend(cls, attention_spec: object | None = None) -> str | None:
        del attention_spec
        return "FLASH_ATTN" if _XPU_FLASH_SERVES_MASKS else None

    @classmethod
    def supports_attention_mask(cls, attention_spec: object | None = None) -> bool:
        return cls.get_mask_fallback_backend(attention_spec) is not None

    @classmethod
    def resolve_capabilities(cls, context: ExecutionContext) -> ExecutionPathResult:
        return ExecutionPathResult.unmigrated(cls.get_name(), replace(context, kernel_variant=None), path="unverified")

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [_V3_HYBRID_HEAD_SIZE]

    @staticmethod
    def get_name() -> str:
        return "SAGE_ATTN_3"

    @staticmethod
    def get_impl_cls() -> type["XPUSageAttention3Impl"]:
        return XPUSageAttention3Impl


class XPUSageAttention3Impl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        if not xpu_utils.is_xe3p():
            # The XPU SageAttention V3 kernels (deepklox) are Xe3P-only. On Xe2 and older this
            # backend would only ever run its flash fallback, so refuse it up front instead.
            raise ValueError(
                "SAGE_ATTN_3 on Intel XPU needs an Xe3P GPU (deepklox SageAttention V3); this device is "
                "not Xe3P. Select FLASH_ATTN, TORCH_SDPA or SAGE_ATTN (auto-round-lib) instead."
            )
        self.causal = causal
        self.head_size = head_size
        self.softmax_scale = softmax_scale
        self.dropout = extra_impl_args.get("dropout_p", 0.0)
        self.role = extra_impl_args.get("role", "self")
        expected_scale = head_size**-0.5
        if not math.isclose(softmax_scale, expected_scale, rel_tol=1e-6):
            raise ValueError(
                "SAGE_ATTN_3 does not expose a custom softmax scale; "
                f"expected {expected_scale} for head_size={head_size}, got {softmax_scale}."
            )
        self.layer_idx = _try_extract_layer_index(prefix)
        # A bool, not layer_idx, reaches forward: Dynamo would otherwise specialize every block on its index.
        self._forced_layer = self.layer_idx is not None and self.layer_idx in _SAGE_ATTN3_FORCE_SDPA_BLOCKS
        # Reference path for every call the V3 kernel declines. None => torch SDPA.
        self._flash_fallback = _make_xpu_flash_fallback(
            num_heads=num_heads,
            head_size=head_size,
            softmax_scale=softmax_scale,
            causal=causal,
            num_kv_heads=num_kv_heads,
            prefix=prefix,
            **extra_impl_args,
        )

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
            kernel_variant=None,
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
        # The XPU kernel path is not migrated to capability planning yet.
        return result

    def _validate_mxfp8_inputs(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
    ) -> None:
        contract = "SAGE_ATTN_PRECISION forced-block mxfp8"
        tensors = (query, key, value)
        if any(t.ndim != 4 for t in tensors):
            raise ValueError(f"{contract} requires rank-4 NHD Q/K/V")
        if any(t.device.type != "xpu" for t in tensors) or not (query.device == key.device == value.device):
            raise ValueError(f"{contract} requires Q/K/V on the same XPU device")
        if any(t.dtype != torch.bfloat16 for t in tensors):
            raise ValueError(f"{contract} requires BF16 Q/K/V; no implicit dtype conversion")
        if not (query.shape == key.shape == value.shape):
            raise ValueError(f"{contract} requires identical Q/K/V shapes (no GQA/MQA)")
        batch, seq, heads, dim = query.shape
        if batch != 1 or heads <= 0 or dim != 128:
            raise ValueError(f"{contract} requires B=1, H>0 and D=128")
        if seq <= 0:
            raise ValueError(f"{contract} requires a positive sequence length, got S={seq}")
        # V2 carries its sequence/batch pitches as int.
        if seq * heads * dim > 2**31 - 1:
            raise ValueError(f"{contract} exceeds the V2 signed 32-bit stride range")
        if self.causal or self.dropout:
            raise ValueError(f"{contract} requires non-causal attention and dropout_p=0")
        # __init__ already requires softmax_scale == head_size**-0.5, so the standard scale 1/sqrt(D)
        # follows from D == head_size. An int check: under torch.compile a float math.isclose on
        # self.softmax_scale is traced symbolically and graph-breaks the compiled block.
        if dim != self.head_size:
            raise ValueError(f"{contract} requires the standard softmax scale 1/sqrt(D)")
        if attn_metadata is not None:
            unsupported_fields = (
                "attn_mask",
                "joint_attn_mask",
                "joint_query",
                "joint_key",
                "joint_value",
                "full_attn_spans",
                "query_ranges",
                "packed_padding",
            )
            unsupported_extra = ("valid_kv_length", "cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k")
            if any(getattr(attn_metadata, name) is not None for name in unsupported_fields) or any(
                attn_metadata.extra.get(name) is not None for name in unsupported_extra
            ):
                raise ValueError(f"{contract} does not support masks, packed/varlen attention or valid K/V prefixes")

    def forward_xpu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        global _xpu_v3_hybrid_available, _xpu_v3_longer_kv_ok

        forced_mxfp8 = (
            _SAGE_ATTN3_FORCED_MXFP8
            and self.role == "self"
            and self._forced_layer
            and (query.ndim != 4 or key.ndim != 4 or query.shape[1] == key.shape[1])
        )
        if forced_mxfp8:
            # Validate the original tensors before the historical V3 BF16 conversion.
            self._validate_mxfp8_inputs(query, key, value, attn_metadata)

        orig_dtype = query.dtype
        batch, seq_q, heads_q, head_dim = query.shape
        heads_kv = key.shape[2]
        seq_kv = key.shape[1]

        if orig_dtype != torch.bfloat16:
            query = query.to(torch.bfloat16)
            key = key.to(torch.bfloat16)
            value = value.to(torch.bfloat16)

        valid_kv_len = None
        if attn_metadata is not None and attn_metadata.extra.get("valid_kv_length") is not None:
            valid_kv_len = int(attn_metadata.extra["valid_kv_length"])
            if not 0 < valid_kv_len <= seq_kv:
                raise ValueError(
                    f"attn_metadata.extra['valid_kv_length']={valid_kv_len} is outside 0 < valid_kv_length <= {seq_kv}"
                )
            if valid_kv_len == seq_kv:
                valid_kv_len = None

        def sdpa_fallback() -> torch.Tensor:
            query_hnd = query.transpose(1, 2).contiguous()
            kv_end = seq_kv if valid_kv_len is None else valid_kv_len
            key_hnd = key[:, :kv_end].transpose(1, 2).contiguous()
            value_hnd = value[:, :kv_end].transpose(1, 2).contiguous()
            output = F.scaled_dot_product_attention(
                query_hnd,
                key_hnd,
                value_hnd,
                is_causal=self.causal,
                dropout_p=self.dropout,
                scale=self.softmax_scale,
                enable_gqa=heads_q != heads_kv,
            )
            return output.transpose(1, 2).contiguous().to(orig_dtype)

        def fallback(kind: str) -> torch.Tensor:
            """Serve a call the V3 kernel declined, preferring flash attention.

            ``kind`` records *why* the kernel was skipped; the fallback_flash /
            fallback_sdpa counters record which implementation actually ran, so a log
            still distinguishes "SDPA because that is the only thing installed" from
            "flash, as intended".
            """
            _sage_attn3_record(kind)
            # dropout_p is 0 for every diffusion self-attention here; the varlen flash
            # path takes no dropout argument, so honour a nonzero value via SDPA
            # rather than silently discarding it.
            if self._flash_fallback is not None and not self.dropout:
                try:
                    output = self._flash_fallback.forward_xpu(query, key, value, attn_metadata)
                    _sage_attn3_record("fallback_flash")
                    return output.to(orig_dtype)
                except (ImportError, RuntimeError, ValueError) as error:
                    # A capability or shape rejection is a property of this layer, not
                    # of this call, so stop retrying instead of paying the exception
                    # once per block per step.
                    self._flash_fallback = None
                    _xpu_warn_once(
                        "flash_fallback",
                        "SageAttention3 XPU flash-attention fallback failed "
                        f"({type(error).__name__}: {error}); using torch SDPA instead.",
                    )
            _sage_attn3_record("fallback_sdpa")
            return sdpa_fallback()

        if attn_metadata is not None and (
            attn_metadata.attn_mask is not None or attn_metadata.full_attn_spans is not None
        ):
            # The kernel takes no mask; the Attention layer sends these calls to the
            # backend's mask fallback (get_mask_fallback_backend), so reaching here means
            # it was bypassed. Refuse rather than silently drop the mask.
            raise ValueError(
                "SAGE_ATTN_3 does not take attn_mask / full_attn_spans itself; on XPU the Attention layer "
                "serves them through FLASH_ATTN. Select a mask-capable backend."
            )

        # Self-attention over a cached prefix (Qwen-Image-2.1 decode: K/V = [cached prefix,
        # target], Q = target) is full attention the kernel can take with K/V longer than Q.
        # Opt-in through extra["cached_prefix_kv"]; any other seq_q != seq_kv call (text
        # cross-attention) keeps the flash path.
        cached_prefix = (
            attn_metadata is not None
            and bool(attn_metadata.extra.get("cached_prefix_kv"))
            and seq_kv > seq_q
            and _xpu_v3_longer_kv_ok
        )
        if (seq_q != seq_kv and not cached_prefix) or (_SAGE_ATTN3_FORCED_MXFP8 and self.role != "self"):
            return fallback("cross_sdpa")

        if self._forced_layer:
            if forced_mxfp8:
                expected = (seq_q * heads_q * head_dim, heads_q * head_dim, head_dim, 1)
                # contiguous() may retain noncanonical singleton strides.
                packed_query, packed_key, packed_value = (
                    tensor if tensor.stride() == expected else tensor.clone(memory_format=torch.contiguous_format)
                    for tensor in (query, key, value)
                )
                # An opaque custom op, so torch.compile neither traces nor graph-breaks on the kernel call.
                output = torch.ops.vllm_omni.sage_attn3_forced_mxfp8(
                    packed_query, packed_key, packed_value, float(self.softmax_scale)
                )
                if _SAGE_ATTN3_CHECK_FINITE and not torch.isfinite(output).all():
                    return fallback("nonfinite_sdpa")
                _sage_attn3_record("forced_sdpa")
                _sage_attn3_record("fallback_mxfp8")
                return output
            return fallback("forced_sdpa")

        if batch != _V3_HYBRID_BATCH or heads_q != heads_kv or head_dim != _V3_HYBRID_HEAD_SIZE or self.causal:
            _xpu_warn_once(
                "contract",
                "SageAttention3 XPU kernel requires batch=1, Hq==Hkv, "
                f"head_dim={_V3_HYBRID_HEAD_SIZE} and non-causal attention; "
                "falling back to flash attention.",
            )
            return fallback("sdpa_fallback")

        if not _xpu_v3_hybrid_kernel_ready():
            _xpu_warn_once(
                "missing",
                "SageAttention3 XPU kernel (deepklox) is not importable; "
                "install deepklox with the Sage V3 Hybrid kernel enabled. "
                "Falling back to flash attention.",
            )
            return fallback("sdpa_fallback")

        try:
            output = _xpu_v3_hybrid_kernel_call(query, key, value, valid_kv_len)
        except RuntimeError as error:
            if xpu_utils.is_deepklox_unsupported_device_error(error):
                _xpu_v3_hybrid_available = False
                _xpu_warn_once(
                    "unsupported",
                    "DeepKLOX Sage V3 Hybrid is not supported on this device; falling back to flash attention.",
                )
                return fallback("sdpa_fallback")
            raise
        except ValueError as error:
            if not cached_prefix:
                raise
            # Older deepklox builds require identical Q/K/V shapes; stop offering them K/V longer than Q.
            _xpu_v3_longer_kv_ok = False
            _xpu_warn_once(
                "longer_kv",
                f"SageAttention3 XPU kernel rejected K/V longer than Q ({error}); "
                "cached-prefix attention falls back to flash attention.",
            )
            return fallback("cross_sdpa")

        if _SAGE_ATTN3_CHECK_FINITE and not torch.isfinite(output).all():
            _xpu_warn_once(
                "nonfinite",
                "SageAttention3 XPU kernel produced non-finite output; re-running with flash attention for this call.",
            )
            return fallback("nonfinite_sdpa")

        _sage_attn3_record("sage")
        if cached_prefix:
            _sage_attn3_record("sage_cached_prefix")
        return output.to(orig_dtype)

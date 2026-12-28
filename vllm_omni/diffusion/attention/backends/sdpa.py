# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import nullcontext
from typing import Literal

import torch
import vllm.envs as envs
from torch.nn.attention import SDPBackend, sdpa_kernel
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    BlockSparseAdapter,
)
from vllm_omni.diffusion.attention.backends.utils.attn_runtime_selector import can_sdpa_use_fused_gqa
from vllm_omni.diffusion.attention.capabilities import (
    CapabilityResult,
    CompilationMode,
    ExecutionContext,
    ExecutionPathResult,
    PackingMode,
    ParallelStrategy,
)
from vllm_omni.diffusion.attention.contracts import MethodCapabilities
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)


SDPAMaskMode = Literal["broadcast_k", "full_qk"]


def _sdpa_preserves_float_bias(query: torch.Tensor, attention_mask: torch.Tensor | None) -> bool:
    # Some fused kernels advertise support but reject FP32 additive bias
    # with low-precision Q. Preserve bias precision in the math kernel.
    return attention_mask is not None and attention_mask.is_floating_point() and attention_mask.dtype != query.dtype


def _sdpa_uses_expanded_kv(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    causal: bool,
) -> bool:
    """Match the forward path's fused-GQA decision on SDPA-layout tensors."""
    return query.shape[1] != key.shape[1] and (
        _sdpa_preserves_float_bias(query, attention_mask)
        or not can_sdpa_use_fused_gqa(query, key, value, attention_mask, causal)
    )


def _sdpa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    causal: bool,
    scale: float,
) -> torch.Tensor:
    # SDPA requires a concrete bool, not a symbolic head-count comparison.
    enable_gqa = False
    if query.shape[1] != key.shape[1]:
        enable_gqa = True
        if _sdpa_uses_expanded_kv(query, key, value, attention_mask, causal):
            if query.shape[1] % key.shape[1] != 0:
                raise ValueError(
                    "GQA requires query heads to be a multiple of KV heads, "
                    f"got q_heads={query.shape[1]} and kv_heads={key.shape[1]}."
                )
            repeat_num = query.shape[1] // key.shape[1]
            key = key.repeat_interleave(repeat_num, dim=1)
            value = value.repeat_interleave(repeat_num, dim=1)
            enable_gqa = False
            if not torch.compiler.is_compiling():
                logger.debug("SDPA is expanding K/V heads for the selected GQA execution path.")
    with sdpa_kernel(SDPBackend.MATH) if _sdpa_preserves_float_bias(query, attention_mask) else nullcontext():
        return torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )


def _packed_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    valid: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """Attend all requests in one FlashAttention call, each over its own tokens.

    With ``num_splits=1``, a request gets the same bits whatever else is in the batch.
    The valid tokens of all requests are packed to the front, and ``ends`` marks where
    each request stops. The outputs of padded tokens are zero.
    """
    from torch.nn.attention.varlen import varlen_attn

    batch, length, heads, dim = query.shape
    query, key, value = (tensor.reshape(-1, heads, dim) for tensor in (query, key, value))
    if valid is None:
        valid = torch.ones(batch, length, dtype=torch.bool, device=query.device)
    ends = torch.nn.functional.pad(valid.sum(1).cumsum(0), (1, 0)).int()
    valid = valid.flatten()
    position = torch.where(valid, valid.cumsum(0) - 1, ends[-1] + (~valid).cumsum(0) - 1)
    query, key, value = (torch.empty_like(tensor).index_copy(0, position, tensor) for tensor in (query, key, value))
    output = varlen_attn(query, key, value, ends, ends, length, length, scale=scale, num_splits=1)
    output = output.index_select(0, position).masked_fill(~valid[:, None, None], 0)
    return output.view(batch, length, heads, dim)


if not hasattr(torch.ops.vllm_omni, "sdpa_gqa_attention"):

    @torch.library.custom_op("vllm_omni::sdpa_gqa_attention", mutates_args=())
    def _sdpa_gqa_attention_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        causal: bool,
        scale: float,
    ) -> torch.Tensor:
        # Keep SDPAParams and runtime kernel selection opaque to Dynamo.
        # Return contiguous BSHD so fake strides match and flattening heads is a view.
        return _sdpa_attention(query, key, value, attention_mask, causal, scale).permute(0, 2, 1, 3).contiguous()

    @_sdpa_gqa_attention_op.register_fake
    def _sdpa_gqa_attention_fake(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        causal: bool,
        scale: float,
    ) -> torch.Tensor:
        return query.new_empty((query.shape[0], query.shape[2], query.shape[1], value.shape[-1]))


_sdpa_gqa_attention_op = torch.ops.vllm_omni.sdpa_gqa_attention


def _cast_sdpa_autocast_input(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    # Mirror SDPA's lower-precision autocast inputs, preserving bool/double masks.
    if tensor.dtype in (torch.float16, torch.bfloat16, torch.float32):
        return tensor.to(dtype=dtype)
    return tensor


def _maybe_reshape_attn_mask(
    query: torch.Tensor,
    key: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    mask_mode: SDPAMaskMode = "broadcast_k",
):
    """
    Reshape Attention Mask
    2D [batch_size, seq_len_k] ->
      - broadcast_k: [batch_size, 1, 1, seq_len_k]
      - full_qk: [batch_size, 1, seq_len_q, seq_len_k]
    """
    # Reshape Attention Mask
    # 2D [batch_size, seq_len_k] mask only.
    if (
        attn_mask is not None
        and attn_mask.ndim == 2
        and attn_mask.shape[0] == query.shape[0]
        and attn_mask.shape[1] == key.shape[1]
    ):
        B, Sq, Skv = attn_mask.shape[0], query.shape[1], key.shape[1]
        attn_mask = attn_mask.to(torch.bool)
        if mask_mode == "full_qk":
            # NPU path requires explicit [B, 1, Q, K] mask layout.
            attn_mask = attn_mask.unsqueeze(1).expand(B, Sq, Skv).unsqueeze(1).contiguous()
        elif mask_mode == "broadcast_k":
            # CUDA-like backends prefer [B, 1, 1, K] and rely on SDPA broadcast.
            attn_mask = attn_mask.unsqueeze(1).unsqueeze(2)
        else:
            raise ValueError(f"Unsupported SDPA mask mode: {mask_mode}")
    return attn_mask


class SDPABackend(AttentionBackend):
    strategy_capabilities = MethodCapabilities(local_execution=True)

    accept_output_buffer: bool = True

    @classmethod
    def get_block_sparse_adapter(cls) -> type[BlockSparseAdapter] | None:
        if not current_omni_platform.is_xpu():
            return None
        from vllm_omni.diffusion.attention.backends.xpu_block_sparse import XPUBlockSparseSDPAAdapter

        return XPUBlockSparseSDPAAdapter

    @classmethod
    def resolve_capabilities(cls, context: ExecutionContext) -> ExecutionPathResult:
        return ExecutionPathResult.unmigrated(cls.get_name(), context, path="runtime_gqa_dependent")

    @classmethod
    def supports_packed_mask_free(cls) -> bool:
        return current_omni_platform.is_npu()

    @classmethod
    def supports_attention_mask(cls, attention_spec: object | None = None) -> bool:
        del attention_spec
        return True

    @classmethod
    def supports_dense_4d_mask(cls, attention_spec: object | None = None) -> bool:
        del attention_spec
        return True

    @classmethod
    def supports_cross_kv_mask(cls, attention_spec: object | None = None) -> bool:
        del attention_spec
        return True

    @classmethod
    def supports_cross_head_geometry(cls, q_heads: int, kv_heads: int) -> bool:
        return kv_heads > 0 and q_heads % kv_heads == 0

    @classmethod
    def supports_cross_pair_mask(cls, attention_spec: object | None = None) -> bool:
        del attention_spec
        return True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [x for x in range(1024)]  # todo

    @staticmethod
    def get_name() -> str:
        return "SDPA"

    @staticmethod
    def get_impl_cls() -> type["SDPAImpl"]:
        return SDPAImpl


class SDPAImpl(AttentionImpl):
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
        self._packs_requests = (
            envs.VLLM_BATCH_INVARIANT and torch.version.hip is None and current_omni_platform.has_device_capability(80)
        )
        if backend_kwargs:
            logger.warning("SDPAImpl ignoring backend_kwargs: %s", list(backend_kwargs.keys()))

    def resolve_execution_path(
        self,
        context: ExecutionContext,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
    ) -> ExecutionPathResult:
        unverified = ExecutionPathResult.unmigrated("SDPA", context, path="sdpa_unverified")
        if (
            context.platform != "cuda"
            or envs.VLLM_BATCH_INVARIANT
            or not query.is_cuda
            or torch.is_autocast_enabled("cuda")
            or self.causal
            or context.parallel_strategy is not ParallelStrategy.NONE
            or context.outer_boundaries
            or context.piecewise
            or context.paged_kv
            or context.packing_mode is not PackingMode.NONE
            or context.kv_cache_dtype is not None
        ):
            return unverified

        extra = attn_metadata.extra if attn_metadata is not None else {}
        if (
            extra.get("kv_cache_dtype") is not None
            or any(key in extra for key in ("cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k"))
            or (
                attn_metadata is not None
                and (attn_metadata.packed_padding is not None or attn_metadata.full_attn_spans is not None)
            )
        ):
            return unverified
        if (
            any(tensor.ndim != 4 for tensor in (query, key, value))
            or query.dtype not in (torch.bfloat16, torch.float16)
            or query.dtype != key.dtype
            or query.dtype != value.dtype
            or query.device != key.device
            or query.device != value.device
            or query.shape[0] != key.shape[0]
            or query.shape[0] != value.shape[0]
            or query.shape[1] == 0
            or key.shape[1] != value.shape[1]
            or query.shape[2] == 0
            or key.shape[2] == 0
            or key.shape[2] != value.shape[2]
            or query.shape[3] != key.shape[3]
            or query.shape[3] != value.shape[3]
        ):
            return unverified

        mask = attn_metadata.attn_mask if attn_metadata is not None else None
        if mask is not None and (
            extra.get("attention_mask_mode") != "padding"
            or mask.ndim != 2
            or mask.shape != (query.shape[0], key.shape[1])
            or mask.dtype is not torch.bool
            or mask.device != query.device
            or mask.layout is not torch.strided
        ):
            return unverified

        q_heads = query.shape[2]
        kv_heads = key.shape[2]
        if q_heads % kv_heads:
            return ExecutionPathResult(
                backend="SDPA",
                path="sdpa_invalid_gqa",
                support=CapabilityResult.unsupported(
                    f"GQA requires query heads to be a multiple of KV heads, got q_heads={q_heads} "
                    f"and kv_heads={kv_heads}."
                ),
                compilation_mode=CompilationMode.EAGER_ONLY,
                platform=context.platform,
                kernel_variant=None,
                parallel_strategy=context.parallel_strategy,
            )

        attention_mask = _maybe_reshape_attn_mask(query, key, mask)
        sdpa_query, sdpa_key, sdpa_value = (tensor.permute(0, 2, 1, 3) for tensor in (query, key, value))
        if q_heads == kv_heads:
            path = "sdpa_equal_heads"
        elif _sdpa_uses_expanded_kv(sdpa_query, sdpa_key, sdpa_value, attention_mask, self.causal):
            path = "sdpa_expanded_kv"
        else:
            path = "sdpa_native_gqa"
        compilation_mode = CompilationMode.TRACEABLE if q_heads == kv_heads else CompilationMode.CUSTOM_OP
        if any(tensor.requires_grad for tensor in (query, key, value)):
            # Only inference compilation is verified; the custom op has no backward.
            compilation_mode = CompilationMode.EAGER_ONLY
        return ExecutionPathResult(
            backend="SDPA",
            path=path,
            support=CapabilityResult.supported(),
            compilation_mode=compilation_mode,
            platform=context.platform,
            kernel_variant=None,
            parallel_strategy=context.parallel_strategy,
        )

    def _forward_impl(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
        mask_mode: SDPAMaskMode = "broadcast_k",
        use_gqa_custom_op: bool = False,
    ) -> torch.Tensor:
        # Normalize mask before permuting q/k/v.
        # _maybe_reshape_attn_mask expects sequence length on dim=1.
        attention_mask = None
        if attn_metadata:
            attention_mask = _maybe_reshape_attn_mask(query, key, attn_metadata.attn_mask, mask_mode=mask_mode)

        use_packed_flash = (
            self._packs_requests
            and query.is_cuda
            and query.dtype in (torch.bfloat16, torch.float16)
            and query.shape == key.shape == value.shape
            and query.shape[-1] % 8 == 0
            and not self.causal
            and (
                attention_mask is None
                or (
                    attn_metadata is not None
                    and attn_metadata.extra.get("attention_mask_mode") == "padding"
                    and not attn_metadata.cross_kv_rows_validated
                    and attention_mask.dtype == torch.bool
                    and attention_mask.shape == (query.shape[0], 1, 1, query.shape[1])
                )
            )
        )
        if use_packed_flash:
            valid = None if attention_mask is None else attention_mask.flatten(1)
            return _packed_flash_attention(query, key, value, valid, self.softmax_scale)
        query, key, value = (x.permute(0, 2, 1, 3) for x in (query, key, value))
        if (
            use_gqa_custom_op
            and torch.compiler.is_compiling()
            and query.is_cuda
            and query.shape[1] != key.shape[1]
            and not any(tensor.requires_grad for tensor in (query, key, value))
            and (attention_mask is None or not attention_mask.requires_grad)
        ):
            # A compiled custom op does not inherit SDPA's autocast policy.
            # Cast before the boundary so real and fake outputs agree on dtype.
            if torch.is_autocast_enabled("cuda"):
                dtype = torch.get_autocast_dtype("cuda")
                query, key, value = (_cast_sdpa_autocast_input(tensor, dtype) for tensor in (query, key, value))
                if attention_mask is not None:
                    attention_mask = _cast_sdpa_autocast_input(attention_mask, dtype)
            return _sdpa_gqa_attention_op(query, key, value, attention_mask, self.causal, self.softmax_scale)
        output = _sdpa_attention(query, key, value, attention_mask, self.causal, self.softmax_scale)
        return output.permute(0, 2, 1, 3)

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        return self._forward_impl(query, key, value, attn_metadata, mask_mode="broadcast_k", use_gqa_custom_op=True)

    def forward_xpu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        return self._forward_impl(query, key, value, attn_metadata, mask_mode="broadcast_k")

    def forward_hip(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        return self._forward_impl(query, key, value, attn_metadata, mask_mode="broadcast_k")

    def forward_oot(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        # Out-of-tree platforms share the generic path and mask semantics of
        # forward_xpu and forward_hip.
        return self._forward_impl(query, key, value, attn_metadata, mask_mode="broadcast_k")

    def forward_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if attn_metadata is not None and attn_metadata.packed_padding is not None:
            if self.causal or attn_metadata.attn_mask is not None:
                raise ValueError("NPU SDPA packed padding requires non-causal attention without an explicit mask")
            # The producer guarantees the [real, pad] layout; slice the padding
            # off K/V instead of materializing the Q x K mask.
            length = attn_metadata.packed_padding.kv_length
            return self._forward_impl(query, key[:, :length], value[:, :length])
        return self._forward_impl(query, key, value, attn_metadata, mask_mode="full_qk")

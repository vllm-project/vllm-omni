# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from functools import cache
from importlib.metadata import version

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    BlockSparseAdapter,
)
from vllm_omni.diffusion.attention.backends.sdpa import _maybe_reshape_attn_mask
from vllm_omni.diffusion.attention.backends.utils.piecewise_attn import piecewise_attn
from vllm_omni.diffusion.attention.block_selection.abstract import BlockSelection
from vllm_omni.diffusion.attention.capabilities import CompilationMode
from vllm_omni.diffusion.attention.contracts import MethodCapabilities

if not hasattr(torch.ops.vllm_omni, "cudnn_selected_attention"):

    @torch.library.custom_op("vllm_omni::cudnn_selected_attention", mutates_args=())
    def _cudnn_selected_attention_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        indices: torch.Tensor,
        counts: torch.Tensor,
        scale: float,
        block_size: int,
    ) -> torch.Tensor:
        return CuDNNSparseAdapter._run(query, key, value, indices, counts, scale, block_size)

    @_cudnn_selected_attention_op.register_fake
    def _cudnn_selected_attention_fake(query, key, value, indices, counts, scale, block_size):
        return query.new_empty((*query.shape[:-1], value.shape[-1]))


_cudnn_selected_attention_op = torch.ops.vllm_omni.cudnn_selected_attention


class CuDNNSparseAdapter(BlockSparseAdapter):
    """Execute selected keys through the cuDNN frontend's CuTe DSL BSA API.

    Keep native head mapping and per-query-head routes, including under GQA.
    Only dependency callables are cached; metadata and workspaces belong to
    each invocation. Installed-provider checks decide device/shape support.
    """

    provider = "CUDNN_ATTN"
    kernel_variant = "cudnn_bsa"
    compilation_mode = CompilationMode.CUSTOM_OP

    @staticmethod
    @cache
    def _load_api():
        from cudnn.torch import block_sparse_attention_forward

        return block_sparse_attention_forward, version("nvidia-cudnn-frontend")

    @staticmethod
    def validate_selection(implementation: str, head_size: int) -> None:
        if implementation != "auto":
            raise ValueError("cuDNN BSA has no kernel-ID selection interface; use implementation='auto'")

    @staticmethod
    def _validate_block_size(block_size: tuple[int, int]) -> None:
        if block_size[0] != block_size[1]:
            raise ValueError("cuDNN BSA takes one block size; unequal Q/KV blocks require a different provider API")

    def prepare(
        self,
        implementation: str,
        head_size: int,
        num_heads: int,
        num_kv_heads: int,
        device: torch.device,
        block_size: tuple[int, int],
    ) -> None:
        self.validate_selection(implementation, head_size)
        self._validate_block_size(block_size)
        if device.type != "cuda":
            raise ValueError("cuDNN BSA requires CUDA")
        _, self.dependency_version = self._load_api()

    @classmethod
    def _run(cls, query, key, value, indices, counts, scale, block_size):
        forward, _ = cls._load_api()
        key_length = key.shape[1]
        blocks = (key_length + block_size - 1) // block_size
        block_sizes = (key_length - torch.arange(blocks, device=key.device, dtype=torch.int32) * block_size).clamp(
            max=block_size
        )
        query, key, value = (t.contiguous() if t.stride(-1) != 1 else t for t in (query, key, value))
        result = forward(
            query,
            key,
            value,
            indices,
            block_sparse_num=indices.shape[-1],
            block_sizes=block_sizes,
            q2k_block_nums=counts,
            sparse_block_size=block_size,
            allow_empty_block_nums=False,
            softmax_scale=scale,
            pack_gqa=False,
            layout="bshd",
            kv_splits=1,
        )
        return result["o_tensor"].contiguous()

    def execute(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        selection: BlockSelection,
        scale: float,
        block_size: tuple[int, int],
    ) -> torch.Tensor:
        self._validate_block_size(block_size)
        return _cudnn_selected_attention_op(
            query, key, value, selection.indices, selection.counts, scale, block_size[0]
        )


class CuDNNAttentionBackend(AttentionBackend):
    strategy_capabilities = MethodCapabilities(local_execution=True)

    accept_output_buffer: bool = True
    supports_prefix_kv_slicing: bool = True
    supports_piecewise_spans: bool = True

    @classmethod
    def get_block_sparse_adapter(cls) -> type[CuDNNSparseAdapter]:
        return CuDNNSparseAdapter

    # cuDNN 9.5+ FMHA on Blackwell: head_dim divisible by 8 and at most 256
    # for BF16/FP16. Used by automatic platform selection; explicit CUDNN_ATTN
    # raises when the configured head size is outside this set.
    _MAX_HEAD_SIZE = 256
    _HEAD_SIZE_MULTIPLE = 8

    @classmethod
    def supports_attention_mask(cls, attention_spec: object | None = None) -> bool:
        del attention_spec
        return True

    @classmethod
    def supports_dense_4d_mask(cls, attention_spec: object | None = None) -> bool:
        # The dense path forwards attn_mask to scaled_dot_product_cudnn_attention,
        # which accepts [B, 1, Q, KV] Boolean masks.
        del attention_spec
        return True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return list(
            range(
                CuDNNAttentionBackend._HEAD_SIZE_MULTIPLE,
                CuDNNAttentionBackend._MAX_HEAD_SIZE + 1,
                CuDNNAttentionBackend._HEAD_SIZE_MULTIPLE,
            )
        )

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return 0 < head_size <= cls._MAX_HEAD_SIZE and head_size % cls._HEAD_SIZE_MULTIPLE == 0

    @staticmethod
    def get_name() -> str:
        return "CUDNN_ATTN"

    @staticmethod
    def get_impl_cls() -> type["CuDNNAttentionImpl"]:
        return CuDNNAttentionImpl


class CuDNNAttentionImpl(AttentionImpl):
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
        self.causal = causal
        self.softmax_scale = softmax_scale
        # Set when AttentionConfig (or --diffusion-attention-backend) selected
        # CUDNN_ATTN. The kv_seq_len=1 MATH path is automatic-only.
        self.backend_explicit = bool(extra_impl_args.get("backend_explicit", False))

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if (
            attn_metadata is not None
            and attn_metadata.full_attn_spans is not None
            and (attn_metadata.attn_mask is None or attn_metadata.attn_mask.ndim != 4)
        ):
            if attn_metadata.attn_mask is not None or "valid_kv_length" in attn_metadata.extra:
                raise ValueError("Piecewise cuDNN attention cannot combine spans with a padding mask.")
            return piecewise_attn(
                query,
                key,
                value,
                attn_metadata.full_attn_spans,
                self.softmax_scale,
                self._piecewise_attention,
                query_ranges=attn_metadata.query_ranges,
            )

        attention_mask = None
        if attn_metadata:
            valid_kv_length = attn_metadata.extra.get("valid_kv_length")
            if attn_metadata.attn_mask is None and isinstance(valid_kv_length, int):
                if not 0 < valid_kv_length <= key.shape[1]:
                    raise ValueError(
                        "valid_kv_length must be within the K/V sequence, "
                        f"got {valid_kv_length} for length {key.shape[1]}"
                    )
                # A contiguous valid prefix is mathematically equivalent to a
                # broadcast key-padding mask. Slicing K/V keeps Q/output in the
                # checkpoint's aligned layout while letting cuDNN select its
                # much faster mask-free FMHA plan.
                key = key[:, :valid_kv_length]
                value = value[:, :valid_kv_length]
            else:
                attention_mask = _maybe_reshape_attn_mask(
                    query,
                    key,
                    attn_metadata.attn_mask,
                    mask_mode="broadcast_k",
                )

        return self._attention(query, key, value, attention_mask, self.causal, self.softmax_scale)

    def _piecewise_attention(self, query, key, value, *, causal, softmax_scale):
        mask = None
        if causal:
            # SDPA's causal flag aligns at the top left. Text segments need
            # bottom-right alignment so every query can also see its prefix.
            q_len, kv_len = query.shape[1], key.shape[1]
            mask = torch.ones(q_len, kv_len, dtype=torch.bool, device=query.device).tril(kv_len - q_len)
            mask = mask[None, None]
        return self._attention(query, key, value, mask, False, softmax_scale)

    def _attention(self, query, key, value, attention_mask, causal, softmax_scale):
        enable_gqa = query.shape[2] != key.shape[2]
        kv_seq_len = key.shape[1]
        query, key, value = (x.permute(0, 2, 1, 3) for x in (query, key, value))

        # Pin one backend only. A priority list like [CUDNN, FLASH, MATH] hits a
        # PyTorch SDPA dispatch quirk: when FLASH rejects a non-None attn_mask,
        # cuDNN gets runtime-disabled in the same call and the dispatcher falls
        # through to MATH even though cuDNN alone handles the mask fine
        # (~11 ms vs ~215 ms for MATH on sm_120 HV-1.5 shapes).
        # Explicit CUDNN_ATTN must not silently substitute MATH/EFFICIENT.
        #
        # Automatic-only: cuDNN FMHA rejects KV sequence length 1
        # ("cudnn SDPA does not support key/value sequence length 1"). Dummy
        # warmup and some I2V layers (e.g. LTX-2) hit this when CUDNN_ATTN is
        # the platform default. MATH is the only kernel that can run that shape.
        # An explicit CUDNN_ATTN request raises instead of silently switching.
        if kv_seq_len <= 1:
            if self.backend_explicit:
                raise ValueError(
                    "CUDNN_ATTN was explicitly selected but cuDNN FMHA does not "
                    f"support key/value sequence length {kv_seq_len}. "
                    "Select TORCH_SDPA or another backend for this shape."
                )
            backends = [SDPBackend.MATH]
        else:
            backends = [SDPBackend.CUDNN_ATTENTION]
        with sdpa_kernel(backends):
            output = torch.nn.functional.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=causal,
                scale=softmax_scale,
                enable_gqa=enable_gqa,
            )
        return output.permute(0, 2, 1, 3)

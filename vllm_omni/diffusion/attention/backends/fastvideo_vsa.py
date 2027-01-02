# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import importlib.util
import math
from collections.abc import Callable, Mapping
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import torch
import torch.nn.functional as F
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    BlockSparseAdapter,
)
from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl
from vllm_omni.diffusion.attention.block_selection.abstract import BlockSelection
from vllm_omni.diffusion.attention.capabilities import CompilationMode
from vllm_omni.diffusion.attention.ops.block_sparse import (
    block_sparse_attn_bshd,
    build_prefix_dense_block_map,
    mean_pool_tiles,
    resolve_block_sparse_provider,
)
from vllm_omni.diffusion.attention.ops.video_tiles import get_tile_metadata
from vllm_omni.diffusion.forward_context import get_forward_context, is_forward_context_available
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

# ARK's 256Q routing consumes 64-token key blocks, so a 256-token Wan VSA tile
# issues four key blocks per selected tile inside one attention reduction.
XPU_KEY_BLOCK_SIZE = 64


# Keep the external FastVideo pybind/CUDA kernel opaque to torch.compile.
# This mirrors the SageAttention3 backend pattern: tracing the raw extension
# through Dynamo can reach Inductor scheduling with unstable internal op names
# (e.g. KeyError: "op12").  The custom op gives Dynamo a single Tensor->Tensor
# boundary and lets Inductor schedule the surrounding Wan block normally.
if not hasattr(torch.ops.vllm_omni, "fastvideo_vsa_bshd"):

    @torch.library.custom_op("vllm_omni::fastvideo_vsa_bshd", mutates_args=())
    def _fastvideo_vsa_bshd_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        variable_block_sizes: torch.Tensor,
        q_variable_block_sizes: torch.Tensor,
        compress_attn_weight: torch.Tensor,
        topk: int,
        block_t: int,
        block_h: int,
        block_w: int,
    ) -> torch.Tensor:
        from fastvideo_kernel import video_sparse_attn_bshd

        return video_sparse_attn_bshd(
            query,
            key,
            value,
            variable_block_sizes=variable_block_sizes,
            q_variable_block_sizes=q_variable_block_sizes,
            topk=topk,
            block_size=(block_t, block_h, block_w),
            compress_attn_weight=compress_attn_weight if compress_attn_weight.numel() else None,
        )

    @_fastvideo_vsa_bshd_op.register_fake
    def _(
        query,
        key,
        value,
        variable_block_sizes,
        q_variable_block_sizes,
        compress_attn_weight,
        topk,
        block_t,
        block_h,
        block_w,
    ):
        del (
            key,
            value,
            variable_block_sizes,
            q_variable_block_sizes,
            compress_attn_weight,
            topk,
            block_t,
            block_h,
            block_w,
        )
        return torch.empty_like(query)


_fastvideo_vsa_bshd_op = torch.ops.vllm_omni.fastvideo_vsa_bshd


def _get_vsa_dit_seq_shape(attn_metadata: AttentionMetadata | None) -> tuple[int, int, int] | None:
    if attn_metadata is None:
        return None
    value = attn_metadata.extra.get("vsa_dit_seq_shape")
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    return (int(value[0]), int(value[1]), int(value[2]))


def _get_gate_compress(attn_metadata: AttentionMetadata | None) -> torch.Tensor | None:
    if attn_metadata is None:
        return None
    value = attn_metadata.extra.get("gate_compress")
    return value if isinstance(value, torch.Tensor) else None


_REPORTED_FALLBACK_REASONS: set[str] = set()


def _warn_fallback_once(reason: str) -> None:
    """Report each distinct fallback reason once.

    ``logger.warning_once`` deduplicates per call site, so every later reason
    was previously hidden behind the first one. Fallback reasons differ by
    role (text encoder vs DiT) and by shape, which are exactly the cases a user
    needs to see.
    """
    if reason in _REPORTED_FALLBACK_REASONS:
        return
    _REPORTED_FALLBACK_REASONS.add(reason)
    logger.warning("FASTVIDEO_VSA falling back to SDPA: %s", reason)


def _preserve_vsa_all_blocks(attn_metadata: AttentionMetadata | None) -> bool:
    if attn_metadata is None:
        return False
    return attn_metadata.extra.get("preserve_vsa_all_blocks") is True


class FastVideoVSASparseAdapter(BlockSparseAdapter):
    """Execute shared BlockSelection patterns via FastVideo's Triton block-sparse kernel.

    Supports SM80+ CUDA GPUs with BF16, ``head_size == 128``, equal Q/KV heads,
    and square logical tiles of size 64 or 128.
    """

    provider = "FASTVIDEO_VSA"
    kernel_variant = "triton_vsa"
    compilation_mode = CompilationMode.EAGER_ONLY

    @staticmethod
    def validate_selection(implementation: str, head_size: int) -> None:
        if implementation != "auto":
            raise ValueError("FASTVIDEO_VSA block_sparse has no kernel-ID selection; use implementation='auto'")
        if head_size not in (-1, 128):
            raise ValueError(f"FASTVIDEO_VSA Triton block_sparse requires head_size=128; got {head_size}")

    @staticmethod
    def _validate_block_size(block_size: tuple[int, int]) -> int:
        if block_size[0] != block_size[1] or block_size[0] not in (64, 128):
            raise ValueError(
                f"FASTVIDEO_VSA Triton block_sparse requires square block_size (64, 64) or (128, 128); got {block_size}"
            )
        return block_size[0]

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
        if num_heads != num_kv_heads:
            raise ValueError(
                f"FASTVIDEO_VSA Triton block_sparse requires equal Q and KV heads; got {num_heads} vs {num_kv_heads}"
            )
        if device.type != "cuda":
            raise ValueError("FASTVIDEO_VSA Triton block_sparse requires CUDA")

        from vllm_omni.diffusion.attention.ops.triton_block_sparse import require_triton_sparse

        require_triton_sparse(device)
        try:
            self.dependency_version = version("fastvideo-kernel")
        except PackageNotFoundError:
            self.dependency_version = "unknown"

    def validate_inputs(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> None:
        if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
            raise ValueError(f"FASTVIDEO_VSA Triton block_sparse requires bfloat16 inputs; got {query.dtype}")
        if query.shape[2] != key.shape[2] or key.shape[2] != value.shape[2]:
            raise ValueError(
                "FASTVIDEO_VSA Triton block_sparse requires equal Q and KV heads; "
                f"got Q={query.shape[2]}, K={key.shape[2]}, V={value.shape[2]}"
            )
        if query.shape[-1] != 128 or key.shape[-1] != 128 or value.shape[-1] != 128:
            raise ValueError(
                "FASTVIDEO_VSA Triton block_sparse requires head_size=128; "
                f"got Q={query.shape[-1]}, K={key.shape[-1]}, V={value.shape[-1]}"
            )

    @staticmethod
    def _selection_to_block_map(selection: BlockSelection, key_blocks: int) -> torch.Tensor:
        """Convert packed ``BlockSelection(indices, counts)`` to a boolean ``[B, H, Q_blk, KV_blk]`` map.

        Per the ``BlockSelection`` contract, only the first ``counts`` entries per
        row are active; trailing slots are ignored even when they contain
        duplicate, negative, or out-of-range padding values colliding with a
        selected block.
        """
        indices = selection.indices.to(dtype=torch.long)
        counts = selection.counts
        slot_positions = torch.arange(indices.shape[-1], device=indices.device, dtype=counts.dtype)
        active = slot_positions < counts.unsqueeze(-1)
        # Route inactive slots to a trailing sink column and slice it off so
        # scatter_ only writes True and inactive slots can never clear or race
        # with an active block selection.
        safe_indices = torch.where(active, indices, key_blocks)
        block_map = torch.zeros(
            (*indices.shape[:-1], key_blocks + 1),
            dtype=torch.bool,
            device=indices.device,
        )
        block_map.scatter_(-1, safe_indices, True)
        return block_map[..., :key_blocks].contiguous()

    def execute(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        selection: BlockSelection,
        scale: float,
        block_size: tuple[int, int],
    ) -> torch.Tensor:
        tile = self._validate_block_size(block_size)
        self.validate_inputs(query, key, value)

        q_len = query.shape[1]
        kv_len = key.shape[1]
        q_pad = (-q_len) % tile
        kv_pad = (-kv_len) % tile

        q_in = F.pad(query, (0, 0, 0, 0, 0, q_pad)) if q_pad else query
        k_in = F.pad(key, (0, 0, 0, 0, 0, kv_pad)) if kv_pad else key
        v_in = F.pad(value, (0, 0, 0, 0, 0, kv_pad)) if kv_pad else value

        key_blocks = k_in.shape[1] // tile
        block_sizes = (kv_len - torch.arange(key_blocks, device=key.device, dtype=torch.int32) * tile).clamp(
            min=0, max=tile
        )
        block_map = self._selection_to_block_map(selection, key_blocks)

        from vllm_omni.diffusion.attention.ops.triton_block_sparse import triton_block_sparse_attention

        out = triton_block_sparse_attention(
            q_in.contiguous(),
            k_in.contiguous(),
            v_in.contiguous(),
            block_map=block_map,
            block_sizes=block_sizes,
            softmax_scale=scale,
            block_size=tile,
        )
        return out[:, :q_len, :, :].contiguous() if q_pad else out.contiguous()


class FastVideoVSABackend(AttentionBackend):
    accept_output_buffer: bool = True

    @classmethod
    def get_block_sparse_adapter(cls) -> type[FastVideoVSASparseAdapter]:
        return FastVideoVSASparseAdapter

    @classmethod
    def supports_packed_mask_free(cls) -> bool:
        # FastVideo accepts variable-sized edge blocks. This lets packed
        # [real, pad] inputs run on their valid prefix without materializing an
        # attention mask; the implementation restores the ignored pad rows.
        if current_omni_platform.is_npu():
            return True
        if current_omni_platform.is_xpu():
            from vllm_omni.diffusion.attention.ops.ark_block_sparse import supports_ark_sparse

            return supports_ark_sparse()
        return current_omni_platform.is_cuda()

    @classmethod
    def validate_available(cls) -> None:
        if current_omni_platform.is_npu():
            return
        if all(
            importlib.util.find_spec(name) is None
            for name in ("fastvideo_kernel", "flashinfer", "cudnn", "auto_round_kernel")
        ):
            raise ImportError(
                "FASTVIDEO_VSA requires fastvideo-kernel on CUDA or auto-round-lib with "
                "block_sparse_sdpa on XPU. Install the `vsa` extra on CUDA "
                "(`uv pip install -e '.[vsa]'`) or install auto-round-lib for XPU."
            )

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        # FastVideo VSA is intended for video DiT head sizes such as 64/128.
        # Keep this permissive and let the runtime fallback handle unsupported
        # cases from the installed fastvideo-kernel build.
        return []

    @staticmethod
    def get_name() -> str:
        return "FASTVIDEO_VSA"

    @staticmethod
    def get_impl_cls() -> type[FastVideoVSAImpl]:
        return FastVideoVSAImpl


class FastVideoVSAImpl(AttentionImpl):
    _supports_tile64_provider = False

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        qkv_layout: str | None = None,
        backend_kwargs: Mapping[str, Any] | None = None,
        **extra_impl_args,
    ) -> None:
        backend_kwargs = backend_kwargs or {}
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.head_size = head_size
        self.softmax_scale = softmax_scale
        self.causal = causal
        self.qkv_layout = qkv_layout
        if "block_sparse" in backend_kwargs:
            self._configure_block_sparse(backend_kwargs["block_sparse"], prefix)

        self.provider = backend_kwargs.get("provider", "auto")
        self.precision = backend_kwargs.get("precision", "bf16")
        self.block_size = self._parse_block_size(backend_kwargs.get("block_size", (4, 8, 8)))
        self.block_elements = self.block_size[0] * self.block_size[1] * self.block_size[2]
        if self.provider not in ("auto", "fastvideo", "flashinfer", "cudnn", "triton", "xpu") or self.precision not in (
            "bf16",
            "sage",
        ):
            raise ValueError("VSA requires provider auto/fastvideo/flashinfer/cudnn/triton/xpu and precision bf16/sage")
        # tile64 providers need explicit block routing; the XPU provider also
        # serves Wan's native tile256 geometry, which has no other provider.
        tile64_routing = self._supports_tile64_provider
        if self.provider in ("cudnn", "triton") and not tile64_routing:
            raise ValueError(f"{self.provider} VSA requires an implementation with explicit block routing")
        if self.provider == "xpu" and not (tile64_routing or self.block_elements == 256):
            raise ValueError("xpu VSA requires 64-token or 256-token block routing")
        if self.provider == "auto" and not tile64_routing:
            self.provider = "fastvideo"
        if self.precision == "sage" and self.provider in ("fastvideo", "cudnn", "triton", "xpu"):
            raise ValueError("Sage VSA requires the FlashInfer provider")
        if self.provider == "flashinfer":
            from vllm_omni.diffusion.attention.ops.flashinfer_block_sparse import require_flashinfer_sparse

            require_flashinfer_sparse(self.precision)
        self.topk = int(backend_kwargs.get("topk", 64))
        if self.topk <= 0:
            raise ValueError("VSA topk must be positive")
        self.min_seq_len = int(backend_kwargs.get("min_seq_len", self.block_elements * 2))
        self.fallback_on_error = bool(backend_kwargs.get("fallback_on_error", True))
        self.disable_when_sp_active = bool(backend_kwargs.get("disable_when_sp_active", True))

        self.sdpa_fallback = SDPAImpl(
            num_heads=num_heads,
            head_size=head_size,
            softmax_scale=softmax_scale,
            causal=causal,
            num_kv_heads=num_kv_heads,
            qkv_layout=qkv_layout,
        )

        if self.block_elements != 256:
            logger.warning(
                "FASTVIDEO_VSA currently uses fastvideo_kernel.video_sparse_attn_bshd, "
                "which supports only 256-token blocks. Configured block_size=%s "
                "(product=%d) will fall back to SDPA.",
                self.block_size,
                self.block_elements,
            )

    def _configure_block_sparse(self, options: dict[str, Any], prefix: str) -> None:
        raise ValueError("FASTVIDEO_VSA block_sparse requires FastH3 on Ascend")

    @staticmethod
    def _parse_block_size(value: Any) -> tuple[int, int, int]:
        if isinstance(value, int):
            return (value, value, value)
        if isinstance(value, (list, tuple)) and len(value) == 3:
            return (int(value[0]), int(value[1]), int(value[2]))
        raise ValueError(f"FASTVIDEO_VSA block_size must be an int or length-3 tuple/list, got {value!r}")

    def _fallback(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
        reason: str,
        *,
        forward_sdpa: Callable[..., torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run dense SDPA, honouring the mask-free packed contract this backend claims.

        ``supports_packed_mask_free`` tells the model it may skip building the
        padding mask, so on this path there is nothing to stop SDPA attending
        the structural pad rows as real keys. Slice to the valid prefix instead
        and leave the pad rows zeroed, exactly as the VSA path does.
        """
        _warn_fallback_once(reason)
        forward_sdpa = self.sdpa_fallback.forward if forward_sdpa is None else forward_sdpa
        packed = attn_metadata.packed_padding if attn_metadata is not None else None
        if attn_metadata is None or packed is None or attn_metadata.attn_mask is not None:
            return forward_sdpa(query, key, value, attn_metadata)
        q_length = min(int(packed.q_length), query.shape[1])
        kv_length = min(int(packed.kv_length), key.shape[1])
        output = forward_sdpa(query[:, :q_length], key[:, :kv_length], value[:, :kv_length], attn_metadata)
        if q_length == query.shape[1]:
            return output
        restored = torch.zeros(
            (output.shape[0], query.shape[1], output.shape[2], output.shape[3]),
            device=output.device,
            dtype=output.dtype,
        )
        restored[:, :q_length] = output
        return restored

    def _fallback_reason(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
    ) -> str | None:
        if self.provider == "flashinfer":
            return "FlashInfer VSA requires a model tile64 layout"
        if self.causal:
            return "causal attention is not supported"
        if self.block_elements != 256:
            return f"block_elements must be 256, got {self.block_elements}"
        if self.topk <= 0:
            return f"topk must be positive, got {self.topk}"
        if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
            return f"expected [B, S, H, D] tensors, got {query.shape}, {key.shape}, {value.shape}"
        if query.shape[0] != key.shape[0] or query.shape[0] != value.shape[0]:
            return "batch dimensions must match"
        if query.shape[2:] != key.shape[2:] or query.shape[2:] != value.shape[2:]:
            return "head/head_dim dimensions must match"
        if query.shape[1] != key.shape[1] or query.shape[1] != value.shape[1]:
            return "initial VSA backend supports self-attention with Sq == Skv only"
        if query.shape[1] < self.min_seq_len:
            return f"sequence length {query.shape[1]} is below min_seq_len {self.min_seq_len}"
        dit_seq_shape = _get_vsa_dit_seq_shape(attn_metadata)
        if dit_seq_shape is None:
            return "vsa_dit_seq_shape metadata is required"
        if math.prod(dit_seq_shape) != query.shape[1]:
            return f"vsa_dit_seq_shape product {math.prod(dit_seq_shape)} != sequence length {query.shape[1]}"
        num_blocks = math.prod(
            math.ceil(seq_dim / tile_dim) for seq_dim, tile_dim in zip(dit_seq_shape, self.block_size)
        )
        if self.topk > num_blocks:
            return f"topk {self.topk} > num_blocks {num_blocks}"
        if query.dtype not in (torch.float16, torch.bfloat16):
            return f"dtype {query.dtype} is not supported"
        if key.dtype != query.dtype or value.dtype != query.dtype:
            return "q/k/v dtypes must match"
        if any(tensor.device.type not in ("cuda", "xpu") for tensor in (query, key, value)):
            return "q/k/v must be CUDA or XPU tensors"
        expected_scale = self.head_size**-0.5
        if abs(float(self.softmax_scale) - float(expected_scale)) > 1e-6:
            return f"softmax_scale {self.softmax_scale} differs from FastVideo VSA scale {expected_scale}"
        if attn_metadata is not None and attn_metadata.attn_mask is not None:
            return "attention masks are not supported"
        if attn_metadata is not None and attn_metadata.full_attn_spans is not None:
            return "piecewise/full attention spans are not supported"
        if self.num_heads != self.num_kv_heads:
            return "GQA/MQA is not supported"
        if self.disable_when_sp_active and is_forward_context_available():
            ctx = get_forward_context()
            if getattr(ctx, "sp_active", False):
                return "sequence parallel context is active"
        return None

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        original_query, original_key, original_value = query, key, value
        original_seq_len = query.shape[1]
        valid_seq_len = original_seq_len
        if attn_metadata is not None and attn_metadata.packed_padding is not None:
            valid_seq_len = attn_metadata.packed_padding.q_length
            if attn_metadata.packed_padding.kv_length != valid_seq_len:
                return self._fallback(
                    original_query, original_key, original_value, attn_metadata, "packed Q/KV lengths must match"
                )
            query = query[:, :valid_seq_len]
            key = key[:, :valid_seq_len]
            value = value[:, :valid_seq_len]

        reason = self._fallback_reason(query, key, value, attn_metadata)
        if reason is not None:
            return self._fallback(original_query, original_key, original_value, attn_metadata, reason)

        seq_len = query.shape[1]
        dit_seq_shape = _get_vsa_dit_seq_shape(attn_metadata)
        assert dit_seq_shape is not None
        num_blocks = math.prod(
            math.ceil(seq_dim / tile_dim) for seq_dim, tile_dim in zip(dit_seq_shape, self.block_size)
        )
        preserve_all_blocks = _preserve_vsa_all_blocks(attn_metadata)
        use_native_sdpa = self.topk == num_blocks and not preserve_all_blocks
        route = "SDPA" if use_native_sdpa else "VSA_ALL_BLOCKS" if self.topk == num_blocks else "VSA"
        checkpoint_mode = "fastvideo_dmd" if preserve_all_blocks else "native"
        logger.info_once(
            "FASTVIDEO_VSA routing: seq_len=%d, dit_seq_shape=%s, block_size=%s, num_blocks=%d, "
            "topk=%d, keep_ratio=%.1f%%, checkpoint_mode=%s, route=%s",
            seq_len,
            dit_seq_shape,
            self.block_size,
            num_blocks,
            self.topk,
            100.0 * self.topk / num_blocks,
            checkpoint_mode,
            route,
        )
        if use_native_sdpa:
            return self._fallback(
                query,
                key,
                value,
                attn_metadata,
                f"topk {self.topk} selects all blocks for a native checkpoint",
            )

        try:
            tile_partition_indices, variable_block_sizes, non_pad_index, untile_combined_index = get_tile_metadata(
                dit_seq_shape,
                self.block_size,
                self.block_elements,
                query.device,
            )

            padded_len = variable_block_sizes.numel() * self.block_elements
            target_shape = (query.shape[0], padded_len, query.shape[2], query.shape[3])
            query_tiled = torch.zeros(target_shape, device=query.device, dtype=query.dtype)
            key_tiled = torch.zeros_like(query_tiled)
            value_tiled = torch.zeros_like(query_tiled)
            query_tiled[:, non_pad_index] = query[:, tile_partition_indices]
            key_tiled[:, non_pad_index] = key[:, tile_partition_indices]
            value_tiled[:, non_pad_index] = value[:, tile_partition_indices]
            # Gate behavior is checkpoint-driven, not user-configured.
            # Wan VSA layers always provide a gate projection. Its zero
            # initialization makes checkpoints without gate weights sparse-only;
            # checkpoints containing to_gate_compress weights use the learned gate.
            gate_compress = _get_gate_compress(attn_metadata)
            if gate_compress is None:
                gate_compress = torch.zeros_like(query)
            elif valid_seq_len != original_seq_len:
                gate_compress = gate_compress[:, :valid_seq_len]
            elif gate_compress.shape != query.shape:
                raise ValueError(f"gate_compress shape {gate_compress.shape} must match query shape {query.shape}")
            gate_tiled = torch.zeros_like(query_tiled)
            gate_tiled[:, non_pad_index] = gate_compress[:, tile_partition_indices]
            compress_attn_weight = gate_tiled

            output = _fastvideo_vsa_bshd_op(
                query_tiled.contiguous(),
                key_tiled.contiguous(),
                value_tiled.contiguous(),
                variable_block_sizes,
                variable_block_sizes,
                compress_attn_weight,
                self.topk,
                self.block_size[0],
                self.block_size[1],
                self.block_size[2],
            )
            output = output[:, untile_combined_index].contiguous()
            if valid_seq_len == original_seq_len:
                return output
            restored = torch.zeros(
                (query.shape[0], original_seq_len, query.shape[2], query.shape[3]),
                device=query.device,
                dtype=query.dtype,
            )
            restored[:, :valid_seq_len] = output
            return restored
        except Exception as exc:
            if not self.fallback_on_error:
                raise
            return self._fallback(
                original_query, original_key, original_value, attn_metadata, f"VSA kernel failed: {exc}"
            )

    def forward_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None or attn_metadata.packed_padding is None:
            return self.sdpa_fallback.forward_npu(query, key, value, attn_metadata)
        return self._fallback(
            query,
            key,
            value,
            attn_metadata,
            "NPU VSA execution is using SDPA",
            forward_sdpa=self.sdpa_fallback.forward_npu,
        )

    def forward_xpu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        original_query, original_key, original_value = query, key, value
        original_seq_len = query.shape[1]
        valid_seq_len = original_seq_len
        if attn_metadata is not None and attn_metadata.packed_padding is not None:
            valid_seq_len = attn_metadata.packed_padding.q_length
            if attn_metadata.packed_padding.kv_length != valid_seq_len:
                return self._fallback(
                    original_query, original_key, original_value, attn_metadata, "packed Q/KV lengths must match"
                )
            query = query[:, :valid_seq_len]
            key = key[:, :valid_seq_len]
            value = value[:, :valid_seq_len]

        reason = self._fallback_reason(query, key, value, attn_metadata)
        if reason is not None:
            return self._fallback(original_query, original_key, original_value, attn_metadata, reason)

        dit_seq_shape = _get_vsa_dit_seq_shape(attn_metadata)
        assert dit_seq_shape is not None
        num_blocks = math.prod(
            math.ceil(seq_dim / tile_dim) for seq_dim, tile_dim in zip(dit_seq_shape, self.block_size)
        )
        preserve_all_blocks = _preserve_vsa_all_blocks(attn_metadata)
        use_native_sdpa = self.topk == num_blocks and not preserve_all_blocks
        route = "SDPA" if use_native_sdpa else "VSA_ALL_BLOCKS" if self.topk == num_blocks else "VSA"
        logger.info_once(
            "FASTVIDEO_VSA XPU routing: seq_len=%d, dit_seq_shape=%s, block_size=%s, num_blocks=%d, "
            "topk=%d, keep_ratio=%.1f%%, checkpoint_mode=%s, route=%s, provider=xpu, "
            "q_block=%d, k_block=%d",
            query.shape[1],
            dit_seq_shape,
            self.block_size,
            num_blocks,
            self.topk,
            100.0 * self.topk / num_blocks,
            "fastvideo_dmd" if preserve_all_blocks else "native",
            route,
            self.block_elements,
            XPU_KEY_BLOCK_SIZE,
        )
        if use_native_sdpa:
            return self._fallback(
                original_query,
                original_key,
                original_value,
                attn_metadata,
                f"topk {self.topk} selects all blocks for a native checkpoint",
            )

        provider = resolve_block_sparse_provider(
            self.provider,
            self.precision,
            query.device,
            query.dtype,
            self.head_size,
            block_size=self.block_elements,
            key_block_size=XPU_KEY_BLOCK_SIZE,
        )
        try:
            tile_partition_indices, variable_block_sizes, non_pad_index, untile_combined_index = get_tile_metadata(
                dit_seq_shape,
                self.block_size,
                self.block_elements,
                query.device,
            )
            padded_len = variable_block_sizes.numel() * self.block_elements
            target_shape = (query.shape[0], padded_len, query.shape[2], query.shape[3])
            query_tiled = torch.zeros(target_shape, device=query.device, dtype=query.dtype)
            key_tiled = torch.zeros_like(query_tiled)
            value_tiled = torch.zeros_like(query_tiled)
            query_tiled[:, non_pad_index] = query[:, tile_partition_indices]
            key_tiled[:, non_pad_index] = key[:, tile_partition_indices]
            value_tiled[:, non_pad_index] = value[:, tile_partition_indices]

            q_pool = mean_pool_tiles(query_tiled, variable_block_sizes, self.block_elements).to(query.dtype)
            k_pool = mean_pool_tiles(key_tiled, variable_block_sizes, self.block_elements).to(query.dtype)
            v_pool = mean_pool_tiles(value_tiled, variable_block_sizes, self.block_elements).to(query.dtype)
            scores = torch.matmul(q_pool, k_pool.transpose(-2, -1)) * self.softmax_scale
            # Like the CUDA kernel, honour topk for DMD checkpoints too; the
            # all-block route applies only when topk == num_blocks.
            block_map = build_prefix_dense_block_map(scores, 0, num_blocks, self.topk)

            key_sizes = (
                torch.stack(
                    [
                        (variable_block_sizes - offset).clamp(0, XPU_KEY_BLOCK_SIZE)
                        for offset in range(0, self.block_elements, XPU_KEY_BLOCK_SIZE)
                    ],
                    dim=-1,
                )
                .flatten()
                .to(torch.int32)
            )
            key_map = block_map.repeat_interleave(self.block_elements // XPU_KEY_BLOCK_SIZE, dim=-1)
            key_map &= key_sizes.view(1, 1, 1, -1) > 0

            sparse = block_sparse_attn_bshd(
                query_tiled,
                key_tiled,
                value_tiled,
                key_map,
                key_sizes,
                self.softmax_scale,
                provider=provider,
                precision=self.precision,
                block_size=self.block_elements,
                key_block_size=XPU_KEY_BLOCK_SIZE,
            )
            sparse = sparse.view(query.shape[0], num_blocks, self.block_elements, query.shape[2], query.shape[3])

            gate_compress = _get_gate_compress(attn_metadata)
            if gate_compress is not None:
                if (
                    gate_compress.shape[0] != query.shape[0]
                    or gate_compress.shape[2:] != query.shape[2:]
                    or gate_compress.shape[1] < query.shape[1]
                ):
                    raise ValueError(
                        f"gate_compress shape {gate_compress.shape} cannot cover query shape {query.shape}"
                    )
                gate_compress = gate_compress[:, : query.shape[1]]
                gate_tiled = torch.zeros_like(query_tiled)
                gate_tiled[:, non_pad_index] = gate_compress[:, tile_partition_indices]
                gate_tiled = gate_tiled.view(
                    query.shape[0], num_blocks, self.block_elements, query.shape[2], query.shape[3]
                )
                coarse = torch.matmul(torch.softmax(scores, dim=-1), v_pool)
                coarse = coarse.permute(0, 2, 1, 3).unsqueeze(2)
                sparse = sparse + coarse * gate_tiled

            output = sparse.reshape(query.shape[0], padded_len, query.shape[2], query.shape[3])
            output = output[:, untile_combined_index].contiguous()
            if valid_seq_len == original_seq_len:
                return output
            restored = torch.zeros(
                (query.shape[0], original_seq_len, query.shape[2], query.shape[3]),
                device=query.device,
                dtype=query.dtype,
            )
            restored[:, :valid_seq_len] = output
            return restored
        except Exception:
            raise

    def forward_musa(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        return self.sdpa_fallback.forward_musa(query, key, value, attn_metadata)

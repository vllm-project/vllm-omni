# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""XPU execution for the shared block selection through DeepKLOX BSA.

The shared selector stays authoritative. This adapter passes its compact
``BlockSelection`` directly to DeepKLOX's external-metadata BSA entry points:
``block_sparse_attention_fp8_forward`` for 64-token blocks and
``block_sparse_attention_forward`` for 128-token blocks. DeepKLOX performs no
top-k, LUT conversion, K/V expansion or dense fallback on this path.
"""

from __future__ import annotations

import functools
import inspect
import math
from importlib.metadata import PackageNotFoundError, version

import torch

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    BlockSparseAdapter,
)
from vllm_omni.diffusion.attention.block_selection.abstract import BlockSelection
from vllm_omni.diffusion.attention.capabilities import CompilationMode
from vllm_omni.diffusion.attention.contracts import MethodCapabilities
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.xpu import utils as xpu_utils

_MISSING_BSA = (
    "The BSA XPU adapter requires DeepKLOX built for Xe3P with BSA support "
    "(DEEPKLOX_BSA=1), exposing BSA.block_sparse_attention_forward and "
    "BSA.block_sparse_attention_fp8_forward."
)
_SUPPORTED_HEAD_SIZES = (128,)
_SUPPORTED_BLOCK_SIZES = {
    (64, 64): "fp8",
    (128, 128): "bf16",
}
_REQUIRED_BSA_PARAMETERS = frozenset(("q2k_block_index", "q2k_block_nums", "sparse_block_size", "layout"))


@functools.cache
def _load_bsa_api():
    try:
        import deepklox
        import deepklox.bsa_interface as bsa_interface

        bsa = deepklox.BSA
    except (ImportError, AttributeError) as exc:
        raise ImportError(_MISSING_BSA) from exc
    methods = {
        "FP8": getattr(bsa, "block_sparse_attention_fp8_forward", None),
        "BF16": getattr(bsa, "block_sparse_attention_forward", None),
    }
    for family, method in methods.items():
        if not callable(method):
            raise ImportError(_MISSING_BSA)
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError) as exc:
            raise ImportError(_MISSING_BSA) from exc
        missing = _REQUIRED_BSA_PARAMETERS - set(parameters)
        if missing:
            raise ImportError(f"{_MISSING_BSA} Missing {family} API parameters: {', '.join(sorted(missing))}.")
    families = frozenset(
        family
        for family, attr in (("fp8", "_HAS_BSA64"), ("bf16", "_HAS_BSA_BF16"))
        if getattr(bsa_interface, attr, False)
    )
    if not families:
        native = getattr(deepklox, "_C", None)
        families = frozenset(
            family
            for family, attr in (("fp8", "bsa64_attn"), ("bf16", "bsa_bf16_attn"))
            if callable(getattr(native, attr, None))
        )
    if not families:
        raise ImportError(_MISSING_BSA)
    try:
        dependency_version = version("deepklox")
    except PackageNotFoundError:
        dependency_version = getattr(deepklox, "__version__", "unknown")
    return bsa, dependency_version, families


def _run_deepklox_bsa(bsa, query, key, value, indices, counts, block_size: int) -> torch.Tensor:
    query = query.contiguous()
    key = key.contiguous()
    value = value.contiguous()
    if block_size == 64:
        if indices.is_inference():
            with torch.inference_mode(False):
                indices = indices.clone(memory_format=torch.contiguous_format)
        else:
            indices = indices.contiguous()
        if counts.is_inference():
            with torch.inference_mode(False):
                counts = counts.clone(memory_format=torch.contiguous_format)
        else:
            counts = counts.contiguous()
        result = bsa.block_sparse_attention_fp8_forward(
            query,
            key,
            value,
            indices,
            q2k_block_nums=counts,
            sparse_block_size=64,
            layout="bshd",
        )
    elif block_size == 128:
        indices = indices.contiguous()
        counts = counts.contiguous()
        result = bsa.block_sparse_attention_forward(
            query,
            key,
            value,
            indices,
            q2k_block_nums=counts,
            sparse_block_size=128,
            layout="bshd",
        )
    else:
        raise ValueError(f"DeepKLOX BSA requires block_size 64 or 128; got {block_size}")
    return result["o_tensor"].contiguous()


if not hasattr(torch.ops.vllm_omni, "deepklox_bsa_selected_attention"):

    @torch.library.custom_op("vllm_omni::deepklox_bsa_selected_attention", mutates_args=())
    def _deepklox_bsa_selected_attention_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        indices: torch.Tensor,
        counts: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        bsa, _, _ = _load_bsa_api()
        return _run_deepklox_bsa(bsa, query, key, value, indices, counts, block_size)

    @_deepklox_bsa_selected_attention_op.register_fake
    def _deepklox_bsa_selected_attention_fake(query, key, value, indices, counts, block_size):
        del key, indices, counts, block_size
        return query.new_empty((*query.shape[:-1], value.shape[-1]))


_deepklox_bsa_selected_attention_op = torch.ops.vllm_omni.deepklox_bsa_selected_attention


def _validate_selection(
    selection: BlockSelection, query: torch.Tensor, key: torch.Tensor, block_size: tuple[int, int]
) -> None:
    indices, counts = selection
    if indices.ndim != 4 or counts.shape != indices.shape[:3]:
        raise ValueError("BlockSelection indices must be [B, H, Qblocks, capacity] with matching counts")
    if indices.dtype != torch.int32 or counts.dtype != torch.int32:
        raise ValueError("DeepKLOX BSA BlockSelection indices and counts must be int32")
    block_q, block_kv = block_size
    expected_rows = (query.shape[0], query.shape[2], math.ceil(query.shape[1] / block_q))
    if tuple(indices.shape[:3]) != expected_rows:
        raise ValueError(
            f"BlockSelection rows must be {expected_rows}; got indices {tuple(indices.shape)} "
            f"and counts {tuple(counts.shape)}"
        )
    if indices.shape[3] < 1:
        raise ValueError("BlockSelection capacity must be positive")
    key_blocks = math.ceil(key.shape[1] / block_kv)
    if indices.shape[3] > key_blocks:
        raise ValueError(f"BlockSelection capacity {indices.shape[3]} exceeds the {key_blocks} KV blocks")
    if indices.device != query.device or counts.device != query.device:
        raise ValueError("DeepKLOX BSA BlockSelection must be on the Q/K/V XPU")


class DeepKLOXBSAAdapter(BlockSparseAdapter):
    """DeepKLOX external-metadata BSA over a shared ``BlockSelection``."""

    provider = "BSA_ATTN"
    kernel_variant = "deepklox_bsa"
    compilation_mode = CompilationMode.CUSTOM_OP
    supported_platforms = ("xpu",)

    @staticmethod
    def validate_selection(implementation: str, head_size: int) -> None:
        if not current_omni_platform.is_xpu():
            raise ValueError(
                f"The DeepKLOX BSA adapter requires XPU; current platform is {current_omni_platform.device_name}"
            )
        if implementation != "auto":
            raise ValueError("DeepKLOX BSA has no kernel-ID selection interface; use implementation='auto'")
        if head_size > 0 and head_size not in _SUPPORTED_HEAD_SIZES:
            raise ValueError(f"DeepKLOX BSA supports head_dim {_SUPPORTED_HEAD_SIZES}; got {head_size}")
        _load_bsa_api()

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
        if device.type != "xpu":
            raise ValueError(f"DeepKLOX BSA requires XPU tensors; got device type {device.type!r}")
        if not xpu_utils.is_xe3p():
            raise ValueError("DeepKLOX BSA runs on Intel Xe3P (CRI) only; this device is not Xe3P")
        if head_size != 128:
            raise ValueError(f"DeepKLOX BSA requires head_dim=128; got {head_size}")
        if num_heads != num_kv_heads:
            raise ValueError("DeepKLOX BSA supports MHA only (Q and KV head counts must match)")
        precision = _SUPPORTED_BLOCK_SIZES.get(block_size)
        if precision is None:
            raise ValueError(
                "DeepKLOX BSA requires block_size (64, 64) for FP8 Q64 or (128, 128) for BF16 Q128; "
                f"got {list(block_size)}"
            )
        _, dependency_version, families = _load_bsa_api()
        if precision not in families:
            raise ImportError(
                f"DeepKLOX was built without the {precision.upper()} BSA backend; "
                f"available: {', '.join(sorted(families))}."
            )
        self.dependency_version = dependency_version
        self.head_size = head_size
        self.block_size = block_size
        self.precision = precision
        self.kernel_variant = f"deepklox_bsa_{precision}_q{block_size[0]}"

    def validate_inputs(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> None:
        if query.dtype != torch.bfloat16 or key.dtype != query.dtype or value.dtype != query.dtype:
            raise ValueError("DeepKLOX BSA requires BF16 Q/K/V")
        if any(tensor.ndim != 4 for tensor in (query, key, value)):
            raise ValueError("DeepKLOX BSA requires four-dimensional BSHD Q/K/V")
        if query.shape[0] != 1 or key.shape[0] != 1 or value.shape[0] != 1:
            raise ValueError("DeepKLOX BSA requires batch size 1")
        if query.shape[2] != key.shape[2] or key.shape[2] != value.shape[2]:
            raise ValueError("DeepKLOX BSA supports MHA only (matching Q/K/V head counts)")
        if query.shape[-1] != 128 or key.shape[-1] != 128 or value.shape[-1] != 128:
            raise ValueError("DeepKLOX BSA requires head_dim=128")
        if key.shape[1] != value.shape[1]:
            raise ValueError("DeepKLOX BSA requires K and V to have matching sequence lengths")
        if not (query.device == key.device == value.device) or query.device.type != "xpu":
            raise ValueError("DeepKLOX BSA requires Q/K/V on the same XPU")

    def execute(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        selection: BlockSelection,
        scale: float,
        block_size: tuple[int, int],
    ) -> torch.Tensor:
        if block_size != self.block_size:
            raise ValueError(f"DeepKLOX BSA was prepared for {list(self.block_size)} but got {list(block_size)}")
        expected_scale = self.head_size**-0.5
        if not math.isclose(scale, expected_scale, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(
                "DeepKLOX BSA does not expose a custom softmax scale; "
                f"expected {expected_scale} for head_dim={self.head_size}, got {scale}"
            )
        self.validate_inputs(query, key, value)
        _validate_selection(selection, query, key, block_size)
        return _deepklox_bsa_selected_attention_op(
            query,
            key,
            value,
            selection.indices,
            selection.counts,
            block_size[0],
        )


class BSAAttentionBackend(AttentionBackend):
    """Xe3P block-sparse provider backed by DeepKLOX's external-metadata BSA kernels.

    The shared block selector owns selection policy. Select this provider through
    a ``BlockSparseAttentionSpec``; dense selection is intentionally unsupported.
    """

    accept_output_buffer: bool = True
    supported_platforms = ("xpu",)
    strategy_capabilities = MethodCapabilities(local_execution=True)

    @classmethod
    def get_block_sparse_adapter(cls) -> type[DeepKLOXBSAAdapter]:
        return DeepKLOXBSAAdapter

    @classmethod
    def validate_available(cls) -> None:
        _load_bsa_api()

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return list(_SUPPORTED_HEAD_SIZES)

    @staticmethod
    def get_name() -> str:
        return "BSA_ATTN"

    @staticmethod
    def get_impl_cls() -> type[BSAAttentionImpl]:
        return BSAAttentionImpl

    @staticmethod
    def get_metadata_cls() -> type[AttentionMetadata]:
        return AttentionMetadata

    @staticmethod
    def get_builder_cls():
        return None


class BSAAttentionImpl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        qkv_layout: str | None = None,
        backend_kwargs: dict | None = None,
        **extra_impl_args,
    ) -> None:
        raise ValueError(
            "BSA_ATTN is a block-sparse-only provider; configure it with name='block_sparse' "
            "and a selection strategy instead of dense attention."
        )

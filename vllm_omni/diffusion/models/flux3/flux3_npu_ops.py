# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend NPU operators and helpers for Flux3."""

from __future__ import annotations

import math
from functools import cache

import torch
from torch import Tensor
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.triton_utils import HAS_TRITON

from vllm_omni.diffusion.layers.indexed_modulation import indexed_gate
from vllm_omni.diffusion.models.flux3.flux3_kernel_adapter import Flux3KernelAdapter, QKNormRopeFn
from vllm_omni.platforms import current_omni_platform

_EAGLE_HEAD_DIM = 128
_EAGLE_MAX_HEADS = 128
_EAGLE_DTYPES = (torch.bfloat16, torch.float16)
_NPU_GROUP_NORM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_NPU_GROUP_NORM_MAX_NDIM = 8
_INDEXED_GATE_SOC_PREFIXES = ("ascend910", "ascend950")
_INT32_MAX = 2**31 - 1


def _valid_eps(eps: float) -> bool:
    return isinstance(eps, (int, float)) and not isinstance(eps, bool) and math.isfinite(eps) and eps > 0


@cache
def _eagle_fused_ops_module():
    try:
        import mindiesd.fused_ops as fused_ops
    except ImportError:
        return None
    if not hasattr(fused_ops, "eagle_split_norm_rope_concat"):
        return None
    return fused_ops


@cache
def _group_norm_silu_module():
    try:
        import mindiesd
    except ImportError:
        return None
    if not hasattr(mindiesd, "group_norm_silu"):
        return None
    return mindiesd


@cache
def _indexed_gate_available() -> bool:
    if not HAS_TRITON:
        return False
    try:
        from mindiesd.layers.index_modulation import indexed_gate as mindiesd_indexed_gate
    except ImportError:
        return False
    return callable(mindiesd_indexed_gate)


@cache
def _supported_indexed_gate_device(device_index: int) -> bool:
    device_name = current_omni_platform.get_device_name(device_index).lower()
    return device_name.startswith(_INDEXED_GATE_SOC_PREFIXES)


def eagle_qkv_qknorm_rope_available() -> bool:
    """Whether MindIE-SD's Eagle QKV/norm/RoPE operator is importable."""
    return _eagle_fused_ops_module() is not None


def _valid_norm_weights(
    q_weight: Tensor,
    k_weight: Tensor,
    qkv: Tensor,
    head_dim: int,
) -> bool:
    for weight in (q_weight, k_weight):
        if (
            weight.shape != (head_dim,)
            or weight.dtype != qkv.dtype
            or weight.device != qkv.device
            or not weight.is_contiguous()
        ):
            return False
    return True


def can_fuse_eagle_qkv_qknorm_rope(
    qkv: Tensor,
    rope_table: Tensor,
    q_weight: Tensor,
    k_weight: Tensor,
    *,
    head_counts: tuple[int, int, int],
    head_dim: int,
    eps: float = 1e-6,
) -> bool:
    """Whether MindIE-SD's Eagle op covers this packed BSND QKV/norm/RoPE contract."""
    if (
        qkv.ndim != 4
        or qkv.device.type != "npu"
        or qkv.dtype not in _EAGLE_DTYPES
        or head_dim != _EAGLE_HEAD_DIM
        or qkv.shape[-1] != head_dim
        or not qkv.is_contiguous()
        or not 0 < qkv.numel() <= _INT32_MAX
        or not _valid_eps(eps)
        or not eagle_qkv_qknorm_rope_available()
    ):
        return False
    q_heads, k_heads, v_heads = head_counts
    total_heads = qkv.shape[2]
    if (
        q_heads <= 0
        or k_heads <= 0
        or q_heads > _EAGLE_MAX_HEADS
        or k_heads > _EAGLE_MAX_HEADS
        or k_heads != v_heads
        or q_heads % k_heads != 0
        or q_heads + k_heads + v_heads != total_heads
        or not _valid_norm_weights(q_weight, k_weight, qkv, head_dim)
    ):
        return False
    return (
        rope_table.ndim == 3
        and rope_table.shape[:2] == qkv.shape[:2]
        and rope_table.shape[-1] == head_dim
        and rope_table.device == qkv.device
        and rope_table.is_floating_point()
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
    )


def eagle_qkv_qknorm_rope(
    qkv: Tensor,
    rope_table: Tensor,
    q_weight: Tensor,
    k_weight: Tensor,
    *,
    head_counts: tuple[int, int, int],
    head_dim: int,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Apply MindIE-SD's Eagle op to a contract accepted by ``can_fuse_eagle_qkv_qknorm_rope``."""
    fused_ops = _eagle_fused_ops_module()
    if fused_ops is None:
        raise RuntimeError("mindiesd.fused_ops.eagle_split_norm_rope_concat is unavailable")
    half = head_dim // 2
    return fused_ops.eagle_split_norm_rope_concat(
        qkv,
        q_weight,
        k_weight,
        rope_table[..., :half].to(qkv.dtype).contiguous(),
        rope_table[..., half:].to(qkv.dtype).contiguous(),
        list(head_counts),
        norm_type=3,
        rope_mode=0,
        rotary_dim=head_dim,
        epsilon=eps,
        output_bnsd=False,
    )


def _valid_group_norm_affine(affine: Tensor | None, x: Tensor) -> bool:
    return affine is None or (
        affine.shape == (x.shape[1],)
        and affine.dtype == x.dtype
        and affine.device == x.device
        and affine.is_contiguous()
    )


def can_fuse_group_norm_silu(
    x: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    num_groups: int,
    *,
    eps: float = 1e-5,
) -> bool:
    """Whether MindIE-SD's GroupNorm+SiLU covers this input contract."""
    if (
        not 2 <= x.ndim <= _NPU_GROUP_NORM_MAX_NDIM
        or x.device.type != "npu"
        or x.dtype not in _NPU_GROUP_NORM_DTYPES
        or not x.is_contiguous()
        or x.numel() == 0
        or num_groups <= 0
        or x.shape[1] <= 0
        or not _valid_eps(eps)
        or _group_norm_silu_module() is None
    ):
        return False
    return (
        x.shape[1] % num_groups == 0
        and _valid_group_norm_affine(weight, x)
        and _valid_group_norm_affine(bias, x)
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
    )


def group_norm_silu_npu(
    x: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    num_groups: int,
    eps: float,
) -> Tensor:
    """Apply MindIE-SD's GroupNorm+SiLU to an input accepted by ``can_fuse_group_norm_silu``."""
    mindiesd = _group_norm_silu_module()
    if mindiesd is None:
        raise RuntimeError("mindiesd.group_norm_silu is unavailable")
    return mindiesd.group_norm_silu(x, weight, bias, num_groups, eps=eps, fused=True)


def can_fuse_indexed_modulation_gate(
    x: Tensor,
    gate_table: Tensor,
    branch: Tensor,
    mod_index: Tensor,
) -> bool:
    """Whether MindIE-SD's indexed gate covers this 3D BF16 modulation contract."""
    return (
        current_omni_platform.is_npu()
        and x.ndim == 3
        and branch.shape == x.shape
        and gate_table.ndim == 3
        and gate_table.shape[0] == x.shape[0]
        and gate_table.shape[1] > 0
        and gate_table.shape[2] == x.shape[2]
        and mod_index.shape == (x.shape[1],)
        and mod_index.dtype in (torch.int32, torch.int64)
        and x.shape[0] > 0
        and x.shape[1] > 0
        and x.shape[2] > 0
        and x.device.type == "npu"
        and gate_table.device == x.device
        and branch.device == x.device
        and mod_index.device == x.device
        and x.dtype == torch.bfloat16
        and gate_table.dtype == torch.bfloat16
        and branch.dtype == torch.bfloat16
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and _indexed_gate_available()
        and _supported_indexed_gate_device(x.device.index or 0)
    )


def apply_indexed_modulation_gate(
    x: Tensor,
    gate_table: Tensor,
    branch: Tensor,
    mod_index: Tensor,
) -> Tensor:
    """Return ``x + gate_table[:, mod_index] * branch`` without gathering the gate.

    ``gate_table`` is ``[B, K, C]`` and ``mod_index`` selects one table row per
    sequence token ``[T]``. On supported Ascend NPUs with BF16 inputs and
    MindIE-SD available, the batch's table rows are concatenated into 2D rows
    for MindIE-SD's indexed gate; unsupported dtypes, devices, or contracts
    fall back natively.
    """
    if not can_fuse_indexed_modulation_gate(x, gate_table, branch, mod_index):
        return x + gate_table[:, mod_index] * branch
    batch, seq_len, hidden = x.shape
    table_rows = gate_table.shape[1]
    indices = mod_index
    if batch > 1:
        batch_offsets = torch.arange(batch, device=x.device, dtype=indices.dtype).mul_(table_rows)
        indices = (indices.unsqueeze(0) + batch_offsets.unsqueeze(1)).reshape(-1)
    return indexed_gate(
        x.contiguous().reshape(batch * seq_len, hidden),
        gate_table.contiguous().reshape(batch * table_rows, hidden),
        branch.contiguous().reshape(batch * seq_len, hidden),
        indices,
    ).reshape(batch, seq_len, hidden)


class Flux3AscendKernelAdapter(Flux3KernelAdapter):
    """Flux3 block ops backed by MindIE-SD kernels on Ascend NPU."""

    backend = "mindiesd"

    def __init__(self, qk_norm_rope: QKNormRopeFn) -> None:
        super().__init__(qk_norm_rope)

    def qkv_qknorm_rope(self, block, prepared_input, rope: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        qkv, _ = block.qkv(prepared_input)
        query_norm = block.norm.query_norm
        key_norm = block.norm.key_norm
        if (
            qkv.ndim == 3
            and block.head_dim > 0
            and qkv.shape[-1] > 0
            and qkv.shape[-1] % block.head_dim == 0
            and isinstance(query_norm, RMSNorm)
            and isinstance(key_norm, RMSNorm)
            and query_norm.weight is not None
            and key_norm.weight is not None
            and query_norm.variance_epsilon == key_norm.variance_epsilon
        ):
            packed = qkv.unflatten(-1, (-1, block.head_dim))
            head_counts = (block.num_heads_local, block.num_kv_heads_local, block.num_kv_heads_local)
            if can_fuse_eagle_qkv_qknorm_rope(
                packed,
                rope,
                query_norm.weight,
                key_norm.weight,
                head_counts=head_counts,
                head_dim=block.head_dim,
                eps=query_norm.variance_epsilon,
            ):
                return eagle_qkv_qknorm_rope(
                    packed,
                    rope,
                    query_norm.weight,
                    key_norm.weight,
                    head_counts=head_counts,
                    head_dim=block.head_dim,
                    eps=query_norm.variance_epsilon,
                )
        return self.split_qkv_qknorm_rope(block, qkv, rope)


__all__ = [
    "Flux3AscendKernelAdapter",
    "apply_indexed_modulation_gate",
    "can_fuse_eagle_qkv_qknorm_rope",
    "can_fuse_group_norm_silu",
    "can_fuse_indexed_modulation_gate",
    "eagle_qkv_qknorm_rope",
    "eagle_qkv_qknorm_rope_available",
    "group_norm_silu_npu",
]

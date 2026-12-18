# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional MindIE-SD adapter for MAGI-2 Preview on Ascend 950."""

import torch

from vllm_omni.platforms.npu import is_a5

from ...common_layers import ModalityDispatcher
from .normalization import MultiModalityRMSNorm

try:
    from mindiesd import indexed_split_qkv_norm_rope
except ImportError:
    indexed_split_qkv_norm_rope = None


def try_fused_qkv(
    qkv: torch.Tensor,
    rope: torch.Tensor,
    dispatcher: ModalityDispatcher,
    q_norm: MultiModalityRMSNorm,
    k_norm: MultiModalityRMSNorm,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Read grouped QKV and emit original-order THD tensors, or defer to the existing path."""
    if (
        indexed_split_qkv_norm_rope is None
        or qkv.ndim != 2
        or torch.is_grad_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or not is_a5(qkv.device)
    ):
        return None

    import torch_npu

    inv, mods = dispatcher.inv_permute_mapping, dispatcher.modality_mapping
    wq, wk = q_norm.weight, k_norm.weight
    n = qkv.size(0)
    max_rows_int32 = (2**31 - 1) // 9216
    if not (
        0 < n <= max_rows_int32
        and qkv.shape == (n, 9216)
        and qkv.dtype == dtype == torch.bfloat16
        and rope.shape == (n, 96)
        and rope.dtype == wq.dtype == wk.dtype == torch.float32
        and inv.shape == mods.shape == (n,)
        and inv.dtype in (torch.int32, torch.int64)
        and mods.dtype in (torch.int32, torch.int64)
        and dispatcher.num_modalities == len(dispatcher.group_size_cpu) == 3
        and q_norm.num_patterns == k_norm.num_patterns == 1
        and q_norm.dim == k_norm.dim == 128
        and q_norm.out_dtype == k_norm.out_dtype == torch.float32
        and q_norm.num_modality == k_norm.num_modality in (1, 3)
        and wq.shape == wk.shape == (q_norm.num_modality * 128,)
        and q_norm.eps == k_norm.eps
        and all(
            t.device == qkv.device and t.is_contiguous() and torch_npu.get_npu_format(t) == 2
            for t in (qkv, rope, inv, mods, wq, wk)
        )
    ):
        return None

    try:
        return indexed_split_qkv_norm_rope(qkv, wq, wk, rope, inv, mods, eps=q_norm.eps, validate_indices=False)
    except NotImplementedError:
        return None

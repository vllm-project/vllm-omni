# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""BF16 SLA with explicit block selection on Ascend A5."""

import torch
from torch import nn
from vllm.logger import init_logger

from .sla_block_map import protected_block_mask

logger = init_logger(__name__)


class MindIESDBF16SLA(nn.Module):
    def __init__(self, provider: nn.Module) -> None:
        super().__init__()
        from mindiesd.layers._custom_ops import block_sparse_attention
        from mindiesd.layers.flash_attn.sparse_linear_attn_triton import get_block_map
        from mindiesd.utils.get_platform import is_a5_device

        if not is_a5_device() or provider.proj_l.in_features not in (64, 128):
            raise ValueError("BF16 SLA prefix protection requires Ascend A5 and head dimension 64 or 128.")
        self.proj_l = provider.proj_l
        self.feature_map_q = provider.feature_map_q
        self.feature_map_k = provider.feature_map_k
        self.topk = provider.topk
        self.BLKQ, self.BLKK = provider.BLKQ, provider.BLKK
        self._block_map = get_block_map
        self._sparse_attention = block_sparse_attention

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        prefix_tokens: int | None = None,
    ) -> torch.Tensor:
        if prefix_tokens is None:
            mask, _, _ = self._block_map(q, k, self.topk, self.BLKQ, self.BLKK)
        else:
            mask = protected_block_mask(
                q, k, topk=self.topk, blkq=self.BLKQ, blkk=self.BLKK, prefix_tokens=prefix_tokens
            )
        sparse, _ = self._sparse_attention(
            query=q,
            key=k,
            value=v,
            block_sparse_mask=mask,
            block_shape=[self.BLKQ, self.BLKK],
            q_input_layout="BNSD",
            kv_input_layout="BNSD",
            num_key_value_heads=k.size(1),
            scale_value=q.size(-1) ** -0.5,
            inner_precise=4,
            softmax_lse_flag=0,
        )
        q_feature = self.feature_map_q(q).contiguous().to(torch.bfloat16)
        k_feature = self.feature_map_k(k).contiguous().to(torch.bfloat16)
        kv = k_feature.transpose(-1, -2) @ v
        denominator = 1e-5 + (q_feature * k_feature.sum(dim=-2, keepdim=True)).sum(dim=-1, keepdim=True)
        linear = (q_feature @ kv) / denominator
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            linear = self.proj_l(linear)
        logger.info_once("Executed MindIE-SD BF16 SparseLinearAttention with explicit block mask")
        return (sparse + linear).to(q.dtype)

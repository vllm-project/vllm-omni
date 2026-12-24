# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math
from collections.abc import Callable

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)


def load_block_sparse_ops(
    path: str,
) -> tuple[Callable[..., tuple[torch.Tensor, object]], Callable[..., tuple[torch.Tensor, object, object]]]:
    try:
        from mindiesd.layers._custom_ops import block_sparse_attention
        from mindiesd.layers.flash_attn.sparse_linear_attn_triton import get_block_map
    except (ImportError, AttributeError) as exc:
        raise ImportError(
            f"{path} requires MindIE-SD exporting mindiesd.layers._custom_ops.block_sparse_attention "
            "and mindiesd.layers.flash_attn.sparse_linear_attn_triton.get_block_map. "
            "Use a compatible MindIE-SD, torch-npu and triton-ascend stack."
        ) from exc
    return block_sparse_attention, get_block_map


def _prefix_block_mask(scores: torch.Tensor, prefix_blocks: int, topk: float) -> tuple[torch.Tensor, int]:
    """Keep prefix KV and apply top-k only to the remaining video columns."""
    total_blocks = scores.size(-1)
    if not 0 < prefix_blocks <= total_blocks:
        raise ValueError("SLA prefix block count is outside the valid KV blocks.")
    video_blocks = total_blocks - prefix_blocks
    mask = torch.zeros_like(scores, dtype=torch.int8)
    mask[..., :prefix_blocks] = 1
    if not video_blocks:
        return mask, 0
    kept = max(1, int(topk * video_blocks))
    indices = scores[..., prefix_blocks:].topk(kept, dim=-1, sorted=False).indices
    mask.scatter_(-1, indices + prefix_blocks, 1)
    return mask, kept


def protected_block_mask(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    topk: float,
    blkq: int,
    blkk: int,
    prefix_tokens: int,
) -> torch.Tensor:
    try:
        from mindiesd.layers.flash_attn.sparse_linear_attn_triton import mean_pool
    except (ImportError, AttributeError) as exc:
        raise ImportError(
            "SLA prefix KV protection requires MindIE-SD exporting "
            "mindiesd.layers.flash_attn.sparse_linear_attn_triton.mean_pool. "
            "Use a compatible MindIE-SD and triton-ascend stack."
        ) from exc

    pooled_q = mean_pool(q, blkq)
    pooled_k = mean_pool(k - k.mean(dim=-2, keepdim=True), blkk)
    scores = pooled_q @ pooled_k.transpose(-1, -2)
    protected = math.ceil(prefix_tokens / blkk)
    mask, kept = _prefix_block_mask(scores, protected, topk)
    logger.info_once(
        "SLA prefix KV protected: kv_blocks=%d protected_blocks=%d video_kept=%d kept_blocks=%d",
        mask.size(-1),
        protected,
        kept,
        protected + kept,
    )
    return mask

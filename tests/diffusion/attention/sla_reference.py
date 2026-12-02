# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Small explicit CPU oracles for the SLA sparse and linear branches."""

import torch
import torch.nn.functional as F


def fp8_roundtrip_reference(tensor: torch.Tensor, block_size: int) -> torch.Tensor:
    """Quantize individual head/block rows, independently of batched scale layout.

    The device primitive supplies its dequantization scale. Byte storage is
    interpreted as E4M3 on CPU before multiplying by that scale; no production
    grouping, scale reshape or sparse kernel is used to form this reference.
    """
    import torch_npu

    result = torch.empty(tensor.shape, dtype=torch.float32)
    for batch in range(tensor.shape[0]):
        for head in range(tensor.shape[1]):
            for start in range(0, tensor.shape[2], block_size):
                stop = min(start + block_size, tensor.shape[2])
                row = tensor[batch, head, start:stop]
                row = F.pad(row, (0, 0, 0, block_size - row.shape[0])).reshape(1, -1).contiguous()
                encoded, scale = torch_npu.npu_dynamic_quant(row, dst_type=torch_npu.float8_e4m3fn)
                decoded = encoded.cpu().view(torch.float8_e4m3fn).float() * scale.float().cpu().item()
                result[batch, head, start:stop] = decoded.reshape(block_size, -1)[: stop - start]
    return result


def sparse_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_mask: torch.Tensor,
    blkq: int,
    blkk: int,
) -> torch.Tensor:
    """Evaluate selected token relations without calling a sparse attention kernel."""
    q, k, v = (tensor.detach().float().cpu() for tensor in (q, k, v))
    mask = block_mask.cpu()
    result = torch.empty_like(q)
    for batch in range(q.shape[0]):
        for head in range(q.shape[1]):
            for block in range(mask.shape[-2]):
                start, stop = block * blkq, min((block + 1) * blkq, q.shape[2])
                selected = mask[batch, head, block].nonzero().flatten().tolist()
                if not selected:
                    raise ValueError("reference requires at least one selected KV block per query block")
                rows = torch.cat(
                    [torch.arange(index * blkk, min((index + 1) * blkk, k.shape[2])) for index in selected]
                )
                scores = q[batch, head, start:stop] @ k[batch, head, rows].T / q.shape[-1] ** 0.5
                result[batch, head, start:stop] = scores.softmax(-1) @ v[batch, head, rows]
    return result


def linear_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Preserve BF16 branch boundaries and the autocast projection for softmax SLA."""
    q, k, v = (tensor.detach().cpu().to(torch.bfloat16) for tensor in (q, k, v))
    q_feature, k_feature = q.softmax(-1), k.softmax(-1)
    summary = k_feature.transpose(-1, -2) @ v
    denominator = 1e-5 + (q_feature * k_feature.sum(-2, keepdim=True)).sum(-1, keepdim=True)
    linear = (q_feature @ summary) / denominator
    return F.linear(linear, weight.detach().cpu().to(torch.bfloat16), bias.detach().cpu().to(torch.bfloat16)).float()

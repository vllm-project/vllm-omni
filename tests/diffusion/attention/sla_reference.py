# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Small explicit CPU oracles for the SLA sparse and linear branches."""

import torch
import torch.nn.functional as F


def video_mask_reference(
    q: torch.Tensor, k: torch.Tensor, *, blkq: int, blkk: int, prefix_blocks: int, keep: int
) -> torch.Tensor:
    """Rank video tiles by averaging centered token-pair scores on CPU."""
    q, k = (x.detach().cpu().float() for x in (q, k))
    scores = q @ k.transpose(-1, -2)
    scores -= scores.mean(dim=-1, keepdim=True)
    tiles = F.avg_pool2d(scores, (blkq, blkk), ceil_mode=True, count_include_pad=False)
    video = tiles[..., prefix_blocks:]
    cutoff = video.sort(descending=True).values[..., keep - 1 : keep]
    selected = video >= cutoff
    assert torch.all(selected.sum(-1) == keep), "ambiguous video block ranking at the cutoff"
    return selected.to(torch.int8)


def fp8_block_reference(tensor: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize individual head/block rows independently of the batched layout.

    Return CPU E4M3 values and one FP32 dequantization scale per block. Keeping
    them separate also lets the attention oracle model Fixpipe scale precision.
    """
    import torch_npu

    values = torch.empty(tensor.shape, dtype=torch.float32)
    count = (tensor.shape[2] + block_size - 1) // block_size
    scales = torch.empty(*tensor.shape[:2], count)
    for batch in range(tensor.shape[0]):
        for head in range(tensor.shape[1]):
            for index, start in enumerate(range(0, tensor.shape[2], block_size)):
                stop = min(start + block_size, tensor.shape[2])
                row = tensor[batch, head, start:stop]
                row = F.pad(row, (0, 0, 0, block_size - row.shape[0])).reshape(1, -1).contiguous()
                encoded, scale = torch_npu.npu_dynamic_quant(row, dst_type=torch_npu.float8_e4m3fn)
                values[batch, head, start:stop] = (
                    encoded.cpu().view(torch.float8_e4m3fn).float().reshape(block_size, -1)[: stop - start]
                )
                scales[batch, head, index] = scale.float().cpu().item()
    return values, scales


def fp8_roundtrip_reference(tensor: torch.Tensor, block_size: int) -> torch.Tensor:
    values, scales = fp8_block_reference(tensor, block_size)
    return values * scales.repeat_interleave(block_size, -1)[..., : tensor.shape[2], None]


def fixpipe_scale_reference(scale: torch.Tensor) -> torch.Tensor:
    """A5 QUANT_PRE M1 consumes FP32 scale bits 13..31, discarding bits 0..12."""
    return scale.float().contiguous().view(torch.int32).bitwise_and(-8192).view(torch.float32)


def _fp8_online_reduce(
    score_tiles: list[torch.Tensor],
    value_tiles: list[torch.Tensor],
    v_scales: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    rows = score_tiles[0].shape[0]
    running_max = torch.full((rows, 1), -torch.inf)
    denominator = torch.zeros_like(running_max)
    numerator = torch.zeros_like(value_tiles[0][:1]).expand(rows, -1)
    for scores, values, v_scale in zip(score_tiles, value_tiles, v_scales, strict=True):
        scores = (scores.to(torch.bfloat16) * scale).float()
        updated_max = torch.maximum(running_max, scores.amax(-1, keepdim=True))
        rescale = (running_max - updated_max).exp()
        exponent = (scores - updated_max).exp()
        denominator = denominator * rescale + exponent.sum(-1, keepdim=True)
        weights = (exponent * 448).to(torch.float8_e4m3fn).float()
        numerator = numerator * rescale + (weights @ values) * fixpipe_scale_reference(v_scale)
        running_max = updated_max
    return numerator / (denominator * 448)


def sparse_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_mask: torch.Tensor,
    blkq: int,
    blkk: int,
    *,
    precision: str = "fp32",
    dequant_scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Evaluate selected relations, optionally including A5 CANN rounding.

    ``fp32`` is the ideal formula. The A5 paths store QK in BF16, multiply
    by a BF16 attention scale, and round exponent weights before PV, keeping
    the unrounded FP32 row sum. FP8 takes raw E4M3 values plus block scales:
    QK and PV dequantization scales pass through Fixpipe; exponent weights
    use E4M3 with a static 448 multiplier. The FP8 oracle visits each selected
    KV block in mask order and rescales the running numerator and denominator
    when the row maximum changes.
    """
    if precision not in ("fp32", "bf16", "fp8"):
        raise ValueError("reference precision must be fp32, bf16 or fp8")
    if precision == "fp8" and dequant_scales is None:
        raise ValueError("FP8 reference requires raw E4M3 values and block dequantization scales")
    q, k, v = (tensor.detach().float().cpu() for tensor in (q, k, v))
    if dequant_scales is not None:
        dequant_scales = tuple(scale.detach().float().cpu() for scale in dequant_scales)
    mask = block_mask.cpu()
    result = torch.empty_like(q)
    for batch in range(q.shape[0]):
        for head in range(q.shape[1]):
            for block in range(mask.shape[-2]):
                start, stop = block * blkq, min((block + 1) * blkq, q.shape[2])
                selected = mask[batch, head, block].nonzero().flatten().tolist()
                if not selected:
                    raise ValueError("reference requires at least one selected KV block per query block")
                tiles = [slice(index * blkk, min((index + 1) * blkk, k.shape[2])) for index in selected]
                score_tiles = []
                for index, rows in zip(selected, tiles):
                    tile_scores = q[batch, head, start:stop] @ k[batch, head, rows].T
                    if precision == "fp8":
                        assert dequant_scales is not None
                        q_scale, k_scale, _ = dequant_scales
                        tile_scores *= fixpipe_scale_reference(
                            q_scale[batch, head, block] * k_scale[batch, head, index]
                        )
                    score_tiles.append(tile_scores)
                value_tiles = [v[batch, head, rows] for rows in tiles]
                scale = torch.tensor(q.shape[-1] ** -0.5, dtype=torch.bfloat16)
                if precision == "fp8":
                    assert dequant_scales is not None
                    output = _fp8_online_reduce(
                        score_tiles, value_tiles, dequant_scales[2][batch, head, selected], scale
                    )
                else:
                    scores = torch.cat(score_tiles, -1)
                    values = torch.cat(value_tiles)
                    if precision == "fp32":
                        output = (scores / q.shape[-1] ** 0.5).softmax(-1) @ values
                    else:
                        scores = (scores.to(torch.bfloat16) * scale).float()
                        exponent = (scores - scores.amax(-1, keepdim=True)).exp()
                        output = (exponent.to(torch.bfloat16).float() @ values) / exponent.sum(-1, keepdim=True)
                result[batch, head, start:stop] = output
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

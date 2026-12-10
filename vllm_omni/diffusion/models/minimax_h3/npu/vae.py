# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Issue independent native decoder projections as a group on Ascend."""

from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F
from vllm.logger import init_logger

logger = init_logger(__name__)
_NATIVE_LINEAR_FORWARD = nn.Linear.forward


def _grouped_linear(tiles: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    import torch_npu

    count = len(tiles)
    values = torch_npu.npu_grouped_matmul(
        list(tiles.unbind()), [weight.t()] * count, bias=[bias.float()] * count, split_item=0, group_type=-1
    )
    return torch.stack(values)


@lru_cache(maxsize=128)
def _matches_tile_linear(device: torch.device, count: int, rows: int, columns: int, inner: int) -> bool:
    # Preserve the released per-tile biased GEMM, including its BF16 rounding.
    # The native grouped kernel can select a different accumulation schedule
    # as either tile dimensions or the number of independent matrices changes.
    generator = torch.Generator(device=device).manual_seed(536918)
    options = {"device": device, "dtype": torch.bfloat16, "generator": generator}
    try:
        weight = torch.randn(columns, inner, **options)
        bias = torch.randn(columns, **options)
        tiles = torch.randn(count, rows, inner, **options)
        actual = _grouped_linear(tiles, weight, bias)
        matches = all(
            torch.equal(x.view(torch.int16), F.linear(tile, weight, bias).view(torch.int16))
            for x, tile in zip(actual.split(1), tiles.split(1), strict=True)
        )
    except torch.OutOfMemoryError:
        logger.info_once("MiniMax H3 decoder linear witness ran out of memory for %s", (count, rows, columns, inner))
        return False
    if not matches:
        logger.info_once("MiniMax H3 decoder linear witness rejected shape %s", (count, rows, columns, inner))
    return matches


def grouped_decoder_linear(linear: nn.Linear, tiles: torch.Tensor) -> torch.Tensor | None:
    import torch_npu

    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.npu.get_device_name(tiles.device.index) != "Ascend910B1"
        or not callable(getattr(torch_npu, "npu_grouped_matmul", None))
        or not torch.is_autocast_enabled("npu")
        or torch.get_autocast_dtype("npu") != torch.bfloat16
        or tiles.ndim != 3
        or len(tiles) < 2
        or tiles.dtype != torch.bfloat16
        or not tiles.is_contiguous()
        or type(linear) is not nn.Linear
        or getattr(linear.forward, "__func__", None) is not _NATIVE_LINEAR_FORWARD
        or linear._forward_hooks
        or linear._forward_pre_hooks
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or linear.weight.device != tiles.device
        or linear.weight.dtype != tiles.dtype
        or not linear.weight.is_contiguous()
        or torch_npu.get_npu_format(linear.weight) != 2
        or linear.bias is None
        or linear.bias.dtype != tiles.dtype
        or not linear.bias.is_contiguous()
        or any(size % 16 for size in linear.weight.shape)
    ):
        return None
    count, rows, inner = tiles.shape
    if not _matches_tile_linear(tiles.device, count, rows, linear.out_features, inner):
        return None
    return _grouped_linear(tiles, linear.weight, linear.bias)

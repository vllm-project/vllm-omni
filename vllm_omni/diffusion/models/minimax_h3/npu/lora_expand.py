# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import torch


def _eligible_layout(y: torch.Tensor, buffer: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        y.device.type == "npu"
        and y.dtype == torch.bfloat16
        and y.stride(1) == 1
        and y.size(1) in (5376, 7168, 14336)
        and buffer.size(1) == 128
        and buffer.is_contiguous()
        and weight.is_contiguous()
    )


def expand(y: torch.Tensor, buffer: torch.Tensor, weight: torch.Tensor) -> None:
    rows = y.size(0)
    if torch.compiler.is_compiling() or not 4096 <= rows <= 6144 or rows % 8 or not _eligible_layout(y, buffer, weight):
        torch.addmm(y, buffer, weight.t(), out=y)
        return
    for start in range(0, rows, 1024):
        tile = y[start : start + 1024]
        torch.addmm(tile, buffer[start : start + 1024], weight.t(), out=tile)


def expand_default(y: torch.Tensor, buffer: torch.Tensor, weight: torch.Tensor) -> None:
    if torch.compiler.is_compiling() or y.size(0) not in (4256, 4312):
        torch.addmm(y, buffer, weight.t(), out=y)
        return
    expand(y, buffer, weight)


def configure(transformer: torch.nn.Module, device: torch.device, *, automatic: bool = False) -> None:
    import torch_npu
    from vllm.distributed import get_tensor_model_parallel_world_size

    if get_tensor_model_parallel_world_size() != 1 or torch_npu.npu.get_device_name(device) != "Ascend910B2":
        return
    for block in transformer.blocks:
        for linear in (block.attn.qkv_proj, block.attn.out_proj, block.mlp.fc1, block.mlp.fc2):
            linear._omni_lora_expand = expand_default if automatic else expand

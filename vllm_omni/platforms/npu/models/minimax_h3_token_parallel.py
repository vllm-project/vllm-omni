# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in token-sharded projections for MiniMax-H3-Image on Ascend."""

from __future__ import annotations

import os
import socket
from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn
from vllm.logger import init_logger
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)

from vllm_omni.diffusion.offloader.config import DIT_COMPONENT, resolve_offload

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel

logger = init_logger(__name__)


def _projections(transformer: MiniMaxH3DiTModel) -> Iterator[nn.Module]:
    for block in transformer.blocks:
        yield from (block.attn.qkv_proj, block.attn.out_proj, block.mlp.fc1, block.mlp.fc2)


class MiniMaxH3ImageTokenParallel:
    """Use the existing TP group to keep residuals split along the token dimension."""

    def __init__(self, transformer: MiniMaxH3DiTModel, group: GroupCoordinator, device: torch.device) -> None:
        import torch_npu

        self.group = group
        self.device = device
        self.world_size = group.world_size
        self._original_projections = tuple((layer, layer.forward) for layer in _projections(transformer))
        self._format = torch_npu.get_npu_format
        self._capturing = torch_npu.npu.is_current_stream_capturing
        self._gather_mm = torch_npu.npu_all_gather_base_mm
        self._mm_scatter = torch_npu.npu_mm_reduce_scatter_base
        self._comm = group.device_group._get_backend(device).get_hccl_comm_name(group.rank)

    def _is_nd(self, tensor: torch.Tensor) -> bool:
        layout = self._format(tensor)
        return layout == 2 or str(layout) == "ND"

    def _supports_projection(self, layer: nn.Module) -> bool:
        if isinstance(layer, BaseLayerWithLoRA) or not isinstance(
            layer, (QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear)
        ):
            return False
        if (
            not isinstance(layer.quant_method, UnquantizedLinearMethod)
            or layer.bias is not None
            or getattr(layer, "custom_op", None) is not None
            or layer._forward_pre_hooks
            or layer._forward_hooks
        ):
            return False
        if isinstance(layer, RowParallelLinear):
            if not layer.input_is_parallel or not layer.reduce_results:
                return False
            expected_shape = (layer.output_size, layer.input_size_per_partition)
        else:
            if layer.gather_output:
                return False
            expected_shape = (layer.output_size_per_partition, layer.input_size)
        weight = layer.weight
        return (
            weight.device == self.device
            and weight.dtype == torch.bfloat16
            and weight.shape == expected_shape
            and 256 <= weight.shape[1] < 65535
            and weight.is_contiguous()
            and self._is_nd(weight)
        )

    def _eligible_rows(self, transformer: MiniMaxH3DiTModel, hidden: torch.Tensor, eligible: bool) -> int:
        rows = hidden.shape[0]
        if (
            not eligible
            or hidden.device != self.device
            or hidden.dtype != torch.bfloat16
            or rows < 2048
            or rows % self.world_size
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("npu")
            or not self._is_nd(hidden)
        ):
            return 0
        live_projections = tuple(_projections(transformer))
        if not self._original_projections or len(live_projections) != len(self._original_projections):
            return 0
        for layer, (original, forward) in zip(live_projections, self._original_projections, strict=True):
            if isinstance(layer, BaseLayerWithLoRA) or layer is not original or layer.forward != forward:
                return 0
            if not self._supports_projection(layer):
                return 0
        return rows

    def should_shard(self, transformer: MiniMaxH3DiTModel, hidden: torch.Tensor, *, eligible: bool) -> bool:
        if torch.compiler.is_compiling() or self._capturing():
            return False
        rows = self._eligible_rows(transformer, hidden, eligible)
        vote = torch.tensor((rows, -rows), dtype=torch.int64, device="cpu")
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
        min_rows, neg_max_rows = vote.tolist()
        if min_rows <= 0 or min_rows != -neg_max_rows:
            return False
        logger.info_once("MiniMax-H3-Image is using fused Ascend TP2 token-parallel projections")
        return True

    def split(self, value: torch.Tensor) -> torch.Tensor:
        return value.chunk(self.world_size, dim=0)[self.group.rank_in_group]

    def gather(self, value: torch.Tensor) -> torch.Tensor:
        return self.group.all_gather(value, dim=0)

    def column(self, value: torch.Tensor, layer: QKVParallelLinear | MergedColumnParallelLinear) -> torch.Tensor:
        output, _ = self._gather_mm(
            value.contiguous(), layer.weight.t(), self._comm, self.world_size, gather_output=False, comm_mode="ai_cpu"
        )
        return output

    def row(self, value: torch.Tensor, layer: RowParallelLinear) -> torch.Tensor:
        return self._mm_scatter(value.contiguous(), layer.weight.t(), self._comm, self.world_size, comm_mode="ai_cpu")


def apply_minimax_h3_image_token_parallel(model: nn.Module, od_config: OmniDiffusionConfig) -> None:
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline

    if not isinstance(model, MiniMaxH3ImagePipeline):
        return
    enabled = (od_config.additional_config or {}).get("npu_h3_dit_token_parallel", False)
    if type(enabled) is not bool:
        raise ValueError("npu_h3_dit_token_parallel must be a bool")
    if not enabled:
        return

    parallel = od_config.parallel_config
    if (
        parallel.tensor_parallel_size != 2
        or parallel.sequence_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or resolve_offload(od_config).offloads(DIT_COMPONENT)
    ):
        logger.warning("MiniMax-H3-Image token parallelism requires a resident DiT with TP2, USP1 and PP1")
        return

    import torch_npu
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    if group.world_size != 2:
        return
    npu = torch_npu.npu
    device = model.device
    index = device.index if device.index is not None else npu.current_device()
    local_supported = (
        npu.device_count() == 2
        and index in (0, 1)
        and npu.get_device_name(index) == "Ascend910B3"
        and callable(getattr(npu, "is_current_stream_capturing", None))
        and callable(getattr(npu, "can_device_access_peer", None))
        and npu.can_device_access_peer(index, 1 - index)
        and callable(getattr(torch_npu, "get_npu_format", None))
        and callable(getattr(torch_npu, "npu_all_gather_base_mm", None))
        and callable(getattr(torch_npu, "npu_mm_reduce_scatter_base", None))
        and dist.get_backend(group.device_group) == "hccl"
    )
    peers: list[tuple[str, str | None, int, bool] | None] = [None] * group.world_size
    dist.all_gather_object(
        peers,
        (socket.gethostname(), os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), index, local_supported),
        group=group.cpu_group,
    )
    left, right = peers
    if not (left and right and left[3] and right[3] and left[:2] == right[:2] and left[2] != right[2]):
        logger.warning(
            "MiniMax-H3-Image token parallelism requires two locally visible Ascend910B3 devices "
            "with peer access and the torch-npu fused collective APIs. Using native TP."
        )
        return
    model.transformer._npu_token_parallel = MiniMaxH3ImageTokenParallel(
        model.transformer, group, torch.device("npu", index)
    )

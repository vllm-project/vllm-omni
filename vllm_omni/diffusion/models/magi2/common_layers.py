# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Checkpoint-compatible native layers for MAGI-2 Preview.

The grouped-linear, normalization, Fourier, and mHC formulas are adapted from
SandAI's Apache-2.0 preview implementation.  They have been modified to remove
MagiCompiler and external Triton runtime dependencies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni.diffusion.layers.swiglu7 import SwiGLU7

from .parallel import Magi2ParallelGroup, get_magi2_tp_group
from .sd import Magi2MXMethod

if TYPE_CHECKING:
    from vllm_omni.platforms.npu.quant.mx_weight import GroupedMXWeightSpec

_swiglu7_op = SwiGLU7()


def swiglu7(
    x: torch.Tensor,
    alpha: float = 1.702,
    limit: float = 7.0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Released GPT-OSS-style clamped SwiGLU activation."""

    # Keep the native expression visible to torch.compile while dispatching
    # the fused CustomOp for eager inference.
    if not torch.compiler.is_compiling():
        return _swiglu7_op(x, alpha, limit, out_dtype)
    return _swiglu7_op.forward_native(x, alpha, limit, out_dtype)


class ModalityDispatcher:
    """Precompute stable modality grouping and inverse permutation metadata."""

    def __init__(self, modality_mapping: torch.Tensor, num_modalities: int) -> None:
        if modality_mapping.ndim != 1:
            raise ValueError("modality mapping must be a one-dimensional tensor")
        self.modality_mapping = modality_mapping
        self.num_modalities = num_modalities
        self.permute_mapping = torch.argsort(modality_mapping, stable=True)
        self.inv_permute_mapping = torch.argsort(self.permute_mapping)
        self.permuted_modality_mapping = modality_mapping.index_select(0, self.permute_mapping)
        self.group_size = torch.bincount(self.permuted_modality_mapping.long(), minlength=num_modalities).to(
            torch.int32
        )
        self.group_size_cpu = [int(value) for value in self.group_size.cpu().tolist()]
        self.cu_group_sizes = F.pad(torch.cumsum(self.group_size, dim=0), (1, 0))

    def dispatch(self, tensor: torch.Tensor) -> list[torch.Tensor]:
        return list(torch.split(tensor, self.group_size_cpu, dim=0))

    @staticmethod
    def undispatch(*groups: torch.Tensor) -> torch.Tensor:
        return torch.cat(groups, dim=0)

    def permute(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.index_select(0, self.permute_mapping)

    def inverse_permute(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.index_select(0, self.inv_permute_mapping)


class Magi2GroupedLinear(nn.Module):
    """Modality-grouped linear with flattened [modality * N, K] checkpoint rows."""

    def create_grouped_quant_method(self, prefix: str, spec: GroupedMXWeightSpec) -> Magi2MXMethod:
        return Magi2MXMethod(spec, "grouped_linear")

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        num_experts: int = 1,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        parallel_mode: str | None = None,
        qkv_splits: tuple[int, int, int] | None = None,
        tp_group: Magi2ParallelGroup | None = None,
        quant_config: object | None = None,
        prefix: str | None = None,
    ) -> None:
        super().__init__()
        if parallel_mode not in (None, "column", "row"):
            raise ValueError(f"unknown MAGI-2 linear parallel mode {parallel_mode!r}")
        if qkv_splits is not None and parallel_mode != "column":
            raise ValueError("segmented QKV slicing requires column parallelism")
        if qkv_splits is not None and sum(qkv_splits) != out_features:
            raise ValueError("QKV splits must sum to out_features")
        self.in_features = in_features
        self.out_features = out_features
        self.num_experts = num_experts
        self.parallel_mode = parallel_mode
        self.qkv_splits = qkv_splits
        self.tp_group = tp_group or get_magi2_tp_group()
        self.local_in_features = in_features
        self.local_out_features = out_features
        if parallel_mode == "column" and self.tp_group.world_size > 1:
            split_dims = qkv_splits or (out_features,)
            if any(size % self.tp_group.world_size for size in split_dims):
                raise ValueError(
                    f"column-parallel output dimensions {split_dims} must divide TP={self.tp_group.world_size}"
                )
            self.local_out_features = sum(size // self.tp_group.world_size for size in split_dims)
        elif parallel_mode == "row" and self.tp_group.world_size > 1:
            if in_features % self.tp_group.world_size:
                raise ValueError(f"row-parallel input {in_features} must divide TP={self.tp_group.world_size}")
            self.local_in_features = in_features // self.tp_group.world_size

        self.mx_method: Magi2MXMethod | None = None
        if quant_config is not None:
            if not prefix:
                raise ValueError("MAGI-2 quantized grouped linear requires a checkpoint prefix")
            self.mx_method = quant_config.get_quant_method(self, prefix)
        shape = (num_experts * self.local_out_features, self.local_in_features)
        if self.mx_method is not None:
            if bias:
                raise ValueError("MAGI-2 quantized grouped linear does not support bias")
            self.mx_method.create_weights(self, "weight", shape, device)
        else:
            self.weight = nn.Parameter(torch.empty(shape, dtype=dtype, device=device))
        if bias:
            bias_features = self.local_out_features if parallel_mode == "column" else out_features
            self.bias = nn.Parameter(torch.empty(num_experts * bias_features, dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)
        if self.tp_group.world_size > 1 and parallel_mode is not None:
            self.weight.checkpoint_weight_transform = self.shard_checkpoint_weight
            if self.bias is not None and parallel_mode == "column":
                self.bias.checkpoint_weight_transform = self.shard_checkpoint_bias

            if self.mx_method is not None and self.mx_method.spec.offline:
                self.weight_scale.checkpoint_weight_transform = self.shard_checkpoint_scale

    def _column_slices(self) -> tuple[tuple[int, int], ...]:
        splits = self.qkv_splits or (self.out_features,)
        offsets: list[tuple[int, int]] = []
        base = 0
        for size in splits:
            local = size // self.tp_group.world_size
            start = base + self.tp_group.rank * local
            offsets.append((start, start + local))
            base += size
        return tuple(offsets)

    def shard_checkpoint_weight(self, checkpoint_tensor: torch.Tensor) -> torch.Tensor:
        """Convert the released grouped weight into this TP rank's shard."""

        spec = self.mx_method.spec if self.mx_method is not None else None
        return self._shard_rows(checkpoint_tensor, spec.pack_factor if spec is not None and spec.offline else 1)

    def shard_checkpoint_scale(self, checkpoint_tensor: torch.Tensor) -> torch.Tensor:
        return self._shard_rows(checkpoint_tensor, 32)

    def _shard_rows(self, checkpoint_tensor: torch.Tensor, pack: int) -> torch.Tensor:
        local_shape = (self.num_experts * self.local_out_features, self.local_in_features // pack)
        if tuple(checkpoint_tensor.shape) == local_shape:
            return checkpoint_tensor
        in_features = self.in_features // pack
        expected = (self.num_experts * self.out_features, in_features)
        if tuple(checkpoint_tensor.shape) != expected:
            raise ValueError(
                f"grouped linear checkpoint has shape {tuple(checkpoint_tensor.shape)}, expected {expected}"
            )
        grouped = checkpoint_tensor.view(self.num_experts, self.out_features, in_features)
        if self.parallel_mode == "column":
            shards = [grouped[:, start:end] for start, end in self._column_slices()]
            return torch.cat(shards, dim=1).reshape(self.num_experts * self.local_out_features, in_features)
        if self.parallel_mode == "row":
            packed_local = self.local_in_features // pack
            start = self.tp_group.rank * packed_local
            return grouped[:, :, start : start + packed_local].reshape(
                self.num_experts * self.out_features,
                packed_local,
            )
        return checkpoint_tensor

    def shard_checkpoint_bias(self, checkpoint_tensor: torch.Tensor) -> torch.Tensor:
        if self.bias is None:
            raise ValueError("cannot load bias into a bias-free grouped linear")
        if tuple(checkpoint_tensor.shape) == tuple(self.bias.shape):
            return checkpoint_tensor
        expected = (self.num_experts * self.out_features,)
        if tuple(checkpoint_tensor.shape) != expected:
            raise ValueError(f"grouped linear bias has shape {tuple(checkpoint_tensor.shape)}, expected {expected}")
        grouped = checkpoint_tensor.view(self.num_experts, self.out_features)
        shards = [grouped[:, start:end] for start, end in self._column_slices()]
        return torch.cat(shards, dim=1).reshape(-1)

    def forward(
        self,
        tensor: torch.Tensor,
        modality_dispatcher: ModalityDispatcher | None = None,
    ) -> torch.Tensor:
        if self.num_experts > 1:
            if modality_dispatcher is None:
                raise ValueError("modality_dispatcher is required for grouped linear")
            if modality_dispatcher.num_modalities != self.num_experts:
                raise ValueError("grouped linear expert count does not match modality dispatcher")
        bias_features = self.local_out_features if self.parallel_mode == "column" else self.out_features
        bias = self.bias.view(self.num_experts, bias_features) if self.bias is not None else None
        if self.mx_method is not None:
            groups = (self.num_experts, self.local_out_features, -1)
            if self.num_experts == 1:
                sizes = [tensor.shape[0]]
            else:
                assert modality_dispatcher is not None
                sizes = modality_dispatcher.group_size_cpu
            output = self.mx_method.apply(
                self,
                tensor,
                weight=self.weight.view(groups),
                weight_scale=self.weight_scale.view(groups),
                group_sizes=sizes,
            )
        else:
            weight = self.weight.view(self.num_experts, self.local_out_features, self.local_in_features)
            linear_bias = None if self.parallel_mode == "row" else bias
            if self.num_experts == 1:
                output = F.linear(tensor, weight[0], None if linear_bias is None else linear_bias[0])
            else:
                assert modality_dispatcher is not None
                perm_mod = getattr(modality_dispatcher, "permuted_modality_mapping", None)
                if perm_mod is not None and tensor.ndim >= 2 and self.local_out_features * self.num_experts <= 128:
                    all_out = F.linear(
                        tensor,
                        self.weight,
                        None if linear_bias is None else linear_bias.reshape(-1),
                    )
                    shaped = all_out.view(*tensor.shape[:-1], self.num_experts, self.local_out_features)
                    idx_shape = (perm_mod.shape[0], *([1] * (tensor.ndim - 2)), 1, 1)
                    idx = perm_mod.long().view(*idx_shape).expand(*tensor.shape[:-1], 1, self.local_out_features)
                    output = shaped.gather(-2, idx).squeeze(-2)
                else:
                    inputs = modality_dispatcher.dispatch(tensor)
                    outputs = [
                        F.linear(part, weight[index], None if linear_bias is None else linear_bias[index])
                        for index, part in enumerate(inputs)
                    ]
                    output = torch.cat(outputs, dim=0)

        if self.parallel_mode == "row" and self.tp_group.world_size > 1:
            dist.all_reduce(output, group=self.tp_group.group)
        if self.parallel_mode == "row" and bias is not None:
            if self.num_experts == 1:
                output = output + bias[0]
            else:
                assert modality_dispatcher is not None
                outputs = [part + bias[index] for index, part in enumerate(modality_dispatcher.dispatch(output))]
                output = torch.cat(outputs, dim=0)
        return output


def make_grouped_linear(
    in_features: int,
    out_features: int,
    *,
    num_experts: int = 1,
    bias: bool = False,
    dtype: torch.dtype | None = None,
    parallel_mode: str | None = None,
    qkv_splits: tuple[int, int, int] | None = None,
    quant_config: object | None = None,
    prefix: str | None = None,
) -> Magi2GroupedLinear:
    return Magi2GroupedLinear(
        in_features,
        out_features,
        num_experts=num_experts,
        bias=bias,
        dtype=dtype,
        parallel_mode=parallel_mode,
        qkv_splits=qkv_splits,
        quant_config=quant_config,
        prefix=prefix,
    )


def _frequency_bands(
    num_bands: int,
    *,
    temperature: float,
    device: torch.device | str | None,
) -> torch.Tensor:
    exponent = torch.arange(num_bands, dtype=torch.float32, device=device) / num_bands
    return 1.0 / temperature**exponent


class ElementWiseFourierEmbed(nn.Module):
    """Nine-coordinate Fourier embedding used as MAGI's element-wise RoPE."""

    def __init__(
        self,
        dim: int,
        *,
        temperature: float = 10000.0,
        learnable: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.temperature = temperature
        bands = _frequency_bands(dim // 8, temperature=temperature, device=device).to(dtype)
        if learnable:
            self.bands = nn.Parameter(bands)
        else:
            # ``bands`` is part of the released checkpoint.  Keep it in the
            # parameter namespace so the generic DLO mmap loader can bind it
            # without first materializing a full CPU transformer.  It remains
            # immutable during inference.
            self.bands = nn.Parameter(bands, requires_grad=False)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        if coords.ndim != 2 or coords.shape[-1] != 9:
            raise ValueError("MAGI coordinates must have shape [tokens,9]")
        xyz = coords[:, :3]
        sizes = coords[:, 3:6]
        references = coords[:, 6:9]
        scales = (references - 1) / (sizes - 1)
        scales = torch.where((references == 1) & (sizes == 1), torch.ones_like(scales), scales)
        if not torch.isfinite(scales).all():
            raise ValueError("invalid MAGI coordinate scale")
        centers = (sizes - 1) / 2
        centers[:, 0] = 0
        projection = (xyz - centers).unsqueeze(-1) * scales.unsqueeze(-1) * self.bands
        return torch.cat((projection.sin(), projection.cos()), dim=1).flatten(1)


MHCTensorTuple = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class MHCWeights(NamedTuple):
    """Already gated BF16 post coefficients and normalized residual matrix."""

    post: torch.Tensor
    residual: torch.Tensor


__all__ = [
    "ElementWiseFourierEmbed",
    "Magi2GroupedLinear",
    "ModalityDispatcher",
    "make_grouped_linear",
    "swiglu7",
]

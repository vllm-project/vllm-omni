# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Prepare local MX weight shards without importing an execution backend."""

from dataclasses import dataclass
from typing import Literal

import torch

from vllm_omni.platforms.npu import is_a5


@dataclass(frozen=True)
class GroupedMXWeightSpec:
    """Weight contract passed to a grouped layer's create_grouped_quant_method.

    The caller supplies [N, K] or [groups, N, K] after sharding. Each row
    has one E8M0 byte per 32 inputs. Keep scales in logical row order so
    the runtime can choose its own packing. The layer decides which
    weight/activation pairs it supports. Only weights are prepared here.
    """

    method: Literal["mxfp4", "mxfp8"]
    offline: bool = False
    scale_alg: int = 0

    @property
    def act_quant(self) -> Literal["fp4", "fp8"]:
        return "fp4" if self.method == "mxfp4" else "fp8"

    @property
    def weight_dtype(self) -> torch.dtype:
        return torch.uint8 if self.method == "mxfp4" else torch.float8_e4m3fn

    @property
    def pack_factor(self) -> int:
        """Logical K elements per stored weight element."""
        return 2 if self.method == "mxfp4" else 1

    def __post_init__(self) -> None:
        if self.method not in ("mxfp4", "mxfp8"):
            raise ValueError(f"Unsupported grouped MX method {self.method!r}")
        if not isinstance(self.offline, bool):
            raise ValueError("Grouped MX checkpoint serialization flag must be a boolean")
        if (
            type(self.scale_alg) is not int
            or self.scale_alg not in (0, 2)
            or (self.method == "mxfp8" and self.scale_alg)
        ):
            raise ValueError(f"Unsupported scale algorithm {self.scale_alg} for {self.method}")

    def storage_shapes(self, shape: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return packed data and scale shapes for a logical rank-local shard."""
        if len(shape) not in (2, 3) or min(shape) <= 0 or shape[-1] % 64:
            raise ValueError(
                f"Expected [N, K] or [groups, N, K] with positive dimensions and K divisible by 64, got {shape}"
            )
        *rows, k = shape
        return (*rows, k // self.pack_factor), (*rows, k // 32)

    @torch.no_grad()
    def prepare(
        self, weight: torch.Tensor, weight_scale: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate a serialized MX shard or quantize a floating shard once at load time."""
        if self.offline:
            if weight.dtype != self.weight_dtype:
                raise ValueError(f"Serialized {self.method} weights require {self.weight_dtype}, got {weight.dtype}")
            if weight_scale is None or weight_scale.dtype != torch.uint8:
                raise ValueError("Serialized MX weights require uint8 E8M0 scales")
            if weight.ndim not in (2, 3):
                raise ValueError("Serialized MX weights must be 2D or 3D")
            _, scale_shape = self.storage_shapes((*weight.shape[:-1], weight.shape[-1] * self.pack_factor))
            if weight_scale.shape != scale_shape or weight_scale.device != weight.device:
                raise ValueError(f"Expected MX scales of shape {scale_shape} on {weight.device}")
            return weight.contiguous(), weight_scale.contiguous()

        if weight_scale is not None or weight.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("Online MX weights must be BF16 or FP16 without checkpoint scales")
        data_shape, scale_shape = self.storage_shapes(tuple(weight.shape))
        if not is_a5(weight.device):
            raise ValueError("Online MX weight quantization requires an Ascend 950 NPU tensor")

        flat = weight.reshape(-1, weight.shape[-1]).contiguous()
        if self.method == "mxfp8":
            from vllm_omni.platforms.npu.layers.moe.expert_weight_quantization import quantize_expert_weight

            data, scale = quantize_expert_weight(flat, "mxfp8")
        else:
            from vllm_omni.quantization.mxfp4_config import _npu_quantize_mxfp4

            data, scale = _npu_quantize_mxfp4(flat, self.scale_alg)
        return data.reshape(data_shape), scale.view(torch.uint8).reshape(scale_shape)

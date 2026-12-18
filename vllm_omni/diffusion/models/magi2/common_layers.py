# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Checkpoint-compatible native layers for MAGI-2 Preview.

The grouped-linear, normalization, Fourier, and mHC formulas are adapted from
SandAI's Apache-2.0 preview implementation.  They have been modified to remove
MagiCompiler and external Triton runtime dependencies.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.utils import replace_parameter

from vllm_omni.diffusion.layers.swiglu7 import SwiGLU7
from vllm_omni.quantization.int8_config import NPU_QUANT_MATMUL_MAX_OUT_FEATURES as _NPU_INT8_MAX_OUT_FEATURES

from .parallel import Magi2ParallelGroup, get_magi2_tp_group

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
    """Modality-grouped linear with the released flattened weight layout.

    Not a vLLM ``LinearBase`` subclass: the duck-typed ``accepts_diffusion_*``
    opt-ins below let DiffusionMXFP8Config / DiffusionInt8Config /
    DiffusionW4A8Config route quant methods to this layer, which carries a 2-D
    ``(N, K)`` weight and reuses the NPU online linear-method contract.
    Unlike the generic LinearBase path — which silently keeps over-wide layers
    in BF16 (its create_weights fallback) — this layer owns its weight, so
    configs that would not actually quantize (e.g. int8 output wider than the
    kernel limit) fail loudly instead.

    Serialized MXFP4 checkpoints (msmodelslim W4A4/W4A8 exports — same weight
    storage, the act_quant knob only picks the runtime GEMM) carry
    pre-quantized weights: u8 fp4-packed ``(E*local_out, K//2)`` rows plus
    ``(E*local_out, K//32)`` u8 E8M0 group scales, both sharded exactly like
    the BF16 weight (out rows for column parallelism, K columns for row
    parallelism — the same arithmetic at half and 1/32 the column count).
    """

    accepts_diffusion_mx_quant = True
    accepts_diffusion_int8_quant = True
    accepts_diffusion_w4a8_quant = True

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

        self.weight = nn.Parameter(
            torch.empty(
                num_experts * self.local_out_features,
                self.local_in_features,
                dtype=dtype,
                device=device,
            )
        )
        if bias:
            bias_features = self.local_out_features if parallel_mode == "column" else out_features
            self.bias = nn.Parameter(torch.empty(num_experts * bias_features, dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)
        if self.tp_group.world_size > 1 and parallel_mode is not None:
            self.weight.checkpoint_weight_transform = self.shard_checkpoint_weight
            if self.bias is not None and parallel_mode == "column":
                self.bias.checkpoint_weight_transform = self.shard_checkpoint_bias

        self.prefix = prefix
        self.quant_config = quant_config
        self.quant_method = None
        if quant_config is not None:
            if prefix is None:
                raise ValueError("a quantized MAGI-2 grouped linear requires its runtime prefix")
            if bias:
                raise ValueError("quantized MAGI-2 grouped linear does not support a bias")
            if self._quant_format() == "int8" and self.local_out_features > _NPU_INT8_MAX_OUT_FEATURES:
                raise ValueError(
                    f"{prefix}: int8 npu_quant_matmul rejects an output dimension wider than "
                    f"{_NPU_INT8_MAX_OUT_FEATURES}, got {self.local_out_features}."
                )
            method = quant_config.get_quant_method(self, prefix)
            self.quant_method = method if method is not None else UnquantizedLinearMethod()

        self.mxfp4_serialized = bool(
            self.is_quantized()
            and self._quant_format() == "mxfp4"
            and getattr(quant_config, "is_checkpoint_mxfp4_serialized", False)
        )
        if self.mxfp4_serialized:
            if self.local_in_features % 64:
                raise ValueError(
                    f"{prefix}: serialized MXFP4 needs K % 64 == 0 (fp4 pairs + even "
                    f"E8M0 groups), got K={self.local_in_features}"
                )
            replace_parameter(
                self,
                "weight",
                nn.Parameter(
                    torch.empty(
                        num_experts * self.local_out_features,
                        self.local_in_features // 2,
                        dtype=torch.uint8,
                        device=device,
                    ),
                    requires_grad=False,
                ),
            )
            self.weight_scale = nn.Parameter(
                torch.empty(
                    num_experts * self.local_out_features,
                    self.local_in_features // 32,
                    dtype=torch.uint8,
                    device=device,
                ),
                requires_grad=False,
            )
            if self.tp_group.world_size > 1 and parallel_mode is not None:
                self.weight.checkpoint_weight_transform = self.shard_checkpoint_weight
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

        if tuple(checkpoint_tensor.shape) == tuple(self.weight.shape):
            return checkpoint_tensor
        pack = 2 if self.mxfp4_serialized else 1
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

    def shard_checkpoint_scale(self, checkpoint_tensor: torch.Tensor) -> torch.Tensor:
        """Convert the released E8M0 group scales into this TP rank's shard."""

        if tuple(checkpoint_tensor.shape) == tuple(self.weight_scale.shape):
            return checkpoint_tensor
        groups = self.in_features // 32
        expected = (self.num_experts * self.out_features, groups)
        if tuple(checkpoint_tensor.shape) != expected:
            raise ValueError(
                f"grouped linear scale checkpoint has shape {tuple(checkpoint_tensor.shape)}, expected {expected}"
            )
        grouped = checkpoint_tensor.view(self.num_experts, self.out_features, groups)
        if self.parallel_mode == "column":
            shards = [grouped[:, start:end] for start, end in self._column_slices()]
            return torch.cat(shards, dim=1).reshape(self.num_experts * self.local_out_features, groups)
        if self.parallel_mode == "row":
            local_groups = self.local_in_features // 32
            start = self.tp_group.rank * local_groups
            return grouped[:, :, start : start + local_groups].reshape(
                self.num_experts * self.out_features,
                local_groups,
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

    def is_quantized(self) -> bool:
        return self.quant_method is not None and not isinstance(self.quant_method, UnquantizedLinearMethod)

    def _quant_format(self) -> str | None:
        """Active weight format: ``"mxfp8"``, ``"int8"`` or ``None`` (BF16)."""

        if self.quant_config is None:
            return None
        name = self.quant_config.get_name()
        return name if isinstance(name, str) else str(name)

    def process_quant_weights(self) -> None:
        """Quantize the loaded BF16 weight once, after checkpoint loading.

        Single-expert layers reuse the NPU online method verbatim (MXFP8 or
        INT8); its ``process_weights_after_loading`` quantizes the (N, K)
        weight and relayouts ``weight``/``weight_scale`` in place on this
        layer. Serialized MXFP4 checkpoints arrive pre-packed (``(E*N, K/2)``
        FP4 pairs + ``(E*N, K/32)`` E8M0 groups): they skip quantization
        entirely and are only relayouted into the per-expert chunks — pure
        contiguous views, byte-identical to the online packed result. All
        other grouped (multi-modality) layers instead build per-expert
        contiguous chunks so each expert slice stays a contiguous GEMM
        operand:

          MXFP8: ``weight`` ``(E, local_out, K)`` fp8 + ``weight_scale``
                 ``(E, local_out, K_groups/2, 2)`` E8M0 blocks (both N-major;
                 the GEMM helper transposes each expert slice as a view)
          MXFP4: ``weight`` ``(E, local_out, K)`` fp4 + ``weight_scale``
                 ``(E, local_out, K_groups/2, 2)`` E8M0 blocks (both N-major;
                 the W4A8 GEMM helper transposes each expert slice as a view;
                 per-row E8M0 scales keep experts independent, so the whole
                 flattened (E*N, K) weight quantizes in one op call)
          INT8 : ``weight`` ``(E, K, local_out)`` int8 + ``weight_scale``
                 ``(E, local_out)`` per-output-channel float32 (K-major int8
                 GEMM operands)
          W4A8 : ``weight`` ``(E, K, local_out // 8)`` int32 int4x8-packed +
                 ``weight_scale`` ``(E, K // 64, local_out)`` BF16 group
                 scales (K-major GEMM operands; packing runs along N and
                 scales along K, so per-expert slices pack independently and
                 N % 8 == 0 keeps one pack call valid across the flattened
                 weight)
        """
        if not self.is_quantized() or getattr(self, "_already_called_process_weights_after_loading", False):
            return
        if self.num_experts == 1:
            self.quant_method.process_weights_after_loading(self)  # type: ignore[attr-defined]
            self._already_called_process_weights_after_loading = True
            return

        if self.mxfp4_serialized:
            experts, out_features = self.num_experts, self.local_out_features
            weight_chunks = self.weight.data.view(experts, out_features, -1)
            scale_chunks = self.weight_scale.data.view(experts, out_features, -1, 2)
            replace_parameter(self, "weight", nn.Parameter(weight_chunks, requires_grad=False))
            replace_parameter(self, "weight_scale", nn.Parameter(scale_chunks, requires_grad=False))
            self._already_called_process_weights_after_loading = True
            return

        format = self._quant_format()
        if format == "mxfp8":
            from vllm_omni.quantization.mx_ops import npu_mx_quantize

            experts, out_features, in_features = self.num_experts, self.local_out_features, self.local_in_features
            weight_fp8, scale_raw = npu_mx_quantize(self.weight.data)
            weight_chunks = weight_fp8.view(experts, out_features, in_features).contiguous()
            scale_chunks = scale_raw.reshape(experts, out_features, -1, 2).contiguous()
        elif format == "mxfp4":
            from vllm_omni.quantization.mx_ops import npu_w4a8_pack_weight

            experts, out_features = self.num_experts, self.local_out_features
            weight_fp4, scale_chunks = npu_w4a8_pack_weight(
                self.weight.data, scale_alg=int(getattr(self.quant_config, "mxfp4_scale_alg", 0))
            )
            weight_chunks = weight_fp4.view(experts, out_features, -1).contiguous()
            scale_chunks = scale_chunks.view(experts, out_features, -1, 2).contiguous()
        elif format == "int8":
            from vllm_omni.quantization.int8_ops import npu_int8_quantize

            experts, out_features = self.num_experts, self.local_out_features
            weight_q, scale_flat = npu_int8_quantize(self.weight.data)
            weight_chunks = weight_q.view(experts, out_features, -1).transpose(1, 2).contiguous()
            scale_chunks = scale_flat.reshape(experts, out_features).contiguous()
        elif format == "w4a8":
            from vllm_omni.quantization.w4a8_ops import npu_w4_pack_weight

            experts, out_features = self.num_experts, self.local_out_features
            flat = self.weight.data.view(experts, out_features, -1)
            packed_chunks = []
            scale_chunks = []
            for expert in range(experts):
                packed_e, scale_e = npu_w4_pack_weight(flat[expert])
                packed_chunks.append(packed_e)
                scale_chunks.append(scale_e)
            weight_chunks = torch.stack(packed_chunks, dim=0).contiguous()
            scale_chunks = torch.stack(scale_chunks, dim=0).contiguous()
        else:
            raise RuntimeError(f"unsupported MAGI-2 grouped-linear quant format {format!r}")
        replace_parameter(self, "weight", nn.Parameter(weight_chunks, requires_grad=False))
        replace_parameter(
            self,
            "weight_scale",
            nn.Parameter(scale_chunks, requires_grad=False),
        )
        self._already_called_process_weights_after_loading = True

    def _quantized_forward(self, tensor: torch.Tensor, modality_dispatcher: ModalityDispatcher | None) -> torch.Tensor:
        if not getattr(self, "_already_called_process_weights_after_loading", False):
            raise RuntimeError(
                "quantized MAGI-2 grouped linear requires process_quant_weights() "
                "(via load_weights) before the first forward"
            )
        if self.num_experts == 1:
            output = self.quant_method.apply(self, tensor)  # type: ignore[attr-defined]
        else:
            if modality_dispatcher is None:
                raise ValueError("modality_dispatcher is required for grouped linear")
            if modality_dispatcher.num_modalities != self.num_experts:
                raise ValueError("grouped linear expert count does not match modality dispatcher")
            format = self._quant_format()
            if format == "mxfp8":
                from vllm_omni.quantization.mx_ops import npu_mx_quant_matmul, npu_mx_quantize

                quantize, quant_matmul = npu_mx_quantize, npu_mx_quant_matmul
            elif format == "mxfp4":
                from vllm_omni.quantization.mx_ops import npu_w4a8_quant_matmul, npu_w4a8_quantize

                quantize, quant_matmul = npu_w4a8_quantize, npu_w4a8_quant_matmul
            elif format == "int8":
                from vllm_omni.quantization.int8_ops import npu_int8_quant_matmul, npu_int8_quantize

                quantize, quant_matmul = npu_int8_quantize, npu_int8_quant_matmul
            elif format == "w4a8":
                from vllm_omni.quantization.w4a8_ops import npu_w4_quant_matmul, npu_w4_quantize

                quantize, quant_matmul = npu_w4_quantize, npu_w4_quant_matmul
            else:
                raise RuntimeError(f"unsupported MAGI-2 grouped-linear quant format {format!r}")
            outputs = []
            for index, part in enumerate(modality_dispatcher.dispatch(tensor)):
                if part.shape[0] == 0:
                    outputs.append(part.new_empty((0, self.local_out_features)))
                    continue
                x_q, x_scale = quantize(part)
                outputs.append(
                    quant_matmul(x_q, x_scale, self.weight[index], self.weight_scale[index], output_dtype=part.dtype)
                )
            output = torch.cat(outputs, dim=0)

        if self.parallel_mode == "row" and self.tp_group.world_size > 1:
            dist.all_reduce(output, group=self.tp_group.group)
        return output

    def forward(
        self,
        tensor: torch.Tensor,
        modality_dispatcher: ModalityDispatcher | None = None,
    ) -> torch.Tensor:
        if self.is_quantized():
            return self._quantized_forward(tensor, modality_dispatcher)
        weight = self.weight.view(self.num_experts, self.local_out_features, self.local_in_features)
        bias_features = self.local_out_features if self.parallel_mode == "column" else self.out_features
        bias = self.bias.view(self.num_experts, bias_features) if self.bias is not None else None
        linear_bias = None if self.parallel_mode == "row" else bias
        if self.num_experts == 1:
            output = F.linear(tensor, weight[0], None if linear_bias is None else linear_bias[0])
        else:
            if modality_dispatcher is None:
                raise ValueError("modality_dispatcher is required for grouped linear")
            if modality_dispatcher.num_modalities != self.num_experts:
                raise ValueError("grouped linear expert count does not match modality dispatcher")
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


__all__ = [
    "ElementWiseFourierEmbed",
    "Magi2GroupedLinear",
    "ModalityDispatcher",
    "make_grouped_linear",
    "swiglu7",
]

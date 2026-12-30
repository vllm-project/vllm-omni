# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/modules/layers.py).
"""PyTorch layers and tensor operations shared by the transformer models."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.config import get_current_diffusion_config_or_none
from vllm_omni.platforms import current_omni_platform
from vllm_omni.quantization import ComponentQuantizationConfig, resolve_component_quant_config

from .kernels.fused import swiglu
from .kernels.gemm import (
    expand_w4a8_weight,
    fused_w4a8_gelu_supported,
    int8_weight_linear,
    native_int8_linear,
    swiglu_int8_supported,
    w4a8_linear,
)

if TYPE_CHECKING:
    from .kernels.moe_gemm import ExpertRouting


def precompute_adaln(
    device: torch.device,
    timestep_embed: nn.Module,
    blocks: Iterable[nn.Module],
    timesteps: Sequence[float],
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.device:
    """Precompute per-timestep AdaLN buffers on NPU (or CPU elsewhere)."""
    block_list = tuple(blocks)
    precompute_device = device if device.type == "npu" else torch.device("cpu")
    if precompute_device.type == "npu":
        timestep_embed.to(device, non_blocking=True)
        for block in block_list:
            for name in ("x_adamod", "a_adamod", "c_adamod", "adaln_modulation"):
                modulation = getattr(block, name, None)
                if modulation is not None:
                    modulation.to(device, non_blocking=True)
    with torch.no_grad(), torch.autocast("cpu", enabled=False):
        embeddings = tuple(
            timestep_embed(torch.tensor([time], dtype=dtype, device=precompute_device)) for time in timesteps
        )
        for block in block_list:
            block.precompute_adaln(embeddings)
    return precompute_device


def build_vidu_attention(num_heads: int, head_dim: int, *, role: str) -> Attention:
    """Construct the shared diffusion Attention layer."""
    return Attention(
        num_heads,
        head_dim,
        causal=False,
        softmax_scale=head_dim**-0.5,
        qkv_layout="BSND",
        role=role,
        role_category="self",
        skip_sequence_parallel=True,
    )


def select_vidu_video_attention(attention: Attention) -> Callable[[Tensor, Tensor, Tensor], Tensor]:
    """Select the video path separately from caption, reference and audio attention."""
    if current_omni_platform.is_npu():
        config = get_current_diffusion_config_or_none()
        if config is not None:
            from vllm_omni.platforms.npu.models.vidu_s3 import maybe_wrap_laser_attention

            return maybe_wrap_laser_attention(attention, config)
    return attention


def enable_fp8_linear(model: nn.Module) -> None:
    """Convert every quantized ``Int8Linear`` layer in *model* to per-channel W8A8 FP8."""
    for module in model.modules():
        if isinstance(module, Int8Linear):
            module.enable_fp8_linear()


def enable_sm90_int8(model: nn.Module, device: torch.device) -> bool:
    """Prepare the SM90 TMA+WGMMA INT8 extension and enable it on ``Int8Linear`` layers."""
    from .kernels.int8_sm90 import prepare_sm90_module

    if prepare_sm90_module(device) is None:
        return False
    for module in model.modules():
        if isinstance(module, Int8Linear):
            module.enable_sm90_int8()
    return True


def validate_online_mxfp8(config: QuantizationConfig | None, device: torch.device, prefix: str) -> None:
    if config is None:
        return
    from vllm_omni.platforms.npu import is_a5
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    if not is_a5(device):
        raise ValueError("Vidu S3 online quantization requires an Ascend A5 device")
    if isinstance(config, ComponentQuantizationConfig):
        entries = {prefix: config.default_config, **config.component_configs}
    else:
        entries = {prefix: config}
    for name, value in entries.items():
        if value is not None and (not isinstance(value, DiffusionMXFP8Config) or value.is_checkpoint_mxfp8_serialized):
            raise ValueError(f"Vidu S3 {name} expects online MXFP8")


class ViduOnlineLinear(ReplicatedLinear):
    def forward(self, x: Tensor) -> Tensor:
        if x.numel() == 0:
            return x.new_empty((*x.shape[:-1], self.output_size))
        return super().forward(x)


@dataclass(frozen=True)
class ViduProjections:
    """Construct projections for one checkpoint prefix, using rank-local dimensions."""

    config: QuantizationConfig | None = None
    device: torch.device = torch.device("cpu")
    prefix: str = ""
    _targets: set[str] = field(default_factory=set, repr=False, compare=False)

    def _resolve(self, prefix: str) -> QuantizationConfig | None:
        if isinstance(self.config, ComponentQuantizationConfig):
            self._targets.add(prefix)
        return resolve_component_quant_config(self.config, prefix)

    def check_overrides(self, names: Iterable[str] = ()) -> None:
        """Reject overrides that matched no quantizable projection in this model variant."""
        if isinstance(self.config, ComponentQuantizationConfig):
            self._targets.update(f"{self.prefix}.{name}" for name in names)
            for key in self.config.component_configs:
                if not any(name == key or name.startswith(f"{key}.") for name in self._targets):
                    raise ValueError(f"Unknown Vidu S3 projection prefix {key!r}")

    def child(self, name: str) -> ViduProjections:
        return replace(self, prefix=f"{self.prefix}.{name}")

    def linear(
        self, name: str, native: type[nn.Module], inputs: int, outputs: int, *, dtype: torch.dtype | None
    ) -> nn.Module:
        if self.config is None:
            return native(inputs, outputs, bias=False, dtype=dtype)
        prefix = f"{self.prefix}.{name}"
        with torch.device(self.device):
            return ViduOnlineLinear(
                inputs,
                outputs,
                bias=False,
                params_dtype=dtype,
                quant_config=self._resolve(prefix),
                prefix=prefix,
                disable_tp=True,
                return_bias=False,
            )

    def grouped(self, name: str, native: type[nn.Module], experts: int, inputs: int, outputs: int) -> nn.Module:
        prefix = f"{self.prefix}.{name}"
        config = self._resolve(prefix)
        if config is not None:
            validate_online_mxfp8(config, self.device, prefix)
            from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped

            from vllm_omni.platforms.npu.models.vidu_s3 import ViduGroupedMXFP8Linear

            if not is_layer_skipped(
                prefix=prefix,
                ignored_layers=config.ignored_layers,
                fused_mapping=config.packed_modules_mapping,
                match_mode=config.ignored_layers_match_mode,
            ):
                return ViduGroupedMXFP8Linear(experts, inputs, outputs, self.device)
        return native(experts, inputs, outputs)


class ViduS3BackboneBlock(nn.Module):
    x_adamod: AdaLN | None
    c_adamod: AdaLN | None
    a_adamod: AdaLN | None

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        assert self.x_adamod is not None and self.c_adamod is not None
        self.register_buffer(
            "x_modulation",
            torch.stack([torch.cat(self.x_adamod(time), dim=0) for time in embeddings]),
            persistent=False,
        )
        self.register_buffer("c_modulation", torch.cat(self.c_adamod(embeddings[0]), dim=0), persistent=False)
        if self.a_adamod is not None:
            self.register_buffer("a_modulation", torch.cat(self.a_adamod(embeddings[0]), dim=0), persistent=False)
            self.a_adamod = None
        self.x_adamod = self.c_adamod = None

    def forward(self, operation, *args, **kwargs):
        return operation(*args, **kwargs)


class TimestepEmbedding(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        *,
        dtype: torch.dtype | None = None,
        fp32_silu: bool = False,
    ):
        super().__init__()
        self.linear1 = nn.Linear(256, hidden_size, dtype=dtype)
        self.linear2 = nn.Linear(hidden_size, hidden_size, dtype=dtype)
        self.fp32_silu = fp32_silu

    def forward(self, time: Tensor) -> Tensor:
        index = torch.arange(128, device=time.device, dtype=torch.float32)
        frequency = torch.exp(-math.log(10000) * index / 128)
        phase = (time * 1000).float()[:, None] * frequency
        features = torch.cat((phase.cos(), phase.sin()), dim=-1).to(self.linear1.weight)
        hidden = self.linear1(features)
        hidden = F.silu(hidden.float()).to(hidden.dtype) if self.fp32_silu else F.silu(hidden)
        return self.linear2(hidden)


class AdaLN(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        *,
        dtype: torch.dtype | None = None,
        fp32_silu: bool = False,
    ):
        super().__init__()
        self.modulate_proj = nn.Linear(hidden_size, 4 * hidden_size, dtype=dtype)
        self.fp32_silu = fp32_silu

    def forward(self, time: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        time = F.silu(time.float()).to(time.dtype) if self.fp32_silu else F.silu(time)
        attn_scale, attn_gate, mlp_scale, mlp_gate = self.modulate_proj(time).chunk(4, dim=-1)
        return 1 + attn_scale, attn_gate.tanh(), 1 + mlp_scale, mlp_gate.tanh()


class GatedMLP(nn.Module):
    """Two-layer MLP with a SwiGLU gate."""

    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        *,
        quantized: bool = False,
        projections: ViduProjections = ViduProjections(),
        tp_group=None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.tp_group = tp_group
        if tp_group is not None:
            import torch.distributed as dist

            full_width = ffn_hidden_size
            alignment = 64 if quantized else 1
            groups, tail = divmod(full_width, alignment)
            tp_world = dist.get_world_size(tp_group)
            if tail or groups < tp_world:
                raise ValueError("Cannot split the Vidu FFN into whole quantization groups")
            rank = dist.get_rank(tp_group)
            base, extra = divmod(groups, tp_world)
            start = (base * rank + min(rank, extra)) * alignment
            ffn_hidden_size = (base + int(rank < extra)) * alignment
        if quantized:
            self.linear_fc1 = Int8Linear(hidden_size, 2 * ffn_hidden_size, group_size=128)
            self.linear_fc2 = Int8Linear(ffn_hidden_size, hidden_size, group_size=64)
        else:
            self.linear_fc1 = projections.linear("linear_fc1", nn.Linear, hidden_size, 2 * ffn_hidden_size, dtype=dtype)
            self.linear_fc2 = projections.linear("linear_fc2", nn.Linear, ffn_hidden_size, hidden_size, dtype=dtype)
        if tp_group is not None:
            self.linear_fc1.checkpoint_slices = {"weight": (0, 2, full_width, start)}
            self.linear_fc2.checkpoint_slices = {"weight": (1, 1, full_width, start)}
            if quantized:
                self.linear_fc1.checkpoint_slices["weight_scale"] = (
                    0,
                    2,
                    full_width,
                    start,
                )
                self.linear_fc2.checkpoint_slices["weight_scale"] = (
                    1,
                    1,
                    full_width // alignment,
                    start // alignment,
                )

    def forward(self, x: Tensor) -> Tensor:
        projected = self.linear_fc1(x)
        if (
            self.tp_group is None
            and isinstance(self.linear_fc2, Int8Linear)
            and self.linear_fc2._fp8_weight_t is not None
        ):
            return self.linear_fc2(projected, swiglu=True)
        if (
            isinstance(self.linear_fc2, Int8Linear)
            and self.linear_fc2.bias is None
            and self.linear_fc2._fp8_weight_t is None
            and self.linear_fc2._native_weight_t is None
            and swiglu_int8_supported(projected)
        ):
            from .kernels.gemm import swiglu_int8_linear

            result = swiglu_int8_linear(
                projected,
                self.linear_fc2.weight,
                self.linear_fc2.weight_scale,
                output_dtype=x.dtype,
                cast_intermediate=True,
                use_sm90=self.linear_fc2._use_sm90_int8,
                autotune=self.linear_fc2.autotune_int8,
            )
            if self.tp_group is not None:
                import torch.distributed as dist

                dist.all_reduce(result, group=self.tp_group)
            return result
        hidden = swiglu(projected).to(x.dtype)
        if self.tp_group is None:
            return self.linear_fc2(hidden)
        if isinstance(self.linear_fc2, Int8Linear):
            hidden = hidden.float()
        import torch.distributed as dist

        result = self.linear_fc2(hidden).to(x.dtype)
        dist.all_reduce(result, group=self.tp_group)
        return result


class CaptionEmbedding(nn.Module):
    def __init__(
        self,
        text_dim: int,
        hidden_size: int,
        caption_length: int,
        *,
        dtype: torch.dtype | None = None,
        buffer_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.register_buffer("y_embedding", torch.empty(caption_length, text_dim, dtype=buffer_dtype))
        self.y_proj = nn.Linear(text_dim, hidden_size, dtype=dtype)

    def forward(self, prompt: Tensor) -> Tensor:
        return self.y_proj(prompt)


class RMSNorm(nn.Module):
    def __init__(self, width: int, *, affine: bool = True, dtype: torch.dtype | None = None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=dtype)) if affine else None

    def forward(self, x: Tensor) -> Tensor:
        weight = self.weight.float() if self.weight is not None else None
        return F.rms_norm(x.float(), (x.shape[-1],), weight, eps=1e-6).to(x.dtype)


class FinalLayer(nn.Module):
    def __init__(
        self,
        hidden: int,
        video_channels: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        norm: nn.Module | None = None,
    ):
        super().__init__()
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden, dtype=dtype))
        self.linear = nn.Linear(hidden, video_channels, dtype=dtype)
        self.norm = RMSNorm(hidden, affine=False) if norm is None else norm

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer(
            "scale",
            torch.cat([1 + self.adaln_modulation(time) for time in embeddings]),
            persistent=False,
        )
        self.adaln_modulation = None

    def forward(self, video: Tensor, step: int) -> Tensor:
        return self.linear(self.norm(video) * self.scale[step])


class Int8Linear(nn.Module):
    """Groupwise W8A8 with [out_features, in_features / group_size] FP32 scales."""

    weight: Tensor | None
    weight_scale: Tensor | None
    _native_weight_t: Tensor | None
    _native_weight_scale: Tensor | None
    _fp8_weight_t: Tensor | None
    _fp8_weight_scale_t: Tensor | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 64,
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0 or group_size <= 0 or in_features % group_size:
            raise ValueError("INT8 dimensions must be positive and in_features divisible by group_size")
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer(
            "weight_scale",
            torch.empty(out_features, in_features // group_size, dtype=torch.float32),
        )
        self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype)) if bias else None
        self.group_size = group_size
        self.register_buffer("_native_weight_t", None, persistent=False)
        self.register_buffer("_native_weight_scale", None, persistent=False)
        self.register_buffer("_fp8_weight_t", None, persistent=False)
        self.register_buffer("_fp8_weight_scale_t", None, persistent=False)
        self._use_sm90_int8 = False
        self.autotune_int8 = False

    def enable_sm90_int8(self) -> None:
        """Enable the preloaded SM90 TMA+WGMMA INT8 GEMM path for this layer."""
        if self._fp8_weight_t is None:
            self._use_sm90_int8 = True

    def dequantize_weight(self, device: torch.device) -> Tensor:
        """Restore each K group with its original FP32 scale before rounding to a target format."""
        weight = self.weight.to(device, non_blocking=True).float()
        scales = self.weight_scale.to(device, non_blocking=True)
        return weight.view(*scales.shape, self.group_size).mul_(scales.unsqueeze(-1)).view_as(weight)

    @torch.no_grad()
    def enable_fp8_linear(self) -> None:
        """Convert groupwise INT8 weights to per-channel FP8 (e4m3fn) for W8A8 FP8 matmul."""
        if self._fp8_weight_t is not None or self.weight is None or self.weight_scale is None:
            return
        w_fp32 = self.dequantize_weight(self.weight.device)
        w_scale = (w_fp32.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0).contiguous()
        w_fp8 = (w_fp32 / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        self._fp8_weight_t = w_fp8.t()
        self._fp8_weight_scale_t = w_scale.t().contiguous()
        self.weight = None
        self.weight_scale = None
        self._use_sm90_int8 = False

    def forward(self, x: Tensor, *, swiglu: bool = False) -> Tensor:
        if self._fp8_weight_t is not None:
            from .kernels.gemm import fp8_linear

            out = fp8_linear(x, self._fp8_weight_t, self._fp8_weight_scale_t, swiglu=swiglu)
            return out if self.bias is None else out + self.bias
        if swiglu:
            raise ValueError("swiglu=True on Int8Linear requires enable_fp8_linear()")
        if self._native_weight_t is not None and self._native_weight_scale is not None:
            out = native_int8_linear(x, self._native_weight_t, self._native_weight_scale, self.group_size)
        else:
            from .kernels.gemm import int8_linear

            out = int8_linear(
                x, self.weight, self.weight_scale, use_sm90=self._use_sm90_int8, autotune=self.autotune_int8
            )
        return out if self.bias is None else out + self.bias


class W4A8Linear(nn.Module):
    """Sign-magnitude W4, G16 integer scales, per-channel scale and input smoothing.

    Each K128 block stores its first 64 columns in low nibbles and the next
    64 columns in high nibbles. The input dimension is padded to 128 in storage.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("W4A8 dimensions must be positive")
        self.in_features = in_features
        padded = (in_features + 127) // 128 * 128
        self.register_buffer("weight", torch.empty(out_features, padded // 2, dtype=torch.uint8))
        self.register_buffer("group_scale", torch.empty(out_features, padded // 16, dtype=torch.uint8))
        self.register_buffer("channel_scale", torch.empty(out_features, dtype=torch.float32))
        self.register_buffer("inv_smooth", torch.empty(padded, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype)) if bias else None

    def use_int8_weight(self) -> None:
        """Hold the weight expanded to INT8 for a cuBLAS product: same bits, twice the bytes."""
        self.weight = expand_w4a8_weight(self.weight, self.group_scale)
        self.group_scale = None

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input channels, got {x.shape[-1]}")
        if self.weight.dtype == torch.int8:
            out = int8_weight_linear(x, self.weight, self.channel_scale, self.inv_smooth)
        else:
            out = w4a8_linear(x, self.weight, self.group_scale, self.channel_scale, self.inv_smooth)
        return out if self.bias is None else out + self.bias

    def forward_gelu(self, x: Tensor) -> Tensor:
        """Apply GELU then W4A8 linear, fusing activation+quantization on GPU."""
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input channels, got {x.shape[-1]}")
        if self.weight.dtype != torch.uint8 or not fused_w4a8_gelu_supported(x, self.in_features):
            return self.forward(F.gelu(x))
        out = w4a8_linear(x, self.weight, self.group_scale, self.channel_scale, self.inv_smooth, apply_gelu=True)
        return out if self.bias is None else out + self.bias


class GroupedW4A8Linear(nn.Module):
    """Complete expert matrices with a leading expert axis in the final state dict."""

    def __init__(self, num_experts: int, in_features: int, out_features: int):
        super().__init__()
        if min(num_experts, in_features, out_features) <= 0:
            raise ValueError("Grouped W4A8 dimensions must be positive")
        self.in_features = in_features
        padded = (in_features + 127) // 128 * 128
        self.register_buffer("weight", torch.empty(num_experts, out_features, padded // 2, dtype=torch.uint8))
        self.register_buffer(
            "group_scale",
            torch.empty(num_experts, out_features, padded // 16, dtype=torch.uint8),
        )
        self.register_buffer("channel_scale", torch.empty(num_experts, out_features, dtype=torch.float32))
        self.register_buffer("inv_smooth", torch.empty(num_experts, padded, dtype=torch.float32))

    def use_int8_weight(self, experts_per_slice: int = 16) -> None:
        """Hold the expert weights expanded to INT8: same bits, about twice the bytes, no decoding per product.

        The expansion goes through INT32 temporaries, so it runs a few experts
        at a time to keep the transient memory small.
        """
        experts, out_features, half = self.weight.shape
        expanded = torch.empty((experts, out_features, 2 * half), device=self.weight.device, dtype=torch.int8)
        for start in range(0, experts, experts_per_slice):
            stop = min(start + experts_per_slice, experts)
            weight = self.weight[start:stop].reshape(-1, half)
            group_scale = self.group_scale[start:stop].reshape(weight.shape[0], -1)
            expanded[start:stop] = expand_w4a8_weight(weight, group_scale).view(stop - start, out_features, -1)
        self.weight = expanded
        self.group_scale = None

    def forward(self, x: Tensor, routing: ExpertRouting, *, gather: bool = False) -> Tensor:
        from .kernels.moe_gemm import grouped_int8_weight_linear, grouped_w4a8_linear

        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input channels, got {x.shape[-1]}")
        if self.weight.dtype == torch.int8:
            return grouped_int8_weight_linear(
                x,
                self.weight,
                self.channel_scale,
                self.inv_smooth,
                routing,
                gather=gather,
            )
        return grouped_w4a8_linear(
            x,
            self.weight,
            self.group_scale,
            self.channel_scale,
            self.inv_smooth,
            routing,
            gather=gather,
        )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend kernel and layout adapters for Vidu S3."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterator
from functools import lru_cache, wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from vllm.logger import init_logger

from vllm_omni.platforms.npu import is_a5, npu_runtime_settings

if TYPE_CHECKING:
    from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import ExpertRouting
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases


logger = init_logger(__name__)


def supports_avatar_acceleration(device: torch.device) -> bool:
    """Match the Ascend model validated with both accelerated Avatar variants."""
    import torch_npu

    return torch_npu.npu.get_device_name(device).startswith("Ascend910B4")


def _is_910b(device: torch.device) -> bool:
    if device.type != "npu":
        return False
    import torch_npu

    return str(torch_npu.npu.get_device_name(device)).startswith("Ascend910B")


_RUNTIME_ENTRYPOINTS = (
    "load_weights",
    "forward",
    "prepare_encode",
    "encode_prompt",
    "denoise_step",
    "post_decode",
)


def _wrap_with_runtime_settings(fn: Any) -> Any:
    @wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        with npu_runtime_settings(disable_internal_format=True, disable_jit_compile=True):
            return fn(*args, **kwargs)

    return _wrapped


def apply_vidu_s3_patches(model: nn.Module, od_config: Any = None) -> None:
    """Wrap Vidu S3 entrypoints with scoped TorchNPU runtime settings.

    NPUOmniPlatform.set_device() enables allow_internal_format for quantized
    LLM weights, which causes Vidu S3's DAC audio encoder, LightVAE, and
    LatentUpscaler to hit slow or failing ACLOP paths on Ascend 910B.
    Scoping the override to Vidu S3 calls restores the process-wide settings
    on exit and exception.
    """
    del od_config
    from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 import ViduS3Pipeline

    if not isinstance(model, ViduS3Pipeline) or getattr(model, "_vidu_npu_runtime_wrapped", False):
        return
    for name in _RUNTIME_ENTRYPOINTS:
        original = getattr(model, name, None)
        if callable(original):
            setattr(model, name, _wrap_with_runtime_settings(original))
    model._vidu_npu_runtime_wrapped = True


def fused_swiglu(projected: Tensor) -> Tensor:
    import torch_npu

    return torch_npu.npu_swiglu(projected, dim=-1)


def _has_ascend_triton() -> bool:
    try:
        from vllm.triton_utils import HAS_TRITON, triton
    except (AttributeError, ImportError, OSError):
        return False
    if not HAS_TRITON:
        return False
    backends = getattr(getattr(triton, "backends", None), "backends", None)
    return isinstance(backends, dict) and ("ascend" in backends or "npu" in backends)


def supports_refiner_video_qk(device: torch.device) -> bool:
    return _is_910b(device) and _has_ascend_triton()


def try_rms_norm_affine(
    x: Tensor,
    scale: Tensor,
    residual: Tensor | None = None,
    *,
    selector: Tensor | None = None,
    round_norm: bool = False,
    mlp_scale: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor] | None:
    """Return None to preserve the original implementation outside the validated A2 layouts."""
    if not _is_910b(x.device) or not _has_ascend_triton():
        return None
    if (
        x.ndim not in (2, 3)
        or x.shape[-1] != 4096
        or not x.numel()
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
    ):
        return None
    if scale.device != x.device or scale.dtype != (x.dtype if round_norm else torch.float32):
        return None
    if not scale.ndim or scale.shape[-1] != x.shape[-1] or scale.stride(-1) != 1:
        return None
    if selector is None:
        if scale.numel() != x.shape[-1] or scale.ndim > x.ndim:
            return None
    elif (
        round_norm
        or scale.ndim != 2
        or scale.shape[0] != 2
        or selector.shape != (x.shape[-2],)
        or selector.device != x.device
        or not selector.is_contiguous()
        or selector.dtype not in (torch.int32, torch.int64)
    ):
        return None
    if residual is not None and (
        residual.shape != x.shape
        or residual.dtype != x.dtype
        or residual.device != x.device
        or not residual.is_contiguous()
    ):
        return None
    if mlp_scale is not None and (
        residual is None
        or mlp_scale.shape != scale.shape
        or mlp_scale.stride() != scale.stride()
        or mlp_scale.dtype != scale.dtype
        or mlp_scale.device != scale.device
    ):
        return None
    from .vidu_s3_rms_norm import rms_norm_affine

    return rms_norm_affine(x, scale, residual, selector=selector, round_norm=round_norm, mlp_scale=mlp_scale)


def refiner_rms_norm(values: Tensor) -> Tensor:
    import torch_npu

    return torch_npu.npu_rms_norm(values.contiguous(), values.new_ones(values.shape[-1]), epsilon=1e-6)[0]


def _quantize_int8(values: Tensor, scales: Tensor) -> Tensor:
    """Round using a split-scale residual at the last finite INT8 boundary."""
    midpoint = (values / scales).abs_().floor_().clamp_max_(126).add_(0.5).mul_(values.sign())
    scale_hi = scales.bfloat16().float()
    residual = values - midpoint * scale_hi
    residual.sub_(midpoint * (scales - scale_hi)).div_(scales)
    return midpoint.add_(residual).round_().clamp_(-127, 127).to(torch.int8)


def _a5_groupwise_int8(
    quantized: Tensor, activation_scale: Tensor, weight: Tensor, weight_scale: Tensor, result: Tensor
) -> None:
    """Bound INT32 partials to 512 MiB and FP32 reduction tiles to 64 MiB when one group fits."""
    m, n = result.shape
    if m == 0 or n == 0:
        return

    import torch_npu

    groups = weight.shape[1]
    unit_scale = torch.ones(n, dtype=torch.float32, device=quantized.device)
    max_groups = min(groups, 1024, max(1, (128 << 20) // (m * n)))
    reduce_step = min(max_groups, max(1, (16 << 20) // (m * n)))
    batch = groups if groups == max_groups else (max_groups // reduce_step) * reduce_step
    for first in range(0, groups, batch):
        end = min(first + batch, groups)
        left = quantized[:, first:end].transpose(0, 1).contiguous()
        right = weight[:, first:end].transpose(0, 1).contiguous().transpose(-1, -2)
        dots = torch_npu.npu_quant_matmul(left, right, unit_scale, output_dtype=torch.int32)
        for start in range(first, end, reduce_step):
            stop = min(start + reduce_step, end)
            scales = activation_scale[:, start:stop].T.unsqueeze(-1) * weight_scale[:, start:stop].T.unsqueeze(1)
            result.add_((dots[start - first : stop - first].float() * scales).sum(0))


def groupwise_int8_linear(
    flat: Tensor,
    grouped_weights: Tensor,
    weight_scale: Tensor,
    *,
    min_amax: float,
) -> Tensor:
    """Accumulate INT8 dot products with FP32 scales in bounded group and row tiles.

    Splitting the scale preserves the residual near an INT8 rounding boundary.
    Limiting the midpoint to the last boundary keeps the residual products finite.
    """
    import torch_npu

    m = flat.shape[0]
    n, groups, group_width = grouped_weights.shape
    rows = flat.reshape(m, groups, group_width).float()
    activation_scale = rows.abs().amax(dim=-1).clamp_min(min_amax) * (1.0 / 127.0)
    row_scales = activation_scale.unsqueeze(-1)
    quantized = _quantize_int8(rows, row_scales)
    del rows

    result = torch.zeros((m, n), dtype=torch.float32, device=flat.device)
    if is_a5(flat.device):
        _a5_groupwise_int8(quantized, activation_scale, grouped_weights, weight_scale, result)
        return result.to(flat.dtype)
    group_tile = min(8, groups)
    row_tile = max(16, min(m, (4 << 20) // (group_tile * n)))
    unit_scale = torch.ones(n, dtype=torch.float32, device=flat.device)
    for start in range(0, groups, group_tile):
        stop = start + group_tile
        right = grouped_weights[:, start:stop, :].permute(1, 0, 2).contiguous().transpose(-1, -2)
        scale = weight_scale[:, start:stop].transpose(0, 1).unsqueeze(1)
        for row in range(0, m, row_tile):
            end = row + row_tile
            left = quantized[row:end, start:stop, :].transpose(0, 1).contiguous()
            dot = torch_npu.npu_quant_matmul(left, right, unit_scale, output_dtype=torch.int32)
            row_scale = activation_scale[row:end, start:stop].transpose(0, 1).unsqueeze(-1)
            result[row:end].add_((dot.float() * (row_scale * scale)).sum(dim=0))
    return result.to(flat.dtype)


def _fused_multiply_add(left: Tensor, right: Tensor, addend: Tensor) -> Tensor:
    """Recover FP32 product and sum rounding errors before rounding the result.

    The Ascend addcmul path rounds the product before adding. Splitting each
    input into high and low significand parts preserves the missing residual.
    """
    left_high = left.view(torch.int32).bitwise_and(~0xFFF).view(torch.float32)
    right_high = right.view(torch.int32).bitwise_and(~0xFFF).view(torch.float32)
    left_low, right_low = left - left_high, right - right_high
    product = left * right
    product_error = (((left_high * right_high - product) + left_high * right_low) + left_low * right_high) + (
        left_low * right_low
    )
    total = product + addend
    recovered_addend = total - product
    sum_error = (product - (total - recovered_addend)) + (addend - recovered_addend)
    return total + (product_error + sum_error)


def prepare_pro_rope() -> None:
    """Register the SD vendor paths before CANN initializes its custom-op registry."""
    if not is_a5():
        return
    try:
        import mindiesd  # noqa: F401
    except ImportError as exc:
        logger.debug("MindIE-SD unavailable for Vidu RoPE: %s", exc)


@lru_cache(maxsize=1)
def _eagle_qkv_op() -> Callable | None:
    """Check the pre-registered plugin and Python API once per worker."""
    from inspect import signature

    if not is_a5():
        return None
    name = "eagle_split_norm_rope_concat_v2"
    native = getattr(getattr(torch.ops.mindiesd, name, None), "default", None)
    if native is None:
        return None
    try:
        from mindiesd import fused_ops
    except ImportError:
        return None
    op = getattr(fused_ops, name, None)
    if op is None:
        return None
    required = {"rotary_dim", "rope_fused", "norm_bf16_gain", "k_cache_mode", "output_bnsd", "norm_out_fp32"}
    wrapper_args = signature(op).parameters.keys()
    native_args = {arg.name for arg in native._schema.arguments}
    if "rope_sections" in wrapper_args | native_args or not required <= wrapper_args & native_args:
        return None
    available = True

    @wraps(op)
    def invoke(*args, **kwargs):
        nonlocal available
        if not available:
            return None
        try:
            return op(*args, **kwargs)
        except RuntimeError as exc:
            if "EZ1008" not in str(exc) or "The tiling function does not exist" not in str(exc):
                raise
            available = False
            logger.warning(
                "CANN cannot find %s tiling. Load MindIE-SD before NPU initialization. Using Vidu RoPE.", name
            )
            return None

    return invoke


def _eagle_qkv(
    packed: Tensor, q_weight: Tensor, k_weight: Tensor, phases: RotaryPhases, **options: bool | int
) -> tuple | None:
    cos, sin, widths = phases
    if not (
        packed.device.type == "npu"
        and packed.dtype == torch.bfloat16
        and packed.ndim == 4
        and packed.shape[2:] == (3, 128)
        and 1 <= packed.shape[1] <= 128
        and 0 < packed.numel() <= 2**31 - 1
        and widths in ((32, 48, 48), (32,))
        and cos.dtype == sin.dtype == torch.float32
        and cos.shape == sin.shape == (packed.shape[0], sum(widths) // 2)
        and cos.device == sin.device == packed.device
        and all(
            w.dtype == packed.dtype and w.device == packed.device and w.shape == (128,) for w in (q_weight, k_weight)
        )
    ):
        return None
    op = _eagle_qkv_op()
    if op is None:
        return None
    return op(
        packed.contiguous(),
        q_weight.contiguous(),
        k_weight.contiguous(),
        cos.contiguous(),
        sin.contiguous(),
        split_sizes=None,
        norm_type=3,
        rope_mode=1,
        epsilon=1e-6,
        rotary_dim=list(widths),
        **options,
    )


def try_eagle_avatar_qkv(
    packed: Tensor, q_weight: Tensor, k_weight: Tensor, phases: RotaryPhases, *, save_kv: bool
) -> tuple[Tensor, Tensor, Tensor, Tensor | None] | None:
    return _eagle_qkv(
        packed, q_weight, k_weight, phases, output_bnsd=False, norm_bf16_gain=True, k_cache_mode=int(save_kv)
    )


def try_refiner_qkv(
    packed: Tensor, q_weight: Tensor, k_weight: Tensor, phases: RotaryPhases, *, fuse_video_qk: bool
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Dispatch single-batch [T,H,3,D] inputs without copying the packed projection."""
    if _is_910b(packed.device):
        if not fuse_video_qk or not _has_ascend_triton():
            return None
        from .vidu_s3_refiner import try_refiner_video_qk

        # Restore the singleton batch axis expected by the A2 video kernel.
        fused = try_refiner_video_qk(packed.unsqueeze(2), q_weight, k_weight, phases)
        if fused is None:
            return None
        q, k = fused
        return q, k, packed.select(-2, 2).transpose(0, 1).unsqueeze(0)
    return _eagle_qkv(packed, q_weight, k_weight, phases, output_bnsd=True, norm_out_fp32=True)


def apply_grouped_rotary(
    x: Tensor,
    cosine: Tensor,
    sine: Tensor,
    widths: tuple[int, ...],
    *,
    fused: bool,
    low_precision: bool,
    dtype: torch.dtype,
) -> Tensor:
    """Apply split-half rotations with a separate phase table for each channel group."""
    if x.ndim == 3:
        cosine, sine = cosine[:, None, :], sine[:, None, :]
    rotated: list[Tensor] = []
    channel = 0
    for width in widths:
        half = width // 2
        left, right = x[..., channel : channel + width].float().split(half, dim=-1)
        cos = cosine[..., channel // 2 : channel // 2 + half].float()
        sin = sine[..., channel // 2 : channel // 2 + half].float()
        if low_precision:
            rotated.extend(
                (
                    (left * cos).to(x.dtype) - (right * sin).to(x.dtype),
                    (right * cos).to(x.dtype) + (left * sin).to(x.dtype),
                )
            )
        elif fused:
            rotated.extend((_fused_multiply_add(left, cos, -right * sin), _fused_multiply_add(right, cos, left * sin)))
        else:
            rotated.extend((left * cos - right * sin, right * cos + left * sin))
        channel += width
    rotated.append(x[..., channel:])
    return torch.cat([part.to(dtype) for part in rotated], dim=-1)


def _unpack_w4a8_weights(weight: Tensor, group_scale: Tensor, padded_k: int) -> Tensor:
    """Expand sign-magnitude K128/G16 weights using integer-exact FP16 arithmetic."""
    blocks = (*weight.shape[:-1], padded_k // 128)
    packed = weight.view(*blocks, 4, 16).half()
    scales = group_scale.view(*blocks, 2, 4, 1).half()
    upper = torch.floor(packed * (1.0 / 16))
    lower = packed - 16 * upper
    del packed

    low_sign = torch.floor(lower * (1.0 / 8))
    high_sign = torch.floor(upper * (1.0 / 8))
    low = (lower - 8 * low_sign) * (1 - 2 * low_sign) * scales.select(-3, 0)
    high = (upper - 8 * high_sign) * (1 - 2 * high_sign) * scales.select(-3, 1)
    # Keep the modulo-256 result of the uint8 product and int8 sign in the reference.
    low = low - 256 * torch.floor((low + 128) * (1.0 / 256))
    high = high - 256 * torch.floor((high + 128) * (1.0 / 256))
    return torch.stack((low, high), dim=-3).to(torch.int8).view(*weight.shape[:-1], padded_k)


def w4a8_linear(
    flat: Tensor,
    weight: Tensor,
    group_scale: Tensor,
    channel_scale: Tensor,
    inv_smooth: Tensor,
) -> Tensor:
    """Unpack K128/G16 weights and apply row and channel scales on Ascend.

    In each 64-byte block, the low and high nibbles hold separate halves of
    the 128 input channels. Four group scales apply to each half.
    """
    import torch_npu

    padded_k = inv_smooth.shape[-1]
    unpacked = _unpack_w4a8_weights(weight, group_scale, padded_k)

    values = flat.float() * inv_smooth[..., None, : flat.shape[-1]]
    row_scale = values.abs().amax(dim=-1, keepdim=True).clamp_min_(1.0e-8) * (1.0 / 127.0)
    quantized = _quantize_int8(values, row_scale)
    del values
    if padded_k != flat.shape[-1]:
        quantized = F.pad(quantized, (0, padded_k - flat.shape[-1]))

    unit_scale = torch.ones(weight.shape[-2], dtype=torch.float32, device=flat.device)
    dot = torch_npu.npu_quant_matmul(quantized, unpacked.transpose(-1, -2), unit_scale, output_dtype=torch.int32)
    return dot.float().mul_(row_scale).mul_(channel_scale.unsqueeze(-2)).to(flat.dtype)


def grouped_bf16_linear(x: Tensor, weight: Tensor, row_offsets: Tensor) -> Tensor:
    """Multiply expert-major rows using cumulative end offsets for each expert."""
    import torch_npu

    return torch_npu.npu_grouped_matmul(
        [x], [weight], group_list=row_offsets[1:].long(), group_list_type=0, group_type=0, split_item=2
    )[0]


class ViduGroupedMXFP8Linear(nn.Module):
    """MXFP8 grouped projection over Vidu's already-dispatched expert rows."""

    quant_mode = "mxfp8"

    def __init__(self, experts: int, inputs: int, outputs: int, device: torch.device):
        super().__init__()
        self.load_device = device
        weight = torch.empty((experts, inputs, outputs), dtype=torch.bfloat16, device="meta")
        weight.weight_loader = self.load_weight
        self.register_buffer("weight", weight)
        self.register_buffer("scale", None)

    def load_weight(self, target: Tensor, source: Tensor) -> None:
        from vllm_omni.platforms.npu.layers.moe.expert_weight_quantization import quantize_expert_weight

        experts, inputs, outputs = source.shape
        weight = torch.empty(target.shape, dtype=torch.float8_e4m3fn, device=self.load_device)
        scales = torch.empty((experts, (inputs + 63) // 64, outputs, 2), dtype=torch.uint8, device=self.load_device)
        for expert, matrix in enumerate(source.unbind()):
            q, scale = quantize_expert_weight(matrix.T.contiguous().to(self.load_device), "mxfp8")
            weight[expert].copy_(q.T)
            scales[expert].copy_(scale.reshape(outputs, -1, 2).transpose(0, 1))
        self.weight, self.scale = weight, scales

    def forward(self, x: Tensor, routing: ExpertRouting, *, gather: bool = False) -> Tensor:
        import torch_npu

        if gather:
            x = x.index_select(0, routing.token_indices.long())
        if x.shape[0] == 0:
            return x.new_empty((0, self.weight.shape[-1]))
        q, per_token = torch_npu.npu_dynamic_mx_quant(x.contiguous(), dst_type=torch.float8_e4m3fn)
        return torch_npu.npu_grouped_matmul(
            [q],
            [self.weight],
            scale=[self.scale],
            per_token_scale=[per_token],
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            group_list=routing.row_offsets[1:].long(),
            group_list_type=0,
            group_type=0,
            split_item=2,
            output_dtype=x.dtype,
        )[0]


def dispatch_expert_routes(
    indices: Tensor, num_experts: int, block_rows: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Build the expert-major routing buffers used by the Ascend projections."""
    selected = indices.flatten()
    valid = (selected >= 0) & (selected < num_experts)
    buckets = selected.masked_fill(~valid, 0).int()
    experts, order = buckets.sort()
    routes = torch.arange(selected.numel(), device=indices.device, dtype=torch.int32)
    reverse = torch.empty_like(routes).scatter_(0, order, routes)
    reverse.masked_fill_(~valid, -1)
    counts = routes.new_zeros(num_experts)
    counts.scatter_add_(0, buckets.long(), torch.ones_like(routes))
    tiles = (counts + block_rows - 1) // block_rows
    start = counts.new_zeros(1)
    token_indices = (order // max(indices.shape[1], 1)).int()
    return (
        token_indices,
        experts,
        reverse.view_as(indices),
        torch.cat((start, counts.cumsum(0, dtype=torch.int32))),
        torch.cat((start, tiles.cumsum(0, dtype=torch.int32))),
    )


def dispatch_expert_routes_fused(
    indices: Tensor, num_experts: int, block_rows: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Build the expert-major routing buffers with the fused Ascend MoE routing op."""
    import torch_npu

    tokens, top_k = indices.shape
    device = indices.device
    routes = tokens * top_k
    valid = (indices >= 0) & (indices < num_experts)
    sanitized = indices.masked_fill(~valid, 0).to(torch.int32).contiguous()
    row_idx = (
        torch.arange(top_k, dtype=torch.int32, device=device)[None, :] * tokens
        + torch.arange(tokens, dtype=torch.int32, device=device)[:, None]
    ).contiguous()
    dummy = torch.zeros((tokens, 1), dtype=torch.float32, device=device)
    _, expanded_row_idx, expert_indices = torch_npu.npu_moe_init_routing(dummy, row_idx, sanitized, tokens)
    order = torch.empty(routes, dtype=torch.int32, device=device)
    order.scatter_(0, expanded_row_idx.long(), torch.arange(routes, dtype=torch.int32, device=device))
    token_indices = (order % tokens).to(torch.int32)
    reverse = expanded_row_idx.view(top_k, tokens).transpose(0, 1).contiguous()
    reverse = reverse.masked_fill(~valid, -1)
    ends = torch_npu.npu_moe_compute_expert_tokens(expert_indices, num_experts)
    row_offsets = torch.cat((ends.new_zeros(1), ends))
    counts = row_offsets[1:] - row_offsets[:-1]
    tiles = (counts + block_rows - 1) // block_rows
    tile_offsets = torch.cat((tiles.new_zeros(1), tiles.cumsum(0, dtype=torch.int32)))
    return (token_indices, expert_indices, reverse, row_offsets, tile_offsets)


def _expert_row_batches(row_offsets: list[int]) -> Iterator[tuple[list[tuple[int, int, int]], int]]:
    """Bound each batch to eight experts and 4096 padded rows.

    An expert with more than 4096 rows runs alone. Within a batch the
    largest expert can have at most twice as many rows as the smallest.
    """
    active = [(expert, lo, hi) for expert, (lo, hi) in enumerate(zip(row_offsets, row_offsets[1:])) if lo < hi]
    active.sort(key=lambda entry: entry[2] - entry[1], reverse=True)
    batch: list[tuple[int, int, int]] = []
    max_rows = 0
    for entry in active:
        rows = entry[2] - entry[1]
        if batch and (len(batch) == 8 or (len(batch) + 1) * max_rows > 4096 or max_rows > 2 * rows):
            yield batch, max_rows
            batch = []
        if not batch:
            max_rows = rows
        batch.append(entry)
    if batch:
        yield batch, max_rows


def grouped_w4a8_into(
    x: Tensor,
    weight: Tensor,
    group_scale: Tensor,
    channel_scale: Tensor,
    inv_smooth: Tensor,
    row_offsets: Tensor,
    token_indices: Tensor | None,
    output: Tensor,
) -> None:
    """Unpack bounded batches of experts with similar token counts."""
    for batch, max_rows in _expert_row_batches(row_offsets.cpu().tolist()):
        expert_ids = torch.tensor([expert for expert, _, _ in batch], device=x.device)
        first_rows = row_offsets.index_select(0, expert_ids)
        last_rows = row_offsets.index_select(0, expert_ids + 1) - 1
        lanes = torch.arange(max_rows, device=x.device)
        rows = torch.minimum(first_rows[:, None] + lanes, last_rows[:, None]).flatten()
        if token_indices is not None:
            rows = token_indices.index_select(0, rows).long()
        values = x.index_select(0, rows).reshape(len(batch), max_rows, x.shape[-1])
        results = w4a8_linear(
            values,
            weight.index_select(0, expert_ids),
            group_scale.index_select(0, expert_ids),
            channel_scale.index_select(0, expert_ids),
            inv_smooth.index_select(0, expert_ids),
        )
        for index, (_, lo, hi) in enumerate(batch):
            output[lo:hi] = results[index, : hi - lo]


def shuffle_weighted_sum(
    inputs: torch.Tensor, output: torch.Tensor, permutation: torch.Tensor, weights: torch.Tensor
) -> None:
    """Combine routed expert outputs in FP32 while ignoring invalid routes."""
    rows = inputs.shape[0]
    if rows == 0:
        output.zero_()
        return
    total = torch.zeros_like(output, dtype=torch.float32)
    for indices, factors in zip(permutation.unbind(1), weights.unbind(1)):
        active = (indices >= 0) & (indices < rows)
        values = inputs.index_select(0, indices.clamp(0, rows - 1).long()).float()
        total.add_(values.mul_(factors[:, None]).masked_fill_(~active[:, None], 0))
    output.copy_(total)


def shuffle_weighted_sum_fused(
    inputs: torch.Tensor, output: torch.Tensor, permutation: torch.Tensor, weights: torch.Tensor
) -> None:
    """Combine routed expert outputs with the fused Ascend MoE unpermute."""
    rows = inputs.shape[0]
    if rows == 0:
        output.zero_()
        return
    import torch_npu

    flat = permutation.reshape(-1).to(torch.int32)
    valid = (flat >= 0) & (flat < rows)
    probs = torch.where(valid.view_as(weights), weights, torch.zeros_like(weights))
    unpermuted = torch_npu.npu_moe_token_unpermute(
        inputs, flat.clamp(0, rows - 1).contiguous(), probs=probs, padded_mode=False
    )
    output.copy_(unpermuted)


def prepare_native_int8_weights(model: nn.Module, device: torch.device) -> None:
    """Pretranspose eligible groupwise INT8 layers for 910B weight-quantized matmul."""
    if not _is_910b(device):
        return
    from vllm_omni.diffusion.models.vidu_s3.layers import Int8Linear

    for module in model.modules():
        if (
            isinstance(module, Int8Linear)
            and module._native_weight_scale is None
            and module.weight is not None
            and module.weight_scale is not None
            and module.group_size in (64, 128)
            and module.weight.shape[0] % 32 == 0
        ):
            module._native_weight_t = module.weight.T.contiguous()
            module._native_weight_scale = module.weight_scale.T.contiguous().bfloat16()
            module.weight = None
            module.weight_scale = None


def native_int8_linear(x: Tensor, weight_t: Tensor, scale: Tensor, group_size: int) -> Tensor:
    """Use BF16 activations with pretransposed groupwise INT8 weights."""
    if not x.numel():
        return torch.empty((*x.shape[:-1], weight_t.shape[-1]), device=x.device, dtype=x.dtype)
    import torch_npu

    flat = x.reshape(-1, x.shape[-1]).bfloat16().contiguous()
    output = torch_npu.npu_weight_quant_batchmatmul(flat, weight_t, scale, antiquant_group_size=group_size)
    return output.reshape(*x.shape[:-1], weight_t.shape[-1]).to(x.dtype)


def load_native_w4_cache(
    model: nn.Module, checkpoint: Path, *, tp_rank: int, tp_size: int, device: torch.device
) -> None:
    """Use the checkpoint's optional Ascend G16 cache when present on 910B."""
    if not _is_910b(device):
        return
    root = checkpoint.parent / "ascend_g16"
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return

    from vllm_omni.diffusion.models.vidu_s3.layers import GroupedW4A8Linear, W4A8Linear

    manifest = json.loads(manifest_path.read_text())
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if manifest["schema"] != 1 or manifest["source_index_sha256"] != checkpoint_sha:
        raise ValueError("The Vidu G16 cache does not belong to the selected checkpoint")
    for name, module in model.named_modules():
        if not isinstance(module, (W4A8Linear, GroupedW4A8Linear)):
            continue
        entry = manifest["weights"].get(f"{name}.weight")
        if entry is None:
            continue
        expected = tuple(module.weight.shape)
        original = tuple(entry["checkpoint_shape"])
        if original not in (expected, (tp_size, *expected)):
            raise ValueError(f"Vidu G16 checkpoint shape differs for {name}")
        channels, half_k = original[-2:]
        packed_shape = (*original[:-2], half_k * 2, channels // 8)
        filename = entry["filename"]
        if (
            channels % 8
            or half_k % 64
            or tuple(entry["vendor_shape"]) != packed_shape
            or filename != f"{name}.weight.i32"
            or not 0 <= entry["max_group_scale"] <= 18
        ):
            raise ValueError(f"Invalid Vidu G16 cache layout for {name}")
        path = root / filename
        count = math.prod(packed_shape)
        if path.stat().st_size != 4 * count:
            raise ValueError(f"Invalid Vidu G16 cache size for {name}")
        stored = torch.from_file(str(path), shared=False, size=count, dtype=torch.int32).view(packed_shape)
        if original != expected:
            stored = stored[tp_rank]
        module.weight = stored.unsqueeze(0) if stored.ndim == 2 else stored
    if tp_rank == 0:
        logger.info("Loaded Vidu Pro Ascend G16 cache", extra={"cache_dir": str(root)})


def native_g16_linear(
    flat: Tensor, weight: Tensor, group_scale: Tensor, channel_scale: Tensor, inv_smooth: Tensor
) -> Tensor:
    """Apply one cache-backed G16 projection using BF16 activations."""
    import torch_npu

    smooth = inv_smooth[: flat.shape[-1]]
    values = (flat.float() * smooth).bfloat16()
    if values.shape[-1] != inv_smooth.shape[-1]:
        values = F.pad(values, (0, inv_smooth.shape[-1] - values.shape[-1]))
    scale = (group_scale.float() * channel_scale[:, None]).T.contiguous().bfloat16()[None]
    ends = torch.tensor([values.shape[0]], dtype=torch.int64, device=flat.device)
    return torch_npu.npu_grouped_matmul(
        [values.contiguous()],
        [weight],
        antiquant_scale=[scale],
        group_list=ends,
        group_type=0,
        split_item=2,
        group_list_type=0,
        output_dtype=torch.bfloat16,
    )[0].to(flat.dtype)


def native_g16_moe(
    x: Tensor,
    weight: Tensor,
    group_scale: Tensor,
    channel_scale: Tensor,
    inv_smooth: Tensor,
    routing: ExpertRouting,
    *,
    gather: bool,
) -> Tensor:
    """Run one native grouped matmul over all experts."""
    import torch_npu

    if gather:
        x = x.index_select(0, routing.token_indices.long())
    hidden = x.shape[-1]
    padded_hidden = inv_smooth.shape[-1]
    values = torch.empty((x.shape[0], padded_hidden), dtype=torch.bfloat16, device=x.device)
    for start in range(0, x.shape[0], 4096):
        stop = min(start + 4096, x.shape[0])
        inverse = inv_smooth.index_select(0, routing.expert_indices[start:stop].long())[:, :hidden]
        values[start:stop, :hidden] = (x[start:stop].float() * inverse).bfloat16()
    if padded_hidden != hidden:
        values[:, hidden:] = 0
    experts = group_scale.shape[0]
    scale = torch.empty(
        (experts, group_scale.shape[-1], channel_scale.shape[-1]), dtype=torch.bfloat16, device=x.device
    )
    for first in range(0, experts, 64):
        stop = min(first + 64, experts)
        scale[first:stop] = (
            (group_scale[first:stop].float() * channel_scale[first:stop][..., None])
            .transpose(1, 2)
            .contiguous()
            .bfloat16()
        )
    return torch_npu.npu_grouped_matmul(
        [values],
        [weight],
        antiquant_scale=[scale],
        group_list=routing.row_offsets[1:].to(torch.int64),
        group_type=0,
        split_item=2,
        group_list_type=0,
        output_dtype=torch.bfloat16,
    )[0]

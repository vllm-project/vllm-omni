# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ascend 910B RMS normalization and modulation for Vidu S3 Avatar Mini."""

import torch
from vllm.triton_utils import tl, triton

from vllm_omni.platforms import current_omni_platform


@triton.jit
def _rms_norm_affine_kernel(
    x,
    scale,
    selector,
    residual,
    out,
    mlp_scale,
    mlp_out,
    rows,
    width: tl.constexpr,
    tokens,
    scale_stride,
    use_selector: tl.constexpr,
    use_residual: tl.constexpr,
    round_norm: tl.constexpr,
    block: tl.constexpr,
    dual: tl.constexpr,
):
    col = tl.arange(0, block)
    if not use_selector:
        shared = tl.load(scale + col, col < width, 0).to(tl.float32)
        if dual:
            mlp_shared = tl.load(mlp_scale + col, col < width, 0).to(tl.float32)
    if round_norm:
        for group in range(tl.program_id(0), tl.cdiv(rows, 2), tl.num_programs(0)):
            pair = group * 2 + tl.arange(0, 2)
            offset = pair[:, None] * width + col[None, :]
            live = (pair[:, None] < rows) & (col[None, :] < width)
            x_pair = tl.load(x + offset, live, 0).to(tl.float32)
            rms_inv = tl.rsqrt(tl.sum(x_pair * x_pair, 1) * (1.0 / width) + 1e-6)
            norm_pair = (x_pair * rms_inv[:, None]).to(tl.bfloat16)
            result = (norm_pair.to(tl.float32) * shared[None, :]).to(tl.bfloat16)
            if use_residual:
                previous = tl.load(residual + offset, live, 0).to(tl.float32)
                result = (previous + result.to(tl.float32)).to(tl.bfloat16)
            tl.store(out + offset, result, live)
            if dual:
                state = result.to(tl.float32)
                inv2 = tl.rsqrt(tl.sum(state * state, 1) * (1.0 / width) + 1e-6)
                norm2 = (state * inv2[:, None]).to(tl.bfloat16)
                scaled = norm2.to(tl.float32) * mlp_shared[None, :]
                tl.store(mlp_out + offset, scaled.to(tl.bfloat16), live)
    else:
        for row in range(tl.program_id(0), rows, tl.num_programs(0)):
            pos = row * width + col
            values = tl.load(x + pos, col < width, 0).to(tl.float32)
            inv = 1.0 / tl.sqrt(tl.sum(values * values, 0) * (1.0 / width) + 1e-6)
            normalized = values * inv
            if use_selector:
                scale_row = tl.load(selector + row % tokens).to(tl.int32)
                factor = tl.load(scale + scale_row * scale_stride + col, col < width, 0).to(tl.float32)
            else:
                factor = shared
            delta = (normalized * factor).to(tl.bfloat16)
            if use_residual:
                skip = tl.load(residual + pos, col < width, 0).to(tl.float32)
                delta = (skip + delta.to(tl.float32)).to(tl.bfloat16)
            tl.store(out + pos, delta, col < width)
            if dual:
                state = delta.to(tl.float32)
                inv2 = 1.0 / tl.sqrt(tl.sum(state * state, 0) * (1.0 / width) + 1e-6)
                if use_selector:
                    factor2 = tl.load(mlp_scale + scale_row * scale_stride + col, col < width, 0).to(tl.float32)
                else:
                    factor2 = mlp_shared
                scaled = (state * inv2) * factor2
                tl.store(mlp_out + pos, scaled.to(tl.bfloat16), col < width)


def rms_norm_affine(x, scale, residual, *, selector, round_norm, mlp_scale):
    """Launch after the NPU adapter has checked the input layout."""
    width = x.shape[-1]
    tokens = x.shape[-2]
    stride = scale.stride(0) if selector is not None else 0
    dual = mlp_scale is not None
    if dual:
        out, mlp_out = x.new_empty((2, *x.shape)).unbind(0)
    else:
        out = mlp_out = torch.empty_like(x)
    rows = x.numel() // width
    with current_omni_platform.device(x.device):
        _rms_norm_affine_kernel[(min(40, rows),)](
            x,
            scale,
            selector if selector is not None else x,
            residual if residual is not None else x,
            out,
            mlp_scale if dual else scale,
            mlp_out,
            rows,
            width,
            tokens,
            stride,
            selector is not None,
            residual is not None,
            round_norm,
            triton.next_power_of_2(width),
            dual,
            enable_fp_fusion=False,
        )
    return (out, mlp_out) if dual else out

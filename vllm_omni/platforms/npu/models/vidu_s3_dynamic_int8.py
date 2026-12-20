# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-card Avatar experiment: INT8 activations and per-channel weights."""

import torch
import torch_npu
from torch import nn


class AvatarDynamicInt8Linear(nn.Module):
    @torch.no_grad()
    def __init__(self, source):
        super().__init__()
        n, k = source.weight.shape
        device = source.weight.device
        weights = torch.empty((n, k), dtype=torch.int8, device=device)
        scales = torch.empty(n, dtype=torch.float32, device=device)
        for start in range(0, n, 1024):
            chunk = slice(start, start + 1024)
            group = source.group_size
            dense = (
                source.weight[chunk].unflatten(-1, (-1, group)).bfloat16()
                * source.weight_scale[chunk].bfloat16().unsqueeze(-1)
            ).flatten(-2)
            scale = dense.float().abs().amax(dim=-1).clamp_min_(1e-12).div_(127)
            weights[chunk] = (dense.float() / scale[:, None]).round_().clamp_(-127, 127).to(torch.int8)
            scales[chunk] = scale
        # QuantMatmul consumes logical [K,N], in the Ascend cube layout.
        prior = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"disable"
        try:
            torch.npu.config.allow_internal_format = True
            packed = torch_npu.npu_format_cast(weights.T.contiguous(), 29)
        finally:
            torch.npu.config.allow_internal_format = prior
        self.register_buffer("weight", packed)
        self.register_buffer("weight_scale", scales)
        self.bias = source.bias
        self.in_features = k
        self.out_features = n

    def forward(self, x):
        shape = (*x.shape[:-1], self.out_features)
        x2d = x.reshape(-1, self.in_features).bfloat16().contiguous()
        quantized, scales = torch_npu.npu_dynamic_quant(x2d)
        y = torch_npu.npu_quant_matmul(
            quantized, self.weight, self.weight_scale,
            pertoken_scale=scales, output_dtype=torch.bfloat16,
        )
        y = y.reshape(shape).to(x.dtype)
        return y if self.bias is None else y + self.bias


def install_avatar_dynamic_video_int8(model):
    from vllm_omni.diffusion.models.vidu_s3.layers import Int8Linear

    for block in model.vidu_blocks:
        for parent, names in (
            (block.self_attention, ("x_qkv", "x_proj")),
            (block.x_mlp, ("linear_fc1", "linear_fc2")),
        ):
            for name in names:
                layer = getattr(parent, name)
                if not isinstance(layer, Int8Linear):
                    raise ValueError(f"Expected groupwise INT8 weights at {name}")
                setattr(parent, name, AvatarDynamicInt8Linear(layer))

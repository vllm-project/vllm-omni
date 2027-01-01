# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ascend 950 MX projections for grouped MAGI-2 modalities outside the fused FFN."""

from __future__ import annotations

import torch
from vllm.logger import init_logger

from vllm_omni.platforms.npu.quant.mx_weight import GroupedMXWeightSpec

logger = init_logger(__name__)


def grouped_linear(
    x: torch.Tensor,
    *,
    spec: GroupedMXWeightSpec,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_sizes: list[int],
) -> torch.Tensor:
    import torch_npu

    from vllm_omni.quantization.mxfp4_config import _npu_quantize_mxfp4

    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[1]))
    if spec.method == "mxfp4":
        xq, scales = _npu_quantize_mxfp4(x.contiguous(), spec.scale_alg)
        dtype = torch_npu.float4_e2m1fn_x2
    else:
        xq, scales = torch_npu.npu_dynamic_mx_quant(x.contiguous(), dst_type=torch.float8_e4m3fn)
        dtype = torch.float8_e4m3fn

    outputs = []
    for index, (rows, row_scales) in enumerate(zip(xq.split(group_sizes), scales.split(group_sizes))):
        if rows.shape[0] == 0:
            continue
        w = weight[index]
        if spec.method == "mxfp4" and len(group_sizes) > 1:
            w = w.clone()
            rows = rows.clone()
        outputs.append(
            torch_npu.npu_quant_matmul(
                rows,
                w.T,
                weight_scale[index].view(w.shape[0], -1, 2).transpose(0, 1),
                x1_dtype=dtype,
                x2_dtype=dtype,
                scale_dtype=torch_npu.float8_e8m0fnu,
                pertoken_scale=row_scales,
                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                output_dtype=x.dtype,
                group_sizes=[1, 1, 32],
            )
        )
    logger.info_once("MAGI-2 executed grouped MX npu_quant_matmul")
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

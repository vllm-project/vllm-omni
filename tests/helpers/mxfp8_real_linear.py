# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real vLLM MXFP8 linears (online and INC) as the consumers of the fused MXFP8 producers.

The layers go through each method's own ``process_weights_after_loading``, so the input
quant key is whatever vLLM publishes: ``kMxfp8Dynamic`` once the kernel takes a
QuantizedActivation (vllm-project/vllm#75209) and the methods expose it
(vllm-project/vllm#78645), None on older vLLM and on tensor-only kernels.
"""

import torch

ONLINE, INC = "online", "inc"
METHODS = (ONLINE, INC)


def make_real_mxfp8_linear(kind: str, weight: torch.Tensor):
    """Return ``(layer, method)`` for an MXFP8 linear holding ``weight`` ([N, K], bf16)."""
    from vllm.model_executor.kernels.linear import init_mxfp8_linear_kernel

    # Each method's create_weights needs a model config / TP group; the parameters it would
    # create are set directly instead, then the method's own weight processing runs.
    layer = torch.nn.Module()
    if kind == ONLINE:
        from vllm_omni.quantization.mxfp8_config import VllmMxfp8OnlineLinearMethod

        method = VllmMxfp8OnlineLinearMethod.__new__(VllmMxfp8OnlineLinearMethod)
        method.requantization_source = None
        method.requantization_source_parameters = {}
        method.out_dtype = method.input_dtype = weight.dtype
        layer.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)  # bf16 checkpoint
        method.kernel = init_mxfp8_linear_kernel(weight_shape=layer.weight.shape)
    elif kind == INC:
        from vllm.model_executor.layers.quantization.inc.schemes.inc_mxfp8_linear import INCMxfp8LinearScheme
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

        from vllm_omni.quantization.inc_config import _MXFlattenedLinearMethod

        scheme = INCMxfp8LinearScheme()
        w_fp8, w_scale = mxfp8_e4m3_quantize(weight.contiguous())  # the checkpoint format
        layer.weight = torch.nn.Parameter(w_fp8, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(w_scale, requires_grad=False)
        scheme.kernel = init_mxfp8_linear_kernel(weight_shape=layer.weight.shape)
        method = _MXFlattenedLinearMethod(scheme)
    else:
        raise ValueError(kind)
    method.process_weights_after_loading(layer)
    return layer, method


def ref_mxfp8_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference dynamic MXFP8 (per-32 e8m0 scale + e4m3fn data) in PyTorch."""
    rows, hidden = x.shape
    blocks = x.float().view(rows, hidden // 32, 32)
    finfo = torch.finfo(torch.float8_e4m3fn)
    raw_scale = (blocks.abs().amax(dim=-1) / finfo.max).clamp(min=1.0 / (448.0 * 512.0))
    scale_f32 = torch.pow(2.0, torch.ceil(torch.log2(raw_scale)))
    q = (blocks / scale_f32.unsqueeze(-1)).clamp(finfo.min, finfo.max).to(torch.float16)
    return q.to(torch.float8_e4m3fn).view(rows, hidden), scale_f32.to(torch.float8_e8m0fnu)


def ref_add_layer_norm_quant(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference ``fused_add_layer_norm_quant``: updates ``x`` in place and returns ``(q, scale, x)``."""
    x.copy_((x + y * gate).to(x.dtype))
    normed = torch.nn.functional.layer_norm(x.float(), (x.shape[-1],), weight.float(), bias.float(), eps).to(x.dtype)
    q, scale = ref_mxfp8_quantize(normed)
    return q, scale, x

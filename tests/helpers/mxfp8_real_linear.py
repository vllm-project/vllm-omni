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

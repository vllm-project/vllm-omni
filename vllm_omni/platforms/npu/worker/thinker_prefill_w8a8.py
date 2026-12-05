# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""W8A8 gate/up projection for MiniCPM-o's larger Thinker appends."""

from types import MethodType

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

PREFILL_ROWS = 79
NPU_FORMAT_ND = 2
NPU_FORMAT_FRACTAL_NZ = 29


@torch.inference_mode()
def pack_gate_up(weight):
    import torch_npu

    values = torch_npu.npu_format_cast(weight, NPU_FORMAT_ND).float()
    scale = (values.abs().amax(dim=1) / 127).clamp_min(torch.finfo(weight.dtype).tiny).to(weight.dtype)
    quantized = (values / scale.float().unsqueeze(1)).round().clamp_(-127, 127).to(torch.int8)
    packed = torch_npu.npu_format_cast(quantized.t().contiguous(), NPU_FORMAT_FRACTAL_NZ)
    return packed, scale


def _forward(layer, positions, hidden_states, residual):
    if hidden_states.ndim != 2 or hidden_states.shape[0] < PREFILL_ROWS:
        return layer._minicpmo_bf16_forward(positions, hidden_states, residual)

    import torch_npu

    if residual is None:
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)
    else:
        hidden_states, residual = layer.input_layernorm(hidden_states, residual)
    hidden_states = layer.self_attn(positions=positions, hidden_states=hidden_states)
    norm = layer.post_attention_layernorm
    quantization = torch.ops.npu.npu_add_rms_norm_dynamic_quant(
        hidden_states, residual, norm.weight, epsilon=norm.variance_epsilon, output_mask=[True, False]
    )
    projected = torch_npu.npu_quant_matmul(
        quantization[0],
        layer._minicpmo_w8a8_gate_up,
        layer._minicpmo_w8a8_weight_scale,
        pertoken_scale=quantization[3],
        output_dtype=hidden_states.dtype,
    )
    output, _ = layer.mlp.down_proj(layer.mlp.act_fn(projected))
    return output, quantization[2]


def enable_thinker_prefill_w8a8(model, parallel_config) -> int:
    from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer

    if (
        getattr(model, "model_stage", None) != "llm"
        or parallel_config.tensor_parallel_size != 1
        or parallel_config.pipeline_parallel_size != 1
    ):
        return 0

    get_language_model = getattr(model, "get_language_model", None)
    if not callable(get_language_model):
        return 0
    all_layers = getattr(getattr(get_language_model(), "model", None), "layers", None)
    if all_layers is None or len(all_layers) != 36:
        return 0
    layers = all_layers[9:27]
    weights = []
    for layer in layers:
        if type(layer) is not Qwen3DecoderLayer:
            return 0
        weight = getattr(layer.mlp.gate_up_proj, "weight", None)
        if (
            not isinstance(weight, torch.Tensor)
            or weight.shape != (24576, 4096)
            or weight.dtype != torch.bfloat16
            or weight.device.type != "npu"
        ):
            return 0
        weights.append(weight)
    import torch_npu

    if (
        not callable(getattr(torch_npu, "npu_format_cast", None))
        or not callable(getattr(torch_npu, "npu_quant_matmul", None))
        or not hasattr(torch.ops.npu, "npu_add_rms_norm_dynamic_quant")
    ):
        return 0
    try:
        buffers = [pack_gate_up(weight) for weight in weights]
    except RuntimeError:
        logger.warning("MiniCPM-o W8A8 packing failed; using BF16", exc_info=True)
        return 0
    for layer, (packed, scale) in zip(layers, buffers, strict=True):
        layer.register_buffer("_minicpmo_w8a8_gate_up", packed, persistent=False)
        layer.register_buffer("_minicpmo_w8a8_weight_scale", scale, persistent=False)
        layer._minicpmo_bf16_forward = layer.forward
        layer.forward = MethodType(_forward, layer)
    return len(layers)

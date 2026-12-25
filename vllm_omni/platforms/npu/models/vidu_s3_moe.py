# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run Vidu S3 Pro experts with MindIE-SD static TP or EP."""

import inspect
from functools import cache

import torch


@cache
def get_fused_moe():
    """Check the optional GELU API before loading the Pro weights."""
    try:
        from mindiesd import fused_moe
    except ImportError as exc:
        raise ImportError(
            "Vidu S3 Pro FusedMoE requires MindIE-SD with fused_moe GELU support (MindIE-SD !1108)"
        ) from exc
    if "activation" not in inspect.signature(fused_moe).parameters:
        raise RuntimeError("MindIE-SD fused_moe lacks non-gated GELU support. Install MindIE-SD !1108 or newer.")
    return fused_moe


def run_fused_moe(layer, x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    up, down = layer.experts.linear_fc1, layer.experts.linear_fc2
    w1, w2 = up.weight, down.weight
    if w1.dtype != w2.dtype or w1.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError(f"Unsupported expert precision pair: {w1.dtype}, {w2.dtype}")
    kwargs: dict[str, object] = {}
    if w1.dtype == torch.float8_e4m3fn:
        from mindiesd.quantization.config import QuantConfig
        from mindiesd.quantization.mode import QuantAlgorithm

        kwargs.update(
            quant_config=QuantConfig(quant_algo=QuantAlgorithm.W8A8_MXFP8),
            w13_weight_scale=up.scale,
            w2_weight_scale=down.scale,
        )
    nz = getattr(up, "gelu_nz", False)
    n = layer.router.gate.out_features
    # Vidu has already gathered the input and owns the final reduction.
    return get_fused_moe()(
        hidden_states=x,
        router_logits=weights[:, :1].expand(-1, n),
        num_experts=n,
        top_k=indices.shape[1],
        w13_weight=w1,
        w2_weight=w2,
        activation="gelu_tanh" if nz else "gelu",
        use_fused_op=nz,
        custom_routing_function=lambda **_: (weights, indices),
        tp_group=None if layer.expert_parallel else layer.tp_group,
        ep_group=layer.tp_group if layer.expert_parallel else None,
        inputs_sharded=False,
        dispatcher_type="static",
        reduce_routed_out=False,
        **kwargs,
    )

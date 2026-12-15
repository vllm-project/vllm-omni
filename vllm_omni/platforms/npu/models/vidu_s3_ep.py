# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Execute the local expert bank through MindIE-SD static EP."""

import inspect
from functools import cache

import torch


@cache
def get_fused_moe():
    """Check the optional GELU API before loading the Pro weights."""
    try:
        from mindiesd import fused_moe
    except ImportError as exc:
        raise ImportError("Vidu S3 EP requires MindIE-SD with fused_moe GELU support (MindIE-SD !1108)") from exc
    if "activation" not in inspect.signature(fused_moe).parameters:
        raise RuntimeError("MindIE-SD fused_moe lacks non-gated GELU support. Install MindIE-SD !1108 or newer.")
    return fused_moe


def run_ep_moe(layer, x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    up, down = layer.experts.linear_fc1, layer.experts.linear_fc2
    n = layer.router.gate.out_features
    return get_fused_moe()(
        hidden_states=x,
        router_logits=weights[:, :1].expand(-1, n),
        num_experts=n,
        top_k=indices.shape[1],
        w13_weight=up.weight,
        w2_weight=down.weight,
        activation="gelu",
        custom_routing_function=lambda **_: (weights, indices),
        ep_group=layer.tp_group,
        inputs_sharded=False,
        dispatcher_type="static",
        reduce_routed_out=False,
    )

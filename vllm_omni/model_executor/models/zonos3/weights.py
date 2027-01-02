# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Iterable, Iterator

import torch


def remap_weights(weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
    """Map the flat official model.pth state to the TP=1 vLLM layout."""
    renamed = {
        "attention.conv.weight": "attention.conv1d.weight",
        "attention.out_weight": "attention.norm.weight",
        "feed_forward.router.router_linear.weight": "feed_forward.gate.weight",
        "feed_forward.router.rmsnorm_eda.weight": "feed_forward.router_norm.weight",
        "feed_forward.experts.gate_up_proj": "feed_forward.experts.routed_experts.w13_weight",
        "feed_forward.experts.down_proj": "feed_forward.experts.routed_experts.w2_weight",
    }
    for name, value in weights:
        if not name.startswith("layers."):
            yield name, value
            continue
        _, layer, suffix = name.split(".", 2)
        prefix = f"layers.{layer}."
        if suffix == "attention.in_proj.weight":
            qkvz, a, b = value.split((2048, 4, 4))
            yield prefix + "attention.in_proj_qkvz.weight", qkvz
            yield prefix + "attention.in_proj_ba.weight", torch.cat((b, a), dim=0)
        elif suffix == "attention.wkv.weight":
            yield name, value.flatten(0, 1)
        elif suffix == "attention.wo.weight" and (int(layer) + 1) % 4 != 0:
            yield prefix + "attention.out_proj.weight", value
        elif suffix == "feed_forward.w_in.weight":
            yield name, torch.cat((value[1], value[0]), dim=0)
        elif suffix == "feed_forward.router.balancing_biases":
            yield prefix + "feed_forward.expert_bias", -value.float()
        else:
            yield prefix + renamed.get(suffix, suffix), value

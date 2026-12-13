# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.model_executor.models.haru.router import fused_biased_logits_topk_softmax
from vllm_omni.model_executor.models.zonos3.ar_config import Zonos3Architecture
from vllm_omni.model_executor.models.zonos3.weights import remap_weights

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_checkpoint_name_and_shape_coverage(release_params):
    c = Zonos3Architecture.from_params(release_params)
    shared = {
        "block_attnres_queries": (23, 1024),
        "multi_output.weight": (40980, 1024),
        "out_norm.weight": (1024,),
        "speaker_projection.weight": (1024, 192),
        "speaker_projection.bias": (1024,),
        **{f"multi_embedder.embedders.{i}.weight": (4098, 1024) for i in range(10)},
        "multi_embedder.embedders.10.weight": (8197, 1024),
        **{f"condition_embeddings.{i}.weight": (n + 1, 1024) for i, n in enumerate(c.condition_bucket_counts)},
    }
    source, target = dict(shared), dict(shared)
    for i in range(c.n_layers):
        prefix = f"layers.{i}."
        common: dict[str, tuple[int, ...]] = {"attention_norm.weight": (1024,), "ffn_norm.weight": (1024,)}
        if c.uses_gdn(i):
            common.update({"attention.A_log": (4,), "attention.dt_bias": (4,)})
            old = {
                "attention.in_proj.weight": (2056, 1024),
                "attention.conv.weight": (1536, 1, 4),
                "attention.out_weight": (128,),
                "attention.wo.weight": (1024, 512),
            }
            new = {
                "attention.in_proj_qkvz.weight": (2048, 1024),
                "attention.in_proj_ba.weight": (8, 1024),
                "attention.conv1d.weight": (1536, 1, 4),
                "attention.norm.weight": (128,),
                "attention.out_proj.weight": (1024, 512),
            }
        else:
            common.update(
                {
                    "attention.wq.weight": (512, 1024),
                    "attention.wo.weight": (1024, 512),
                    "attention.temp": (1, 16, 1),
                    "attention.gater.weight": (16, 1024),
                }
            )
            old = {"attention.wkv.weight": (2, 128, 1024)}
            new = {"attention.wkv.weight": (256, 1024)}
        if i == 0:
            common["feed_forward.w_out.weight"] = (1024, 2048)
            old["feed_forward.w_in.weight"] = (2, 2048, 1024)
            new["feed_forward.w_in.weight"] = (4096, 1024)
        else:
            common.update(
                {
                    "feed_forward.latent_down.weight": (256, 1024),
                    "feed_forward.latent_up.weight": (1024, 256),
                }
            )
            old.update(
                {
                    "feed_forward.experts.gate_up_proj": (64, 3072, 256),
                    "feed_forward.experts.down_proj": (64, 256, 1536),
                    "feed_forward.router.balancing_biases": (64,),
                    "feed_forward.router.router_linear.weight": (64, 1024),
                    "feed_forward.router.rmsnorm_eda.weight": (1024,),
                }
            )
            new.update(
                {
                    "feed_forward.experts.routed_experts.w13_weight": (64, 3072, 256),
                    "feed_forward.experts.routed_experts.w2_weight": (64, 256, 1536),
                    "feed_forward.expert_bias": (64,),
                    "feed_forward.gate.weight": (64, 1024),
                    "feed_forward.router_norm.weight": (1024,),
                }
            )
        source.update({prefix + name: shape for name, shape in (common | old).items()})
        target.update({prefix + name: shape for name, shape in (common | new).items()})
    tensors = [(name, torch.empty(shape, device="meta")) for name, shape in source.items()]
    mapped = list(remap_weights(tensors))
    assert len(mapped) == len(target)
    assert {name: tuple(t.shape) for name, t in mapped} == target


def test_ffn_and_gdn_gate_order():
    dense = torch.tensor([[[1.0]], [[2.0]]])
    projection = torch.arange(2056).unsqueeze(1)
    mapped = dict(
        remap_weights(
            [
                ("layers.0.feed_forward.w_in.weight", dense),
                ("layers.0.attention.in_proj.weight", projection),
            ]
        )
    )
    assert mapped["layers.0.feed_forward.w_in.weight"].flatten().tolist() == [2.0, 1.0]
    assert mapped["layers.0.attention.in_proj_ba.weight"].flatten().tolist() == [
        2052,
        2053,
        2054,
        2055,
        2048,
        2049,
        2050,
        2051,
    ]


def test_moe_weights_use_unbiased_selected_logits():
    rng = torch.Generator().manual_seed(83)
    logits = torch.randn(256, 64, generator=rng)
    balancing_biases = torch.randn(64, generator=rng)
    expected = (logits - balancing_biases).topk(2, dim=-1).indices
    weights, experts = fused_biased_logits_topk_softmax(logits, -balancing_biases, 2)
    torch.testing.assert_close(experts.long().sort(-1).values, expected.sort(-1).values)
    torch.testing.assert_close(weights, logits.gather(-1, experts.long()).softmax(-1))

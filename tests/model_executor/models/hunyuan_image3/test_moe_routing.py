# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import math
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import CustomRoutingRouter

from vllm_omni.model_executor.models.hunyuan_image3 import hunyuan_image3 as model
from vllm_omni.model_executor.models.hunyuan_image3.hunyuan_image3 import (
    HunyuanImage3SparseMoeBlock,
    _hunyuan_image3_topk,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _reference_topk(logits: list[list[float]], topk: int) -> tuple[list[list[float]], list[list[int]]]:
    weights: list[list[float]] = []
    indices: list[list[int]] = []
    for row in logits:
        shift = max(row)
        scores = [math.exp(value - shift) for value in row]
        normalizer = sum(scores)
        probabilities = [score / normalizer for score in scores]
        chosen = sorted(range(len(row)), key=lambda index: -probabilities[index])[:topk]
        selected = [probabilities[index] for index in chosen]
        denominator = max(sum(selected), 1e-8)
        weights.append([value / denominator for value in selected])
        indices.append(chosen)
    return weights, indices


def _route(logits: list[list[float]], topk: int, dtype: torch.dtype):
    gating_output = torch.tensor(logits, dtype=torch.float32)
    hidden_states = torch.empty(gating_output.shape[0], 4, dtype=dtype)
    weights, indices = _hunyuan_image3_topk(
        hidden_states=hidden_states,
        gating_output=gating_output,
        topk=topk,
        renormalize=False,
    )
    expected_weights, expected_indices = _reference_topk(logits, topk)
    rounded = torch.tensor(expected_weights, dtype=torch.float32).to(dtype).float()
    return weights, indices, rounded, torch.tensor(expected_indices, dtype=torch.int32)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_moe_routing_matches_independent_softmax(dtype):
    logits = [
        [1.0, 3.0, 0.0, -1.0, 2.0],
        [0.0, 0.0, 4.0, 1.0, 4.001],
    ]
    weights, indices, expected_weights, expected_indices = _route(logits, 2, dtype)
    torch.testing.assert_close(weights, expected_weights, rtol=torch.finfo(dtype).eps * 2, atol=1e-7)
    torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
    assert weights.dtype == torch.float32
    assert indices.dtype == torch.int32


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_moe_routing_matches_torch_topk_for_ties(dtype):
    logits = torch.tensor([[4.0, 4.0, 0.0]])
    weights, indices = _hunyuan_image3_topk(torch.empty(1, 4, dtype=dtype), logits, 1, False)
    expected = torch.topk(logits.softmax(dim=-1), 1, dim=-1).indices
    torch.testing.assert_close(indices, expected.int())
    torch.testing.assert_close(weights, torch.ones_like(weights))


@pytest.mark.parametrize("ep,dp,pcp,width", [(False, 1, 1, 64), (True, 1, 1, 16), (False, 2, 1, 16), (False, 1, 2, 16)])
def test_sparse_moe_routes_through_vllm(monkeypatch, ep, dp, pcp, width):
    logits = torch.randn(3, 64, generator=torch.Generator().manual_seed(42))
    states = torch.ones(1, 3, 4, dtype=torch.bfloat16)
    parallel = SimpleNamespace(
        enable_expert_parallel=ep,
        data_parallel_size=dp,
        prefill_context_parallel_size=pcp,
        eplb_config=SimpleNamespace(num_redundant_experts=0),
    )
    group = SimpleNamespace(device_group=SimpleNamespace(size=lambda: 2), rank_in_group=0)
    monkeypatch.setattr(model, "get_ep_group", lambda: group)
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(model, "get_current_vllm_config", lambda: SimpleNamespace(parallel_config=parallel))

    def gate(x):
        assert x.dtype == torch.float32
        return logits, None

    def build_experts(**kwargs):
        router = CustomRoutingRouter(
            top_k=kwargs["top_k"],
            global_num_experts=kwargs["num_experts"],
            custom_routing_function=kwargs["custom_routing_function"],
            renormalize=kwargs["renormalize"],
        )

        def experts(*, hidden_states, router_logits):
            assert router_logits.shape == (3, width)
            assert router_logits.dtype == torch.float32
            if width == 64:
                assert router_logits is logits
            weights, ids = router.select_experts(hidden_states, router_logits)
            expected_weights, expected_ids = _reference_topk(logits.tolist(), 8)
            torch.testing.assert_close(ids, torch.tensor(expected_ids, dtype=torch.int32))
            expected = torch.tensor(expected_weights, dtype=torch.bfloat16).float()
            torch.testing.assert_close(weights, expected, rtol=torch.finfo(hidden_states.dtype).eps, atol=1e-7)
            return hidden_states

        return experts

    monkeypatch.setattr(model, "ReplicatedLinear", lambda *args, **kwargs: gate)
    monkeypatch.setattr(model, "SharedFusedMoE", build_experts)
    config = SimpleNamespace(
        num_experts=64, moe_topk=8, hidden_size=4, intermediate_size=8, moe_intermediate_size=None, use_mixed_mlp_moe=0
    )
    block = HunyuanImage3SparseMoeBlock(config)
    torch.testing.assert_close(block(states), states)


def test_real_fused_moe_factory_uses_hunyuan_callback(tmp_path):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    config = SimpleNamespace(
        num_experts=8,
        moe_topk=2,
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=None,
        use_mixed_mlp_moe=0,
    )
    if torch.distributed.is_initialized():
        pytest.skip("Requires a standalone process group")
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0, distributed_init_method=(tmp_path / "dist").as_uri(), backend="gloo"
        )
        try:
            initialize_model_parallel(1, 1, backend="gloo")
            block = HunyuanImage3SparseMoeBlock(config, prefix="model.layers.0.mlp")
            assert not block.pack_routing
            router = block.experts.router
            assert router.custom_routing_function is _hunyuan_image3_topk
            logits = torch.arange(16, dtype=torch.float32).view(2, 8)
            hidden = torch.zeros(2, 128, dtype=torch.bfloat16)
            weights, ids = router.select_experts(hidden, logits)
            torch.testing.assert_close(ids, torch.tensor([[7, 6], [7, 6]], dtype=torch.int32))
            expected = torch.softmax(logits[:, [7, 6]], dim=-1).bfloat16().float()
            torch.testing.assert_close(weights, expected)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()

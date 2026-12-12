# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import math

import pytest
import torch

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
        chosen = sorted(range(len(row)), key=lambda index: (-probabilities[index], index))[:topk]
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
        [0.0, 0.0, 4.0, 1.0, 4.0],
    ]
    weights, indices, expected_weights, expected_indices = _route(logits, 2, dtype)
    torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)
    torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
    assert weights.dtype == torch.float32
    assert indices.dtype == torch.int32


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_moe_routing_breaks_equal_scores_toward_the_lower_index(dtype):
    weights, indices, expected_weights, expected_indices = _route([[4.0, 4.0, 0.0]], 1, dtype)
    torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)
    torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
    assert indices.tolist() == [[0]]
    torch.testing.assert_close(weights, torch.ones_like(weights), rtol=0, atol=0)


def test_sparse_moe_forward_hands_full_fp32_logits_to_experts():
    logits = torch.tensor([[1.0, 3.0, 0.0, -1.0, 2.0]], dtype=torch.float32)
    captured: dict[str, torch.Tensor] = {}

    class _Gate:
        def __call__(self, hidden_states: torch.Tensor):
            assert hidden_states.dtype == torch.float32
            assert hidden_states.shape == (1, 4)
            return logits, None

    class _Experts:
        def __call__(self, *, hidden_states: torch.Tensor, router_logits: torch.Tensor):
            captured["hidden_states"] = hidden_states
            captured["router_logits"] = router_logits
            weights, indices = _hunyuan_image3_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=2,
                renormalize=False,
            )
            captured["weights"] = weights
            captured["indices"] = indices
            return hidden_states

    block = HunyuanImage3SparseMoeBlock.__new__(HunyuanImage3SparseMoeBlock)
    block.gate = _Gate()
    block.experts = _Experts()
    hidden_states = torch.ones(1, 1, 4, dtype=torch.bfloat16)
    output = block.forward(hidden_states)

    assert captured["router_logits"] is logits
    assert captured["router_logits"].shape == (1, 5)
    assert captured["hidden_states"].dtype == torch.bfloat16
    assert captured["indices"].dtype == torch.int32
    assert captured["weights"].dtype == torch.float32
    assert output.shape == hidden_states.shape
    _, _, expected_weights, expected_indices = _route(logits.tolist(), 2, torch.bfloat16)
    torch.testing.assert_close(captured["weights"], expected_weights, rtol=0, atol=0)
    torch.testing.assert_close(captured["indices"], expected_indices, rtol=0, atol=0)

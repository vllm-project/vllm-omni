# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Parity tests for the fused MAGI-2 multi-head MoE route construction.

The MUSA path must reproduce the unfused fallback: the same expert bank
per head, a bias that steers selection only, the same route weights, and a
bit-identical CSR layout.
"""

from __future__ import annotations

import pytest
import torch

from tests.helpers.device import DEVICE_TYPE
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.layers.musa.fused_moe_kernels import (
    _reference_global_sort_routes,
    global_sort_routes,
)
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import (
    _reference_topk_probs_and_indices,
    compute_topk_probs_and_indices,
    torch_mh_moe_forward,
)

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    pytest.mark.skipif(not hasattr(torch, "musa") or not torch.musa.is_available(), reason="requires MUSA"),
]


# ``heads, tokens, experts, top_k``.  The released MAGI-2 Preview bank is
# ``(12, S, 256, 6)``; the rest cover padding, non-power-of-two banks and the
# degenerate top_k values.
ROUTING_SHAPES = [
    (12, 1024, 256, 6),
    (12, 1, 256, 6),
    (1, 37, 256, 6),
    (4, 512, 8, 2),
    (3, 100, 12, 5),
    (2, 77, 64, 1),
    (2, 64, 32, 32),
    (5, 129, 1024, 8),
]


def _router_inputs(
    heads: int,
    tokens: int,
    experts: int,
    *,
    device: str,
    with_bias: bool = True,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    generator = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn(heads, tokens, experts, device=device, generator=generator)
    if not with_bias:
        return logits, None
    return logits, torch.randn(heads, experts, device=device, generator=generator) * 0.01


@hardware_test(res={"musa": "S5000"}, num_cards=1)
@pytest.mark.parametrize(("heads", "tokens", "experts", "top_k"), ROUTING_SHAPES)
def test_global_sort_routes_is_bit_identical_to_reference(heads: int, tokens: int, experts: int, top_k: int) -> None:
    logits, expert_bias = _router_inputs(heads, tokens, experts, device=DEVICE_TYPE)
    probs, indices = compute_topk_probs_and_indices(logits, top_k, expert_bias=expert_bias)
    expected = _reference_global_sort_routes(probs, indices, experts)
    actual = global_sort_routes(probs, indices, experts)
    for reference_tensor, candidate, name in zip(expected, actual, ("gather_ids", "probs", "offsets"), strict=True):
        assert candidate.dtype == reference_tensor.dtype, name
        assert torch.equal(candidate, reference_tensor), name


@hardware_test(res={"musa": "S5000"}, num_cards=1)
def test_global_sort_routes_layout_invariants() -> None:
    heads, tokens, experts, top_k = 6, 333, 64, 3
    logits, expert_bias = _router_inputs(heads, tokens, experts, device=DEVICE_TYPE)
    probs, indices = compute_topk_probs_and_indices(logits, top_k, expert_bias=expert_bias)
    gather_ids, sorted_probs, offsets = global_sort_routes(probs, indices, experts)

    assert offsets.numel() == heads * experts + 1
    assert int(offsets[0]) == 0
    assert int(offsets[-1]) == heads * tokens * top_k
    assert (offsets.diff() >= 0).all()
    assert gather_ids.numel() == sorted_probs.numel() == heads * tokens * top_k
    assert int(gather_ids.min()) >= 0 and int(gather_ids.max()) < tokens

    # Each flat expert bucket holds exactly the tokens that routed to it, in
    # ascending token order -- the stability the expert kernel's tiling relies on.
    for flat_expert in range(0, heads * experts, 17):
        head, expert = divmod(flat_expert, experts)
        begin, end = int(offsets[flat_expert]), int(offsets[flat_expert + 1])
        bucket = gather_ids[begin:end].long()
        assert torch.equal(bucket, bucket.sort().values)
        expected_tokens = (indices[head] == expert).any(dim=-1).nonzero().flatten()
        assert torch.equal(bucket, expected_tokens.to(bucket.dtype))


@hardware_test(res={"musa": "S5000"}, num_cards=1)
def test_routes_drive_the_expert_kernel_identically() -> None:
    """The two route builders must produce interchangeable expert inputs."""

    heads, tokens, experts, top_k, head_dim, expert_dim = 3, 64, 16, 4, 32, 48
    device = DEVICE_TYPE
    generator = torch.Generator(device=device).manual_seed(7)
    logits, expert_bias = _router_inputs(heads, tokens, experts, device=device, seed=7)
    hidden = torch.randn(tokens, heads, head_dim, device=device, generator=generator)
    flat_experts = heads * experts
    w_gate = torch.randn(flat_experts, head_dim, expert_dim, device=device, generator=generator) * 0.05
    w_up = torch.randn(flat_experts, head_dim, expert_dim, device=device, generator=generator) * 0.05
    w_down = torch.randn(flat_experts, expert_dim, head_dim, device=device, generator=generator) * 0.05

    outputs = []
    for builder, layout in (
        (_reference_topk_probs_and_indices, _reference_global_sort_routes),
        (compute_topk_probs_and_indices, global_sort_routes),
    ):
        probs, indices = builder(logits, top_k, expert_bias=expert_bias)
        gather_ids, sorted_probs, offsets = layout(probs, indices, experts)
        outputs.append(torch_mh_moe_forward(hidden, gather_ids, sorted_probs, offsets, w_gate, w_up, w_down))
    torch.testing.assert_close(outputs[1], outputs[0], rtol=1e-5, atol=1e-5)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Verify role-specific parsing of SparSP routing and planning."""

import pytest

from vllm_omni.diffusion.attention.sparsp.config import SparSPSpec
from vllm_omni.diffusion.data import AttentionSpec, parse_attention_config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("routing", ["full_ring", "selective_direct"])
def test_sparsp_parses_routing(routing):
    attention = parse_attention_config(
        {"per_role": {"ltx2.video_self": {"backend": "SPARSP_ATTN", "sparsp": {"routing": routing}}}}
    )
    spec, _ = attention.resolve_with_source("ltx2.video_self", "self")
    assert spec is not None
    assert spec.backend_kwargs()["sparsp"] == {
        "routing": routing,
        "cdf": 0.9,
        "sim_threshold": 0.1,
        "pv_threshold": 50.0,
        "demand_planner": "torch",
        "placement": "none",
    }
    assert attention.resolve_with_source("self", "self")[0] is None


def test_sparsp_requires_its_backend():
    with pytest.raises(ValueError, match="sparsp options require backend=SPARSP_ATTN"):
        AttentionSpec(backend="TORCH_SDPA", sparsp=SparSPSpec(routing="selective_direct"))


def test_sparsp_serializes_manifest_demand():
    spec = AttentionSpec(backend="SPARSP_ATTN", sparsp={"routing": "selective_direct", "demand_planner": "manifest"})
    assert spec.backend_kwargs()["sparsp"]["demand_planner"] == "manifest"


@pytest.mark.parametrize("planner", ["manifest", "per_hop"])
def test_sparsp_demand_planners_require_selective_direct(planner):
    with pytest.raises(ValueError, match=f"{planner} demand planner requires selective_direct routing"):
        SparSPSpec(demand_planner=planner)
    assert SparSPSpec(routing="selective_direct", demand_planner=planner).demand_planner == planner


def test_sparsp_rejects_removed_pair_relay():
    with pytest.raises(ValueError, match="invalid SparSP routing"):
        SparSPSpec(routing="selective_pair_relay", demand_planner="manifest")


def test_demand_plans_keep_each_peers_native_head_and_block_order(monkeypatch):
    import torch

    from vllm_omni.diffusion.attention.sparsp.executor import SparseRingExecutor

    executor = SparseRingExecutor.__new__(SparseRingExecutor)
    executor.tokens, executor.heads, executor.world, executor.rank = 128, 2, 3, 1
    monkeypatch.setattr(executor, "group", None, raising=False)
    selected = torch.zeros(1, 2, 2, 6, dtype=torch.bool)
    selected[0, 0, 0, 1] = True
    selected[0, 1, 1, 4] = True

    def exchange(gives, wants, *, group):
        assert wants[0, 0, 1] and wants[2, 1, 0]
        assert wants.sum() == 2
        gives.zero_()
        gives[2, 0, 0] = True
        gives[2, 1, 1] = True

    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
    send, receive = executor._demands(selected)
    assert send[0].tolist() == [[0, 1], [0, 1]]
    assert send[1].numel() == 0
    assert receive[0].tolist() == [[0], [1]]
    assert receive[1].tolist() == [[1], [0]]


def test_backend_owned_ring_dispatch_reaches_sparsp_only_in_pure_ring(monkeypatch):
    from types import SimpleNamespace

    import torch

    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.backends.sparsp_attn import SparSPAttentionBackend, SparSPAttentionImpl
    from vllm_omni.diffusion.attention.layer import Attention
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig

    config = OmniDiffusionConfig(
        model="test/model",
        enforce_eager=True,
        diffusion_attention_config={"per_role": {"ltx.video_self": {"backend": "SPARSP_ATTN"}}},
        parallel_config=DiffusionParallelConfig(),
    )
    monkeypatch.setattr(SparSPAttentionBackend, "validate_available", classmethod(lambda cls: None))
    with set_current_diffusion_config(config):
        layer = Attention(
            num_heads=2, head_size=64, softmax_scale=64**-0.5, causal=False, role="ltx.video_self", role_category="self"
        )
    seen = []

    def forward(self, query, key, value, attn_metadata=None):
        seen.append(attn_metadata)
        return query

    monkeypatch.setattr(SparSPAttentionImpl, "forward", forward)
    strategy = SimpleNamespace(enabled=True, name="ring")
    monkeypatch.setattr(Attention, "_get_active_parallel_strategy", lambda self: strategy)
    query = torch.zeros(1, 64, 2, 64, dtype=torch.bfloat16)
    metadata = AttentionMetadata(extra={"sparsp_sharded_text_tokens": 16})

    assert layer(query, query, query, metadata) is query
    assert seen[0].extra["sparsp_sharded_text_tokens"] == 16

    for strategy in (SimpleNamespace(enabled=True, name="ulysses"), SimpleNamespace(enabled=False, name="none")):
        with pytest.raises(ValueError, match="requires an active pure Ring region"):
            layer(query, query, query, metadata)
    assert len(seen) == 1

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression tests for MAGI-2 MindIE-SD MHMoE chunk capping."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def _load_mh_moe(monkeypatch: pytest.MonkeyPatch):
    if "torch_npu" not in sys.modules:
        try:
            importlib.import_module("torch_npu")
        except ImportError:
            monkeypatch.setitem(sys.modules, "torch_npu", ModuleType("torch_npu"))
    return importlib.import_module("vllm_omni.diffusion.models.magi2.layers.npu.mh_moe")


def test_mhmoe_chunk_count_caps_long_sequences(monkeypatch):
    mh_moe = _load_mh_moe(monkeypatch)
    assert mh_moe._mhmoe_chunk_count([129], 64) == 3
    assert mh_moe._mhmoe_chunk_count([0] * 8, 250_000) == 1
    assert mh_moe._mhmoe_chunk_count([100, 0, 200, 0, 0, 0, 0, 0], 250_000) == 1
    for configured in (0, 16_384, 250_000):
        sizes = [38_000] * 8
        chunks = mh_moe._mhmoe_chunk_count(sizes, configured)
        assert chunks == 19
        for index in range(chunks):
            counts = tuple(size // chunks + int(index < size % chunks) for size in sizes)
            assert sum(counts) <= mh_moe._MHMOE_MAX_CHUNK_ROWS


@pytest.mark.parametrize("configured", [0, 250_000, 4_096])
def test_fused_mhmoe_caps_dispatched_splits_and_preserves_order(monkeypatch, configured):
    mh_moe = _load_mh_moe(monkeypatch)
    world = 8
    sizes = [20_000, 0, 38_000, 12_345, 38_000, 0, 1_000, 37_999]
    cap = min(configured, mh_moe._MHMOE_MAX_CHUNK_ROWS) if configured else mh_moe._MHMOE_MAX_CHUNK_ROWS
    call_counts = []

    for rank in range(world):
        local = sizes[rank]
        group = Magi2ParallelGroup(None, world, rank)
        moe = SimpleNamespace(
            ep_group=group,
            tp_heads=16,
            num_heads=16,
            padded_heads=16,
            copy_engine=False,
            chunk_rows=configured,
            npu_precision_mode=None,
            num_experts=256,
            top_k=8,
            route_scale=5.16,
            checkpoint_rows=lambda _name: (0, 2),
            W_gate_up=torch.zeros(2, 4, 2),
            W_down=torch.zeros(2, 2, 2),
            router=SimpleNamespace(weight=torch.zeros(2, 2), expert_bias=torch.zeros(2, 2)),
        )
        layer = SimpleNamespace(
            moe_mlp=moe,
            split_linear=SimpleNamespace(weight=torch.zeros(2, 2)),
            merge_linear=SimpleNamespace(weight=torch.zeros(2, 2)),
            shared_gate_up_proj=SimpleNamespace(weight=torch.zeros(2, 2)),
            shared_down_proj=SimpleNamespace(weight=torch.zeros(2, 2)),
            modality_gate_up_proj=SimpleNamespace(num_modality=3, weight=torch.zeros(6, 2)),
            modality_down_proj=SimpleNamespace(weight=torch.zeros(6, 2)),
        )
        x = torch.arange(local * 2, dtype=torch.float32).view(local, 2)
        mod_sizes = [local // 2, local - local // 2, 0]
        ctx = SimpleNamespace(split_sizes=sizes, sizes=mod_sizes)

        recorded = []

        def fake_prepare(**kwargs):
            return kwargs

        def fake_fused(rows, _weights, *, modality_group_sizes, token_state):
            assert token_state is not None
            counts = token_state["split_sizes"]
            assert len(counts) == world
            assert sum(counts) <= cap
            assert counts[rank] == len(rows)
            assert sum(modality_group_sizes) == len(rows)
            recorded.append(counts)
            return rows + 1

        monkeypatch.setitem(
            sys.modules,
            "mindiesd",
            SimpleNamespace(prepare_mhmoe_weights=fake_prepare, fused_mhmoe=fake_fused),
        )
        out = mh_moe.fused_mhmoe(layer, x, ctx)
        assert torch.equal(out, x + 1)
        assert [sum(c[r] for c in recorded) for r in range(world)] == sizes
        call_counts.append(len(recorded))

    assert len(set(call_counts)) == 1

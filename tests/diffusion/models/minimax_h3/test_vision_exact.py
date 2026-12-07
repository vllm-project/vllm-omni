# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Cache invalidation and exact static-position contracts on CPU."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def load_exact():
    path = Path(__file__).resolve().parents[4] / "vllm_omni/diffusion/models/minimax_h3/vision_exact.py"
    spec = importlib.util.spec_from_file_location("vision_exact_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bias_reuse_and_inplace_update():
    module = load_exact()
    owner = nn.Linear(4, 3).to(torch.bfloat16).eval()
    with torch.no_grad():
        first = module.fused_bias(owner, owner.bias)
        assert first is not None and first[0].dtype == torch.float32
        assert module.fused_bias(owner, owner.bias) is first
        previous = first[0].clone()
        owner.bias.add_(1)
        updated = module.fused_bias(owner, owner.bias)
        assert updated is not first
        assert torch.equal(updated[0], owner.bias.float())
        assert not torch.equal(previous, updated[0])


def test_bias_storage_rebinding_and_offset():
    module = load_exact()
    owner = nn.Linear(4, 3).to(torch.bfloat16).eval()
    backing = torch.arange(12, dtype=torch.bfloat16)
    with torch.no_grad():
        owner.bias.data = backing[:3]
        first = module.fused_bias(owner, owner.bias)
        owner.bias.data = backing[3:6]
        second = module.fused_bias(owner, owner.bias)
        assert second is not first
        assert torch.equal(second[0], backing[3:6].float())
        owner.bias.data = backing[3:6].clone()
        third = module.fused_bias(owner, owner.bias)
        assert third is not second
        assert torch.equal(third[0], second[0])


def test_bias_training_and_disabled_path(monkeypatch):
    module = load_exact()
    owner = nn.Linear(4, 3).to(torch.bfloat16)
    with torch.no_grad():
        first = module.fused_bias(owner, owner.bias)
        assert module.fused_bias(owner, owner.bias) is not first
        owner.eval()
        monkeypatch.setattr(module, "_ENABLED", False)
        first = module.fused_bias(owner, owner.bias)
        assert module.fused_bias(owner, owner.bias) is not first
    assert module.fused_bias(owner, None) is None


class PositionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_embed = nn.Embedding(8, 4)
        self.rotary_pos_emb = nn.Module()
        self.rotary_pos_emb._inv_freq = torch.arange(1, 3, dtype=torch.float32)
        self.spatial_merge_size = 2
        self.num_grid_per_side = 4
        self.calls = 0

    def fast_pos_embed_interpolate(self, grid, token_indices):
        self.calls += 1
        return self.pos_embed(torch.tensor(token_indices))

    def rot_pos_emb(self, grid, token_indices):
        self.calls += 1
        return torch.tensor(token_indices, dtype=torch.float32)[:, None] * self.rotary_pos_emb._inv_freq[None]


def test_static_positions_reuse_and_geometry():
    module = load_exact()
    model = PositionModel().eval()
    grid = torch.tensor([[1, 2, 4]])
    with torch.no_grad():
        first = module.positions(model, grid, (0, 3))
        assert model.calls == 2
        repeated = module.positions(model, grid.clone(), (0, 3))
        assert all(a is b for a, b in zip(first, repeated, strict=True))
        assert model.calls == 2
        other = module.positions(model, torch.tensor([[1, 4, 2]]), (0, 3))
        assert model.calls == 4
        assert all(torch.equal(a, b) for a, b in zip(first, other, strict=True))
        module.positions(model, grid, (1, 2))
        assert model.calls == 6


@pytest.mark.parametrize("update", ["position", "inverse_frequency"])
def test_position_values_track_parameter_mutation(update):
    module = load_exact()
    model = PositionModel().eval()
    grid = torch.tensor([[1, 2, 4]])
    with torch.no_grad():
        before = module.positions(model, grid, (0, 3))
        if update == "position":
            model.pos_embed.weight.add_(1)
        else:
            model.rotary_pos_emb._inv_freq.add_(1)
        after = module.positions(model, grid, (0, 3))
        assert model.calls == 4
        index = 0 if update == "position" else 1
        assert not torch.equal(before[index], after[index])
        module.clear_positions(model)
        fresh = module.positions(model, grid, (0, 3))
        assert all(torch.equal(a, b) for a, b in zip(after, fresh, strict=True))


def test_positions_disabled_and_training_paths(monkeypatch):
    module = load_exact()
    model = PositionModel()
    grid = torch.tensor([[1, 2, 4]])
    with torch.no_grad():
        module.positions(model, grid, (0, 3))
        module.positions(model, grid, (0, 3))
        assert model.calls == 4
        model.eval()
        monkeypatch.setattr(module, "_ENABLED", False)
        module.positions(model, grid, (0, 3))
        module.positions(model, grid, (0, 3))
        assert model.calls == 8

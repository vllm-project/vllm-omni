# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the image AdaLN request plan without loading a checkpoint."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import _resident_adaln_allowed

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_image_adaln_resident_offload_policy():
    assert _resident_adaln_allowed(SimpleNamespace())
    assert not _resident_adaln_allowed(SimpleNamespace(enable_cpu_offload=True))
    for mode, components, allowed in (
        ("layer", ["text_encoder"], True),
        ("layer", ["dit"], False),
        ("layer", ["text_encoder", "dit"], False),
        ("module", ["text_encoder"], False),
    ):
        config = SimpleNamespace(diffusion_offload_config={"mode": mode, "components": components})
        assert _resident_adaln_allowed(config) is allowed


class _Linear(nn.Linear):
    def __init__(self):
        super().__init__(4, 3 * 6 * 8, dtype=torch.bfloat16)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return super().forward(x), None


def _module(cls):
    module = cls.__new__(cls)
    nn.Module.__init__(module)
    return module


def _model():
    model = _module(h3.MiniMaxH3DiTModel)
    model.arch = h3.MiniMaxH3DiTArchConfig(adaln_out_features=3 * 6 * 8)
    model.adaln_cache = h3.MiniMaxH3RuntimeAdalnCache(max_bytes=0)
    model.time_embedder = nn.Sequential(nn.Unflatten(0, (-1, 1)), nn.Linear(1, 4))
    model.blocks = nn.ModuleList()
    for _ in range(3):
        block = _module(h3.MiniMaxH3DiTBlock)
        proj = _module(h3.MiniMaxH3AdalnProj)
        proj._adaln_cache = model.adaln_cache
        proj._cache_name = f"blocks.{len(model.blocks)}.adaln_proj.linear"
        proj._offload_weights = proj._online_checkpoint = False
        proj._weight_stager = None
        proj.linear = _Linear()
        proj.modality_num, proj.expand_ratio, proj.hidden_size = 3, 6, 8
        block.adaln_proj = proj
        model.blocks.append(block)
    return model.eval()


def _timesteps():
    return tuple(torch.tensor([step / 6]) for step in range(6))


@torch.no_grad()
def test_image_adaln_batched_rows():
    model = _model()
    ts = _timesteps()
    with patch.object(h3, "ColumnParallelLinear", _Linear), patch.object(h3, "get_tp_group") as tp:
        tp.return_value.all_reduce.side_effect = lambda vote: 2 * vote
        plans = model.batch_image_adaln(ts)
        tp.return_value.all_reduce.assert_called_once()
    assert len(plans) == len(ts)
    for block_index, block in enumerate(model.blocks):
        assert block.adaln_proj.linear.calls == 1
        for timestep, plan in zip(ts, plans, strict=True):
            expected = model.time_embedder(timestep)
            torch.testing.assert_close(plan.embedding, expected, rtol=0, atol=0)
            for actual, ref in zip(plan.block_modulations[block_index], block.adaln_proj(expected), strict=True):
                assert actual.shape == (3, 8)
                torch.testing.assert_close(actual, ref, rtol=0.02, atol=0.005)
    assert not model.adaln_cache._entries


def test_image_adaln_falls_back_before_projection():
    model = _model()
    ts = _timesteps()
    with patch.object(h3, "ColumnParallelLinear", _Linear), patch.object(h3, "get_tp_group") as tp:
        tp.return_value.all_reduce.side_effect = lambda vote: 2 * vote
        with torch.enable_grad():
            assert model.batch_image_adaln(ts) == ()
        with torch.no_grad():
            assert model.batch_image_adaln(ts[:-1]) == ()
            assert model.batch_image_adaln((torch.zeros(2), *ts[1:])) == ()
            model.train()
            assert model.batch_image_adaln(ts) == ()
            model.eval()
            handle = model.blocks[0].adaln_proj.linear.register_forward_hook(lambda *_: None)
            assert model.batch_image_adaln(ts) == ()
            handle.remove()
            model.arch.adaln_out_features = 128 * 1024**2
            assert model.batch_image_adaln(ts) == ()
            model.arch.adaln_out_features = 144
            tp.return_value.all_reduce.side_effect = lambda vote: vote
            assert model.batch_image_adaln(ts) == ()
        assert not any(block.adaln_proj.linear.calls for block in model.blocks)

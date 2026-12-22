# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from vllm.distributed import parallel_state

from tests.diffusion.models.minimax_h3.test_minimax_h3_quantization import _FakeAttention, _small_od_config
from vllm_omni.diffusion.distributed import hsdp
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def tp1(monkeypatch):
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))


@pytest.mark.parametrize("expand, modalities", [(6, 3), (2, 1)])
def test_curve_projection(expand, modalities):
    arch = h3.MiniMaxH3DiTArchConfig(hidden_size=2, time_embed_dim=2, adaln_curve_grid=3)
    proj = h3.MiniMaxH3AdalnProj(
        arch, expand * modalities * 2, None, expand_ratio=expand, modality_num=modalities, prefix="test"
    )
    proj.linear.weight.data.fill_(1)
    proj.linear.bias.data.fill_(0.125)
    coords = torch.tensor([[-2.0, 1.001], [0.001, 2.0]])
    expected = torch.tensor([-0.874, 2.126]).repeat_interleave(modalities).unsqueeze(1).expand(-1, 2)
    for part in proj(coords):
        torch.testing.assert_close(part, expected, rtol=0, atol=3e-7)


def test_dense_projection():
    arch = h3.MiniMaxH3DiTArchConfig(hidden_size=2, time_embed_dim=2)
    proj = h3.MiniMaxH3AdalnProj(arch, 4, None, expand_ratio=2, modality_num=1, prefix="test")
    proj.linear.weight.data.fill_(1)
    proj.linear.bias.data.zero_()
    coords = torch.tensor([[-2.0, 1.001]])
    expected = torch.nn.functional.linear(
        torch.nn.functional.silu(coords).to(torch.bfloat16), proj.linear.weight, proj.linear.bias
    )
    torch.testing.assert_close(torch.cat(proj(coords), dim=-1), expected, rtol=0, atol=0)


@pytest.fixture
def curve_model(monkeypatch):
    monkeypatch.setattr(blocks, "build_attention", _FakeAttention)
    monkeypatch.setattr(h3.current_omni_platform, "is_cuda", lambda: False)
    config = _small_od_config()
    config.tf_model_config["adaln_curve_grid"] = 3
    return h3.MiniMaxH3DiTModel(config)


@pytest.mark.parametrize("parameter", ["time_embedder.table", "blocks.0.adaln_proj.linear.weight"])
def test_fp32_restore(curve_model, parameter):
    param = curve_model.get_parameter(parameter)
    param.data = param.data.to(torch.bfloat16)
    with pytest.raises(ValueError, match="fp32"):
        curve_model.validate_restored_host_weights()


def test_hsdp_precision(curve_model):
    assert hsdp._hsdp_mixed_precision_policy(curve_model, hsdp.HSDPInferenceConfig()).param_dtype is None

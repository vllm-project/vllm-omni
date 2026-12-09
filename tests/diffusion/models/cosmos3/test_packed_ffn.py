# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3 as model
from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline
from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import Cosmos3Relu2MLP

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.diffusion,
    pytest.mark.usefixtures("_single_rank_tensor_parallel"),
]


@pytest.fixture
def packed_pipeline():
    pipe = object.__new__(Cosmos3OmniDiffusersPipeline)
    nn.Module.__init__(pipe)
    pipe.transformer = nn.Module()
    layer = nn.Module()
    layer.mlp = model.Cosmos3NPUFusedGatedMLP(2, 3, "transformer.gen_layers.0.mlp")
    pipe.transformer.gen_layers = nn.ModuleList([layer])
    pipe.transformer.post_load_weights = Mock()
    pipe.transformer.validate_loaded_weights = Mock()
    return pipe


@pytest.mark.parametrize("up_first", [True, False], ids=["up-first", "gate-first"])
def test_load_packed_ffn_in_gate_up_order(packed_pipeline, up_first):
    gate = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    up = -gate
    down = torch.tensor([[2.0, 3.0, 5.0], [7.0, 11.0, 13.0]])
    ckpt = "transformer.model.layers.0.mlp_moe_gen"
    prefix = "transformer.gen_layers.0.mlp"
    shards = [(f"{ckpt}.gate_proj.weight", gate), (f"{ckpt}.up_proj.weight", up)]
    if up_first:
        shards.reverse()
    loaded = packed_pipeline.load_weights(iter([*shards, (f"{prefix}.down_proj.weight", down)]))

    mlp = packed_pipeline.transformer.gen_layers[0].mlp
    assert torch.equal(mlp.gate_up_proj.weight, torch.cat((gate, up)))
    assert torch.equal(mlp.down_proj.weight, down)
    assert loaded == {f"{prefix}.gate_up_proj.weight", f"{prefix}.down_proj.weight"}
    packed_pipeline.transformer.validate_loaded_weights.assert_called_once_with(loaded)


@torch.no_grad()
def test_packed_ffn_matches_unfused_forward(packed_pipeline):
    prefix = "transformer.gen_layers.0.mlp"
    reference = model.Cosmos3GatedMLP(hidden_size=2, intermediate_size=3, prefix=prefix).float()
    packed = packed_pipeline.transformer.gen_layers[0].mlp.float()
    # Distinct, signed weights make applying SiLU to the wrong half observable.
    gate = torch.tensor([[1.0, -0.5], [-0.25, 0.75], [0.5, 1.0]], dtype=torch.float32)
    up = torch.tensor([[-0.5, 1.0], [1.5, -0.25], [0.25, 0.5]], dtype=torch.float32)
    down = torch.tensor([[1.0, -0.5, 0.25], [-0.25, 0.75, 1.0]], dtype=torch.float32)
    reference.gate_proj.weight.copy_(gate)
    reference.up_proj.weight.copy_(up)
    reference.down_proj.weight.copy_(down)
    ckpt = "transformer.model.layers.0.mlp_moe_gen"
    packed_pipeline.load_weights(
        [(f"{ckpt}.gate_proj.weight", gate), (f"{ckpt}.up_proj.weight", up), (f"{ckpt}.down_proj.weight", down)]
    )

    x = torch.tensor([[[1.0, -2.0], [-1.5, 0.0], [0.25, 0.75]]], dtype=torch.float32)
    torch.testing.assert_close(packed(x), reference(x), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("part,other", [("gate_proj", "up_proj"), ("up_proj", "gate_proj")])
def test_load_packed_ffn_rejects_missing_shard(packed_pipeline, part, other):
    prefix = "transformer.gen_layers.0.mlp"
    with pytest.raises(ValueError, match=rf"Missing FFN shards:.*{other}"):
        packed_pipeline.load_weights([(f"{prefix}.{part}.weight", torch.ones(3, 2))])
    packed_pipeline.transformer.post_load_weights.assert_not_called()


@pytest.mark.parametrize("part", ["gate_proj", "up_proj"])
def test_load_packed_ffn_rejects_duplicate_shard_across_namespaces(packed_pipeline, part):
    weight = torch.ones(3, 2)
    with pytest.raises(ValueError, match=rf"Duplicate FFN shard:.*{part}"):
        packed_pipeline.load_weights(
            [
                (f"transformer.model.layers.0.mlp_moe_gen.{part}.weight", weight),
                (f"transformer.gen_layers.0.mlp.{part}.weight", weight),
            ]
        )
    packed_pipeline.transformer.post_load_weights.assert_not_called()


@pytest.mark.parametrize(
    "is_npu,tp,quantized,cls,expected",
    [
        (True, 1, False, model.Cosmos3GatedMLP, model.Cosmos3NPUFusedGatedMLP),
        (False, 1, False, model.Cosmos3GatedMLP, model.Cosmos3GatedMLP),
        (True, 2, False, model.Cosmos3GatedMLP, model.Cosmos3GatedMLP),
        (True, 1, True, model.Cosmos3GatedMLP, model.Cosmos3GatedMLP),
        (True, 1, False, Cosmos3Relu2MLP, Cosmos3Relu2MLP),
    ],
    ids=["eligible", "non-npu", "tp2", "quantized", "edge-relu2"],
)
def test_packed_ffn_dispatch(monkeypatch, is_npu, tp, quantized, cls, expected):
    monkeypatch.setattr(model.current_omni_platform, "is_npu", lambda: is_npu)
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: tp)
    quant_config = object() if quantized else None
    kwargs = dict(hidden_size=2, intermediate_size=3, prefix="mlp", quant_config=quant_config)
    with patch.object(expected, "__init__", autospec=True, return_value=None) as init:
        mlp = model._make_mlp(cls, **kwargs)
    assert type(mlp) is expected
    if expected is cls:
        init.assert_called_once_with(mlp, **kwargs)

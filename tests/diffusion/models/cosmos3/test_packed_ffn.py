# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from unittest.mock import Mock, patch

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3 as model
from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline
from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import Cosmos3Relu2MLP
from vllm_omni.lora.manager import LoRAManager
from vllm_omni.lora.request import LoRARequest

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


@pytest.fixture
@torch.no_grad()
def matched_ffns(packed_pipeline):
    prefix = "transformer.gen_layers.0.mlp"
    reference = model.Cosmos3GatedMLP(hidden_size=2, intermediate_size=3, prefix=prefix).float()
    packed = packed_pipeline.transformer.gen_layers[0].mlp.float()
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
    return reference, packed, x


def test_packed_ffn_matches_unfused_forward(matched_ffns):
    reference, packed, x = matched_ffns
    torch.testing.assert_close(packed(x), reference(x), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "targets", [("gate_proj",), ("up_proj",), ("gate_proj", "up_proj")], ids=["gate", "up", "both"]
)
@torch.no_grad()
def test_packed_ffn_preserves_runtime_lora_delta(matched_ffns, tmp_path, targets, monkeypatch):
    monkeypatch.setattr("vllm.lora.lora_model.PIN_MEMORY", False)
    reference, packed, x = matched_ffns
    factors = {
        "gate_proj": ([[1.0, -0.5]], [[0.25], [1.0], [-0.5]]),
        "up_proj": ([[-0.25, 1.0]], [[1.0], [-0.5], [0.75]]),
    }
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": 1, "target_modules": targets}))
    weights = {
        f"base_model.model.transformer.mlp.{name}.lora_{factor}.weight": torch.tensor(data, dtype=torch.float32)
        for name in targets
        for factor, data in zip(("A", "B"), factors[name])
    }
    save_file(weights, tmp_path / "adapter_model.safetensors")
    request = LoRARequest(lora_name="ffn", lora_int_id=1, lora_path=str(tmp_path))

    def adapter_delta(mlp):
        pipe = nn.Module()
        pipe.transformer = nn.Module()
        pipe.transformer.mlp = mlp
        manager = LoRAManager(pipe, device=torch.device("cpu"), dtype=torch.float32)
        base = mlp(x)
        manager.set_active_adapter(request)
        delta = mlp(x) - base
        manager.set_active_adapter(None)
        torch.testing.assert_close(mlp(x), base, rtol=1e-5, atol=1e-6)
        return delta

    expected = adapter_delta(reference)
    assert not torch.allclose(expected, torch.zeros_like(expected))
    torch.testing.assert_close(adapter_delta(packed), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("part,other", [("gate_proj", "up_proj"), ("up_proj", "gate_proj")])
def test_load_packed_ffn_rejects_missing_shard(packed_pipeline, part, other):
    prefix = "transformer.gen_layers.0.mlp"
    with pytest.raises(ValueError, match=rf"Missing FFN shards:.*{other}"):
        packed_pipeline.load_weights([(f"{prefix}.{part}.weight", torch.ones(3, 2))])
    packed_pipeline.transformer.post_load_weights.assert_not_called()


@pytest.mark.parametrize(
    "prefix",
    ["transformer.gen_layers.0.mlp", "transformer.model.layers.0.mlp_moe_gen", "transformer.model.layers.0.mlp"],
)
@pytest.mark.parametrize("position", [None, 0, 1, 2], ids=["alone", "first", "middle", "last"])
def test_load_packed_ffn_rejects_direct_target(packed_pipeline, prefix, position):
    if prefix == "transformer.model.layers.0.mlp":
        transformer = packed_pipeline.transformer
        transformer.language_model = nn.Module()
        transformer.language_model.layers = transformer.gen_layers
        del transformer.gen_layers
    shards = []
    if position is not None:
        shards = [(f"{prefix}.{part}_proj.weight", torch.ones(3, 2)) for part in ("gate", "up")]
    shards.insert(position or 0, (f"{prefix}.gate_up_proj.weight", torch.zeros(6, 2)))
    with pytest.raises(ValueError, match=r"Unexpected packed FFN weight:.*gate_up_proj"):
        packed_pipeline.load_weights(iter(shards))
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

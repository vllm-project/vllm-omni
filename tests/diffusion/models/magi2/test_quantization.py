# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.distributed import parallel_state
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod

from tests.diffusion.models.magi2.test_native_preview import _initialize_tiny_model, _tiny_config
from vllm_omni.config.omni_config import _DiffusionConfigProjection
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.magi2 import pipeline_magi2
from vllm_omni.diffusion.models.magi2.common_layers import ModalityDispatcher
from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2PreviewTransformer
from vllm_omni.diffusion.models.magi2.projections import Magi2ModalityLinear

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.fixture(autouse=True)
def _tp1(monkeypatch):
    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0))


class _StandardBF16:
    online_quantization_config = None

    def get_name(self):
        return "test-bf16"

    def get_quant_method(self, layer, prefix):
        return UnquantizedLinearMethod()


def _model(standard: bool) -> Magi2PreviewTransformer:
    config = _tiny_config(torch.bfloat16, num_layers=2)
    config = replace(config, multimodal_layers=(0,), moe=replace(config.moe, layers=(1,)))
    return Magi2PreviewTransformer(config, quant_config=_StandardBF16() if standard else None)


@torch.no_grad()
def test_bf16_projection_parity():
    gen = torch.Generator().manual_seed(42)
    native, standard = _model(False), _model(True)
    _initialize_tiny_model(native, seed=42)
    loaded = standard.load_weights(native.state_dict().items())
    standard.validate_loaded_weights(loaded)
    for name, projection in standard.named_modules():
        if ".linears." in name or not isinstance(projection, (ReplicatedLinear, Magi2ModalityLinear)):
            continue
        original = native.get_submodule(name)
        children = [projection] if isinstance(projection, ReplicatedLinear) else projection.linears
        assert len(children) == original.num_experts
        assert "shared" not in name and "moe_mlp" not in name
        restored = torch.cat([part.weight for part in children])
        torch.testing.assert_close(restored, original.weight, rtol=0, atol=0)
        for mapping in ([2, 0, 1, 2, 1], [2, 0], []):
            dispatcher = ModalityDispatcher(torch.tensor(mapping, dtype=torch.long), 3)
            x = dispatcher.permute(torch.randn(len(mapping), original.in_features, dtype=torch.bfloat16, generator=gen))
            y = projection(x) if isinstance(projection, ReplicatedLinear) else projection(x, dispatcher)
            torch.testing.assert_close(y, original(x, dispatcher), rtol=0, atol=0)


@torch.no_grad()
def test_strict_projection_keys():
    model = _model(True)
    name = "block.layers.0.attention.linear_qkv.weight"
    weight = torch.zeros(144, 16, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="duplicate"):
        model.load_weights([(name, weight), (f"transformer.{name}", weight)])
    with pytest.raises(ValueError, match="unexpected"):
        model.load_weights([(name.replace(".weight", ".linears.0.weight"), weight)])
    with pytest.raises(ValueError, match="shape"):
        model.load_weights([(name, weight[:-1])])
    with pytest.raises(ValueError, match="missing"):
        model.load_weights([(name, weight)])


@torch.no_grad()
def test_direct_loader_and_generated_scale(monkeypatch):
    model = _model(True)
    path = "block.layers.1.attention.linear_qkv"
    layer = model.get_submodule(path)
    original_loader = layer.weight.weight_loader

    def loader(param, rows):
        assert rows.shape == (48, 16)
        original_loader(param, rows)
        layer.register_parameter("weight_scale", torch.nn.Parameter(torch.ones(1), requires_grad=False))

    monkeypatch.setattr(layer.weight, "weight_loader", loader)
    loaded = model.load_weights((f"transformer.{k}", v) for k, v in _model(False).state_dict().items())
    assert {f"{path}.weight", f"{path}.weight_scale"} <= loaded
    model.validate_loaded_weights(loaded)
    with pytest.raises(ValueError, match="shape"):
        model.load_weights([(f"{path}.weight", torch.zeros(47, 16))])


def test_preview_projection_inventory():
    from vllm_omni.diffusion.models.magi2.configuration_magi2 import MAGI2_PREVIEW_CONFIG

    with torch.device("meta"):
        model = Magi2PreviewTransformer(MAGI2_PREVIEW_CONFIG, quant_config=_StandardBF16())
    for i, layer in enumerate(model.block.layers):
        modal = i in (0, 1, 38, 39)
        expected = {"attention.linear_g", "attention.linear_proj", "attention.linear_qkv"}
        expected.update({"mlp.up_gate_proj", "mlp.down_proj"} if modal else {"mlp.split_linear", "mlp.merge_linear"})
        kind = Magi2ModalityLinear if modal else ReplicatedLinear
        assert {name for name, op in layer.named_modules() if isinstance(op, kind)} == expected
        assert sum(isinstance(op, ReplicatedLinear) for op in layer.modules()) == (15 if modal else 5)


@pytest.mark.parametrize("cls", [_DiffusionConfigProjection, OmniDiffusionConfig])
@pytest.mark.parametrize("expected", [None, "int8", "mxfp8"])
def test_transformer_config(monkeypatch, cls, expected):
    monkeypatch.setattr(pipeline_magi2, "current_omni_platform", SimpleNamespace(is_npu=lambda: True))
    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda: expected == "mxfp8")
    spec = {"method": "online", "linear": {"weight": "mxfp8"}} if expected == "mxfp8" else {"method": expected}
    config = cls(model_class_name="Magi2Pipeline", quantization_config={"transformer": spec} if expected else None)
    linear = pipeline_magi2._resolve_linear_quant_config(config)
    assert (linear.get_name() if linear else None) == expected


@pytest.mark.parametrize("cls", [_DiffusionConfigProjection, OmniDiffusionConfig])
def test_disabled_transformer_quantization(cls):
    config = cls(model_class_name="Magi2Pipeline", quantization_config={"transformer": None})
    assert pipeline_magi2._resolve_linear_quant_config(config) is None


@pytest.mark.parametrize("quantization", [None, {"transformer": None}])
def test_bf16_layerwise_load_starts_on_cpu(monkeypatch, quantization):
    from vllm.config.load import LoadConfig

    from vllm_omni.diffusion.model_loader import diffusers_loader

    config = OmniDiffusionConfig(
        model_class_name="Magi2Pipeline", enable_layerwise_offload=True, quantization_config=quantization
    )
    loader = diffusers_loader.DiffusersPipelineLoader(LoadConfig(), config)

    def check_device(*args, **kwargs):
        assert torch.empty(0).device.type == "cpu"
        raise RuntimeError("stopped before MAGI-2 initialization")

    monkeypatch.setattr(diffusers_loader, "initialize_model", check_device)
    with pytest.raises(RuntimeError, match="stopped before MAGI-2 initialization"):
        loader.load_model(load_device="cpu", device=torch.device("cuda:0"))


def test_mxfp8_requires_a5(monkeypatch):
    monkeypatch.setattr(pipeline_magi2, "current_omni_platform", SimpleNamespace(is_npu=lambda: True))
    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda: False)
    spec = {"method": "online", "linear": {"weight": "mxfp8"}}
    with pytest.raises(ValueError, match="Ascend 950"):
        pipeline_magi2._resolve_linear_quant_config(SimpleNamespace(quantization_config={"transformer": spec}))


@pytest.mark.parametrize(
    "config, error",
    [
        ({"text_encoder": {"method": "mxfp8"}}, ValueError),
        ({"transformer": {"method": "online", "moe": {"weight": "mxfp8"}}}, NotImplementedError),
        ({"transformer": {"method": "mxfp8"}}, NotImplementedError),
        (
            {"transformer": {"method": "online", "linear": {"weight": "mxfp8"}, "moe": {"weight": "mxfp8"}}},
            NotImplementedError,
        ),
        ({"transformer": {"method": "int8", "is_checkpoint_int8_serialized": True}}, ValueError),
        ({"transformer": {"method": "mxfp8", "is_checkpoint_mxfp8_serialized": True}}, ValueError),
        ({"transformer": {"method": "online", "linear": {"weight": "mxfp8"}, "ignore": ["x"]}}, ValueError),
        ({"transformer": {"method": "online", "linear": {"weight": "mxfp8", "activation": None}}}, ValueError),
    ],
)
def test_invalid_scope(config, error):
    with pytest.raises(error):
        pipeline_magi2._resolve_linear_quant_config(SimpleNamespace(quantization_config=config))

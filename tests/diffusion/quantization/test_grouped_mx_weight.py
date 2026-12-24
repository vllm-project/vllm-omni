# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU coverage for grouped MX configuration and serialized local shards."""

import sys
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

from vllm_omni.platforms.npu.quant import mx_weight
from vllm_omni.platforms.npu.quant.mx_weight import GroupedMXWeightSpec
from vllm_omni.quantization import mxfp4_config, mxfp8_config
from vllm_omni.quantization.factory import build_quant_config, resolve_quant_config_from_disk

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class GroupedLayer(torch.nn.Module):
    def create_grouped_quant_method(self, prefix, spec):
        self.prefix = prefix
        self.spec = spec
        return Mock(spec=QuantizeMethodBase)


@pytest.fixture
def platform(monkeypatch):
    fake = Mock()
    fake.is_npu.return_value = True
    for module in (mxfp4_config, mxfp8_config):
        monkeypatch.setattr(module, "current_omni_platform", fake)
    return fake


@pytest.mark.parametrize(
    "method,weight,activation",
    [("mxfp4", "mxfp4", "fp4"), ("w4a8_mxfp4", "mxfp4", "fp8"), ("mxfp8", "mxfp8", "fp8")],
)
def test_grouped_method_dispatch(platform, method, weight, activation):
    config = build_quant_config({"transformer": {"method": method, "ignored_layers": ["transformer.skip"]}})
    layer = GroupedLayer()
    assert config.get_quant_method(layer, "vae.proj") is None
    assert config.get_quant_method(layer, "transformer.skip") is None
    assert not hasattr(layer, "spec")
    assert isinstance(config.get_quant_method(layer, "transformer.proj"), QuantizeMethodBase)
    assert layer.prefix == "transformer.proj"
    assert layer.spec == GroupedMXWeightSpec(weight, act_quant=activation)
    assert config.get_quant_method(torch.nn.LayerNorm(4), "transformer.norm") is None
    platform.is_npu.return_value = False
    with pytest.raises(NotImplementedError, match="Ascend NPU"):
        config.get_quant_method(layer, "transformer.proj")


def test_grouped_layer_owns_precision_support(platform):
    class W4A8Only(GroupedLayer):
        def create_grouped_quant_method(self, prefix, spec):
            if (spec.method, spec.act_quant) != ("mxfp4", "fp8"):
                raise NotImplementedError(f"{prefix} only supports W4A8")
            return super().create_grouped_quant_method(prefix, spec)

    layer = W4A8Only()
    for method in ("mxfp4", "mxfp8"):
        with pytest.raises(NotImplementedError, match="proj only supports W4A8"):
            build_quant_config(method).get_quant_method(layer, "proj")
    assert isinstance(build_quant_config("w4a8_mxfp4").get_quant_method(layer, "proj"), QuantizeMethodBase)


def test_grouped_w4a4_keeps_existing_linear_dispatch(platform):
    layer = Mock(spec=LinearBase)
    layer.create_grouped_quant_method = Mock()
    config = build_quant_config("mxfp4", w4a8_fallback_layers=["proj"])
    method = config.get_quant_method(layer, "proj")
    assert isinstance(method, mxfp4_config.NPUMxfp4OnlineLinearMethod)
    assert method.is_w4a8_fallback_layer
    layer.create_grouped_quant_method.assert_not_called()


def test_grouped_mxfp8_keeps_existing_expert_dispatch(platform):
    config = build_quant_config("mxfp8", is_checkpoint_mxfp8_serialized=True)
    with pytest.raises(NotImplementedError, match="online"):
        config.get_quant_method(GroupedLayer(), "group")
    experts = Mock(spec=["create_expert_quant_method"])
    config.get_quant_method(experts, "experts")
    experts.create_expert_quant_method.assert_called_once_with("mxfp8", "experts", offline=True)


@pytest.mark.parametrize(
    "disk_method,active_method,activation",
    [("w4a8_mxfp4", "w4a8_mxfp4", "fp8"), ("mxfp4", "w4a8_mxfp4", "fp8"), ("mxfp4", "mxfp4", "fp4")],
)
def test_grouped_serialized_policy_and_scale_alg(platform, disk_method, active_method, activation):
    disk = {"quant_method": disk_method, "is_checkpoint_mxfp4_serialized": True, "ignored_layers": ["skip"]}
    active = build_quant_config(active_method, mxfp4_scale_alg=2)
    resolved = resolve_quant_config_from_disk(active, disk)
    assert resolved.get_name() == "mxfp4"
    assert resolved.act_quant == activation
    layer = GroupedLayer()
    assert resolved.get_quant_method(layer, "skip") is None
    resolved.get_quant_method(layer, "group")
    assert layer.spec == GroupedMXWeightSpec("mxfp4", offline=True, scale_alg=2, act_quant=activation)
    assert "act_quant" not in disk


@pytest.mark.parametrize("scale_alg", [0, 2])
def test_grouped_mxfp4_passes_scale_policy_to_kernel(platform, monkeypatch, scale_alg):
    npu = Mock(spec=["float4_e2m1fn_x2", "npu_dynamic_mx_quant"])
    npu.npu_dynamic_mx_quant.return_value = (
        torch.empty(6, 32, dtype=torch.uint8),
        torch.empty(6, 1, 2, dtype=torch.uint8),
    )
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    monkeypatch.setattr(mx_weight, "is_a5", lambda device: True)
    layer = GroupedLayer()
    build_quant_config("mxfp4", mxfp4_scale_alg=scale_alg).get_quant_method(layer, "proj")
    layer.spec.prepare(torch.zeros(2, 3, 64, dtype=torch.bfloat16))

    npu.npu_dynamic_mx_quant.assert_called_once()
    call = npu.npu_dynamic_mx_quant.call_args
    assert call.args[0].shape == (6, 64)
    assert call.kwargs["scale_alg"] == scale_alg
    if scale_alg == 2:
        assert call.kwargs["dst_type_max"] == 7.25
    else:
        assert "dst_type_max" not in call.kwargs


def test_grouped_preset_auto_detection_and_conflicts(platform):
    disk = {"quant_method": "w4a8_mxfp4", "act_quant": "fp8", "is_checkpoint_mxfp4_serialized": True}
    config = resolve_quant_config_from_disk(None, disk)
    assert config.is_checkpoint_mxfp4_serialized
    assert config.act_quant == "fp8"
    with pytest.raises(ValueError, match="act_quant"):
        resolve_quant_config_from_disk(build_quant_config("mxfp4"), disk)
    with pytest.raises(ValueError, match="quant_method"):
        resolve_quant_config_from_disk(build_quant_config("mxfp8"), disk)
    with pytest.raises(NotImplementedError, match="grouped layer"):
        config.get_quant_method(Mock(spec=LinearBase), "proj")


def test_explicit_grouped_policy_round_trip(platform):
    cfg = mxfp4_config.DiffusionMXFP4Config.from_config({"act_quant": "fp8"})
    assert resolve_quant_config_from_disk(cfg, "w4a8_mxfp4") is cfg
    assert build_quant_config("mxfp4").act_quant == "fp4"
    with pytest.raises(ValueError, match="act_quant"):
        resolve_quant_config_from_disk(cfg, {"quant_method": "w4a8_mxfp4", "act_quant": "fp4"})
    with pytest.raises(ValueError, match="act_quant"):
        build_quant_config("mxfp4", act_quant="other")


@pytest.mark.parametrize(
    "option",
    [
        {"act_quant": "fp4"},
        {"mxfp4_recipe": "mxfp4_c7"},
        {"w4a8_fallback_steps": [1]},
        {"w4a8_fallback_layers": ["proj"]},
        {"is_checkpoint_mxfp4_serialized": True, "require_smooth_scale": True},
    ],
)
def test_grouped_rejects_conflicting_options(option):
    with pytest.raises(ValueError, match="act_quant|W4A8"):
        build_quant_config("w4a8_mxfp4", **option)


@pytest.mark.parametrize(
    "option",
    [
        {"mxfp4_recipe": "mxfp4_c7"},
        {"w4a8_fallback_steps": [1]},
        {"w4a8_fallback_layers": ["proj"]},
        {"is_checkpoint_mxfp4_serialized": True, "require_smooth_scale": True},
    ],
)
def test_grouped_w4a4_rejects_unsupported_recipes_before_dispatch(platform, option):
    config = build_quant_config("mxfp4", **option)
    layer = GroupedLayer()
    with pytest.raises(NotImplementedError, match="Grouped W4A4"):
        config.get_quant_method(layer, "proj")
    assert not hasattr(layer, "spec")


@pytest.mark.parametrize("shape", [(16, 128), (3, 16, 128)])
@pytest.mark.parametrize("activation", ["fp4", "fp8"])
def test_offline_grouped_shard_is_byte_preserving(shape, activation):
    spec = GroupedMXWeightSpec("mxfp4", offline=True, act_quant=activation)
    packed, scales = spec.storage_shapes(shape)
    assert packed == (*shape[:-1], 64)
    assert scales == (*shape[:-1], 4)
    weight = torch.randint(256, packed, dtype=torch.uint8)
    scale = torch.randint(256, scales, dtype=torch.uint8)
    for axis in (-2, -1):
        parts = [spec.prepare(w, s) for w, s in zip(weight.chunk(2, axis), scale.chunk(2, axis))]
        assert torch.equal(torch.cat([w for w, _ in parts], axis), weight)
        assert torch.equal(torch.cat([s for _, s in parts], axis), scale)
    w, s = spec.prepare(weight, scale)
    assert w.data_ptr() == weight.data_ptr()
    assert s.data_ptr() == scale.data_ptr()


def test_invalid_weight_contracts():
    with pytest.raises(ValueError, match="activation"):
        GroupedMXWeightSpec("mxfp4", act_quant="other")
    spec = GroupedMXWeightSpec("mxfp4", offline=True)
    packed = torch.zeros(2, 8, 32, dtype=torch.uint8)
    scale = torch.zeros(2, 8, 2, dtype=torch.uint8)
    with pytest.raises(ValueError, match="uint8"):
        spec.prepare(packed)
    with pytest.raises(ValueError, match="uint8"):
        spec.prepare(packed.float(), scale)
    with pytest.raises(ValueError, match="uint8"):
        spec.prepare(packed, scale.float())
    with pytest.raises(ValueError, match="shape"):
        spec.prepare(packed, scale.transpose(0, 1))
    with pytest.raises(ValueError, match="divisible"):
        spec.prepare(packed[..., :16], scale[..., :1])
    online = GroupedMXWeightSpec("mxfp8")
    with pytest.raises(ValueError, match="BF16"):
        online.prepare(packed, scale)
    with pytest.raises(ValueError, match="NPU tensor"):
        online.prepare(torch.zeros(8, 64, dtype=torch.bfloat16))


@pytest.mark.parametrize("shape", [(64,), (2, 0, 64), (4, 96), (2, 3, 4, 64)])
def test_invalid_logical_shards(shape):
    with pytest.raises(ValueError, match="divisible by 64"):
        GroupedMXWeightSpec("mxfp8").storage_shapes(shape)

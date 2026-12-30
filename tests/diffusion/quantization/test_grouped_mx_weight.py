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


@pytest.mark.parametrize("method,activation", [("mxfp4", "fp4"), ("mxfp8", "fp8")])
def test_grouped_method_dispatch(platform, method, activation):
    config = build_quant_config({"transformer": {"method": method, "ignored_layers": ["transformer.skip"]}})
    layer = GroupedLayer()
    assert config.get_quant_method(layer, "vae.proj") is None
    assert config.get_quant_method(layer, "transformer.skip") is None
    assert not hasattr(layer, "spec")
    assert isinstance(config.get_quant_method(layer, "transformer.proj"), QuantizeMethodBase)
    assert layer.prefix == "transformer.proj"
    assert layer.spec == GroupedMXWeightSpec(method)
    assert layer.spec.act_quant == activation
    assert config.get_quant_method(torch.nn.LayerNorm(4), "transformer.norm") is None
    platform.is_npu.return_value = False
    with pytest.raises(NotImplementedError, match="Ascend NPU"):
        config.get_quant_method(layer, "transformer.proj")


def test_grouped_layer_owns_precision_support(platform):
    class W4Only(GroupedLayer):
        def create_grouped_quant_method(self, prefix, spec):
            if spec.method != "mxfp4":
                raise NotImplementedError(f"{prefix} only supports W4A4")
            return super().create_grouped_quant_method(prefix, spec)

    layer = W4Only()
    with pytest.raises(NotImplementedError, match="proj only supports W4A4"):
        build_quant_config("mxfp8").get_quant_method(layer, "proj")
    assert isinstance(build_quant_config("mxfp4").get_quant_method(layer, "proj"), QuantizeMethodBase)


def test_grouped_w4a4_keeps_existing_linear_dispatch(platform):
    layer = Mock(spec=LinearBase)
    layer.create_grouped_quant_method = Mock()
    config = build_quant_config("mxfp4", w4a8_fallback_layers=["proj"])
    method = config.get_quant_method(layer, "proj")
    assert isinstance(method, mxfp4_config.NPUMxfp4OnlineLinearMethod)
    assert method.is_w4a8_fallback_layer
    layer.create_grouped_quant_method.assert_not_called()
    group = GroupedLayer()
    config.get_quant_method(group, "experts")
    assert group.spec == GroupedMXWeightSpec("mxfp4")


def test_matching_mxfp4_checkpoint_preserves_online_policy(platform):
    config = build_quant_config("mxfp4", ignored_layers=["skip"], w4a8_fallback_layers=["proj"])
    resolved = resolve_quant_config_from_disk(config, {"quant_method": "mxfp4"})
    assert resolved is config
    layer = GroupedLayer()
    resolved.get_quant_method(layer, "group")
    assert layer.spec.act_quant == "fp4"


@pytest.mark.parametrize("activation", ["fp4", "fp8"])
def test_mxfp4_has_no_activation_override(activation):
    with pytest.raises(TypeError, match="act_quant"):
        build_quant_config("mxfp4", act_quant=activation)


@pytest.mark.parametrize("auto", [False, True])
def test_grouped_serialized_mxfp4_rejects_fp8_activation_before_dispatch(auto):
    disk = {"quant_method": "mxfp4", "is_checkpoint_mxfp4_serialized": True, "act_quant": "fp8"}
    active = None if auto else build_quant_config("mxfp4")
    with pytest.raises(TypeError, match="act_quant"):
        resolve_quant_config_from_disk(active, disk)


def test_grouped_mxfp8_keeps_existing_expert_dispatch(platform):
    config = build_quant_config("mxfp8", is_checkpoint_mxfp8_serialized=True)
    experts = Mock(spec=["create_expert_quant_method"])
    config.get_quant_method(experts, "experts")
    experts.create_expert_quant_method.assert_called_once_with("mxfp8", "experts", offline=True)


@pytest.mark.parametrize("method,alg", [("mxfp4", 0), ("mxfp4", 2), ("mxfp8", 0)])
@pytest.mark.parametrize("auto", [False, True])
def test_grouped_serialized_config(platform, method, alg, auto):
    disk = {"quant_method": method, f"is_checkpoint_{method}_serialized": True, "ignored_layers": ["skip"]}
    options = {"mxfp4_scale_alg": alg} if method == "mxfp4" else {}
    disk.update(options)
    active = None if auto else build_quant_config(method, **options)
    resolved = resolve_quant_config_from_disk(active, disk)
    layer = GroupedLayer()
    assert resolved.get_quant_method(layer, "skip") is None
    resolved.get_quant_method(layer, "group")
    assert layer.spec == GroupedMXWeightSpec(method, offline=True, scale_alg=alg)
    assert layer.spec.act_quant == ("fp4" if method == "mxfp4" else "fp8")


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


def test_grouped_rejects_mixed_precision():
    with pytest.raises(ValueError, match="Unknown quantization method"):
        build_quant_config("w4a8_mxfp4")
    with pytest.raises(ValueError, match="quant_method"):
        resolve_quant_config_from_disk(build_quant_config("mxfp4"), {"quant_method": "mxfp8"})


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_grouped_online_mxfp8_uses_expert_quantizer(monkeypatch, dtype):
    fake = Mock()
    data = torch.arange(6 * 64).reshape(6, 64).to(torch.float8_e4m3fn)
    scales = torch.arange(12, dtype=torch.uint8).reshape(6, 2)
    fake.quantize_expert_weight.return_value = (data, scales)
    monkeypatch.setitem(sys.modules, "vllm_omni.platforms.npu.layers.moe.expert_weight_quantization", fake)
    monkeypatch.setattr(mx_weight, "is_a5", lambda device: True)
    x = torch.randn(2, 64, 3, dtype=dtype).transpose(1, 2)
    weight, scale = GroupedMXWeightSpec("mxfp8").prepare(x)
    fake.quantize_expert_weight.assert_called_once()
    flat, method = fake.quantize_expert_weight.call_args.args
    assert method == "mxfp8" and flat.is_contiguous()
    torch.testing.assert_close(flat, x.reshape(6, 64))
    assert torch.equal(weight.view(torch.uint8), data.view(torch.uint8).reshape(2, 3, 64))
    assert torch.equal(scale, scales.reshape(2, 3, 2))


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
@pytest.mark.parametrize("method,cols,dtype", [("mxfp4", 64, torch.uint8), ("mxfp8", 128, torch.float8_e4m3fn)])
def test_offline_grouped_shard_is_byte_preserving(shape, method, cols, dtype):
    spec = GroupedMXWeightSpec(method, offline=True)
    packed, scales = spec.storage_shapes(shape)
    assert packed == (*shape[:-1], cols)
    assert scales == (*shape[:-1], 4)
    weight = torch.randint(256, packed, dtype=torch.uint8).view(dtype)
    scale = torch.randint(256, scales, dtype=torch.uint8)
    for axis in (-2, -1):
        parts = [spec.prepare(w, s) for w, s in zip(weight.chunk(2, axis), scale.chunk(2, axis))]
        assert torch.equal(torch.cat([w.view(torch.uint8) for w, _ in parts], axis), weight.view(torch.uint8))
        assert torch.equal(torch.cat([s for _, s in parts], axis), scale)
    w, s = spec.prepare(weight, scale)
    assert w.data_ptr() == weight.data_ptr()
    assert s.data_ptr() == scale.data_ptr()


@pytest.mark.parametrize("method", ["mxfp4", "mxfp8"])
def test_invalid_weight_contracts(method):
    spec = GroupedMXWeightSpec(method, offline=True)
    packed = torch.zeros(2, 8, 64 // spec.pack_factor, dtype=spec.weight_dtype)
    scale = torch.zeros(2, 8, 2, dtype=torch.uint8)
    with pytest.raises(ValueError, match="uint8"):
        spec.prepare(packed)
    with pytest.raises(ValueError, match="weights require"):
        spec.prepare(packed.float(), scale)
    with pytest.raises(ValueError, match="uint8"):
        spec.prepare(packed, scale.float())
    with pytest.raises(ValueError, match="shape"):
        spec.prepare(packed, scale.transpose(0, 1))
    with pytest.raises(ValueError, match="shape"):
        spec.prepare(packed, scale.to("meta"))
    with pytest.raises(ValueError, match="divisible"):
        spec.prepare(packed[..., :16], scale[..., :1])
    online = GroupedMXWeightSpec(method)
    with pytest.raises(ValueError, match="BF16"):
        online.prepare(packed, scale)
    with pytest.raises(ValueError, match="NPU tensor"):
        online.prepare(torch.zeros(8, 64, dtype=torch.bfloat16))


def test_invalid_grouped_spec():
    with pytest.raises(ValueError, match="Unsupported grouped"):
        GroupedMXWeightSpec("int8")
    with pytest.raises(ValueError, match="boolean"):
        GroupedMXWeightSpec("mxfp8", offline="false")
    with pytest.raises(ValueError, match="algorithm"):
        GroupedMXWeightSpec("mxfp8", scale_alg=2)


@pytest.mark.parametrize("shape", [(64,), (2, 0, 64), (4, 96), (2, 3, 4, 64)])
def test_invalid_logical_shards(shape):
    with pytest.raises(ValueError, match="divisible by 64"):
        GroupedMXWeightSpec("mxfp8").storage_shapes(shape)

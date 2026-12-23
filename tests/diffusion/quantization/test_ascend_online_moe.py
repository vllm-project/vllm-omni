# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tests.helpers.mark import hardware_marks, hardware_test
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires Ascend NPU"),
]


@hardware_test(res={"npu": "A5"})
@pytest.mark.parametrize("stage", ["ar", "dit"])
@pytest.mark.parametrize(
    ("spec", "method"),
    [
        ({"method": "int8", "quantize_experts": True}, "int8"),
        ({"method": "int8"}, None),
        ({"method": "mxfp8"}, "mxfp8"),
        ({"default": None, "model.experts": {"method": "mxfp8"}}, "mxfp8"),
        ({"default": None, "model.proj": {"method": "mxfp8"}}, None),
    ],
)
def test_stage_expert_selection(monkeypatch, stage, spec, method):
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    from vllm_omni.platforms.npu.layers.moe import mindiesd_moe, online_moe
    from vllm_omni.quantization.factory import build_quant_config

    config = build_quant_config(spec)
    if stage == "ar":
        layer = Mock(spec=RoutedExperts, moe_config=object())
        monkeypatch.setattr(online_moe, "AscendOnlineMoEMethod", lambda mode, moe: mode)
    else:
        layer = Mock(
            spec=mindiesd_moe.MindIESDFusedMoE,
            create_expert_quant_method=mindiesd_moe.MindIESDFusedMoE.create_expert_quant_method,
        )
        monkeypatch.setattr(mindiesd_moe, "MindIESDExpertMethod", lambda mode, prefix, *, offline: mode)

    assert config.get_quant_method(layer, "model.experts") == method


@hardware_test(res={"npu": "A5"})
@pytest.mark.parametrize("stage", ["ar", "dit_ascend", "dit_mindiesd"])
@pytest.mark.parametrize(
    ("weight", "method"),
    [("int8_per_channel_static", "int8"), ("mxfp8", "mxfp8")],
)
def test_online_moe_weight_only_selects_routed_experts(monkeypatch, stage, weight, method):
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    from vllm_omni.platforms.npu.layers.moe import mindiesd_moe, online_moe
    from vllm_omni.platforms.npu.platform import NPUOmniPlatform
    from vllm_omni.quantization.factory import build_quant_config

    prefix = "model.layers.0.mlp.experts"
    ignored = "model.layers.1.mlp.experts"
    spec = {"moe": {"weight": weight}, "ignore": [ignored]}
    model = SimpleNamespace(quantization_config=QuantizationConfigArgs(**spec), hf_config=None)
    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: SimpleNamespace(model_config=model))

    if stage == "ar":
        config = NPUOmniPlatform.prepare_model_quant_config(None, model_config=model)
    else:
        config = build_quant_config(spec)
    if stage == "dit_mindiesd":
        experts = Mock(
            spec=mindiesd_moe.MindIESDFusedMoE,
            create_expert_quant_method=mindiesd_moe.MindIESDFusedMoE.create_expert_quant_method,
        )
        monkeypatch.setattr(mindiesd_moe, "MindIESDExpertMethod", lambda mode, prefix, *, offline: mode)
    else:
        experts = Mock(spec=RoutedExperts, moe_config=object())
        monkeypatch.setattr(online_moe, "AscendOnlineMoEMethod", lambda mode, moe: mode)
    experts_config = NPUOmniPlatform.resolve_expert_quant_config(config, prefix)
    assert experts_config.get_quant_method(experts, prefix) == method
    assert NPUOmniPlatform.resolve_expert_quant_config(config, ignored) is None
    assert set(config.quantized_layers) == {prefix}
    dense_method = config.get_quant_method(Mock(spec=LinearBase), "model.layers.0.mlp.gate_up_proj")
    assert isinstance(dense_method, UnquantizedLinearMethod)


@hardware_test(res={"npu": "A5"})
def test_expert_config_keeps_serialized_quantization_config():
    from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig

    from vllm_omni.platforms.npu.platform import NPUOmniPlatform
    from vllm_omni.quantization.int8_config import DiffusionInt8Config
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    configs = (
        DiffusionInt8Config(is_checkpoint_int8_serialized=True, quantize_experts=True),
        DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=True),
        Mock(spec=AscendModelSlimConfig),
    )
    for config in configs:
        assert NPUOmniPlatform.resolve_expert_quant_config(config, "model.layers.0.mlp.experts") is config


@hardware_test(res={"npu": "A5"})
def test_prebuilt_component_preserves_omni_expert_skip_rules():
    from vllm_omni.platforms.npu.layers.moe.mindiesd_moe import MindIESDFusedMoE
    from vllm_omni.quantization.component_config import ComponentQuantizationConfig
    from vllm_omni.quantization.factory import build_quant_config

    source = build_quant_config({"method": "mxfp8", "ignored_layers": ["dit.mapped.ignore"]})
    component = build_quant_config(ComponentQuantizationConfig({"dit": source}, default_config=None))
    assert component.resolve("dit.block.experts") is source
    runner = Mock(spec=MindIESDFusedMoE)
    assert component.get_quant_method(runner, "dit.mapped.ignore") is None
    runner.create_expert_quant_method.assert_not_called()
    assert component.resolve("vae.block") is None
    assert build_quant_config(component) is component


@hardware_test(res={"npu": "A5"})
def test_global_int8_leaves_routed_experts_unquantized():
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    from vllm_omni.quantization.factory import build_quant_config

    config = build_quant_config("int8")
    assert config.get_quant_method(Mock(spec=RoutedExperts), "model.experts") is None


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param(
            "int8",
            marks=[*hardware_marks(res={"npu": "A2"}), *hardware_marks(res={"npu": "A3"})],
        ),
        pytest.param("mxfp8", marks=hardware_marks(res={"npu": "A5"})),
    ],
)
def test_online_expert_load(mode, monkeypatch):
    """Compare load-time quantization with native packing of independently quantized expert matrices."""
    import torch
    import torch_npu
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    from vllm_omni.platforms.npu.layers.moe.online_moe import AscendOnlineMoEMethod
    from vllm_omni.quantization.factory import build_quant_config

    supported = (AscendDeviceType.A2, AscendDeviceType.A3) if mode == "int8" else (AscendDeviceType.A5,)
    if get_ascend_device_type() not in supported:
        pytest.skip(f"{mode} packing requires {supported}")

    if mode == "int8":
        from vllm_ascend.quantization.methods.w8a8 import w8a8_dynamic as module

        expected_scheme = module.AscendW8A8DynamicFusedMoEMethod
        monkeypatch.setattr(module, "get_mc2_group", lambda: None)
    else:
        from vllm_ascend.quantization.methods.w8a8 import w8a8_mxfp8 as module

        expected_scheme = module.AscendW8A8MXFP8DynamicFusedMoEMethod

    runtime = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=None, dtype=torch.bfloat16, quantization_config=None),
        quant_config=None,
        lora_config=None,
        use_v2_model_runner=False,
        parallel_config=SimpleNamespace(enable_eplb=False),
    )
    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: runtime)
    prefix = "model.experts"
    spec = {"method": mode}
    if mode == "int8":
        spec["quantize_experts"] = True
    config = build_quant_config(spec)
    experts = Mock(spec=RoutedExperts, moe_config=SimpleNamespace(has_bias=False, w13_num_shards=2))
    layer = torch.nn.Module()
    ascend_config = SimpleNamespace(
        enable_fused_mc2=0, eplb_config=SimpleNamespace(dynamic_eplb=False), weight_nz_mode=1
    )
    if mode == "int8":
        monkeypatch.setattr(module, "get_ascend_config", lambda: ascend_config)
    with (
        torch.device("npu"),
        patch.object(module, "get_current_vllm_config", return_value=runtime),
        patch.object(module, "use_cann_megamoe", return_value=False),
        patch("vllm_ascend.utils.get_ascend_config", return_value=ascend_config),
    ):
        method = config.get_quant_method(experts, prefix)
        assert isinstance(method, AscendOnlineMoEMethod)
        scheme = method.quant_method
        assert isinstance(scheme, expected_scheme)
        layer.quant_method = method
        method.create_weights(layer, 2, 128, 64, torch.bfloat16, weight_loader=default_weight_loader)
        reference = torch.nn.Module()
        for name in ("w13_weight", "w2_weight"):
            param = getattr(layer, name)
            source = torch.randn(param.shape, dtype=torch.bfloat16)
            param.weight_loader(param, source)
            if mode == "mxfp8":
                weight, scale = torch_npu.npu_dynamic_mx_quant(source, dst_type=torch.float8_e4m3fn)
                scale = scale.view(torch.uint8).flatten(2)
            else:
                weight, scale = torch_npu.npu_dynamic_quant(source.reshape(-1, source.shape[-1]))
                weight = weight.reshape_as(source)
                scale = scale.reshape(*source.shape[:2], 1).to(source.dtype)
                reference.register_parameter(name + "_offset", torch.nn.Parameter(torch.zeros_like(scale), False))
            reference.register_parameter(name, torch.nn.Parameter(weight, False))
            reference.register_parameter(name + "_scale", torch.nn.Parameter(scale, False))
        scheme.process_weights_after_loading(reference)
        assert layer._already_called_process_weights_after_loading
        with patch("vllm_omni.platforms.npu.layers.moe.online_moe.quantize_expert_weight") as quantize:
            method.process_weights_after_loading(layer)
            quantize.assert_not_called()
        if mode == "int8":
            torch.testing.assert_close(layer.w13_weight_scale_fp32, reference.w13_weight_scale_fp32)
        for name, expected in reference.named_parameters():
            actual = getattr(layer, name)
            assert actual.dtype == expected.dtype
            assert torch.equal(
                actual.cpu().contiguous().view(torch.uint8), expected.cpu().contiguous().view(torch.uint8)
            )

        invalid_layer = torch.nn.Module()
        method.create_weights(invalid_layer, 2, 128, 64, torch.bfloat16, weight_loader=default_weight_loader)
        with pytest.raises(ValueError, match="FP16 or BF16 checkpoint shards"):
            invalid_layer.w2_weight.weight_loader(invalid_layer.w2_weight, torch.zeros((1, 1), dtype=torch.int8))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tests.helpers.mark import hardware_marks, hardware_test

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"npu": "A5"})
@pytest.mark.parametrize("stage", ["ar", "dit"])
@pytest.mark.parametrize(
    ("spec", "method"),
    [
        ({"moe": {"weight": "int8_per_channel_static"}}, "int8"),
        ({"moe": {"weight": "mxfp8"}}, "mxfp8"),
        ({"moe": {"weight": "mxfp8"}, "ignore": ["model.experts"]}, None),
        ({"linear": {"weight": "mxfp8"}}, None),
        ({"targets": {"*.experts": {"weight": "mxfp8"}}}, "mxfp8"),
        ({"targets": {"*.proj": {"weight": "mxfp8"}}}, None),
    ],
)
def test_stage_expert_selection(monkeypatch, stage, spec, method):
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
    from vllm_ascend.ops.fused_moe import routed_experts

    from vllm_omni.platforms.npu.platform import NPUOmniPlatform
    from vllm_omni.platforms.npu.quant import online_moe

    args = QuantizationConfigArgs(**spec)
    stage_config = None if stage == "ar" else OnlineQuantizationConfig(args)
    model = SimpleNamespace(quantization_config=args, hf_config=None)
    monkeypatch.setattr(online_moe, "get_current_vllm_config", lambda: SimpleNamespace(model_config=model))
    config = NPUOmniPlatform.prepare_model_quant_config(stage_config, model_config=model)
    experts = Mock(spec=online_moe.RoutedExperts, moe_config=Mock())

    with (
        patch.object(online_moe, "AscendOnlineMoEMethod") as quantized,
        patch.object(routed_experts, "AscendUnquantizedFusedMoEMethod") as unquantized,
    ):
        selected = config.get_quant_method(experts, "model.experts")
        if method is None:
            assert selected is unquantized.return_value
            unquantized.assert_called_once_with(experts.moe_config)
        else:
            assert selected is quantized.return_value
            quantized.assert_called_once_with(method, experts.moe_config)
        assert ("model.experts" in config.quantized_layers) == (method is not None)
    linear = Mock()
    with patch.object(OnlineQuantizationConfig, "get_quant_method") as upstream:
        assert config.get_quant_method(linear, "model.proj") is upstream.return_value
        upstream.assert_called_once_with(linear, "model.proj")


@hardware_test(res={"npu": "A5"})
def test_global_int8_leaves_routed_experts_unquantized():
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    from vllm_omni.quantization.factory import build_quant_config

    config = build_quant_config("int8")
    assert config.get_quant_method(Mock(spec=RoutedExperts), "model.experts") is None


@pytest.mark.parametrize(
    ("mode", "weight_spec"),
    [
        pytest.param(
            "int8",
            "int8_per_channel_static",
            marks=[*hardware_marks(res={"npu": "A2"}), *hardware_marks(res={"npu": "A3"})],
        ),
        pytest.param("mxfp8", "mxfp8", marks=hardware_marks(res={"npu": "A5"})),
    ],
)
def test_online_expert_load(mode, weight_spec, monkeypatch):
    """Compare load-time quantization with native packing of independently quantized expert matrices."""
    import torch
    import torch_npu
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    from vllm_omni.platforms.npu.layers.moe.online_moe import AscendOnlineMoEMethod
    from vllm_omni.platforms.npu.platform import NPUOmniPlatform
    from vllm_omni.platforms.npu.quant import online_moe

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

    args = QuantizationConfigArgs(moe={"weight": weight_spec})
    runtime = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=None, dtype=torch.bfloat16, quantization_config=args),
        quant_config=None,
        use_v2_model_runner=False,
        parallel_config=SimpleNamespace(enable_eplb=False),
    )
    monkeypatch.setattr(online_moe, "get_current_vllm_config", lambda: runtime)
    prefix = "model.experts"
    config = NPUOmniPlatform.prepare_model_quant_config(OnlineQuantizationConfig(args))
    experts = Mock(spec=RoutedExperts, moe_config=SimpleNamespace(has_bias=False, w13_num_shards=2))
    layer = torch.nn.Module()
    ascend_config = SimpleNamespace(
        enable_fused_mc2=0, eplb_config=SimpleNamespace(dynamic_eplb=False), weight_nz_mode=1
    )
    with (
        torch.device("npu"),
        patch.object(module, "get_current_vllm_config", return_value=runtime),
        patch.object(module, "use_cann_megamoe", return_value=False),
        patch("vllm_ascend.utils.get_ascend_config", return_value=ascend_config),
        patch.object(module, "get_ascend_config", return_value=ascend_config),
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

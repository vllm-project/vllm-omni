# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A5"})]


@pytest.mark.parametrize("stage", ["ar", "dit"])
@pytest.mark.parametrize(
    ("spec", "method"),
    [
        ({"moe": {"weight": "int8_per_channel_static"}}, "int8"),
        ({"moe": {"weight": "mxfp8"}}, "mxfp8"),
        ({"moe": {"weight": "mxfp8"}, "ignore": ["model.experts"]}, None),
        ({"linear": {"weight": "mxfp8"}}, None),
    ],
)
def test_stage_expert_selection(monkeypatch, stage, spec, method):
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig

    from vllm_omni.quantization import hunyuan_image3_moe

    args = QuantizationConfigArgs(**spec)
    stage_config = None if stage == "ar" else OnlineQuantizationConfig(args)
    model = SimpleNamespace(quantization_config=args, hf_config=None)
    monkeypatch.setattr(hunyuan_image3_moe.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(hunyuan_image3_moe, "get_current_vllm_config", lambda: SimpleNamespace(model_config=model))
    chosen = hunyuan_image3_moe.hunyuan_expert_quant_config(stage_config, "model.experts")
    assert (chosen.get_name() if chosen else None) == method


@pytest.mark.parametrize("mode", ["mxfp8", "int8"])
def test_online_expert_load_and_reload(mode):
    """Compare two layerwise loads with native packing of independently quantized expert matrices."""
    torch_npu = pytest.importorskip("torch_npu")
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
    )
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm_ascend.quantization.methods.w8a8 import w8a8_dynamic, w8a8_mxfp8
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    from vllm_omni.diffusion.model_loader.weight_reload import prepare_model_for_weight_reload
    from vllm_omni.platforms.npu.layers.online_moe import AscendOnlineMoEMethod

    soc = get_ascend_device_type()
    if mode == "mxfp8" and soc == AscendDeviceType.A5:
        module = w8a8_mxfp8
        cls = module.AscendW8A8MXFP8DynamicFusedMoEMethod
    elif mode == "int8" and soc in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5):
        module = w8a8_dynamic
        cls = module.AscendW8A8DynamicFusedMoEMethod
    else:
        pytest.skip(f"Unsupported device {soc}")
    scheme = cls.__new__(cls)
    scheme.use_expert_weight_list = False
    scheme.group_size = 32
    method = AscendOnlineMoEMethod.__new__(AscendOnlineMoEMethod)
    method.mode = mode
    method.quant_method = scheme
    method.moe = SimpleNamespace(has_bias=False, w13_num_shards=2)
    layer = torch.nn.Module()
    layer.quant_method = method
    with (
        torch.device("npu"),
        patch.object(module, "get_current_vllm_config"),
        patch.object(module, "use_cann_megamoe", return_value=False),
        patch("vllm_ascend.utils.get_ascend_config", return_value=SimpleNamespace(weight_nz_mode=1)),
        patch.object(module, "get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)),
    ):
        method.create_weights(layer, 2, 128, 64, torch.bfloat16, weight_loader=default_weight_loader)
        layer.supports_weight_reload = True
        config = SimpleNamespace(
            weight_transfer_config={"backend": "ipc"},
            parallel_config=SimpleNamespace(use_hsdp=False),
            quantization_config=OnlineQuantizationConfig(
                QuantizationConfigArgs(moe={"weight": "mxfp8" if mode == "mxfp8" else "int8_per_channel_static"})
            ),
            cache_backend=None,
        )
        prepare_model_for_weight_reload(layer, config, torch.device("npu"))
        initial_pointers: dict[str, int] = {}
        for generation in range(2):
            if generation:
                initialize_layerwise_reload(layer)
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
            if generation:
                finalize_layerwise_reload(layer, SimpleNamespace(dtype=torch.bfloat16))
            scheme.process_weights_after_loading(reference)
            method.process_weights_after_loading(layer)
            if mode == "int8":
                torch.testing.assert_close(layer.w13_weight_scale_fp32, reference.w13_weight_scale_fp32)
            pointers = {name: tensor.data_ptr() for name, tensor in layer.named_parameters()}
            if mode == "int8":
                pointers["w13_weight_scale_fp32"] = layer.w13_weight_scale_fp32.data_ptr()
            if generation:
                assert pointers == initial_pointers
            else:
                initial_pointers = pointers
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

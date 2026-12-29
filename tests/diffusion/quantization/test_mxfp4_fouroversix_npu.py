# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise both FourOverSix operands and the single-scale Wan checkpoint layout on A5."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.diffusion.quantization.test_mxfp4_c7_packed import unpack
from tests.helpers.mark import hardware_marks
from vllm_omni.quantization import build_quant_config
from vllm_omni.quantization.mxfp4_config import NPUMxfp4LinearMethod, NPUMxfp4OnlineLinearMethod

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A5"}, num_cards=1)]


def test_fouroversix_selects_both_scales():
    x = torch.zeros(64, 64, dtype=torch.bfloat16)
    x[:, 32:] = 0.5
    x[:, 0] = x[:, 32] = 8
    method = NPUMxfp4OnlineLinearMethod(build_quant_config("mxfp4_fouroversix"))
    layer = torch.nn.Linear(64, 64, bias=False, dtype=x.dtype, device="npu").requires_grad_(False)
    layer.weight.copy_(x)
    method.process_weights_after_loading(layer)
    assert layer.weight_scale.cpu().tolist() == [[[128, 127]]] * 64
    assert layer.weight.shape == (64, 32)
    expected = torch.full((64, 64), 107.75, dtype=x.dtype)
    torch.testing.assert_close(method.apply(layer, x.npu()).cpu(), expected, rtol=0, atol=0)


@torch.inference_mode()
@pytest.mark.parametrize("rows", [1, 1280])
def test_fouroversix_midpoint_rounding(rows):
    x = torch.tensor([0.25, 1.25, 2.5, 5.0, -0.25, -1.25, -2.5, -5.0], dtype=torch.bfloat16).repeat(rows, 128)
    method = NPUMxfp4OnlineLinearMethod(build_quant_config("mxfp4_fouroversix"))
    layer = torch.nn.Linear(x.shape[1], rows, bias=False, dtype=x.dtype, device="npu").requires_grad_(False)
    layer.weight.copy_(x)
    method.process_weights_after_loading(layer)
    xq, xs = method._quantize_activation(x.npu())

    weight = unpack(layer.weight.cpu(), layer.weight_scale.cpu().flatten(1), torch.float32)
    activation = unpack(xq.cpu(), xs.cpu().flatten(1), torch.float32)
    expected_w = torch.tensor([0.5, 1.5, 3.0, 6.0, -0.5, -1.5, -3.0, -6.0])
    expected_x = torch.tensor([0.0, 1.0, 2.0, 4.0, 0.0, -1.0, -2.0, -4.0])
    assert torch.equal(weight, expected_w.repeat(rows, 128))
    assert torch.equal(activation, expected_x.repeat(rows, 128))


@torch.inference_mode()
@pytest.mark.parametrize("by_layer", [False, True])
def test_fouroversix_online_w4a8_fallback(by_layer):
    from vllm_omni.diffusion.forward_context import ForwardContext, override_forward_context

    prefix = "blocks.0.attn1.to_qkv"
    config = build_quant_config(
        "mxfp4_fouroversix",
        w4a8_fallback_layers=[prefix] if by_layer else [],
        w4a8_fallback_steps=[] if by_layer else [1],
    )
    method = NPUMxfp4OnlineLinearMethod(config, prefix=prefix)
    layer = torch.nn.Linear(128, 64, bias=False, dtype=torch.bfloat16, device="npu").requires_grad_(False)
    layer.weight.fill_(1)
    method.process_weights_after_loading(layer)
    pointers = layer.weight.data_ptr(), layer.weight_scale.data_ptr()
    x = torch.zeros(16, 128, dtype=torch.bfloat16)
    x[:, ::32] = 4
    x[:, 1::32] = 1.25
    x = x.npu()
    outputs = []
    for step in range(3):
        with override_forward_context(ForwardContext(denoise_step_idx=step)):
            outputs.append(method.apply(layer, x).cpu())
    assert torch.all(outputs[1] == 21)
    assert torch.equal(outputs[0], outputs[2])
    assert torch.equal(outputs[0], outputs[1]) == by_layer
    assert (layer.weight.data_ptr(), layer.weight_scale.data_ptr()) == pointers


@pytest.mark.parametrize("shape", [(5, 96), (2, 3, 128)])
@pytest.mark.parametrize("weight_recipe", ["default", "fouroversix"])
@pytest.mark.parametrize("activation_recipe", ["default", "fouroversix"])
def test_fouroversix_online_and_serialized_matmul(shape, weight_recipe, activation_recipe):
    active = build_quant_config("mxfp4", mxfp4_recipe=weight_recipe, mxfp4_activation_recipe=activation_recipe)
    online = NPUMxfp4OnlineLinearMethod(active)
    import torch_npu
    from mindiesd.layers._custom_ops import quant_four_over_six_a5

    def reference(tensor, recipe, *, round_mode="rint"):
        if recipe == "fouroversix":
            return quant_four_over_six_a5(tensor, round_mode=round_mode)
        return torch_npu.npu_dynamic_mx_quant(
            tensor, dst_type=torch_npu.float4_e2m1fn_x2, axis=-1, block_size=32, round_mode="rint", scale_alg=0
        )

    torch.manual_seed(42)
    k = shape[-1]
    x = torch.randn(*shape, dtype=torch.bfloat16, device="npu")
    w = torch.randn(64, k, dtype=x.dtype, device=x.device)
    bias = torch.randn(64, dtype=x.dtype, device=x.device)
    layer = torch.nn.Linear(k, 64, bias=False, device=x.device, dtype=x.dtype).requires_grad_(False)
    layer.weight.copy_(w)
    online.process_weights_after_loading(layer)
    online.process_weights_after_loading(layer)
    wq, ws = reference(w, weight_recipe, round_mode="round")
    xq, xs = reference(x.reshape(-1, k), activation_recipe)
    groups = k // 32
    scales = ws.cpu().flatten(1)[:, :groups]
    torch.testing.assert_close(layer.weight.cpu(), wq.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(layer.weight_scale.cpu().flatten(1)[:, :groups], scales, rtol=0, atol=0)
    expected = torch.nn.functional.linear(
        unpack(xq.cpu(), xs.cpu().flatten(1)[:, :groups], torch.float32).reshape(shape),
        unpack(wq.cpu(), scales, torch.float32),
        bias.cpu().float(),
    ).to(x.dtype)
    result = online.apply(layer, x, bias)
    torch.testing.assert_close(result.cpu(), expected, rtol=0.01, atol=0.03125)

    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import resolve_wan_transformer_quant_config

    metadata = {"quant_method": "mxfp4", "mxfp4_recipe": weight_recipe, "is_checkpoint_mxfp4_serialized": True}
    config = resolve_wan_transformer_quant_config({"quantization_config": metadata}, active, "transformer")
    offline = NPUMxfp4LinearMethod(config)
    serialized = torch.nn.Module()
    serialized.orig_dtype = x.dtype
    values = unpack(wq.cpu(), torch.full_like(scales, 127), x.dtype)
    serialized.weight = torch.nn.Parameter(values.npu(), requires_grad=False)
    serialized.weight_scale = torch.nn.Parameter(scales.contiguous().npu(), requires_grad=False)
    serialized.mul_scale = torch.nn.Parameter(torch.ones(k, device=x.device), requires_grad=False)
    offline.process_weights_after_loading(serialized)
    torch.testing.assert_close(offline.apply(serialized, x, bias), result, rtol=0, atol=0)


@torch.inference_mode()
@pytest.mark.parametrize(
    "weight,activation", [("fouroversix", "fouroversix"), ("default", "fouroversix"), ("fouroversix", "default")]
)
def test_wan_fouroversix_experts(tmp_path, weight, activation):
    active = build_quant_config("mxfp4", mxfp4_recipe=weight, mxfp4_activation_recipe=activation)

    from vllm.config import get_current_vllm_config
    from vllm.utils.network_utils import get_file_store_init_method
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import create_transformer_from_config

    torch.manual_seed(42)
    od = OmniDiffusionConfig(model="", dtype=torch.bfloat16, quantization_config=active)
    config = dict(num_attention_heads=2, attention_head_dim=64, text_dim=128, freq_dim=64, ffn_dim=256, num_layers=1)
    init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method=get_file_store_init_method(), backend="gloo"
    )
    try:
        initialize_model_parallel(backend="gloo")
        with (
            set_forward_context(vllm_config=get_current_vllm_config(), omni_diffusion_config=od),
            set_default_torch_dtype(torch.bfloat16),
            torch.device("npu"),
        ):
            latents = torch.randn(1, 16, 2, 8, 8)
            text = torch.randn(1, 16, 128)
            for component, t in (("transformer", 990), ("transformer_2", 200)):
                online = create_transformer_from_config(config, active, component=component).eval()
                weights = {n: torch.randn(p.shape, device="cpu") * 0.02 for n, p in online.named_parameters()}
                loaded = online.load_weights(weights.items())
                assert loaded == set(weights)
                offline_weights = dict(weights)
                methods = []
                for name, layer in online.named_modules():
                    if isinstance(getattr(layer, "quant_method", None), NPUMxfp4OnlineLinearMethod):
                        methods.append(name)
                        assert layer.weight.dtype == torch.uint8
                        scales = layer.weight_scale.cpu().flatten(1)
                        offline_weights[name + ".weight"] = layer.weight.cpu()
                        offline_weights[name + ".weight_scale"] = scales
                assert len(methods) == 8, methods
                timestep = torch.tensor([t], dtype=torch.long)
                y = online(latents, timestep, text, return_dict=False)[0]
                assert torch.isfinite(y).all() and y.abs().max() > 0
                metadata = {
                    "quant_method": "mxfp4",
                    "mxfp4_recipe": weight,
                    "mxfp4_activation_recipe": activation,
                    "mxfp4_packed": True,
                    "is_checkpoint_mxfp4_serialized": True,
                }
                directory = tmp_path / component
                directory.mkdir()
                path = directory / "diffusion_pytorch_model.safetensors"
                save_file(offline_weights, path)
                config_path = directory / "config.json"
                config_path.write_text(json.dumps({**config, "quantization_config": metadata}))
                offline = create_transformer_from_config(
                    json.loads(config_path.read_text()), component=component
                ).eval()
                assert offline.load_weights(load_file(path).items()) == set(offline_weights)
                for name in methods:
                    layer = offline.get_submodule(name)
                    assert type(layer.quant_method) is NPUMxfp4LinearMethod
                    layer.quant_method.process_weights_after_loading(layer)
                    assert torch.equal(layer.weight.cpu(), offline_weights[name + ".weight"])
                    assert torch.equal(layer.weight_scale.cpu().flatten(1), offline_weights[name + ".weight_scale"])
                torch.testing.assert_close(offline(latents, timestep, text, return_dict=False)[0], y, rtol=0, atol=0)
    finally:
        destroy_model_parallel()
        destroy_distributed_env()

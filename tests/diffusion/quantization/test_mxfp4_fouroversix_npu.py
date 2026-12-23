# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise both FourOverSix operands and the single-scale Wan checkpoint layout on A5."""

import pytest
import torch

from tests.diffusion.quantization.test_mxfp4_c7_packed import unpack
from tests.helpers.mark import hardware_marks
from vllm_omni.quantization import build_quant_config
from vllm_omni.quantization.factory import resolve_quant_config_from_disk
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


@pytest.mark.parametrize("shape", [(5, 96), (2, 3, 128)])
def test_fouroversix_online_and_serialized_matmul(shape):
    online = NPUMxfp4OnlineLinearMethod(build_quant_config("mxfp4_fouroversix"))
    from mindiesd.layers._custom_ops import quant_four_over_six_a5

    torch.manual_seed(42)
    k = shape[-1]
    x = torch.randn(*shape, dtype=torch.bfloat16, device="npu")
    w = torch.randn(64, k, dtype=x.dtype, device=x.device)
    bias = torch.randn(64, dtype=x.dtype, device=x.device)
    layer = torch.nn.Linear(k, 64, bias=False, device=x.device, dtype=x.dtype).requires_grad_(False)
    layer.weight.copy_(w)
    online.process_weights_after_loading(layer)
    online.process_weights_after_loading(layer)
    wq, ws = quant_four_over_six_a5(w)
    xq, xs = quant_four_over_six_a5(x.reshape(-1, k))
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

    config = resolve_quant_config_from_disk(
        None, {"quant_method": "mxfp4", "mxfp4_recipe": "fouroversix", "is_checkpoint_mxfp4_serialized": True}
    )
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
def test_wan_fouroversix_experts():
    active = build_quant_config("mxfp4_fouroversix")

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
                        offline_weights[name + ".weight"] = unpack(
                            layer.weight.cpu(), torch.full_like(scales, 127), torch.bfloat16
                        )
                        offline_weights[name + ".weight_scale"] = scales
                assert len(methods) == 8, methods
                timestep = torch.tensor([t], dtype=torch.long)
                y = online(latents, timestep, text, return_dict=False)[0]
                assert torch.isfinite(y).all() and y.abs().max() > 0
                metadata = {
                    "quant_method": "mxfp4",
                    "mxfp4_recipe": "fouroversix",
                    "is_checkpoint_mxfp4_serialized": True,
                }
                offline = create_transformer_from_config(
                    {**config, "quantization_config": metadata}, component=component
                ).eval()
                assert offline.load_weights(offline_weights.items()) == set(offline_weights)
                for name in methods:
                    layer = offline.get_submodule(name)
                    assert type(layer.quant_method) is NPUMxfp4LinearMethod
                    layer.quant_method.process_weights_after_loading(layer)
                torch.testing.assert_close(offline(latents, timestep, text, return_dict=False)[0], y, rtol=0, atol=0)
    finally:
        destroy_model_parallel()
        destroy_distributed_env()

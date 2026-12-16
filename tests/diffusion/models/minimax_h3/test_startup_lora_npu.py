# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A5 validation of MiniMax H3 startup LoRA fusion and online quantization."""

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.lora.lora_model import LoRAModel
from vllm.lora.lora_weights import LoRALayerWeights
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3DiTArchConfig
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
from vllm_omni.diffusion.models.minimax_h3.startup_lora import MiniMaxH3StartupLoRA
from vllm_omni.lora.layers.base_linear import OmniBaseLinearLayerWithLoRA
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.npu import is_a5
from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def prepare_a5_tp_test(monkeypatch, tp_size, tp_rank):
    if not current_omni_platform.is_npu():
        pytest.skip("requires an NPU")
    device = current_omni_platform.get_torch_device()
    if not is_a5(device):
        pytest.skip("requires an Ascend A5")
    current_omni_platform.set_device(device)
    device = torch.empty(0, device=device).device
    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: tp_size)
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: tp_rank)
    config = VllmConfig()
    current_omni_platform.init_diffusion_worker_vllm_config(config)
    return device, config


@pytest.mark.parametrize("checkpoint_format", ["native", "diffusers"])
@pytest.mark.parametrize("adapter_layout", ["fused", "split"])
@pytest.mark.parametrize(("tp_size", "tp_rank"), [(1, 0), (2, 0), (2, 1)])
@hardware_test(res={"npu": "A5"}, num_cards=1)
def test_startup_merge_npu_quantizes_original_qkv_once(
    monkeypatch, checkpoint_format, adapter_layout, tp_size, tp_rank
):
    import torch_npu

    device, config = prepare_a5_tp_test(monkeypatch, tp_size, tp_rank)
    with set_current_vllm_config(config), torch.device(device):
        transformer = MiniMaxH3DiTModel.__new__(MiniMaxH3DiTModel)
        torch.nn.Module.__init__(transformer)
        transformer.arch = MiniMaxH3DiTArchConfig(num_attention_heads=4, attention_head_dim=32)
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        layer = linear.QKVParallelLinear(
            128, 32, 4, bias=False, params_dtype=torch.bfloat16, quant_config=DiffusionMXFP8Config()
        )
        block.attn.qkv_proj = layer
        transformer.blocks = torch.nn.ModuleList([block])
        generator = torch.Generator(device="cpu").manual_seed(781)
        source = torch.randn(384, 128, generator=generator, device="cpu", dtype=torch.bfloat16)
        a = torch.randint(-4, 5, (4, 128), generator=generator, device="cpu").float() / 8
        b_rows = torch.randint(-4, 5, (128, 4), generator=generator, device="cpu").float() / 8
        b = torch.cat((b_rows - 2, b_rows, b_rows + 2))
        if adapter_layout == "fused":
            name = "transformer.blocks.0.attn.qkv_proj"
            loras = {name: LoRALayerWeights(name, 4, 4, a, b)}
        else:
            loras = {}
            for label, projection_b in zip(("q", "k", "v"), b.chunk(3), strict=True):
                name = f"transformer_blocks.0.attn.to_{label}"
                loras[name] = LoRALayerWeights(name, 4, 4, a, projection_b)
        scale = 0.75
        fusion = MiniMaxH3StartupLoRA(LoRAModel(1, 4, loras), scale)
        original_quant = torch_npu.npu_dynamic_mx_quant
        calls = []

        def count_quant(tensor, *args, **kwargs):
            assert tensor.device == device
            calls.append(tensor.detach().clone())
            return original_quant(tensor, *args, **kwargs)

        original_addmm, original_cpu = torch.addmm, torch.Tensor.cpu
        fusion_devices = []

        def observe_addmm(input, mat1, mat2, **kwargs):
            fusion_devices.append((input.device, mat1.device, mat2.device))
            return original_addmm(input, mat1, mat2, **kwargs)

        def reject_weight_download(tensor, *args, **kwargs):
            if tensor.device.type == "npu" and tensor.numel() > 1:
                raise AssertionError("startup fusion downloaded a device tensor")
            return original_cpu(tensor, *args, **kwargs)

        monkeypatch.setattr(torch_npu, "npu_dynamic_mx_quant", count_quant)
        with monkeypatch.context() as transfer_guard:
            transfer_guard.setattr(torch, "addmm", observe_addmm)
            transfer_guard.setattr(torch.Tensor, "cpu", reject_weight_download)
            if checkpoint_format == "diffusers":
                transformer._diffusers_weights = True
                transformer._serialized_weight_map = {}
                transformer._rope_theta = 10000.0
                transformer.rope = torch.nn.Module()
                transformer.rope.register_buffer("inv_freq", torch.empty(transformer.arch.rope_inv_freq_len))
                canonical_source = source.view(4, 3, 32, 128).permute(1, 0, 2, 3).reshape(384, 128)
                weights = [
                    (f"transformer_blocks.0.attn.to_{label}.weight", chunk)
                    for label, chunk in zip(("q", "k", "v"), canonical_source.chunk(3), strict=True)
                ]
            else:
                weights = [("blocks.0.attn.qkv_proj.weight", source)]
            transformer.load_weights(weights, startup_lora=fusion)
        assert fusion_devices and all(all(value == device for value in call) for call in fusion_devices)
        layer.quant_method.process_weights_after_loading(layer)
        fusion.validate()
        assert len(calls) == 1
        canonical = source.view(4, 3, 32, 128).permute(1, 0, 2, 3).reshape(384, 128)
        full_weight = torch.addmm(canonical.float(), b, a, alpha=scale).bfloat16()
        expected = torch.cat([projection.chunk(tp_size)[tp_rank] for projection in full_weight.chunk(3)])
        torch.testing.assert_close(calls[0].cpu(), expected, rtol=0, atol=0)
        values, scales = original_quant(expected.to(device), dst_type=torch_npu.float8_e4m3fn)
        assert torch.equal(layer.weight.cpu().view(torch.uint8), values.t().contiguous().cpu().view(torch.uint8))
        expected_scales = scales.reshape(expected.shape[0], -1, 2).transpose(0, 1).contiguous()
        assert torch.equal(layer.weight_scale.cpu().view(torch.uint8), expected_scales.cpu().view(torch.uint8))
        assert block.attn.qkv_proj is layer

        def reject_runtime_lora(*args, **kwargs):
            raise AssertionError("runtime LoRA executed for a fixed startup policy")

        monkeypatch.setattr(OmniBaseLinearLayerWithLoRA, "apply", reject_runtime_lora)
        with torch.inference_mode():
            output = layer(torch.ones(2, 128, dtype=torch.bfloat16, device=device))[0]
        assert torch.isfinite(output).all()

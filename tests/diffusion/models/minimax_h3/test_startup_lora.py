# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Original-checkpoint LoRA fusion before TP/online quantization."""

import json

import pytest
import torch
from safetensors.torch import save_file
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.lora.lora_model import LoRAModel
from vllm.lora.lora_weights import LoRALayerWeights
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear

from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3DiTArchConfig
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
from vllm_omni.diffusion.models.minimax_h3.startup_lora import MiniMaxH3StartupLoRA, load_startup_peft_adapter
from vllm_omni.lora.request import LoRARequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture(autouse=True)
def cpu_adapter_loading_does_not_allocate_accelerator_pinned_memory(monkeypatch):
    import vllm.lora.lora_model as lora_model

    monkeypatch.setattr(lora_model, "PIN_MEMORY", False)


def _adapter(name="transformer.blocks.0.attn.qkv_proj", rows=6, rank=2):
    generator = torch.Generator().manual_seed(281)
    a = torch.randn(rank, 4, generator=generator)
    b = torch.randn(rows, rank, generator=generator)
    weights = LoRALayerWeights(name, rank, 3, a, b)
    return LoRAModel(1, rank, {name: weights}), a, b


@pytest.mark.parametrize("size,rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("checkpoint_format", ["native", "diffusers", "diffusers-peft-q"])
@pytest.mark.parametrize("lazy_materialize", [False, True])
def test_qkv_merges_after_layout_conversion_before_tp_loader(
    monkeypatch, tmp_path, size, rank, checkpoint_format, lazy_materialize
):
    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: size)
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: rank)
    with set_current_vllm_config(VllmConfig()):
        transformer = MiniMaxH3DiTModel.__new__(MiniMaxH3DiTModel)
        torch.nn.Module.__init__(transformer)
        transformer.arch = MiniMaxH3DiTArchConfig(num_attention_heads=2, attention_head_dim=1)
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        layer = linear.QKVParallelLinear(4, 1, 2, bias=False, params_dtype=torch.bfloat16)
        block.attn.qkv_proj = layer
        transformer.blocks = torch.nn.ModuleList([block])
        adapter, a, b = _adapter()
        if checkpoint_format == "diffusers-peft-q":
            b = b[:2].contiguous()
            (tmp_path / "adapter_config.json").write_text(
                json.dumps({"r": 2, "lora_alpha": 3, "target_modules": ["to_q"]})
            )
            name = "base_model.model.transformer_blocks.0.attn.to_q"
            save_file(
                {f"{name}.lora_A.weight": a, f"{name}.lora_B.weight": b},
                str(tmp_path / "adapter_model.safetensors"),
            )
            adapter = load_startup_peft_adapter(str(tmp_path), LoRARequest("startup", 1, str(tmp_path)))
        fusion = MiniMaxH3StartupLoRA(adapter, 0.7)
        source = torch.arange(24).reshape(6, 4).to(torch.bfloat16) / 16
        canonical = source[[0, 3, 1, 4, 2, 5]]
        expected = canonical.clone()
        expected[: b.shape[0]] = torch.addmm(canonical[: b.shape[0]].float(), b, a, alpha=1.05).bfloat16()
        original_loader = layer.weight.weight_loader
        materialized_weight = layer.weight
        if lazy_materialize:
            layer._load_device = torch.device("cpu")
            layer.register_parameter(
                "weight", torch.nn.Parameter(torch.empty_like(layer.weight, device="meta"), requires_grad=False)
            )
        observed = []
        merge_devices = []
        original_merge = fusion.merge

        def observe_merge(*args, **kwargs):
            merge_devices.append(kwargs["device"])
            return original_merge(*args, **kwargs)

        def observe_before_quant(param, tensor, *args):
            observed.append(tensor.clone())
            if layer.weight.device.type == "meta":
                layer.register_parameter("weight", materialized_weight)
                del layer._load_device
            return original_loader(layer.weight, tensor, *args)

        monkeypatch.setattr(fusion, "merge", observe_merge)
        monkeypatch.setattr(layer.weight, "weight_loader", observe_before_quant, raising=False)
        if checkpoint_format != "native":
            transformer._diffusers_weights = True
            transformer._serialized_weight_map = {}
            transformer._rope_theta = 10000.0
            transformer.rope = torch.nn.Module()
            transformer.rope.register_buffer("inv_freq", torch.empty(transformer.arch.rope_inv_freq_len))
            weights = [
                (f"transformer_blocks.0.attn.to_{label}.weight", value)
                for label, value in zip(("q", "k", "v"), canonical.chunk(3))
            ]
        else:
            weights = [("blocks.0.attn.qkv_proj.weight", source)]
        transformer.load_weights(weights, startup_lora=fusion)
        fusion.validate()
        assert merge_devices and all(device == torch.device("cpu") for device in merge_devices)
        torch.testing.assert_close(torch.cat(observed), expected, rtol=0, atol=0)
        rows = 2 // size
        local = torch.cat([expected[i * 2 + rank * rows : i * 2 + (rank + 1) * rows] for i in range(3)])
        torch.testing.assert_close(layer.weight, local, rtol=0, atol=0)
        assert block.attn.qkv_proj is layer

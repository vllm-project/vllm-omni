# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from vllm_omni.quantization.convrot_config import (
    SerializedConvRotInt8Config,
    SerializedConvRotInt8LinearMethod,
    ascend_convrot_int8_linear,
    regular_hadamard,
    rotate,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def comfy_linear_tensors(prefix: str, group: int = 256) -> dict[str, torch.Tensor]:
    metadata = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group})
    return {
        prefix + ".comfy_quant": torch.tensor(list(metadata.encode()), dtype=torch.uint8),
        prefix + ".weight": torch.zeros(4, 256, dtype=torch.int8),
        prefix + ".weight_scale": torch.ones(4, 1),
    }


def test_serialized_convrot_reads_per_module_groups(tmp_path: Path) -> None:
    path = tmp_path / "dit.safetensors"
    qkv = "blocks.0.attn.qkv_proj"
    fc1 = "blocks.0.mlp.fc1"
    save_file({**comfy_linear_tensors(qkv, 256), **comfy_linear_tensors(fc1, 64)}, path)
    config = SerializedConvRotInt8Config.from_dit(path)
    assert config.modules == {qkv: 256, fc1: 64}
    assert config.is_checkpoint_int8_serialized
    assert config.is_checkpoint_quantized
    assert config.get_name() == "serialized_convrot_int8"


@pytest.mark.parametrize("failure", ["format", "group", "scale", "dtype", "metadata", "missing"])
def test_serialized_convrot_rejects_invalid_checkpoint(tmp_path: Path, failure: str) -> None:
    path = tmp_path / "dit.safetensors"
    prefix = "blocks.0.attn.out_proj"
    tensors = comfy_linear_tensors(prefix, 32 if failure == "group" else 64)
    if failure == "format":
        bad = json.dumps({"format": "int8_rowwise", "convrot": True, "convrot_groupsize": 64})
        tensors[prefix + ".comfy_quant"] = torch.tensor(list(bad.encode()), dtype=torch.uint8)
    elif failure == "scale":
        tensors[prefix + ".weight_scale"] = torch.ones(1)
    elif failure == "dtype":
        tensors[prefix + ".weight"] = torch.zeros(4, 256)
    elif failure == "metadata":
        del tensors[prefix + ".comfy_quant"]
    elif failure == "missing":
        del tensors[prefix + ".weight_scale"]
    save_file(tensors, path)
    with pytest.raises(ValueError):
        SerializedConvRotInt8Config.from_dit(path)


def test_serialized_convrot_routes_platform_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    from vllm_omni.platforms import current_omni_platform

    config = SerializedConvRotInt8Config({"blocks.0.attn.qkv_proj": 256})
    linear = Mock(spec=LinearBase)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    method = config.get_quant_method(linear, "transformer.blocks.0.attn.qkv_proj")
    assert isinstance(method, SerializedConvRotInt8LinearMethod)
    assert method.on_npu and method.group == 256
    assert isinstance(
        config.get_quant_method(Mock(spec=LinearBase), "blocks.0.attn.out_proj"), UnquantizedLinearMethod
    )
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    with pytest.raises(NotImplementedError):
        config.get_quant_method(linear, "blocks.0.attn.qkv_proj")


class _FakeTorchNpu(types.ModuleType):
    def __init__(self, *, rotate_quant: bool) -> None:
        super().__init__("torch_npu")
        self.calls = {"dynamic_quant": 0, "rotate_quant": 0, "quant_matmul": 0}
        self._rotate_quant = rotate_quant
        if rotate_quant:

            def npu_rotate_quant(x, h, **kwargs):
                del kwargs
                self.calls["rotate_quant"] += 1
                return self._quantize(rotate(x, h))

            self.npu_rotate_quant = npu_rotate_quant

    def _quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.float()
        scale = (x.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-30)
        return torch.round(x / scale).clamp(-127, 127).to(torch.int8), scale

    def npu_dynamic_quant(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.calls["dynamic_quant"] += 1
        return self._quantize(x)

    def npu_quant_matmul(self, qx, wt, ws, pertoken_scale=None, bias=None, output_dtype=torch.bfloat16):
        self.calls["quant_matmul"] += 1
        out = (qx.float() @ wt.float()) * pertoken_scale.reshape(-1, 1) * ws.reshape(1, -1)
        if bias is not None:
            out = out + bias.float().reshape(1, -1)
        return out.to(output_dtype)


@pytest.mark.parametrize("rotate_quant", [False, True])
def test_ascend_serialized_convrot_matches_dequantized_reference(
    monkeypatch: pytest.MonkeyPatch, rotate_quant: bool
) -> None:
    fake = _FakeTorchNpu(rotate_quant=rotate_quant)
    monkeypatch.setitem(sys.modules, "torch_npu", fake)
    torch.manual_seed(3)
    group = 256
    weight = torch.randint(-127, 128, (16, group), dtype=torch.int8)
    weight_scale = torch.rand(16, 1) / 128
    x = torch.randn(2, 5, group, dtype=torch.bfloat16)
    out = ascend_convrot_int8_linear(
        x, weight, weight_scale, None, group_size=group, out_dtype=torch.bfloat16
    )
    assert out.shape == (2, 5, 16) and out.dtype == torch.bfloat16
    reference = (rotate(x.reshape(-1, group).float(), regular_hadamard(group)) @ weight.float().T) * weight_scale.reshape(1, -1)
    rel = (out.float().reshape(-1, 16) - reference).abs().mean() / reference.abs().mean()
    assert rel < 0.05
    if rotate_quant:
        assert fake.calls["rotate_quant"] == 1
    else:
        assert fake.calls["dynamic_quant"] == 1
    assert fake.calls["quant_matmul"] == 1


def test_ascend_serialized_convrot_clones_nonzero_offset_views(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeTorchNpu(rotate_quant=False)
    monkeypatch.setitem(sys.modules, "torch_npu", fake)
    weight = torch.zeros(1280, dtype=torch.int8).as_strided((4, 256), (256, 1), storage_offset=256)
    scale = torch.ones(8).as_strided((4, 1), (1, 1), storage_offset=4)
    x = torch.randn(1, 256, dtype=torch.bfloat16)
    out = ascend_convrot_int8_linear(x, weight, scale, None, group_size=256, out_dtype=torch.bfloat16)
    assert out.shape == (1, 4)


def test_serialized_method_create_and_process_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1)
    config = SerializedConvRotInt8Config({"proj": 256})
    method = SerializedConvRotInt8LinearMethod(config, 256, on_npu=True)
    layer = nn.Module()
    method.create_weights(
        layer,
        input_size_per_partition=256,
        output_partition_sizes=[4],
        input_size=256,
        output_size=4,
        params_dtype=torch.bfloat16,
        weight_loader=lambda param, value, *args: param.copy_(value),
    )
    assert layer.weight.dtype == torch.int8
    assert tuple(layer.weight.shape) == (4, 256)
    assert layer.weight_scale.dtype == torch.float32
    assert tuple(layer.weight_scale.shape) == (4, 1)
    method.process_weights_after_loading(layer)
    assert layer.weight_scale.dtype == torch.float32
    assert layer.weight_scale.shape == (4, 1)


def test_serialized_convrot_rejects_runtime_lora_before_file_access() -> None:
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3.qat import h3_quantization_lora_error
    from vllm_omni.errors import OmniClientError

    config = SerializedConvRotInt8Config({"proj": 256})
    error = h3_quantization_lora_error(config)
    assert error is not None and "does not support runtime LoRA" in error

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline.transformer = nn.Module()
    pipeline.transformer._quantization_lora_error = error
    with pytest.raises(OmniClientError, match="does not support runtime LoRA"):
        pipeline._load_diffusion_lora_adapter(
            lora_request=object(),
            lora_path="/does-not-exist.safetensors",
            dtype=torch.bfloat16,
        )

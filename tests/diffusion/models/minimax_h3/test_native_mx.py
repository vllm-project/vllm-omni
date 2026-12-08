# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for delivery-driven native mixed MX loading."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod

from vllm_omni.diffusion.models.minimax_h3 import native_mx

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _cp(desc):
    return SimpleNamespace(tensors=desc, description=desc, execution_mode="native_mx", diffusers_weights=True)


def test_delivery_bits_and_fused_mapping_are_preserved(monkeypatch):
    for mod in ("vllm.model_executor.layers.linear", "vllm.model_executor.parameter"):
        monkeypatch.setattr(f"{mod}.get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(f"{mod}.get_tensor_model_parallel_world_size", lambda: 1)
    desc = {f"transformer_blocks.2.attn.to_{r}.weight": "W4A4_MXFP4_DUALSCALE" for r in "qkv"}
    desc.update({"transformer_blocks.2.ff.net.2.weight": "W8A8_MXFP8", "proj_in.weight": "FLOAT"})
    cfg = native_mx.H3NativeMXConfig.from_checkpoint(_cp(desc))
    assert cfg.targets == {"blocks.2.attn.qkv_proj": 4, "blocks.2.mlp.fc2": 8}
    for prefix, bits in (("blocks.2.attn.qkv_proj", 4), ("transformer.blocks.2.mlp.fc2", 8)):
        layer = ReplicatedLinear(64, 32, quant_config=cfg, prefix=prefix)
        assert isinstance(layer.quant_method, native_mx.NativeMXLinearMethod) and layer.quant_method.bits == bits
    assert isinstance(
        ReplicatedLinear(64, 32, quant_config=cfg, prefix="video_patch_proj").quant_method, UnquantizedLinearMethod
    )
    mixed = {
        "transformer_blocks.2.attn.to_q.weight": "W4A4_MXFP4_DUALSCALE",
        "transformer_blocks.2.attn.to_k.weight": "W8A8_MXFP8",
    }
    with pytest.raises(ValueError, match="must share one delivery scheme"):
        native_mx.H3NativeMXConfig.from_checkpoint(_cp(mixed))


@pytest.mark.parametrize("bits", [4, 8])
@torch.no_grad()
def test_lazy_loading_registers_runtime_scale_after_complete_weight(monkeypatch, bits):
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr("vllm_omni.diffusion.distributed.utils.get_local_device", lambda: torch.device("cpu"))
    calls = []
    q_ret = (torch.zeros(8, 32 if bits == 4 else 64, dtype=torch.uint8), torch.ones(8, 1, 2, dtype=torch.uint8))
    monkeypatch.setattr(native_mx, "quantize_mx_weight", lambda w, b, d: calls.append((w.clone(), b, d)) or q_ret)
    method, layer = native_mx.NativeMXLinearMethod(bits), nn.Module()
    method.create_weights(layer, 24, [8], 24, 8, torch.bfloat16, weight_loader=lambda p, w: p.copy_(w))
    assert layer.weight.device.type == "meta"
    weight = torch.arange(8 * 24, dtype=torch.bfloat16).reshape(8, 24)
    layer.weight.weight_loader(layer.weight, weight)
    assert len(calls) == 1 and calls[0][1] == bits
    torch.testing.assert_close(calls[0][0], weight)
    assert layer.weight.dtype == layer.weight_scale.dtype == torch.uint8
    assert layer.weight.device.type == layer.weight_scale.device.type == "cpu"
    method.process_weights_after_loading(layer)
    assert len(calls) == 1


def test_native_kernel_guards_and_target_validation(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import offline_quantization as mod

    w, s = torch.zeros(3, 64, dtype=torch.uint8), torch.zeros(3, 1, 2, dtype=torch.uint8)
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    for dtype in (torch.uint8, torch.int32):
        with pytest.raises(ValueError, match="activations must be FP16, BF16, or FP32"):
            native_mx.native_mx_linear(torch.ones(2, 64, dtype=dtype), w, s, 8, None)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    with pytest.raises(ValueError, match="same NPU"):
        native_mx.native_mx_linear(torch.ones(2, 64), w, s, 8, None)

    assert torch.float32 in native_mx.H3NativeMXConfig({}).get_supported_act_dtypes()
    model = nn.Module()
    model.a, model.b, model.c = nn.Module(), nn.Module(), nn.Module()
    model.a.quant_method, model.b.quant_method = native_mx.NativeMXLinearMethod(4), native_mx.NativeMXLinearMethod(8)
    cfg = native_mx.H3NativeMXConfig({"a": 4, "b": 8})
    cfg.validate_model_targets(model)
    with pytest.raises(ValueError, match=r"'a': \(8, 4\)"):
        native_mx.H3NativeMXConfig({"a": 8, "b": 8}).validate_model_targets(model)
    delattr(model.a, "quant_method")
    with pytest.raises(ValueError, match=r"'a': \(4, None\)"):
        cfg.validate_model_targets(model)

    fake_npu = SimpleNamespace(
        float8_e4m3fn=torch.float8_e4m3fn,
        float4_e2m1fn_x2=torch.uint8,
        npu_dynamic_mx_quant=lambda *_a, **_kw: pytest.fail("must not quantize non-finite"),
    )
    monkeypatch.setitem(sys.modules, "torch_npu", fake_npu)
    monkeypatch.setattr(mod, "resolve_npu_quant_family", lambda _d=None: "mx")
    ovf = torch.full((2, 32), float(torch.finfo(torch.float32).max))
    with pytest.raises(ValueError, match="remain finite after BF16 staging"):
        native_mx.quantize_mx_weight(ovf, 8, SimpleNamespace(type="npu"))

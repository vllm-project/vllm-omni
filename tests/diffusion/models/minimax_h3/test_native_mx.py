# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for delivery-driven native mixed MX loading."""

import inspect
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod

from vllm_omni.diffusion.models.minimax_h3 import native_mx
from vllm_omni.quantization import npu_mx

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _cp(desc, *, diffusers=True):
    return SimpleNamespace(tensors=desc, description=desc, execution_mode="native_mx", diffusers_weights=diffusers)


def _raises(err, fn, *args, **kwargs):
    with pytest.raises(ValueError, match=err):
        fn(*args, **kwargs)


def test_delivery_mapping_and_guards(monkeypatch):
    cfg_cls, meth_cls = native_mx.H3NativeMXConfig, npu_mx.NativeMXLinearMethod
    src = inspect.getsource(npu_mx)
    assert "minimax_h3" not in src and "fasth3" not in src
    for mod in ("vllm.model_executor.layers.linear", "vllm.model_executor.parameter"):
        monkeypatch.setattr(f"{mod}.get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(f"{mod}.get_tensor_model_parallel_world_size", lambda: 1)
    desc = {f"transformer_blocks.2.attn.to_{r}.weight": "W4A4_MXFP4_DUALSCALE" for r in "qkv"}
    desc |= {"transformer_blocks.2.ff.net.2.weight": "W8A8_MXFP8", "proj_in.weight": "FLOAT"}
    cfg = cfg_cls.from_checkpoint(_cp(desc))
    assert cfg.targets == {"blocks.2.attn.qkv_proj": 4, "blocks.2.mlp.fc2": 8}
    for prefix, bits in (("blocks.2.attn.qkv_proj", 4), ("transformer.blocks.2.mlp.fc2", 8)):
        layer = ReplicatedLinear(64, 32, quant_config=cfg, prefix=prefix)
        assert isinstance(layer.quant_method, meth_cls) and layer.quant_method.bits == bits
    assert isinstance(ReplicatedLinear(64, 32, quant_config=cfg, prefix="v").quant_method, UnquantizedLinearMethod)
    p = "transformer_blocks.2.attn.to_"
    mix = {f"{p}q.weight": "W4A4_MXFP4", f"{p}k.weight": "W8A8_MXFP8"}
    _raises("must share one delivery scheme", cfg_cls.from_checkpoint, _cp(mix))

    class _CP:
        execution_mode, checks = "native_mx", 0
        description = tensors = {"blocks.0.a.weight": "W8A8_MXFP8", "blocks.1.b.weight": "W4A4_MXFP4"}

        @property
        def diffusers_weights(self) -> bool:
            self.checks += 1
            return False

    cp = _CP()
    assert cfg_cls.from_checkpoint(cp).targets == {"blocks.0.a": 8, "blocks.1.b": 4} and cp.checks == 1
    w, s = torch.zeros(3, 64, dtype=torch.uint8), torch.zeros(3, 1, 2, dtype=torch.uint8)
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    act_err = "activations must be FP16, BF16, or FP32"
    for dtype in (torch.uint8, torch.int32):
        _raises(act_err, npu_mx.native_mx_linear, torch.ones(2, 64, dtype=dtype), w, s, 8, None)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    _raises("same NPU", npu_mx.native_mx_linear, torch.ones(2, 64), w, s, 8, None)
    assert torch.float32 in cfg_cls({}).get_supported_act_dtypes()
    model, mcfg = nn.Module(), cfg_cls({"a": 4, "b": 8})
    model.a, model.b, model.c = nn.Module(), nn.Module(), nn.Module()
    model.a.quant_method, model.b.quant_method = meth_cls(4), meth_cls(8)
    mcfg.validate_model_targets(model)
    _raises(r"'a': \(8, 4\)", cfg_cls({"a": 8, "b": 8}).validate_model_targets, model)
    delattr(model.a, "quant_method")
    _raises(r"'a': \(4, None\)", mcfg.validate_model_targets, model)

    fake_npu = SimpleNamespace(
        float8_e4m3fn=torch.float8_e4m3fn,
        float4_e2m1fn_x2=torch.uint8,
        npu_dynamic_mx_quant=lambda *_a, **_kw: pytest.fail("must not quantize non-finite"),
    )
    monkeypatch.setitem(sys.modules, "torch_npu", fake_npu)
    monkeypatch.setattr(npu_mx, "require_native_mx_device", lambda _d=None: None)
    ovf = torch.full((2, 32), float(torch.finfo(torch.float32).max))
    _raises("remain finite after BF16 staging", npu_mx.quantize_mx_weight, ovf, 8, SimpleNamespace(type="npu", index=0))


@pytest.mark.parametrize("bits", [4, 8])
@torch.no_grad()
def test_lazy_loading_registers_runtime_scale_after_complete_weight(monkeypatch, bits):
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr("vllm_omni.diffusion.distributed.utils.get_local_device", lambda: torch.device("cpu"))
    calls = []
    q_ret = (torch.zeros(8, 32 if bits == 4 else 64, dtype=torch.uint8), torch.ones(8, 1, 2, dtype=torch.uint8))

    def fake_quant(w, b, d):
        calls.append((w.clone(), b, d))
        return q_ret

    monkeypatch.setattr(npu_mx, "quantize_mx_weight", fake_quant)
    method, layer = npu_mx.NativeMXLinearMethod(bits), nn.Module()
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

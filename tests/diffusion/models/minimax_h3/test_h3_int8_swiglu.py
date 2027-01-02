# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the optional INT8 path without loading the H3 checkpoint."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.ops import int8_swiglu as op
from vllm_omni.quantization import int8_config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_OP = "mindiesd.layers.h3_fc1_swiglu_quant"


def _layer():
    layer = nn.Module()
    layer.bias = None
    layer.quant_method = object.__new__(op.NPUInt8OnlineLinearMethod)
    layer.quant_method._is_310p = False
    return layer


def _mlp():
    up, down = _layer(), _layer()
    up.logical_widths, up.input_size_per_partition, up.gather_output = [op._F, op._F], op._K, False
    down.input_size_per_partition, down.output_size_per_partition, down.input_is_parallel = op._F, op._K, True
    return SimpleNamespace(fc1=up, fc2=down, act_fn=Mock())


@pytest.fixture
def api(monkeypatch):
    native = ModuleType(_OP)
    native.is_available = Mock(return_value=True)
    native.h3_fc1_swiglu_quant = Mock()
    native.pack_weight = Mock()
    monkeypatch.setitem(sys.modules, _OP, native)
    return native


def test_unavailable_library_leaves_both_projections_alone(monkeypatch, api):
    mlp = _mlp()
    api.is_available.return_value = False
    assert not op.configure_int8_mlp(mlp)
    monkeypatch.setitem(sys.modules, _OP, None)
    assert not op.configure_int8_mlp(mlp)
    assert mlp.fc1.quant_method.weight_layout is mlp.fc2.quant_method.weight_layout is None
    api.pack_weight.assert_not_called()


def test_refuse_shards_bias_and_unquantized_layers(api):
    mlp = _mlp()
    mlp.fc1.logical_widths = [op._F // 2] * 2
    assert not op.configure_int8_mlp(mlp)
    mlp = _mlp()
    mlp.fc2.bias = torch.ones(1)
    assert not op.configure_int8_mlp(mlp)
    mlp = _mlp()
    mlp.fc2.quant_method = None
    assert not op.configure_int8_mlp(mlp)
    api.is_available.assert_not_called()


def test_forward_preserves_hooks_and_passes_scale_to_down(monkeypatch, api):
    mlp = _mlp()
    assert op.configure_int8_mlp(mlp)
    monkeypatch.setattr(op, "_K", 16)
    monkeypatch.setattr(op, "_F", 16)
    x = torch.zeros(4096, 16, dtype=torch.bfloat16)
    q = torch.ones(4096, 16, dtype=torch.int8)
    scale = torch.ones(4096)
    api.h3_fc1_swiglu_quant.return_value = (q, scale)
    npu = SimpleNamespace(get_npu_format=lambda t: 2, npu_quant_matmul=Mock(return_value=x))
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    monkeypatch.setattr(int8_config, "torch_npu", npu)
    events = []
    for layer, n in [(mlp.fc1, 32), (mlp.fc2, 16)]:
        layer.weight = torch.zeros(16, n, dtype=torch.int8)
        layer.weight_scale = torch.ones(n)
        layer.forward = lambda x, owner=layer: (owner.quant_method.apply(owner, x), None)
        layer.register_forward_pre_hook(lambda owner, args: events.append(owner))
    monkeypatch.setattr(op, "_eligible", lambda _: True)
    assert torch.equal(op.try_int8_mlp(mlp, x), x)
    assert events == [mlp.fc1, mlp.fc2]
    mlp.act_fn.assert_not_called()
    assert npu.npu_quant_matmul.call_args.kwargs["pertoken_scale"].data_ptr() == scale.data_ptr()
    assert npu.npu_quant_matmul.call_args.kwargs["output_dtype"] == x.dtype
    api.h3_fc1_swiglu_quant.side_effect = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        op.try_int8_mlp(mlp, x)
    assert op._active.get() is None
    assert npu.npu_quant_matmul.call_count == 1


@pytest.mark.parametrize(("rows", "expected"), [(4095, False), (4096, True), (65536, True), (65537, False)])
def test_row_limits(rows, expected):
    x = Mock(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, requires_grad=False, ndim=2, shape=(rows, op._K))
    x.is_contiguous.return_value = True
    x.numel.return_value = rows * op._K
    assert op._eligible(x) is expected


def test_packed_linear_fallback_restores_original_bytes(monkeypatch, api):
    mlp = _mlp()
    assert op.configure_int8_mlp(mlp)
    monkeypatch.setattr(op, "_K", 32)
    monkeypatch.setattr(op, "_F", 32)
    w = torch.arange(32 * 64).to(torch.int8).reshape(32, 64)
    api.pack_weight.side_effect = lambda w: w.view(2, 16, 2, 32).permute(2, 0, 1, 3).contiguous()
    mlp.fc1.weight = mlp.fc1.quant_method.weight_layout.pack(w)
    mlp.fc1.weight_scale = torch.ones(64)
    x = torch.zeros(33, 32, dtype=torch.bfloat16)
    expected = torch.ones_like(x)
    npu = SimpleNamespace(
        npu_dynamic_quant=Mock(return_value=(x.to(torch.int8), torch.ones(33))),
        npu_quant_matmul=Mock(side_effect=[torch.zeros(33, 64), expected]),
    )
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    assert op.try_int8_mlp(mlp, x) is None
    monkeypatch.setattr(int8_config, "torch_npu", npu)
    monkeypatch.setattr(op, "_eligible", lambda _: True)
    npu.get_npu_format = lambda _: 3
    mlp.fc2.weight = torch.zeros(32, 32, dtype=torch.int8)
    mlp.fc2.weight_scale = torch.ones(32)
    mlp.act_fn.side_effect = lambda hidden: hidden[:, :32].contiguous()
    for layer in (mlp.fc1, mlp.fc2):
        layer.forward = lambda x, owner=layer: (owner.quant_method.apply(owner, x), None)
    assert torch.equal(op.try_int8_mlp(mlp, x), expected)
    mlp.act_fn.assert_called_once()
    assert npu.npu_quant_matmul.call_count == 2
    assert torch.equal(npu.npu_quant_matmul.call_args_list[0].args[1], w)
    assert npu.npu_quant_matmul.call_args.args[1] is mlp.fc2.weight
    api.h3_fc1_swiglu_quant.assert_not_called()


def test_layout_conversion_runs_once_during_loading(monkeypatch, api):
    mlp = _mlp()
    assert op.configure_int8_mlp(mlp)
    monkeypatch.setattr(op, "_K", 32)
    monkeypatch.setattr(op, "_F", 32)
    layer = mlp.fc1
    layer.weight = nn.Parameter(torch.randn(64, 32), requires_grad=False)
    scales = torch.ones(64)
    weight = torch.zeros(64, 32, dtype=torch.int8)
    native = SimpleNamespace(npu_dynamic_quant=Mock(return_value=(weight, scales)))
    monkeypatch.setattr(int8_config, "torch_npu", native)
    api.pack_weight.return_value = weight.contiguous().view(2, 2, 16, 32)
    layer.quant_method.process_weights_after_loading(layer)
    layer.quant_method.process_weights_after_loading(layer)
    api.pack_weight.assert_called_once()
    native.npu_dynamic_quant.assert_called_once()
    assert layer.weight.shape == (32, 64)


def test_device_guard_excludes_host(api):
    mlp = _mlp()
    assert op.configure_int8_mlp(mlp)
    assert op.try_int8_mlp(mlp, torch.empty(4096, op._K, device="meta", dtype=torch.bfloat16)) is None
    api.h3_fc1_swiglu_quant.assert_not_called()


def test_disabled_by_default(monkeypatch):
    from vllm_omni.diffusion import envs

    monkeypatch.delenv("VLLM_OMNI_MINIMAX_H3_NPU_INT8_MLP", raising=False)
    assert not envs.VLLM_OMNI_MINIMAX_H3_NPU_INT8_MLP
    monkeypatch.setenv("VLLM_OMNI_MINIMAX_H3_NPU_INT8_MLP", "1")
    assert envs.VLLM_OMNI_MINIMAX_H3_NPU_INT8_MLP

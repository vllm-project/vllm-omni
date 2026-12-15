# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare the H3 W8A8 MLP input against BF16 modulation followed by npu_dynamic_quant."""

import pytest
import torch
from vllm.model_executor.layers.linear import MergedColumnParallelLinear

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.layers import indexed_modulation as im
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3MLP
from vllm_omni.quantization.int8_config import DiffusionInt8Config, NPUInt8OnlineLinearMethod

torch_npu = pytest.importorskip("torch_npu")

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A2"}, num_cards=1)]

_HIDDEN = 5376


def _inputs(rows: int):
    if torch.npu.get_device_name(torch.npu.current_device()).lower() != "ascend910b3":
        pytest.skip("Requires a 910B3")
    torch.manual_seed(42)
    residual = torch.randn(rows, _HIDDEN, device="npu", dtype=torch.bfloat16)
    branch = torch.randn_like(residual)
    weight = (1 + 0.1 * torch.randn(_HIDDEN, device="npu")).bfloat16()
    gate, shift, scale = (0.3 * torch.randn(6, 3 * _HIDDEN, device="npu")).bfloat16().chunk(3, dim=1)
    indices = torch.randint(0, 6, (rows, 2), device="npu")[:, 0]
    return residual, gate, branch, weight, shift, scale, indices, 1e-5


@pytest.mark.parametrize("rows", [1, 777, 4808])
@torch.inference_mode()
def test_quantized_modulation_matches_npu_dynamic_quant(rows: int, monkeypatch: pytest.MonkeyPatch) -> None:
    args = _inputs(rows)
    assert im.indexed_modulation_quant_supported(args[0])
    expected, activation = im.indexed_gate_rms_norm_scale_shift(*args)
    codes, scales = torch_npu.npu_dynamic_quant(activation)
    if rows == 777:
        monkeypatch.setattr(im, "_MAX_1D_GRID_SIZE", 256)
    updated, quantized, token_scale = im.indexed_gate_rms_norm_scale_shift_quant(*args)
    assert torch.equal(updated, expected)
    assert torch.equal(quantized, codes)
    assert torch.equal(token_scale, scales)


@torch.inference_mode()
def test_quantization_requires_verified_layout_and_part(monkeypatch: pytest.MonkeyPatch) -> None:
    x = torch.empty((2, _HIDDEN), device="npu", dtype=torch.bfloat16)
    assert not im.indexed_modulation_quant_supported(x.float())
    assert not im.indexed_modulation_quant_supported(x[:, :1024])
    assert not im.indexed_modulation_quant_supported(x.expand(2, 2, _HIDDEN))
    assert not im.indexed_modulation_quant_supported(x[:1].expand(2, _HIDDEN))
    monkeypatch.setattr(im, "_npu_part_name", lambda _: "ascend910b4")
    assert not im.indexed_modulation_quant_supported(x)


@torch.inference_mode()
def test_zero_and_rounding_boundaries() -> None:
    args = _inputs(3)
    residual, _, branch, _, shift, _, indices, _ = args
    residual.zero_()
    branch.zero_()
    shift.zero_()
    indices.copy_(torch.arange(3, device="npu"))
    shift[1, :6] = shift.new_tensor([127.0, 0.5, 1.5, -0.5, -1.5, 2.5])
    shift[2, :3] = shift.new_tensor([4.09375, 2.046875, -2.046875])
    _, activation = im.indexed_gate_rms_norm_scale_shift(*args)
    _, quantized, scales = im.indexed_gate_rms_norm_scale_shift_quant(*args)
    expected, expected_scales = torch_npu.npu_dynamic_quant(activation)
    assert torch.equal(quantized, expected)
    assert torch.equal(scales, expected_scales)


@torch.inference_mode()
def test_fc1_consumes_quantized_rows_once(monkeypatch: pytest.MonkeyPatch) -> None:
    mlp = MiniMaxH3MLP.__new__(MiniMaxH3MLP)
    torch.nn.Module.__init__(mlp)
    fc1 = MergedColumnParallelLinear.__new__(MergedColumnParallelLinear)
    torch.nn.Module.__init__(fc1)
    fc1.quant_method = NPUInt8OnlineLinearMethod(DiffusionInt8Config())
    fc1.bias = None
    fc1.gather_output = False
    weights = torch.randn(256, _HIDDEN, device="npu", dtype=torch.bfloat16)
    quantized_weight, fc1.weight_scale = torch_npu.npu_dynamic_quant(weights)
    fc1.weight = quantized_weight.t().contiguous()
    mlp.fc1 = fc1
    mlp.act_fn = torch.nn.Identity()
    mlp.fc2 = lambda x: (x, None)
    x = torch.randn(8, _HIDDEN, device="npu", dtype=torch.bfloat16)
    codes, scales = torch_npu.npu_dynamic_quant(x)
    expected = fc1.quant_method.apply(fc1, x)
    assert mlp.can_consume_quantized_input()
    monkeypatch.setattr(torch_npu, "npu_dynamic_quant", lambda *_: pytest.fail("double quantization"))
    assert torch.equal(mlp(codes, token_scale=scales), expected)
    with fc1.register_forward_pre_hook(lambda *_: None):
        assert not mlp.can_consume_quantized_input()
    fc1.gather_output = True
    assert not mlp.can_consume_quantized_input()
    fc1.gather_output = False
    fc1.custom_op = object()
    assert not mlp.can_consume_quantized_input()

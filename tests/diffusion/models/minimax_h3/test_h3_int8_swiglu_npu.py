# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare packed H3 projections with the original NPU INT8 method."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3.ops import int8_swiglu as op

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A2"}, num_cards=1)]


class _Linear(nn.Module):
    def __init__(self, k, n):
        super().__init__()
        self.quant_method = object.__new__(op.NPUInt8OnlineLinearMethod)
        self.quant_method._is_310p = False
        self.bias = None
        self.weight = torch.randint(-32, 33, (k, n), device="npu", dtype=torch.int8)
        self.weight_scale = torch.rand(n, device="npu") * 0.008 + 0.002
        self.input_size_per_partition = k
        self.output_size_per_partition = n

    def forward(self, x):
        return self.quant_method.apply(self, x), None


@pytest.mark.parametrize("rows", [33, 4096, 12642])
def test_h3_int8_projection_pair(rows):
    try:
        vendor = import_module("mindiesd.layers.h3_fc1_swiglu_quant")
    except ImportError:
        pytest.skip("Requires the MindIE-SD H3 operator")
    if not vendor.is_available():
        pytest.skip("Requires the MindIE-SD H3 operator on Ascend 910B")
    torch.manual_seed(42)
    up = _Linear(op._K, 2 * op._F)
    down = _Linear(op._F, op._K)
    up.logical_widths = [op._F, op._F]
    up.gather_output = False
    down.input_is_parallel = True

    def activate(y):
        gate, value = y.chunk(2, -1)
        return torch.nn.functional.silu(gate) * value

    mlp = SimpleNamespace(fc1=up, fc2=down, act_fn=activate)
    x = torch.randn(rows, op._K, device="npu", dtype=torch.bfloat16)
    reference = down(activate(up(x)[0]))[0]
    assert op.configure_int8_mlp(mlp)
    for layer in (up, down):
        layer.weight = layer.quant_method.weight_layout.pack(layer.weight)
    with patch.object(vendor, "h3_fc1_swiglu_quant", wraps=vendor.h3_fc1_swiglu_quant) as fused:
        actual = op.try_int8_mlp(mlp, x)
    assert fused.call_count == (0 if rows == 33 else 1)
    if rows == 33:
        assert actual is None
        torch.testing.assert_close(down(activate(up(x)[0]))[0], reference, rtol=0, atol=0)
    else:
        assert actual is not None
        assert (actual.float() - reference.float()).norm() / reference.float().norm() < 0.03

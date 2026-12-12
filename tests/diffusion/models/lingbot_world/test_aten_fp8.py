# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU coverage of LingBot's optional immutable FP8 column scales."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.lingbot_world import aten_fp8

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _model(sp_size=2):
    method_type = type("Fp8PerTensorOnlineLinearMethod", (), {})
    kernel_type = type("CutlassFP8ScaledMMLinearKernel", (), {})

    def linear(k=5120, n=5120):
        layer = torch.nn.Module()
        layer.tp_size, layer.skip_bias_add = 1, False
        layer.weight = SimpleNamespace(is_cuda=True, shape=(k, n), stride=lambda: (1, k), dtype=torch.float8_e4m3fn)
        layer.weight_scale = torch.nn.Parameter(torch.tensor([k / n]), requires_grad=False)
        layer.bias = torch.zeros(n, dtype=torch.bfloat16)
        layer.quant_method = method_type()
        kernel = layer.quant_method.fp8_linear = kernel_type()
        kernel.config = SimpleNamespace(activation_quant_key=aten_fp8.kFp8DynamicTokenSym)
        kernel.layer_param_names = ["weight", "weight_scale", "input_scale", "input_scale_ub"]
        return layer

    return SimpleNamespace(
        blocks=[
            SimpleNamespace(
                self_attn=SimpleNamespace(ulysses_world_size=sp_size, _sp2_weight=object(), o=linear()),
                cross_attn=SimpleNamespace(q=linear(), o=linear()),
                ffn=[linear(n=13824), None, linear(k=13824)],
            )
            for _ in range(40)
        ]
    )


@pytest.mark.parametrize("sp_size", [2, 4])
def test_sp2_fixed_scale_scope_and_ownership(monkeypatch, sp_size):
    monkeypatch.setattr(aten_fp8.envs, "VLLM_BATCH_INVARIANT", False)
    model = _model(sp_size)
    assert aten_fp8.install(model) == 200
    for block in model.blocks:
        for layer in (block.ffn[0], block.ffn[2], block.self_attn.o, block.cross_attn.q, block.cross_attn.o):
            kernel = layer.quant_method.fp8_linear
            assert list(layer.state_dict()) == ["weight_scale"]
            assert kernel.apply_scaled_mm is aten_fp8._apply_scaled_mm
            columns = layer.get_buffer(kernel.layer_param_names[1])
            assert columns.is_contiguous() and columns.dtype == torch.float32
            assert torch.equal(columns, layer.weight_scale.expand(1, layer.weight.shape[1]))


def test_sp2_fixed_scale_rejects_incomplete_installation(monkeypatch):
    monkeypatch.setattr(aten_fp8.envs, "VLLM_BATCH_INVARIANT", False)
    model = _model()
    del model.blocks[-1].self_attn._sp2_weight
    with pytest.raises(ValueError, match="immutable gathered"):
        aten_fp8.install(model)
    assert not hasattr(model.blocks[0].self_attn.o, "_lingbot_fp8_columns")


@pytest.mark.parametrize("local_tokens", [2340, 1170])
def test_sp2_fixed_columns_and_dynamic_activation_scale(monkeypatch, local_tokens):
    seen = []

    def scaled_mm(x, weight, scale, columns, *, bias, out_dtype, use_fast_accum):
        assert use_fast_accum and out_dtype == torch.bfloat16 and columns.is_contiguous()
        seen.append(columns)
        return ((x.float() * scale) @ (weight.float() * columns) + bias).to(out_dtype)

    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
    x = torch.ones((local_tokens, 32), dtype=torch.float8_e4m3fn)
    weight = torch.ones((64, 32), dtype=torch.float8_e4m3fn).t()
    scale = torch.ones((local_tokens, 1))
    bias = torch.zeros(64, dtype=torch.bfloat16)
    fixed = torch.full((1, 64), 0.25)
    shape = (1, local_tokens, 64)

    def run():
        return aten_fp8._apply_scaled_mm(
            A=x, B=weight, As=scale, Bs=fixed, bias=bias, out_dtype=torch.bfloat16, output_shape=shape
        )

    expected = torch.full(shape, 8.0, dtype=torch.bfloat16)
    assert torch.equal(expected, run())
    assert seen[-1].data_ptr() == fixed.data_ptr()
    scale.mul_(2)
    assert torch.equal(2 * expected, run())

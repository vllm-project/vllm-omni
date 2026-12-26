# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend A3 real integer GEMM oracle and NativeIntLinear/Method NPU tests."""

import importlib
import os

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_marks
from vllm_omni.platforms.npu.quant.minimax_h3_int import native_int_linear, prepare_integer_weight
from vllm_omni.quantization.npu_int import NativeIntLinear, NativeIntLinearMethod
from vllm_omni.quantization.npu_mx import resolve_npu_quant_family

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A3"}, num_cards=1)]


@pytest.fixture(scope="module")
def a3_device() -> torch.device:
    fail_or_skip = pytest.fail if os.environ.get("BUILDKITE") else pytest.skip
    try:
        importlib.import_module("torch_npu")
        if not torch.npu.is_available() or resolve_npu_quant_family() != "int":
            fail_or_skip("requires an Ascend A3 integer NPU")
    except (ImportError, ValueError) as exc:
        fail_or_skip(str(exc))
    return torch.device("npu:0")


def _ref(x, codes, scales, qs, bits, bias, w=None, k=0):
    bcpu, qmax = x.cpu().to(torch.bfloat16).float(), 7.0 if bits == 4 else 127.0
    sx_ref = bcpu.abs().amax(-1) / qmax
    sx_safe = torch.where(sx_ref == 0, torch.ones_like(sx_ref), sx_ref)
    qx_ref = torch.round(bcpu / sx_safe[:, None]).clamp(-qmax, qmax)
    if w is None:
        qx_cpu, sxc = qx_ref, sx_safe
    else:
        import torch_npu

        bridge = F.pad(x.to(torch.bfloat16), (0, w.shape[1] * (8 if bits == 4 else 1) - k))
        qx, sx = torch_npu.npu_dynamic_quant(bridge, dst_type=torch.quint4x2 if bits == 4 else torch.int8)
        c4 = (qx.cpu().to(torch.int64).unsqueeze(-1) >> torch.arange(0, 32, 4)) & 15
        qx_cpu = ((c4 - (c4 >= 8).to(torch.int64) * 16).flatten(-2).float() if bits == 4 else qx.cpu().float())[:, :k]
        torch.testing.assert_close(sx.cpu(), sx_ref, rtol=1e-5, atol=1e-6)
        assert ((qx_cpu - qx_ref).abs() <= 1).all()
        sxc = sx.cpu()
    acc, n = qx_cpu.double() @ codes.double().T, codes.shape[0]
    if bits == 4:
        assert qs is not None
        qsc = qs[:n].cpu()
        ref = (acc * qsc.double()).half().float() * sxc[:, None] * (scales / qsc)[None, :]
    else:
        ref = (acc.float() * sxc[:, None] * scales[None, :]).bfloat16().float()
    return ref.to(x.dtype) + bias.cpu()


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("n,k", [(35, 65), (65568, 64), (33, 16384)])
@torch.no_grad()
def test_actual_integer_operands_scale_offsets_padding_and_float_boundaries(a3_device, bits, dtype, n, k):
    torch.manual_seed(113)
    codes = torch.randint(-8 if bits == 4 else -127, 8 if bits == 4 else 128, (n, k), dtype=torch.int8)
    scales = (torch.arange(n) % 31 + 1).float() * 0.00010003
    w, s, qs = prepare_integer_weight(codes, scales, bits)
    w, s = torch.cat((torch.zeros_like(w[:3]), w)).to(a3_device)[3:], torch.cat((torch.ones(3), s)).to(a3_device)[3:]
    qs = None if qs is None else torch.cat((torch.ones(3), qs)).to(a3_device)[3:]
    base = torch.randn(4, k * 2)
    base[0], base[1], base[2] = 0, base[1] * 1e-5, base[2] * 20
    x, bias = base.to(a3_device, dtype)[:, ::2], torch.linspace(-0.1, 0.1, n, device=a3_device, dtype=dtype)
    y = native_int_linear(x, w, s, bits, bias, n, k, qs)
    assert y.dtype == dtype and y.shape == (4, n) and torch.isfinite(y).all()
    torch.testing.assert_close(y.cpu(), _ref(x, codes, scales, qs, bits, bias, w, k), rtol=0.008, atol=0.003)
    assert F.layer_norm(y.float(), (n,)).dtype == torch.float32


@pytest.mark.parametrize("bits", [4, 8])
@torch.no_grad()
def test_native_int_linear_and_method_device_move_and_dispatch(a3_device, bits, monkeypatch):
    torch.manual_seed(71)
    n, k, wdt = 35, 65, torch.int32 if bits == 4 else torch.int8
    codes = torch.randint(-8 if bits == 4 else -127, 8 if bits == 4 else 128, (n, k), dtype=torch.int8)
    scales = (torch.arange(n) % 19 + 1).float() * 0.0025

    def _check(wt, sc, qs):
        assert wt.device == sc.device == a3_device and wt.dtype == wdt and sc.dtype == torch.float32
        assert (qs is not None and qs.device == a3_device and qs.dtype == torch.float32) if bits == 4 else qs is None

    lin = NativeIntLinear(torch.nn.Linear(k, n, bias=True), bits, codes, scales).to(a3_device).bfloat16()
    _check(lin.packed_weight, lin.weight_scale, lin.qmm_scale)
    x = ((torch.arange(4 * k) % 15) - 7).reshape(4, k).to(a3_device, torch.bfloat16)
    y_lin = lin(x)
    ref = _ref(x, codes, scales, lin.qmm_scale, bits, lin.bias)
    torch.testing.assert_close(y_lin.cpu(), ref, rtol=0.008, atol=0.003)
    tp = type("_T", (), {"rank_in_group": 0, "world_size": 1})()
    monkeypatch.setattr("vllm.distributed.parallel_state.get_tp_group", lambda: tp)
    method, layer = NativeIntLinearMethod(bits), torch.nn.Module()
    method.create_weights(layer, k, [n], k, n, torch.bfloat16)
    layer.weight.copy_(codes)
    layer.weight_scale.copy_(scales[:, None])
    method.process_weights_after_loading(layer)
    layer.to(a3_device).bfloat16()
    _check(layer.weight, layer.weight_scale, layer.qmm_scale)
    torch.testing.assert_close(method.apply(layer, x, lin.bias).cpu(), y_lin.cpu(), rtol=0, atol=0)

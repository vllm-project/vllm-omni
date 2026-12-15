# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""INT8 SM100 fallback kernels and the Cosmos3 MAPS INT8 A16 path on a real GPU."""

import types

import pytest
import torch
from pytest_mock import MockerFixture
from torch.nn import Module, Parameter
from vllm import _custom_ops as ops

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.cosmos3.mixed_precision.strategy import Int8W8A8W8A16Strategy
from vllm_omni.quantization import build_quant_config
from vllm_omni.quantization.int8_config import Int8LinearMethod
from vllm_omni.quantization.int8_sm100 import Int8Sm100ScaledMMLinearKernel
from vllm_omni.quantization.int8_sm100_triton import (
    dequant_weight_bf16,
    dynamic_per_token_quant,
    int8_scale_epilogue,
)

pytestmark = [pytest.mark.full_model, pytest.mark.diffusion]

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA GPU")
requires_sm100 = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10),
    reason="Requires an SM100 GPU",
)


def _weight_quant(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = w.abs().amax(dim=1, keepdim=True)
    q = torch.round(w * (127.0 / amax)).clamp(-128, 127).to(torch.int8)
    return q, amax / 127.0


def _torch_epilogue(acc, x_scale, w_scale, bias, out_dtype):
    out = acc.float() * x_scale.reshape(-1, 1).float() * w_scale.reshape(1, -1).float()
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype)


def _sm100_layer(n: int, k: int, input_scale: float | None = None):
    w_q, w_s = _weight_quant(torch.randn(n, k, device="cuda"))
    layer = Module()
    layer.weight = Parameter(w_q.t(), requires_grad=False)
    layer.weight_scale = Parameter(w_s, requires_grad=False)
    layer.input_scale = None
    if input_scale is not None:
        layer.input_scale = Parameter(torch.tensor([input_scale], device="cuda"), requires_grad=False)
    kernel = object.__new__(Int8Sm100ScaledMMLinearKernel)
    kernel.config = types.SimpleNamespace(input_symmetric=True)
    kernel.layer_param_names = ["weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj"]
    return kernel, layer, w_q, w_s


@hardware_test(res={"cuda": ["H100", "B200"]})
@requires_sm100
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("m", [4, 64])
def test_sm100_kernel_matches_dequantized_reference(m: int, static: bool) -> None:
    torch.manual_seed(0)
    k, n = 256, 128
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    input_scale = float(x.abs().max()) / 127 if static else None
    kernel, layer, w_q, w_s = _sm100_layer(n, k, input_scale)
    out = kernel.apply_weights(layer, x)
    if static:
        x_q, x_s, _ = ops.scaled_int8_quant(x, layer.input_scale, None, symmetric=True)
    else:
        x_q, x_s, _ = ops.scaled_int8_quant(x, None, None, symmetric=True)
    acc = (x_q.double() @ w_q.double().t()).to(torch.int32)
    expected = _torch_epilogue(acc, x_s, w_s, None, torch.bfloat16)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, expected)


@hardware_test(res={"cuda": ["H100", "B200"]})
@requires_sm100
@pytest.mark.parametrize("static", [False, True])
def test_sm100_kernel_pre_quant_scale_matches_scaled_input(static: bool) -> None:
    torch.manual_seed(0)
    k, n = 512, 256
    x = torch.randn(64, k, device="cuda", dtype=torch.bfloat16)
    pq = torch.rand(k, device="cuda") + 0.5
    kernel, layer, _, _ = _sm100_layer(n, k, float((x * pq).abs().max()) / 127 if static else None)
    fused = kernel.apply_weights(layer, x, pre_quant_scale=pq)
    unfused = kernel.apply_weights(layer, (x * pq.to(x.dtype)).contiguous())
    assert torch.equal(fused, unfused)


@hardware_test(res={"cuda": ["H100", "B200"]})
@requires_cuda
@pytest.mark.parametrize("m,k", [(1, 256), (37, 4096), (300, 12288)])
def test_triton_quant_matches_scaled_int8_quant(m: int, k: int) -> None:
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    q_ref, s_ref, _ = ops.scaled_int8_quant(x, None, None, symmetric=True)
    q, s = dynamic_per_token_quant(x)
    assert torch.equal(q, q_ref)
    assert torch.equal(s, s_ref)


@hardware_test(res={"cuda": ["H100", "B200"]})
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m,k", [(1, 256), (37, 4096), (300, 12288)])
def test_triton_quant_fused_pre_quant_scale_bit_identical(m: int, k: int, dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    pq = torch.rand(k, device="cuda", dtype=torch.float32) * 3 + 0.1
    q_ref, s_ref = dynamic_per_token_quant((x * pq.to(x.dtype)).contiguous())
    q, s = dynamic_per_token_quant(x, pq)
    assert torch.equal(q, q_ref)
    assert torch.equal(s, s_ref)


@hardware_test(res={"cuda": ["H100", "B200"]})
@requires_cuda
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("static_scale", [False, True])
def test_triton_epilogue_matches_torch_epilogue(with_bias: bool, static_scale: bool, out_dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    m, n = 53, 300
    acc = torch.randint(-(2**20), 2**20, (m, n), device="cuda", dtype=torch.int32)
    x_s = torch.rand(1 if static_scale else m, 1, device="cuda") + 0.01
    w_s = torch.rand(n, 1, device="cuda") + 0.01
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16) if with_bias else None
    out = int8_scale_epilogue(acc, x_s, w_s, bias, out_dtype)
    assert out.dtype == out_dtype
    assert torch.equal(out, _torch_epilogue(acc, x_s, w_s, bias, out_dtype))


@hardware_test(res={"cuda": ["H100", "B200"]})
@requires_cuda
@pytest.mark.parametrize("stored_view", [True, False])
@pytest.mark.parametrize("k,n", [(4096, 1024), (4096, 4096), (12288, 4096), (300, 70)])
@pytest.mark.parametrize("smooth", [False, True])
def test_dequant_weight_matches_torch_reference(smooth: bool, k: int, n: int, stored_view: bool) -> None:
    torch.manual_seed(0)
    q = torch.randint(-128, 128, (n, k), dtype=torch.int8, device="cuda")
    q_kn = q.t() if stored_view else q.t().contiguous()
    w_s = torch.rand(n, 1, device="cuda") + 0.01
    pq = torch.rand(k, device="cuda") + 0.5 if smooth else None
    dense = dequant_weight_bf16(q_kn, w_s, pq)
    ref = q_kn.float() * w_s.reshape(1, -1)
    if smooth:
        ref = ref * pq.reshape(-1, 1)
    assert dense.is_contiguous()
    assert torch.equal(dense, ref.t().to(torch.bfloat16))


@hardware_test(res={"cuda": ["H100", "B200"]})
@requires_cuda
@pytest.mark.parametrize("smooth", [False, True])
def test_int8_materialize_cuda_matches_cpu(smooth: bool) -> None:
    torch.manual_seed(0)
    n, k, pad = 96, 160, 32

    def layer_on(device: str) -> Module:
        layer = Module()
        layer.output_size_per_partition = n
        layer.input_size_per_partition = k
        layer.weight = weight.to(device)
        layer.weight_scale = scale.to(device)
        if smooth:
            layer.pre_quant_scale = pre_quant_scale.to(device)
        return layer

    weight = torch.randint(-128, 128, (k + pad, n + pad), dtype=torch.int8)
    scale = torch.rand(n, 1) + 0.01
    pre_quant_scale = torch.rand(k) + 0.5
    strategy = Int8W8A8W8A16Strategy()
    dense = strategy.materialize(layer_on("cuda"))
    assert dense.shape == (n, k)
    assert torch.equal(dense.cpu(), strategy.materialize(layer_on("cpu")))


@pytest.fixture
def _tp_stub(mocker: MockerFixture):
    group = mocker.Mock(rank_in_group=0, world_size=1)
    mocker.patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=0, create=True)
    mocker.patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=1, create=True)
    mocker.patch("vllm.distributed.parallel_state.get_tp_group", return_value=group)


def _loaded_linear(config, shards: tuple[int, ...], k: int):
    method = Int8LinearMethod(config)
    layer = Module()
    method.create_weights(
        layer,
        input_size_per_partition=k,
        output_partition_sizes=list(shards),
        input_size=k,
        output_size=sum(shards),
        params_dtype=torch.bfloat16,
        weight_loader=None,
    )
    layer.to("cuda")
    w_q, w_s = _weight_quant(torch.randn(sum(shards), k, device="cuda"))
    layer.weight.data.copy_(w_q)
    layer.weight_scale.data.copy_(w_s)
    if hasattr(layer, "input_scale"):
        layer.input_scale.data.copy_(0.02 * torch.arange(1, len(shards) + 1, device="cuda"))
    if hasattr(layer, "pre_quant_scale"):
        layer.pre_quant_scale.data.copy_(torch.rand(k, device="cuda") + 0.5)
    method.process_weights_after_loading(layer)
    return method, layer, w_q


@hardware_test(res={"cuda": ["H100", "B200"]})
@requires_sm100
@pytest.mark.parametrize(
    "scheme,smoothquant,shards",
    [("dynamic", False, (256,)), ("dynamic", True, (256,)), ("static", False, (64, 64, 128)), ("static", True, (256,))],
)
def test_sm100_int8_linear_method_loads_and_matches_reference(_tp_stub, scheme, smoothquant, shards) -> None:
    torch.manual_seed(0)
    k = 512
    config = build_quant_config(
        "int8", is_checkpoint_int8_serialized=True, activation_scheme=scheme, smoothquant=smoothquant
    )
    method, layer, w_q = _loaded_linear(config, shards, k)
    assert type(method.int8_linear) is Int8Sm100ScaledMMLinearKernel
    assert tuple(layer.weight.shape) == (k, sum(shards))
    if scheme == "static":
        assert layer.input_scale.numel() == 1
        assert float(layer.input_scale) == pytest.approx(0.02 * len(shards))
    x = torch.randn(2, 40, k, device="cuda", dtype=torch.bfloat16)
    out = method.apply(layer, x)
    x_in = x.reshape(-1, k)
    if smoothquant:
        x_in = x_in * layer.pre_quant_scale.to(x.dtype)
    input_scale = layer.input_scale if scheme == "static" else None
    x_q, x_s, _ = ops.scaled_int8_quant(x_in.contiguous(), input_scale, None, symmetric=True)
    acc = (x_q.double() @ w_q.double().t()).to(torch.int32)
    expected = _torch_epilogue(acc, x_s, layer.weight_scale, None, torch.bfloat16)
    assert out.shape == (2, 40, sum(shards))
    assert torch.equal(out.reshape(-1, sum(shards)), expected)


@hardware_test(res={"cuda": ["H100", "B200"]})
@requires_cuda
def test_int8_apply_high_peak_is_one_dense_weight() -> None:
    torch.manual_seed(0)
    n, k, m = 24576, 4096, 1024
    layer = Module()
    layer.output_size_per_partition = n
    layer.input_size_per_partition = k
    layer.weight = torch.randint(-128, 128, (n, k), dtype=torch.int8, device="cuda").t()
    layer.weight_scale = torch.rand(n, 1, device="cuda") + 0.01
    layer.pre_quant_scale = torch.rand(k, device="cuda") + 0.5
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    strategy = Int8W8A8W8A16Strategy()
    strategy.apply_high(layer, x, None)
    torch.accelerator.synchronize()
    base = torch.accelerator.memory_allocated()
    torch.accelerator.reset_peak_memory_stats()
    out = strategy.apply_high(layer, x, None)
    torch.accelerator.synchronize()
    dense_bytes = n * k * 2
    out_bytes = out.numel() * out.element_size()
    peak = torch.accelerator.max_memory_allocated() - base
    assert torch.accelerator.memory_allocated() - base == out_bytes
    assert dense_bytes + out_bytes <= peak <= dense_bytes + out_bytes + (1 << 20)

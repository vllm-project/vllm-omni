# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys

import pytest
import torch

from vllm_omni.diffusion.layers import npu_quantmm_swiglu as fusion

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("serialized", [False, True], ids=["online", "offline"])
@pytest.mark.parametrize(
    ("offload_options", "can_fuse", "nz_timing"),
    [
        ({}, True, "load"),
        ({"enable_layerwise_offload": True}, True, None),
        ({"enable_distributed_layerwise_offload": True}, False, None),
        ({"diffusion_offload_config": {"mode": "layer", "components": ["text_encoder"]}}, True, "forward"),
        ({"diffusion_offload_config": {"mode": "module", "components": ["text_encoder"]}}, True, "forward"),
        ({"diffusion_offload_config": {"mode": "module", "components": ["dit"]}}, False, None),
    ],
    ids=["resident", "layerwise", "distributed", "layer-encoder", "module-encoder", "module-dit"],
)
@pytest.mark.parametrize(("quantize_fc1", "quantize_fc2"), [(True, False), (False, True), (True, True)])
def test_dit_mxfp8_fusion_policy(mocker, serialized, offload_options, can_fuse, nz_timing, quantize_fc1, quantize_fc2):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
    from vllm_omni.quantization.mxfp8_config import (
        DiffusionMXFP8Config,
        NPUMxfp8LinearMethod,
        NPUMxfp8OnlineLinearMethod,
    )

    quant_config = DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=serialized)
    method = NPUMxfp8LinearMethod if serialized else NPUMxfp8OnlineLinearMethod
    for name, quantized in (("MergedColumnParallelLinear", quantize_fc1), ("RowParallelLinear", quantize_fc2)):
        layer = torch.nn.Module()
        layer.tp_size = 1
        layer.quant_method = method(quant_config) if quantized else UnquantizedLinearMethod()
        mocker.patch.object(blocks, name, return_value=layer)

    config = OmniDiffusionConfig(additional_config={"minimax_h3_dit_quantmm_swiglu": True}, **offload_options)
    with set_current_diffusion_config(config):
        mlp = blocks.MiniMaxH3MLP(blocks.MiniMaxH3DiTArchConfig(), quant_config, prefix="mlp")

    eligible = quantize_fc1 and quantize_fc2
    assert mlp._quantmm_swiglu_enabled is (eligible and can_fuse)
    assert getattr(mlp.fc1, "_prepare_nz_for_quantmm_swiglu", False) is (eligible and nz_timing == "load")
    assert mlp._prepare_nz_on_first_use is (eligible and nz_timing == "forward")


@pytest.fixture
def dit_mlp_and_input(mocker):
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3MLP
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config, NPUMxfp8LinearMethod

    mlp = MiniMaxH3MLP.__new__(MiniMaxH3MLP)
    torch.nn.Module.__init__(mlp)
    dev = mocker.Mock(spec=torch.device, type="npu")
    x = mocker.Mock(spec=torch.Tensor, shape=(8, 64), device=dev, dtype=torch.bfloat16)
    x.numel.return_value = 512
    for name, shape in (("fc1", (64, 256)), ("fc2", (128, 64))):
        layer = torch.nn.Module()
        layer.weight = mocker.Mock(spec=torch.Tensor, shape=shape, ndim=2, device=dev)
        layer.weight_scale = mocker.Mock(spec=torch.Tensor, device=dev)
        layer.bias = None
        layer.quant_method = NPUMxfp8LinearMethod(DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=True))
        layer._already_called_process_weights_after_loading = True
        setattr(mlp, name, layer)
    mlp.eval()
    mlp._quantmm_swiglu_enabled = True
    mlp._prepare_nz_on_first_use = False
    return mlp, x


def test_dit_uses_restored_nd_weight_and_requires_nz_for_resident_weight(mocker, dit_mlp_and_input):
    mlp, x = dit_mlp_and_input
    fused = mocker.patch.object(fusion, "try_quantmm_swiglu", return_value=(object(), object()))
    down = mocker.patch.object(mlp.fc2.quant_method, "_quant_matmul", return_value=torch.empty(8, 64))

    assert mlp._try_quantmm_swiglu(x).shape == (8, 64)
    fused.assert_called_once_with(x, mlp.fc1.weight, mlp.fc1.weight_scale, mlp.fc1.quant_method._quantize_activation)
    down.assert_called_once_with(*fused.return_value, mlp.fc2, None, x.dtype)

    mlp.fc1._prepare_nz_for_quantmm_swiglu = True
    assert mlp._try_quantmm_swiglu(x) is None
    mlp.fc1._quantmm_swiglu_nz_ready = True
    mlp.fc2.weight_scale.device = torch.device("cpu")
    assert mlp._try_quantmm_swiglu(x) is None
    assert fused.call_count == 1


@pytest.mark.parametrize("nz_available", [True, False])
def test_encoder_offload_prepares_resident_nz_once_on_device(mocker, dit_mlp_and_input, nz_available):
    mlp, x = dit_mlp_and_input
    mlp._prepare_nz_on_first_use = True
    weight = mlp.fc1.weight
    nd = weight.data
    nz = mocker.Mock(spec=torch.Tensor) if nz_available else None
    prepare = mocker.patch.object(fusion, "prepare_quantmm_swiglu_nz", return_value=nz)
    fused = mocker.patch.object(fusion, "try_quantmm_swiglu", return_value=(object(), object()))
    mocker.patch.object(mlp.fc2.quant_method, "_quant_matmul", return_value=torch.empty(8, 64))

    weight.device = torch.device("cpu")
    assert mlp._try_quantmm_swiglu(x) is None
    prepare.assert_not_called()
    weight.device = x.device

    if nz_available:
        for _ in range(2):
            assert mlp._try_quantmm_swiglu(x).shape == (8, 64)
        assert weight.data is nz
        assert fused.call_count == 2
    else:
        assert mlp._try_quantmm_swiglu(x) is None
        assert weight.data is nd
        assert not mlp._quantmm_swiglu_enabled
        fused.assert_not_called()
    prepare.assert_called_once_with(nd)


def test_optional_package_missing_keeps_existing_kernel(monkeypatch):
    fusion._runtime.cache_clear()
    monkeypatch.setattr(fusion, "is_a5", lambda: True)
    monkeypatch.setitem(sys.modules, "cann_ops_nn", None)
    try:
        assert fusion._runtime() is None
    finally:
        fusion._runtime.cache_clear()


@pytest.mark.parametrize("format_after_cast", [2, 29])
def test_prepare_dit_weight_checks_the_actual_format(monkeypatch, mocker, format_after_cast):
    device = mocker.Mock(spec=torch.device, type="npu")
    weight = mocker.Mock(spec=torch.Tensor, device=device, dtype=torch.float8_e4m3fn)
    npu = mocker.Mock()
    npu.get_npu_format.side_effect = (2, format_after_cast)
    monkeypatch.setattr(fusion, "_runtime", lambda: (mocker.Mock(), npu))

    result = fusion.prepare_quantmm_swiglu_nz(weight)

    npu.npu_format_cast.assert_called_once_with(weight, 29, customize_dtype=torch.float8_e4m3fn)
    assert result is (npu.npu_format_cast.return_value if format_after_cast == 29 else None)


@pytest.mark.parametrize(
    ("failure", "fallback"),
    [
        pytest.param(RuntimeError("activationType swiglu is not supported"), True, id="unsupported-activation"),
        pytest.param(
            TypeError("got an unexpected keyword argument 'activation_type'"), True, id="old-activation-keyword"
        ),
        pytest.param(TypeError("got an unexpected keyword argument 'x2scale_dtype'"), True, id="old-scale-keyword"),
        pytest.param(RuntimeError("undefined symbol: aclnnQuantMatmulActivationQuant"), True, id="missing-symbol"),
        pytest.param(
            RuntimeError(
                "ninja is required to JIT compile operator 'quant_matmul_activation_quant', please install it"
            ),
            True,
            id="missing-ninja",
        ),
        pytest.param(
            RuntimeError("Failed to JIT compile operator 'quant_matmul_activation_quant': missing compiler header"),
            True,
            id="unavailable-extension",
        ),
        pytest.param(
            RuntimeError("Failed to JIT compile operator 'other_operator': error"), False, id="other-operator"
        ),
        pytest.param(RuntimeError("out of memory"), False, id="oom"),
        pytest.param(None, False, id="available"),
    ],
)
def test_fused_dispatch_only_recovers_unavailable_runtime(monkeypatch, mocker, failure, fallback):
    dev = mocker.Mock(spec=torch.device, type="npu")
    x = mocker.Mock(spec=torch.Tensor, device=dev, dtype=torch.bfloat16, ndim=2, shape=(8, 64))
    x.numel.return_value = 512
    weight = mocker.Mock(spec=torch.Tensor, device=dev, dtype=torch.float8_e4m3fn, ndim=2, shape=(64, 128))
    e8m0_code = 293
    scales = mocker.Mock(spec=torch.Tensor, device=dev, dtype=torch.uint8, shape=(1, 128, 2))
    npu = mocker.Mock(float8_e4m3fn=292, float8_e8m0fnu=e8m0_code)
    op = mocker.Mock(return_value=(object(), object()))
    quantize = mocker.Mock(return_value=(object(), object()))
    monkeypatch.setattr(fusion, "_runtime_unavailable", False)
    monkeypatch.setattr(fusion, "_runtime", lambda: None)
    x.dtype = torch.float32
    assert fusion.try_quantmm_swiglu(x, weight, scales, quantize, activation_dtype=torch.bfloat16) is None
    x.to.assert_not_called()
    x.reshape.assert_not_called()
    quantize.assert_not_called()
    x.dtype = torch.bfloat16
    monkeypatch.setattr(fusion, "_runtime", lambda: (op, npu))

    op.side_effect = failure
    if failure is None:
        assert fusion.try_quantmm_swiglu(x, weight, scales, quantize) == op.return_value
        assert op.call_args.kwargs["activation_type"] == "swiglu"
        assert op.call_args.kwargs["x2scale_dtype"] == e8m0_code
    elif not fallback:
        with pytest.raises(type(failure)) as exc:
            fusion.try_quantmm_swiglu(x, weight, scales, quantize)
        assert exc.value is failure
        assert not fusion._runtime_unavailable
    else:
        assert fusion.try_quantmm_swiglu(x, weight, scales, quantize) is None
        assert fusion.try_quantmm_swiglu(x, weight, scales, quantize) is None
        assert op.call_count == 1
        assert quantize.call_count == 1

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn as nn

from tests.helpers.mark import hardware_marks, hardware_test
from vllm_omni.diffusion.models.magi2.turbo_vae import _RMSNorm

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@pytest.fixture
def sd():
    mindiesd = pytest.importorskip("mindiesd")
    if not hasattr(mindiesd, "channel_rms_norm_act"):
        pytest.skip("MindIE-SD with channel_rms_norm_act is required")
    return mindiesd


@pytest.mark.parametrize(
    "activation",
    [
        pytest.param(nn.ReLU(), marks=hardware_marks(res={"npu": "A2"}), id="A2"),
        pytest.param(nn.SiLU(), marks=hardware_marks(res={"npu": "A3"}), id="A3"),
    ],
)
@torch.inference_mode()
def test_turbo_norm_skips_mindiesd_on_a2_a3(monkeypatch, activation):
    sd = Mock()
    monkeypatch.setitem(sys.modules, "mindiesd", sd)
    x = torch.randn(1, 512, 2, 8, 16, dtype=torch.bfloat16, device="npu")
    norm = _RMSNorm()
    expected = activation((x * torch.rsqrt(x.float().pow(2).mean(1, keepdim=True) + norm.eps)).to(x.dtype))
    actual = norm(x, activation)
    sd.channel_rms_norm_act.assert_not_called()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@hardware_test(res={"npu": "A5"})
@pytest.mark.parametrize("channels", [64, 128, 256, 512])
@pytest.mark.parametrize("activation", [None, nn.SiLU(), nn.ReLU()])
@pytest.mark.parametrize("tail", [False, True])
@torch.inference_mode()
def test_turbo_norm_on_ascend(sd, channels, activation, tail):
    from vllm_omni.diffusion.models.magi2.layers.npu import turbo_vae_norm

    eps = 1e-6 if activation is None else 1e-8
    torch.manual_seed(77)
    shape = (2, channels, 3, 13, 19) if tail else (1, channels, 2, 8, 16)
    x = torch.randn(shape, dtype=torch.bfloat16, device="npu")
    if tail:
        x = x.transpose(-1, -2)
        x[0].zero_()
        x[1, :, :1].mul_(1e-5)

    from mindiesd.layers import _channel_rms_norm_triton as backend

    with patch.object(turbo_vae_norm, "try_rmsnorm_activation", return_value=None):
        reference = _RMSNorm(eps)(x, activation)
    with patch.object(backend, "launch_channel_rms", wraps=backend.launch_channel_rms) as launch:
        actual = _RMSNorm(eps)(x, activation)
        launch.assert_called_once()
    assert actual.dtype == x.dtype and actual.shape == x.shape
    assert torch.isfinite(actual).all()
    if tail:
        assert torch.equal(actual[0], reference[0])
    relative_l2 = (actual.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-12)
    assert relative_l2.item() < 1e-3
    torch.testing.assert_close(actual, reference, rtol=0.02, atol=0.02)


@hardware_test(res={"npu": "A5"})
@torch.inference_mode()
def test_turbo_norm_unsupported_inputs(sd):
    from mindiesd.layers import _channel_rms_norm_triton as backend

    from vllm_omni.diffusion.models.magi2.layers.npu import turbo_vae_norm

    norm = _RMSNorm()
    for dtype, channels in ((torch.float32, 64), (torch.bfloat16, 48)):
        x = torch.randn(1, channels, 2, 3, 5, dtype=dtype, device="npu")
        with patch.object(turbo_vae_norm, "try_rmsnorm_activation", return_value=None):
            expected = norm(x)
        with (
            patch.object(sd, "channel_rms_norm_act", wraps=sd.channel_rms_norm_act) as op,
            patch.object(backend, "launch_channel_rms") as launch,
        ):
            torch.testing.assert_close(norm(x), expected, rtol=0, atol=0)
            op.assert_called_once_with(x, norm.eps, None, fused=None)
            launch.assert_not_called()


@hardware_test(res={"npu": "A5"})
@torch.inference_mode()
def test_turbo_norm_compile_fallback(sd):
    from vllm_omni.diffusion.models.magi2.layers.npu import turbo_vae_norm

    x = torch.randn(1, 64, 2, 3, 5, dtype=torch.bfloat16, device="npu")
    activation = nn.SiLU()

    with patch.object(turbo_vae_norm, "try_rmsnorm_activation", return_value=None):
        reference = _RMSNorm()(x, activation)

    norm = _RMSNorm()
    with patch.object(sd, "channel_rms_norm_act", wraps=sd.channel_rms_norm_act) as fused:
        norm(x, activation)
        fused.assert_called_once()
        fused.reset_mock()

        compiled = torch.compile(norm, backend="eager", fullgraph=True)
        actual = compiled(x, activation)
        fused.assert_not_called()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@hardware_test(res={"npu": "A5"})
@pytest.mark.parametrize("channels", [64, 128, 256, 512])
@pytest.mark.parametrize("activation", [None, nn.SiLU(), nn.ReLU()])
@pytest.mark.parametrize("transposed", [False, True])
@torch.inference_mode()
def test_turbo_norm_triton_ascend_fallback(channels, activation, transposed):
    from vllm_omni.diffusion.models.magi2.layers.npu import turbo_vae_norm

    eps = 1e-6 if activation is None else 1e-8
    torch.manual_seed(77)
    data = torch.randn((2, channels, 3, 13, 19), dtype=torch.bfloat16, device="npu")
    data[0].zero_()
    data[1, :, :1].mul_(1e-5)
    x = data.transpose(1, 2).contiguous().transpose(1, 2) if transposed else data

    with patch.object(turbo_vae_norm, "try_rmsnorm_activation", return_value=None):
        reference = _RMSNorm(eps)(x, activation)

    act_code = turbo_vae_norm._ACT_CODES[type(activation)]
    actual = turbo_vae_norm._try_triton_rmsnorm_activation(x, eps, act_code)
    assert actual is not None
    assert actual.dtype == x.dtype and actual.shape == x.shape and actual.stride() == x.stride()
    assert torch.isfinite(actual).all()
    assert torch.equal(actual[0], reference[0])
    relative_l2 = (actual.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-12)
    assert relative_l2.item() < 1e-3
    torch.testing.assert_close(actual, reference, rtol=0.02, atol=0.02)


@hardware_test(res={"npu": "A5"})
def test_turbo_norm_triton_ascend_guards_and_dispatch(monkeypatch):
    from vllm_omni.diffusion.models.magi2.layers.npu import turbo_vae_norm

    x = torch.randn((1, 64, 2, 8, 8), dtype=torch.bfloat16, device="npu")
    with patch.object(turbo_vae_norm, "try_rmsnorm_activation", return_value=None):
        with torch.inference_mode():
            ref = _RMSNorm(1e-8)(x, nn.SiLU())

    returned = []
    orig_triton = turbo_vae_norm._try_triton_rmsnorm_activation

    def _spy(*a, **kw):
        res = orig_triton(*a, **kw)
        returned.append(res)
        return res

    monkeypatch.setitem(sys.modules, "mindiesd", None)
    with patch.object(turbo_vae_norm, "_try_triton_rmsnorm_activation", side_effect=_spy):
        with torch.inference_mode():
            out = _RMSNorm(1e-8)(x, nn.SiLU())
    assert len(returned) == 1 and returned[0] is not None
    torch.testing.assert_close(out, ref, rtol=0.02, atol=0.02)

    sd_none = Mock()
    sd_none.channel_rms_norm_act.return_value = None
    monkeypatch.setitem(sys.modules, "mindiesd", sd_none)
    returned.clear()
    with patch.object(turbo_vae_norm, "_try_triton_rmsnorm_activation", side_effect=_spy):
        with torch.inference_mode():
            out_fb = _RMSNorm(1e-8)(x, nn.SiLU())
    assert sd_none.channel_rms_norm_act.call_count == 1
    assert len(returned) == 1 and returned[0] is not None
    torch.testing.assert_close(out_fb, ref, rtol=0.02, atol=0.02)

    x_one = torch.randn((1, 64, 1, 1, 1), dtype=torch.bfloat16, device="npu")
    with torch.inference_mode():
        out_one = turbo_vae_norm._try_triton_rmsnorm_activation(x_one, 1e-8, 0)
    assert out_one is not None and out_one.shape == x_one.shape

    assert turbo_vae_norm._try_triton_rmsnorm_activation(x.transpose(-1, -2), 1e-8, 1) is None
    assert turbo_vae_norm._try_triton_rmsnorm_activation(torch._neg_view(x), 1e-8, 1) is None
    assert turbo_vae_norm._try_triton_rmsnorm_activation(x, float("nan"), 1) is None
    with torch.enable_grad():
        xg = x.detach().clone().requires_grad_(True)
        assert turbo_vae_norm._try_triton_rmsnorm_activation(xg, 1e-8, 1) is None

    import torch_npu

    with patch.object(torch_npu, "get_npu_format", return_value=29):
        assert turbo_vae_norm._try_triton_rmsnorm_activation(x, 1e-8, 1) is None

    with patch.object(torch.compiler, "is_compiling", return_value=True):
        assert turbo_vae_norm._try_triton_rmsnorm_activation(x, 1e-8, 1) is None

    saved = set(turbo_vae_norm._WARMED_SPECS)
    try:
        turbo_vae_norm._WARMED_SPECS.clear()
        with patch.object(turbo_vae_norm, "_is_stream_capturing", return_value=True):
            assert turbo_vae_norm._try_triton_rmsnorm_activation(x, 1e-8, 1) is None
        with torch.inference_mode():
            assert turbo_vae_norm._try_triton_rmsnorm_activation(x, 1e-8, 1) is not None
        dev_idx = turbo_vae_norm._npu_device_index(x.device)
        warmed = list(turbo_vae_norm._WARMED_SPECS)
        assert len(warmed) == 1
        with patch.object(turbo_vae_norm, "_is_stream_capturing", return_value=True):
            with torch.inference_mode():
                assert turbo_vae_norm._try_triton_rmsnorm_activation(x, 1e-8, 1) is not None
        turbo_vae_norm._WARMED_SPECS.clear()
        turbo_vae_norm._WARMED_SPECS.add((dev_idx + 1, *warmed[0][1:]))
        with patch.object(turbo_vae_norm, "_is_stream_capturing", return_value=True):
            assert turbo_vae_norm._try_triton_rmsnorm_activation(x, 1e-8, 1) is None
    finally:
        turbo_vae_norm._WARMED_SPECS.clear()
        turbo_vae_norm._WARMED_SPECS.update(saved)

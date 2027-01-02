# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.distributed import utils
from vllm_omni.diffusion.models.vidu_s3 import dense_refiner, layers
from vllm_omni.diffusion.models.vidu_s3.dense_refiner import RefinerAttention
from vllm_omni.platforms.npu.models import vidu_s3

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def setup_laser(monkeypatch):
    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    monkeypatch.setattr(utils, "get_local_device", lambda: torch.device("meta"))
    monkeypatch.setattr(vidu_s3, "_is_910b", lambda device: True)
    kernel = Mock(side_effect=lambda q, k, v, **kwargs: q)
    monkeypatch.setitem(sys.modules, "mindiesd.layers.flash_attn", SimpleNamespace(attention_forward=kernel))
    fallback = Mock()
    config = SimpleNamespace(
        model_config={"model_variant": "avatar-mini"},
        parallel_config=SimpleNamespace(world_size=1),
    )
    return fallback, config, kernel


@pytest.mark.parametrize(
    "npu,a2,enabled", [(True, True, True), (True, True, False), (True, False, True), (False, False, True)]
)
def test_refiner_caller(setup_laser, monkeypatch, npu, a2, enabled):
    fallback, config, kernel = setup_laser
    config.model_config["enable_refiner_laser_attention"] = enabled
    monkeypatch.setattr(vidu_s3, "_is_910b", lambda device: a2)
    monkeypatch.setattr(dense_refiner, "current_omni_platform", SimpleNamespace(is_npu=lambda: npu))
    factory = Mock(return_value=fallback)
    monkeypatch.setattr(layers, "Attention", factory)
    with torch.device("meta"), set_current_diffusion_config(config):
        layer = RefinerAttention(4096, 32, avatar=True, quantized=False)
        q = torch.empty(1, 32, 16539, 128, dtype=torch.bfloat16)
    assert factory.call_args.kwargs["role"] == "vidu_s3.refiner"
    fallback.side_effect = lambda q, k, v: q
    out = layer.attend(q, q, q)
    assert out.shape == (16539, 32, 1, 128)
    if npu and a2 and enabled:
        kernel.assert_called_once()
        fallback.assert_not_called()
    else:
        fallback.assert_called_once()
        kernel.assert_not_called()


def test_refiner_passes_only_tensors_and_scale_to_adapter(setup_laser, monkeypatch):
    fallback, config, _ = setup_laser
    config.model_config["enable_refiner_laser_attention"] = True
    monkeypatch.setattr(dense_refiner, "current_omni_platform", SimpleNamespace(is_npu=lambda: True))
    monkeypatch.setattr(layers, "Attention", Mock(return_value=fallback))
    adapter = Mock(side_effect=lambda q, k, v, *, scale: q)
    monkeypatch.setattr(vidu_s3, "get_refiner_laser_attention", lambda config: adapter)
    with torch.device("meta"), set_current_diffusion_config(config):
        layer = RefinerAttention(4096, 32, avatar=True, quantized=False)
        q, k, v = (torch.empty(1, 17, 32, 128).transpose(1, 2) for _ in range(3))
    assert layer.attend(q, k, v).shape == (17, 32, 1, 128)
    adapter.assert_called_once_with(q, k, v, scale=128**-0.5)
    fallback.assert_not_called()


@pytest.mark.parametrize("soc", ["Ascend910B2C", "Ascend910B4", "Ascend910_9391", "Ascend950", "Ascend310P3"])
def test_a2_only(monkeypatch, soc):
    npu = SimpleNamespace(get_device_name=lambda device: soc)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu))
    assert vidu_s3._is_910b(SimpleNamespace(type="npu")) == (soc in ("Ascend910B2C", "Ascend910B4"))
    assert not vidu_s3._is_910b(torch.device("cpu"))


@pytest.mark.parametrize("case", ["pro", "editing", "multi", "split", "missing", "unset", "string"])
def test_preserve_default(setup_laser, monkeypatch, case):
    fallback, config, kernel = setup_laser
    cfg = config.model_config
    if case != "unset":
        cfg["enable_refiner_laser_attention"] = True
    if case == "pro":
        cfg["model_variant"] = "avatar-pro"
    elif case == "editing":
        cfg["model_variant"] = "editing-mini"
    elif case == "multi":
        config.parallel_config.world_size = 2
    elif case == "split":
        cfg["text_encoder_device"] = "cuda:1"
    elif case == "missing":
        monkeypatch.setitem(sys.modules, "mindiesd.layers.flash_attn", None)
    elif case == "string":
        cfg["enable_refiner_laser_attention"] = "false"
    monkeypatch.setattr(dense_refiner, "current_omni_platform", SimpleNamespace(is_npu=lambda: True))
    monkeypatch.setattr(layers, "Attention", Mock(return_value=fallback))
    with torch.device("meta"), set_current_diffusion_config(config):
        layer = RefinerAttention(4096, 32, avatar=case != "editing", quantized=False)
    assert layer._laser_attention is None
    kernel.assert_not_called()


@pytest.mark.parametrize(
    "batch,heads,tokens,dim,dtype",
    [
        (1, 32, 16537, 128, torch.bfloat16),
        (1, 32, 3999, 128, torch.bfloat16),
        (2, 8, 1024, 64, torch.float16),
    ],
)
def test_delegate_shape_selection_to_mindiesd(setup_laser, monkeypatch, batch, heads, tokens, dim, dtype):
    fallback, config, kernel = setup_laser
    config.model_config["enable_refiner_laser_attention"] = True
    monkeypatch.setattr(dense_refiner, "current_omni_platform", SimpleNamespace(is_npu=lambda: True))
    monkeypatch.setattr(layers, "Attention", Mock(return_value=fallback))
    with torch.device("meta"), set_current_diffusion_config(config):
        layer = RefinerAttention(heads * dim, heads, avatar=True, quantized=False)
        q = torch.empty(batch, tokens, heads, dim, dtype=dtype).transpose(1, 2)
    assert layer.attend(q, q, q).shape == (tokens, heads, batch, dim)
    kernel.assert_called_once()
    args, kwargs = kernel.call_args
    for arg in args:
        assert arg.shape == (batch, heads, tokens, dim)
        assert arg.is_contiguous()
        assert arg.dtype == dtype
    assert kwargs == dict(
        head_first=True, scale=dim**-0.5, opt_mode="manual", op_type="ascend_laser_attention", layout="BNSD"
    )

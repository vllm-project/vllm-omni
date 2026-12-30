# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.distributed import utils
from vllm_omni.diffusion.models.vidu_s3 import layers
from vllm_omni.platforms.npu.models import vidu_s3

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def setup_laser(monkeypatch):
    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    monkeypatch.setattr(utils, "get_local_device", lambda: torch.device("meta"))
    monkeypatch.setattr(vidu_s3, "_is_910b", lambda device: True)
    kernel = Mock(side_effect=lambda q, k, v, **kwargs: q)
    monkeypatch.setitem(sys.modules, "mindiesd.layers.flash_attn", SimpleNamespace(attention_forward=kernel))
    fallback = Mock(role="vidu_s3.refiner", backend_explicit=False, backend_pref="FLASH_ATTN")
    config = SimpleNamespace(
        model_config={"model_variant": "avatar-mini"},
        parallel_config=SimpleNamespace(world_size=1),
        diffusion_attention_schedule=None,
        diffusion_kv_cache_dtype=None,
    )
    return fallback, config, kernel


@pytest.mark.parametrize("refiner,backbone", [(False, False), (True, False), (False, True), (True, True)])
def test_independent_opt_in(setup_laser, refiner, backbone):
    fallback, config, _ = setup_laser
    if refiner:
        config.model_config["enable_refiner_laser_attention"] = True
    if backbone:
        config.model_config["enable_backbone_laser_attention"] = True
    for stage, enabled in (("refiner", refiner), ("backbone", backbone)):
        fallback.role = f"vidu_s3.{stage}"
        assert (vidu_s3.maybe_wrap_laser_attention(fallback, config) is not fallback) == enabled


@pytest.mark.parametrize("npu", [True, False])
def test_model_config_wiring(setup_laser, monkeypatch, npu):
    fallback, config, _ = setup_laser
    config.model_config["enable_refiner_laser_attention"] = True
    monkeypatch.setattr(layers, "current_omni_platform", SimpleNamespace(is_npu=lambda: npu))
    monkeypatch.setattr(layers, "Attention", Mock(return_value=fallback))
    with set_current_diffusion_config(config):
        layer = layers.select_vidu_video_attention(layers.build_vidu_attention(32, 128, role="vidu_s3.refiner"))
    assert (layer is not fallback) == npu


def test_non_a2_keeps_both_roles(setup_laser, monkeypatch):
    fallback, config, kernel = setup_laser
    monkeypatch.setattr(vidu_s3, "_is_910b", lambda device: False)
    config.model_config.update(enable_refiner_laser_attention=True, enable_backbone_laser_attention=True)
    for role in ("vidu_s3.refiner", "vidu_s3.backbone"):
        fallback.role = role
        assert vidu_s3.maybe_wrap_laser_attention(fallback, config) is fallback
    kernel.assert_not_called()


@pytest.mark.parametrize("soc", ["Ascend910B2C", "Ascend910B4", "Ascend910_9391", "Ascend950", "Ascend310P3"])
def test_a2_only(monkeypatch, soc):
    npu = SimpleNamespace(get_device_name=lambda device: soc)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu))
    assert vidu_s3._is_910b(SimpleNamespace(type="npu")) == (soc in ("Ascend910B2C", "Ascend910B4"))
    assert not vidu_s3._is_910b(torch.device("cpu"))


@pytest.mark.parametrize(
    "case", ["pro", "editing", "multi", "split", "explicit", "schedule", "kv", "env", "missing", "string"]
)
def test_preserve_default(setup_laser, monkeypatch, case):
    fallback, config, _ = setup_laser
    cfg = config.model_config
    cfg["enable_refiner_laser_attention"] = True
    if case == "pro":
        cfg["model_variant"] = "avatar-pro"
    elif case == "editing":
        cfg["model_variant"] = "editing-mini"
    elif case == "multi":
        config.parallel_config.world_size = 2
    elif case == "split":
        cfg["text_encoder_device"] = "cuda:1"
    elif case == "explicit":
        fallback.backend_explicit = True
    elif case == "schedule":
        config.diffusion_attention_schedule = object()
    elif case == "kv":
        config.diffusion_kv_cache_dtype = "fp8"
    elif case == "env":
        monkeypatch.setenv("MINDIE_SD_FA_TYPE", "fused_attn_score")
    elif case == "missing":
        monkeypatch.setitem(sys.modules, "mindiesd.layers.flash_attn", None)
    elif case == "string":
        cfg["enable_refiner_laser_attention"] = "false"
    assert vidu_s3.maybe_wrap_laser_attention(fallback, config) is fallback


@pytest.mark.parametrize("kv", [4767, 7863, 10959, 14055, 17151, 20247, 23360, 16539, 8123])
def test_stock_kernel_layout_and_fallback(setup_laser, kv):
    fallback, config, kernel = setup_laser
    stage = "refiner" if kv == 16539 else "backbone"
    fallback.role = f"vidu_s3.{stage}"
    config.model_config[f"enable_{stage}_laser_attention"] = True
    layer = vidu_s3.maybe_wrap_laser_attention(fallback, config)
    tokens = kv if stage == "refiner" else (1728 if kv == 8123 else 3096)
    q = torch.empty(1, tokens, 32, 128, device="meta", dtype=torch.bfloat16)
    k = q.new_empty(1, kv, 32, 128)
    v = torch.empty_like(k)
    assert layer(q, k, v).shape == q.shape
    args, kwargs = kernel.call_args
    for arg, length in zip(args, (tokens, kv, kv)):
        assert arg.shape == (1, 32, length, 128)
        assert arg.is_contiguous()
        assert arg.dtype == torch.bfloat16
    assert kwargs == dict(
        head_first=True, scale=128**-0.5, opt_mode="manual", op_type="ascend_laser_attention", layout="BNSD"
    )
    for inputs in ((q, k[:, :-1], v), (q, k, v.half()), (q[:, :100], k[:, :100], v[:, :100])):
        assert layer(*inputs) is fallback.return_value
        fallback.assert_called_with(*inputs)
    kernel.assert_called_once()

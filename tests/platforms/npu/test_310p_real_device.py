# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real-device 310P wiring tests.

``test_310p_patches.py`` covers the same contract with fake dependency modules,
which pins the import path but cannot qualify device behavior. These tests run
on a real 310P card and assert the chain end to end: the runtime reports 310P,
``is_310p()`` agrees, and the module-level branches it gates actually select the
310P worker, model runner and patches.

The branches are evaluated at import time, so a detection regression silently
leaves a 310P host on the generic worker/runner with no 310P patch applied.
"""

from __future__ import annotations

import importlib.util

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("vllm_ascend")

import torch_npu
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType, device_type_from_runtime_soc

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.omni, *hardware_marks(res={"npu": "310P"}, num_cards=1)]


@pytest.fixture(scope="module", autouse=True)
def require_real_310p() -> None:
    """Skip rather than fail if the runner is not actually a 310P card."""
    runtime = device_type_from_runtime_soc(torch_npu.npu.get_soc_version())
    if runtime is not AscendDeviceType._310P:
        pytest.skip(f"not a 310P host (runtime device type: {runtime})")


def test_runtime_and_package_agree_on_310p() -> None:
    runtime = device_type_from_runtime_soc(torch_npu.npu.get_soc_version())
    assert runtime is AscendDeviceType._310P
    # vllm-ascend resolves the device from build info; a mismatch means the
    # installed package was built for other hardware.
    assert get_ascend_device_type() is AscendDeviceType._310P


def test_omni_detects_310p_and_not_a5() -> None:
    from vllm_omni.platforms.npu import is_a5
    from vllm_omni.platforms.npu._310p import is_310p

    assert is_310p() is True
    assert is_a5() is False


def test_worker_base_selects_310p_worker() -> None:
    from vllm_ascend._310p.worker_310p import NPUWorker310

    from vllm_omni.platforms.npu.worker.base import OmniNPUWorkerBase

    assert NPUWorker310 in OmniNPUWorkerBase.__mro__


def test_worker_patch_is_applied() -> None:
    from vllm_omni.platforms.npu._310p import apply_patches
    from vllm_omni.platforms.npu._310p import patch as patch_registry

    apply_patches()
    assert patch_registry._WORKER_PATCHED is True


def test_default_diffusion_attn_selector_picks_sdpa_with_mindiesd() -> None:
    from vllm_omni.diffusion.attention import selector
    from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
    from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend
    from vllm_omni.platforms import current_omni_platform
    from vllm_omni.platforms.npu.platform import NPUOmniPlatform

    assert importlib.util.find_spec("mindiesd") is not None, "expected mindiesd to be installed on 310P CI"
    assert isinstance(current_omni_platform, NPUOmniPlatform)
    assert current_omni_platform.supports_diffusion_dense_flash_attention() is False

    backend_path = current_omni_platform.get_diffusion_attn_backend_cls(None, head_size=64)
    assert backend_path == DiffusionAttentionBackendEnum.TORCH_SDPA.get_path()

    selector._cached_get_backend_cls.cache_clear()
    try:
        backend_cls, spec = selector.get_attn_backend_for_role("self", head_size=64)
    finally:
        selector._cached_get_backend_cls.cache_clear()

    assert backend_cls is SDPABackend
    assert spec is None


def test_310p_int8_linear_real_device_accuracy_and_bias_dtype() -> None:
    from vllm_omni.quantization.int8_config import (
        DiffusionInt8Config,
        NPUInt8LinearMethod,
        NPUInt8OnlineLinearMethod,
    )

    assert DiffusionInt8Config.get_supported_act_dtypes() == [torch.float16]

    torch.manual_seed(0)
    weight_fp16 = torch.randn(128, 64, dtype=torch.float16, device="npu")
    x = torch.randn(2, 16, 64, dtype=torch.float16, device="npu")
    bias_fp32 = torch.randn(128, dtype=torch.float32, device="npu")
    ref = F.linear(x.cpu().float(), weight_fp16.cpu().float(), bias_fp32.cpu().float())
    ref_norm = ref.norm().clamp(min=1e-6)

    quant_config = DiffusionInt8Config(activation_scheme="dynamic")

    online_layer = torch.nn.Module()
    online_layer.weight = torch.nn.Parameter(weight_fp16.clone(), requires_grad=False)
    online_layer.orig_dtype = torch.float16
    online_method = NPUInt8OnlineLinearMethod(quant_config)
    online_method.process_weights_after_loading(online_layer)
    assert online_layer.weight.shape == (128, 64)
    assert online_layer.weight.dtype == torch.int8
    assert online_layer.weight.is_contiguous()
    assert online_layer.weight_scale.shape == (128,)
    assert online_layer.weight_scale.dtype == torch.float32
    assert online_layer.weight_scale_fp32.dtype == torch.float32

    online_out = online_method.apply(online_layer, x, bias=bias_fp32)
    assert online_out.shape == (2, 16, 128)
    assert online_out.dtype == torch.float16
    assert torch.isfinite(online_out).all()
    online_rel_rmse = (online_out.cpu().float() - ref).norm() / ref_norm
    assert online_rel_rmse.item() <= 0.05

    qweight, scale = torch_npu.npu_dynamic_quant(weight_fp16)
    offline_layer = torch.nn.Module()
    offline_layer.weight = torch.nn.Parameter(qweight, requires_grad=False)
    offline_layer.weight_scale = torch.nn.Parameter(scale.reshape(128, 1), requires_grad=False)
    offline_layer.orig_dtype = torch.float16
    offline_method = NPUInt8LinearMethod(quant_config)
    offline_method.process_weights_after_loading(offline_layer)
    assert offline_layer.weight.shape == (128, 64)
    assert offline_layer.weight.dtype == torch.int8
    assert offline_layer.weight_scale.shape == (128,)
    assert offline_layer.weight_scale.dtype == torch.float32

    offline_out = offline_method.apply(offline_layer, x, bias=bias_fp32)
    assert offline_out.shape == (2, 16, 128)
    assert offline_out.dtype == torch.float16
    assert torch.isfinite(offline_out).all()
    offline_rel_rmse = (offline_out.cpu().float() - ref).norm() / ref_norm
    assert offline_rel_rmse.item() <= 0.05

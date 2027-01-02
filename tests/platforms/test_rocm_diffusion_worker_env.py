# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""ROCm diffusion workers disable MIOpen's nondeterministic NHWC GTC conv solver."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

GTC_NHWC_FWD = "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_ASM_FWD_GTC_XDLOPS_NHWC"
MIOPEN_GEMM = "MIOPEN_DEBUG_CONV_GEMM"
MIOPEN_DIRECT = "MIOPEN_DEBUG_CONV_DIRECT"


@pytest.mark.parametrize(("user_value", "expected"), [(None, "0"), ("1", "1")], ids=["default", "user-override"])
def test_rocm_diffusion_worker_disables_gtc_nhwc_solver(monkeypatch, user_value, expected):
    # ROCm import reads the architecture; this policy test needs no device.
    with patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(gcnArchName="gfx942")):
        from vllm_omni.platforms.rocm.platform import RocmOmniPlatform

    # Record the variable so monkeypatch also undoes the worker's setdefault.
    monkeypatch.setenv(GTC_NHWC_FWD, user_value or "")
    if user_value is None:
        monkeypatch.delenv(GTC_NHWC_FWD)

    RocmOmniPlatform.init_diffusion_worker_vllm_config(vllm_config=None)

    assert os.environ[GTC_NHWC_FWD] == expected


@pytest.mark.parametrize(
    ("user_values", "expected"),
    [
        ((None, None), ("1", "1")),
        (("0", "1"), ("0", "1")),
        (("1", "0"), ("1", "0")),
    ],
    ids=["defaults", "explicit-0-1", "explicit-1-0"],
)
def test_gfx1201_diffusion_worker_preserves_miopen_solver_overrides(monkeypatch, user_values, expected):
    with patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(gcnArchName="gfx942")):
        import vllm.platforms.rocm as rocm

        from vllm_omni.platforms.rocm.platform import RocmOmniPlatform

    monkeypatch.setattr(rocm, "on_gfx1201", lambda: True)
    for name, value in zip((MIOPEN_GEMM, MIOPEN_DIRECT), user_values, strict=True):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    RocmOmniPlatform.init_diffusion_worker_vllm_config(vllm_config=None)

    assert (os.environ[MIOPEN_GEMM], os.environ[MIOPEN_DIRECT]) == expected


def test_torch_sdpa_dispatch_preserves_miopen_solver_overrides(monkeypatch):
    with patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(gcnArchName="gfx942")):
        import vllm._aiter_ops as aiter_ops
        import vllm.platforms.rocm as rocm

        from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
        from vllm_omni.platforms.rocm.aiter_support import is_aiter_supported_for_diffusion
        from vllm_omni.platforms.rocm.platform import RocmOmniPlatform

    monkeypatch.setattr(aiter_ops, "is_aiter_found_and_supported", lambda: False)
    monkeypatch.setattr(aiter_ops, "is_aiter_found_and_supported_on_rdna", lambda: True)
    monkeypatch.setattr(rocm, "on_gfx1201", lambda: True)
    monkeypatch.setattr(rocm, "on_gfx1250", lambda: False)
    monkeypatch.setenv(MIOPEN_GEMM, "0")
    monkeypatch.setenv(MIOPEN_DIRECT, "1")

    assert is_aiter_supported_for_diffusion()
    path = RocmOmniPlatform.get_diffusion_attn_backend_cls("TORCH_SDPA", head_size=128)

    assert path == DiffusionAttentionBackendEnum.TORCH_SDPA.get_path()
    assert (os.environ[MIOPEN_GEMM], os.environ[MIOPEN_DIRECT]) == ("0", "1")

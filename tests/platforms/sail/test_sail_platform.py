# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import importlib
import sys
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import pytest
from vllm.platforms import current_platform

# PPUOmniPlatform extends CudaOmniPlatform, which imports the CUDA-only
# vllm.platforms.cuda extension. Skip on non-CUDA builds before importing it.
if not current_platform.is_cuda():
    pytest.skip("SAIL platform tests need vLLM's CUDA platform module", allow_module_level=True)

from vllm.config import CompilationConfig, CompilationMode, DeviceConfig, VllmConfig  # noqa: E402
from vllm.platforms.cuda import CudaPlatformBase  # noqa: E402

from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum  # noqa: E402

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def ppu_platform_cls(monkeypatch):
    """Import PPUOmniPlatform against a stand-in vllm-sail without PPU hardware."""

    class PPUPlatform(CudaPlatformBase):
        @classmethod
        def is_ppu(cls) -> bool:
            # Omni must not take its PPU identity from vllm-sail through the MRO.
            return False

    platform_module: Any = ModuleType("vllm_sail.platform")
    platform_module.PPUPlatform = PPUPlatform
    package: Any = ModuleType("vllm_sail")
    package.platform = platform_module
    monkeypatch.setitem(sys.modules, "vllm_sail", package)
    monkeypatch.setitem(sys.modules, "vllm_sail.platform", platform_module)
    for name in ("vllm_omni.platforms.sail", "vllm_omni.platforms.sail.platform"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module("vllm_omni.platforms.sail.platform").PPUOmniPlatform


def test_ppu_identity_is_owned_by_omni(ppu_platform_cls):
    platform = ppu_platform_cls()
    assert ppu_platform_cls.is_ppu() is True
    assert platform.is_ppu() is True
    # SAIL is CUDA-compatible, so CUDA-gated Omni paths stay enabled.
    assert platform.is_cuda() is True


@pytest.mark.parametrize(
    ("has_fa3", "selected", "expected"),
    [
        (True, None, "FLASH_ATTN"),
        (False, None, "TORCH_SDPA"),
        (True, "flash_attn", "FLASH_ATTN"),
        (False, "TORCH_SDPA", "TORCH_SDPA"),
    ],
)
def test_diffusion_backend_selection(monkeypatch, ppu_platform_cls, has_fa3, selected, expected):
    validate = Mock()
    monkeypatch.setattr(ppu_platform_cls, "has_flash_attn_package", classmethod(lambda cls: has_fa3))
    monkeypatch.setattr(ppu_platform_cls, "validate_diffusion_attn_backend", validate)

    path = ppu_platform_cls.get_diffusion_attn_backend_cls(selected, head_size=128)

    assert path == DiffusionAttentionBackendEnum[expected].get_path()
    validate.assert_called_once_with(expected)


@pytest.mark.parametrize(
    ("has_fa3", "selected", "error", "match"),
    [
        (False, "FLASH_ATTN", ImportError, "FlashAttention 3 package"),
        (True, "SAGE_ATTN", ValueError, "unavailable on SAIL PPU"),
    ],
)
def test_diffusion_backend_rejections(monkeypatch, ppu_platform_cls, has_fa3, selected, error, match):
    validate = Mock()
    monkeypatch.setattr(ppu_platform_cls, "has_flash_attn_package", classmethod(lambda cls: has_fa3))
    monkeypatch.setattr(ppu_platform_cls, "validate_diffusion_attn_backend", validate)

    with pytest.raises(error, match=match):
        ppu_platform_cls.get_diffusion_attn_backend_cls(selected, head_size=128)
    validate.assert_not_called()


def test_default_ir_op_priority_keeps_triton_for_sparse_gelu(ppu_platform_cls):
    vllm_config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(mode=CompilationMode.NONE),
    )
    priority = ppu_platform_cls.get_default_ir_op_priority(vllm_config)
    assert priority.rms_norm == ["native"]
    assert priority.gelu_and_mul_sparse == ["triton", "native"]
    # Runs upstream provider validation for every field.
    with priority.set_priority():
        pass

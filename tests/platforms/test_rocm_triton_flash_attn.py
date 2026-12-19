# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for opt-in Triton-AMD FLASH_ATTN backend selection on ROCm."""

from __future__ import annotations

import os
import sys
import types
from unittest.mock import patch

from vllm_omni.diffusion.attention.backends.registry import (
    DiffusionAttentionBackendEnum,
)
from vllm_omni.platforms.rocm.platform import RocmOmniPlatform


def test_rocm_flash_attn_falls_back_to_sdpa_without_opt_in(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_ROCM_TRITON_FA", raising=False)
    monkeypatch.delenv("FLASH_ATTENTION_TRITON_AMD_ENABLE", raising=False)

    with (
        patch("vllm._aiter_ops.is_aiter_found_and_supported", return_value=False),
        patch("torch.cuda.get_device_capability", return_value=(12, 0)),
    ):
        backend = RocmOmniPlatform.get_diffusion_attn_backend_cls("FLASH_ATTN", 128)

    assert backend == DiffusionAttentionBackendEnum.TORCH_SDPA.get_path()


def test_rocm_flash_attn_uses_triton_amd_with_opt_in(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_ROCM_TRITON_FA", "1")
    monkeypatch.delenv("FLASH_ATTENTION_TRITON_AMD_ENABLE", raising=False)

    fake_fa = types.ModuleType("flash_attn")
    fake_fa.flash_attn_func = lambda *args, **kwargs: None
    fake_fa.flash_attn_varlen_func = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "flash_attn", fake_fa)

    with (
        patch("vllm._aiter_ops.is_aiter_found_and_supported", return_value=False),
        patch("torch.cuda.get_device_capability", return_value=(12, 0)),
    ):
        backend = RocmOmniPlatform.get_diffusion_attn_backend_cls("FLASH_ATTN", 128)

    assert backend == DiffusionAttentionBackendEnum.FLASH_ATTN.get_path()
    assert os.environ.get("FLASH_ATTENTION_TRITON_AMD_ENABLE") == "TRUE"


def test_rocm_flash_attn_falls_back_to_sdpa_when_flash_attn_missing(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_ROCM_TRITON_FA", "1")
    monkeypatch.delenv("FLASH_ATTENTION_TRITON_AMD_ENABLE", raising=False)
    monkeypatch.setitem(sys.modules, "flash_attn", None)

    with (
        patch("vllm._aiter_ops.is_aiter_found_and_supported", return_value=False),
        patch("torch.cuda.get_device_capability", return_value=(12, 0)),
    ):
        backend = RocmOmniPlatform.get_diffusion_attn_backend_cls("FLASH_ATTN", 128)

    assert backend == DiffusionAttentionBackendEnum.TORCH_SDPA.get_path()

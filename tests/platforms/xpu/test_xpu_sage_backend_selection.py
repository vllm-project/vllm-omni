# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
import types
from importlib.machinery import ModuleSpec

import pytest
import torch

from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
from vllm_omni.platforms.xpu.platform import XPUOmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_XE3P_CAPABILITY = {"architecture": 37627101184, "version": "35.11.0", "name": "Intel(R) Graphics"}
_XE2_CAPABILITY = {"architecture": 21516779520, "version": "20.4.0", "name": "Intel(R) Arc(TM)"}
_PVC_CAPABILITY = {"architecture": 13136561920, "version": "12.60.7", "name": "Intel(R) Data Center GPU Max"}


def _make_fake_deepklox(*, with_v2: bool = True) -> types.ModuleType:
    pkg = types.ModuleType("deepklox")
    pkg.__spec__ = ModuleSpec("deepklox", loader=None)
    setattr(pkg, "sageattn", lambda *args, **kwargs: None)
    c_mod = types.ModuleType("deepklox._C")
    if with_v2:
        setattr(c_mod, "sageattn_v2", lambda *args, **kwargs: None)
    setattr(pkg, "_C", c_mod)
    return pkg


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        (_XE3P_CAPABILITY, True),
        ({"version": "35.10.0"}, True),
        (_XE2_CAPABILITY, False),
        (_PVC_CAPABILITY, False),
        ({}, False),
        ({"version": "unknown"}, False),
        (None, False),
    ],
)
def test_is_xe3p_capability_detection(capability, expected):
    assert XPUOmniPlatform._is_xe3p_capability(capability) is expected


@pytest.mark.parametrize("head_size", [-1, 64, 128, 256])
def test_xe3p_sage_attn_accepts_supported_head_sizes(monkeypatch, head_size):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: _XE3P_CAPABILITY)
    monkeypatch.setitem(sys.modules, "deepklox", _make_fake_deepklox(with_v2=True))
    monkeypatch.setattr(XPUOmniPlatform, "validate_diffusion_attn_backend", classmethod(lambda cls, name: None))

    path = XPUOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN", head_size=head_size)
    assert path == DiffusionAttentionBackendEnum.SAGE_ATTN.get_path()


@pytest.mark.parametrize("head_size", [32, 96, 160])
def test_xe3p_sage_attn_rejects_unsupported_head_sizes(monkeypatch, head_size):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: _XE3P_CAPABILITY)
    monkeypatch.setitem(sys.modules, "deepklox", _make_fake_deepklox(with_v2=True))

    with pytest.raises(ValueError, match=r"Supported head sizes: \[64, 128, 256\]"):
        XPUOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN", head_size=head_size)


def test_xe3p_sage_attn_raises_when_deepklox_missing(monkeypatch):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: _XE3P_CAPABILITY)
    monkeypatch.setitem(sys.modules, "deepklox", None)

    with pytest.raises(ImportError, match="deepklox package is not available"):
        XPUOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN", head_size=128)


def test_xe3p_sage_attn_raises_when_deepklox_lacks_v2(monkeypatch):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: _XE3P_CAPABILITY)
    monkeypatch.setitem(sys.modules, "deepklox", _make_fake_deepklox(with_v2=False))

    with pytest.raises(ImportError, match="sageattn_v2"):
        XPUOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN", head_size=128)


def test_non_xe3p_sage_attn_preserves_existing_selection(monkeypatch):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: _XE2_CAPABILITY)
    monkeypatch.delitem(sys.modules, "deepklox", raising=False)
    monkeypatch.setattr(XPUOmniPlatform, "validate_diffusion_attn_backend", classmethod(lambda cls, name: None))

    path = XPUOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN", head_size=96)
    assert path == DiffusionAttentionBackendEnum.SAGE_ATTN.get_path()


def test_xe3p_default_backend_remains_flash_attn(monkeypatch):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: _XE3P_CAPABILITY)

    path = XPUOmniPlatform.get_diffusion_attn_backend_cls(None, head_size=128)
    assert path == DiffusionAttentionBackendEnum.FLASH_ATTN.get_path()

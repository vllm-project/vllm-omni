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


def _make_fake_deepklox(
    *,
    with_v2: bool = True,
    with_v3_hybrid_py: bool = True,
    with_v3_hybrid_c: bool = True,
    v3_hybrid_callable: bool = True,
    with_v3_pure_py: bool = True,
    with_v3_pure_c: bool = True,
    v3_pure_callable: bool = True,
    with_v3_phhybrid_py: bool = True,
    with_v3_phhybrid_c: bool = True,
    v3_phhybrid_callable: bool = True,
) -> types.ModuleType:
    pkg = types.ModuleType("deepklox")
    pkg.__spec__ = ModuleSpec("deepklox", loader=None)
    setattr(pkg, "sageattn", lambda *args, **kwargs: None)
    c_mod = types.ModuleType("deepklox._C")
    if with_v2:
        setattr(c_mod, "sageattn_v2", lambda *args, **kwargs: None)
    if with_v3_hybrid_py:
        v3_kernel = (lambda *args, **kwargs: None) if v3_hybrid_callable else None
        setattr(pkg, "sageattn_v3_hybrid", v3_kernel)
    if with_v3_hybrid_c:
        setattr(c_mod, "sageattn_v3_hybrid", lambda *args, **kwargs: None)
    if with_v3_pure_py:
        v3_pure = (lambda *args, **kwargs: None) if v3_pure_callable else None
        setattr(pkg, "sageattn_v3", v3_pure)
    if with_v3_pure_c:
        setattr(c_mod, "sageattn_v3", lambda *args, **kwargs: None)
    if with_v3_phhybrid_py:
        v3_phhybrid = (lambda *args, **kwargs: None) if v3_phhybrid_callable else None
        setattr(pkg, "sageattn_phhybrid", v3_phhybrid)
    if with_v3_phhybrid_c:
        setattr(c_mod, "sageattn_phhybrid", lambda *args, **kwargs: None)
    setattr(pkg, "_C", c_mod)
    return pkg


@pytest.mark.parametrize("head_size", [-1, 128, 256])
def test_xe3p_sage_attn3_accepts_supported_head_sizes(monkeypatch, head_size):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: _XE3P_CAPABILITY)
    monkeypatch.setitem(sys.modules, "deepklox", _make_fake_deepklox())
    monkeypatch.setattr(XPUOmniPlatform, "validate_diffusion_attn_backend", classmethod(lambda cls, name: None))

    path = XPUOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN_3", head_size=head_size)

    assert path == DiffusionAttentionBackendEnum.SAGE_ATTN_3.get_path()


@pytest.mark.parametrize("head_size", [32, 64, 96, 160, 512])
def test_xe3p_sage_attn3_rejects_unsupported_head_sizes(monkeypatch, head_size):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: _XE3P_CAPABILITY)
    monkeypatch.setitem(sys.modules, "deepklox", _make_fake_deepklox())

    with pytest.raises(ValueError, match=r"Supported head sizes: \[128, 256\]"):
        XPUOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN_3", head_size=head_size)


def test_xe3p_sage_attn3_raises_when_deepklox_missing(monkeypatch):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: _XE3P_CAPABILITY)
    monkeypatch.setitem(sys.modules, "deepklox", None)

    with pytest.raises(ImportError, match="deepklox package is not available"):
        XPUOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN_3", head_size=128)


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "with_v3_hybrid_py": False,
            "with_v3_hybrid_c": False,
            "with_v3_pure_py": False,
            "with_v3_pure_c": False,
            "with_v3_phhybrid_py": False,
            "with_v3_phhybrid_c": False,
        },
        {
            "with_v3_hybrid_py": False,
            "with_v3_pure_py": False,
            "with_v3_phhybrid_py": False,
        },
        {
            "with_v3_hybrid_c": False,
            "with_v3_pure_c": False,
            "with_v3_phhybrid_c": False,
        },
        {
            "v3_hybrid_callable": False,
            "v3_pure_callable": False,
            "v3_phhybrid_callable": False,
        },
    ],
)
def test_xe3p_sage_attn3_raises_when_deepklox_lacks_v3_entries(monkeypatch, kwargs):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: _XE3P_CAPABILITY)
    monkeypatch.setitem(sys.modules, "deepklox", _make_fake_deepklox(**kwargs))

    with pytest.raises(ImportError) as exc_info:
        XPUOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN_3", head_size=128)
    message = str(exc_info.value)
    assert "sageattn_v3_hybrid" in message
    assert "sageattn_v3" in message
    assert "sageattn_phhybrid" in message


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"with_v3_pure_py": False, "with_v3_pure_c": False},
        {"with_v3_hybrid_py": False, "with_v3_hybrid_c": False},
        {"with_v3_hybrid_py": False, "with_v3_hybrid_c": False, "with_v3_pure_py": False, "with_v3_pure_c": False},
        {"with_v3_hybrid_c": False},
        {"with_v3_pure_c": False},
        {"with_v3_phhybrid_c": False},
        {"with_v3_hybrid_c": False, "with_v3_pure_c": False},
    ],
)
def test_xe3p_sage_attn3_accepts_any_implemented_v3_entry(monkeypatch, kwargs):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: _XE3P_CAPABILITY)
    monkeypatch.setitem(sys.modules, "deepklox", _make_fake_deepklox(**kwargs))
    monkeypatch.setattr(XPUOmniPlatform, "validate_diffusion_attn_backend", classmethod(lambda cls, name: None))

    path = XPUOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN_3", head_size=128)

    assert path == DiffusionAttentionBackendEnum.SAGE_ATTN_3.get_path()


def test_xe3p_sage_attn3_accepts_phhybrid_only_build(monkeypatch):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: _XE3P_CAPABILITY)
    monkeypatch.setitem(
        sys.modules,
        "deepklox",
        _make_fake_deepklox(
            with_v2=False,
            with_v3_hybrid_py=False,
            with_v3_hybrid_c=False,
            with_v3_pure_py=False,
            with_v3_pure_c=False,
        ),
    )
    monkeypatch.setattr(XPUOmniPlatform, "validate_diffusion_attn_backend", classmethod(lambda cls, name: None))

    path = XPUOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN_3", head_size=128)

    assert path == DiffusionAttentionBackendEnum.SAGE_ATTN_3.get_path()


@pytest.mark.parametrize("capability", [_XE2_CAPABILITY, _PVC_CAPABILITY])
def test_non_xe3p_sage_attn3_is_rejected(monkeypatch, capability):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: capability)

    with pytest.raises(ValueError, match="requires an Xe3P"):
        XPUOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN_3", head_size=128)


@pytest.mark.parametrize("head_size", [64, 128, 256])
def test_xe3p_sage_attn_v2_selection_preserved(monkeypatch, head_size):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: _XE3P_CAPABILITY)
    monkeypatch.setitem(sys.modules, "deepklox", _make_fake_deepklox())
    monkeypatch.setattr(XPUOmniPlatform, "validate_diffusion_attn_backend", classmethod(lambda cls, name: None))

    path = XPUOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN", head_size=head_size)

    assert path == DiffusionAttentionBackendEnum.SAGE_ATTN.get_path()


def test_non_xe3p_sage_attn_selection_preserved(monkeypatch):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: _XE2_CAPABILITY)
    monkeypatch.delitem(sys.modules, "deepklox", raising=False)
    monkeypatch.setattr(XPUOmniPlatform, "validate_diffusion_attn_backend", classmethod(lambda cls, name: None))

    path = XPUOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN", head_size=96)

    assert path == DiffusionAttentionBackendEnum.SAGE_ATTN.get_path()


def test_xe3p_default_backend_remains_flash_attn(monkeypatch):
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *args, **kwargs: _XE3P_CAPABILITY)

    path = XPUOmniPlatform.get_diffusion_attn_backend_cls(None, head_size=128)

    assert path == DiffusionAttentionBackendEnum.FLASH_ATTN.get_path()


def test_sage_attn3_backend_loads_without_sageattn3(monkeypatch):
    module_name = "vllm_omni.diffusion.attention.backends.sage_attn3"
    monkeypatch.setitem(sys.modules, "sageattn3", None)
    monkeypatch.delitem(sys.modules, module_name, raising=False)

    backend_cls = DiffusionAttentionBackendEnum.SAGE_ATTN_3.get_class()

    assert backend_cls.get_name() == "SAGE_ATTN_3"
    assert backend_cls.supported_platforms == ("cuda", "xpu")
    assert backend_cls.supports_prefix_kv_slicing is True
    assert backend_cls.strategy_capabilities is not None

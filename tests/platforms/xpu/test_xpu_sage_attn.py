# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SAGE_ATTN on Intel XPU: deepklox on Xe3P, auto-round-lib (the generic forward_xpu) elsewhere."""

import importlib
import sys
import types
from importlib.machinery import ModuleSpec

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

XPU_MODULE = "vllm_omni.platforms.xpu.attention.sage_attn"
GENERIC_MODULE = "vllm_omni.diffusion.attention.backends.sage_attn"


@pytest.fixture(autouse=True)
def isolated_compiler_cache():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.fixture
def sage_backends(monkeypatch):
    package = types.ModuleType("sageattention")
    package.__spec__ = ModuleSpec("sageattention", loader=None)
    setattr(package, "sageattn", lambda *args, **kwargs: pytest.fail("unexpected Sage kernel call"))
    monkeypatch.setitem(sys.modules, "sageattention", package)
    for name in (XPU_MODULE, GENERIC_MODULE):
        sys.modules.pop(name, None)
    try:
        yield importlib.import_module(XPU_MODULE), importlib.import_module(GENERIC_MODULE)
    finally:
        for name in (XPU_MODULE, GENERIC_MODULE):
            sys.modules.pop(name, None)


def test_xpu_platform_serves_sage_attn_with_its_backend():
    from vllm_omni.platforms.xpu.platform import XPUOmniPlatform

    assert XPUOmniPlatform.get_attn_backend_impl_path("SAGE_ATTN") == f"{XPU_MODULE}.XPUSageAttentionBackend"
    assert XPUOmniPlatform.get_attn_backend_impl_path("FLASH_ATTN") is None


def test_xpu_deepklox_sage_is_opaque_to_compile(sage_backends, monkeypatch):
    backend, _ = sage_backends
    calls = []

    def kernel(q, k, v, *, tensor_layout, is_causal, sm_scale, precision):
        calls.append((tensor_layout, is_causal, sm_scale, precision))
        return q + k + v

    interface = types.ModuleType("deepklox.sageattn_interface")
    setattr(interface, "sageattn", kernel)
    package = types.ModuleType("deepklox")
    setattr(package, "sageattn_interface", interface)
    monkeypatch.setitem(sys.modules, "deepklox", package)
    monkeypatch.setitem(sys.modules, interface.__name__, interface)
    monkeypatch.setattr(backend, "_xpu_deepklox_sageattn", kernel)
    monkeypatch.setattr(backend, "_SAGE_ATTN_PRECISION", "mxfp8")
    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: True)

    scale = 0.17
    impl = backend.XPUSageAttentionBackend.get_impl_cls()(4, 64, scale, causal=True)
    q, k, v = [torch.randn(1, 12, 4, 64, dtype=torch.bfloat16) for _ in range(3)]
    expected = impl.forward_xpu(q, k, v)
    actual = torch.compile(impl.forward_xpu, fullgraph=True)(q, k, v)
    torch.testing.assert_close(actual, expected)
    assert actual.dtype == torch.bfloat16
    assert calls == [("NHD", True, scale, "mxfp8")] * 2
    torch.library.opcheck(backend._deepklox_sageattn_op.default, (q, k, v, True, scale, "mxfp8"))


def test_xpu_xe2_keeps_auto_round_lib_when_deepklox_is_installed(sage_backends, monkeypatch):
    backend, generic = sage_backends
    deepklox_calls, ark_calls = [], []
    monkeypatch.setattr(backend, "_xpu_deepklox_sageattn", lambda *a, **k: deepklox_calls.append(1))
    monkeypatch.setattr(backend, "_deepklox_sageattn_op", lambda *a, **k: deepklox_calls.append(1))
    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: False)

    def ark(q, k, v, **kwargs):
        ark_calls.append(kwargs)
        return q

    monkeypatch.setattr(generic, "xpu_sageattn", ark, raising=False)
    monkeypatch.setattr(generic, "_sagev1_has_tensor_layout", True, raising=False)
    monkeypatch.setattr(generic, "_sagev1_scale_param", "sm_scale", raising=False)

    impl = backend.XPUSageAttentionImpl(4, 64, 0.125)
    q, k, v = [torch.randn(1, 12, 4, 64, dtype=torch.bfloat16) for _ in range(3)]
    impl.forward_xpu(q, k, v)

    assert impl._use_deepklox is False
    assert ark_calls and not deepklox_calls

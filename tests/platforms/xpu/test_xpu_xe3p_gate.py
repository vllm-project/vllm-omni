# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Xe3P vs Xe2 split of the XPU attention paths.

Xe3P runs the DeepSymm / deepklox kernels; Xe2 (BMG) and older XPUs keep the existing paths:
the generic SDPA ring with RingComm, auto-round-lib SAGE_ATTN, and no SAGE_ATTN_3.
"""

import os
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.attention.parallel import ring
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.xpu import utils as xpu_utils
from vllm_omni.platforms.xpu.attention.ring import select as ring_attn_utils
from vllm_omni.platforms.xpu.distributed.ring_pull_comm import RING_COMM_TRANSPORT_ENV
from vllm_omni.platforms.xpu.platform import XPUOmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def xpu_ring_hooks(monkeypatch):
    """The generic ring strategy asks the XPU platform, as it does on an XPU host."""
    for name in ("supports_ring_attention_backend", "get_ring_attention_impl"):
        monkeypatch.setattr(ring.current_omni_platform, name, getattr(XPUOmniPlatform, name))


@pytest.fixture
def xe2(monkeypatch, xpu_ring_hooks):
    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: False)
    monkeypatch.delenv(RING_COMM_TRANSPORT_ENV, raising=False)
    monkeypatch.delenv("VLLM_OMNI_RING_ATTN_TYPE", raising=False)
    yield
    os.environ.pop(RING_COMM_TRANSPORT_ENV, None)


_SP_GROUP = SimpleNamespace(ring_world_size=2, ring_group=None)


@pytest.mark.parametrize("has_deepsymm", [False, True])
def test_xe2_default_ring_is_untouched(xe2, monkeypatch, has_deepsymm):
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEPSYMM_RING_ATTN", has_deepsymm)

    assert ring_attn_utils.select_xpu_ring_attn_kwargs(torch.zeros(1, 4, 2, 8), None, _SP_GROUP) is None
    # No DeepSymm default and no transport probe: the env is left as the user set it.
    assert RING_COMM_TRANSPORT_ENV not in os.environ


@pytest.mark.parametrize("attn_type", ["sycl_tla", "klox_sage_v3_hybrid", "klox_sage_v3_pure"])
def test_xe2_rejects_xe3p_ring_kernels(xe2, monkeypatch, attn_type):
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEPSYMM_RING_ATTN", True)
    monkeypatch.setenv("VLLM_OMNI_RING_ATTN_TYPE", attn_type)

    with pytest.raises(ValueError, match="needs an Intel Xe3P GPU"):
        ring_attn_utils.select_xpu_ring_attn_kwargs(torch.zeros(1, 4, 2, 8), None, _SP_GROUP)


def test_xe2_generic_ring_type_still_falls_through(xe2, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_RING_ATTN_TYPE", "torch")

    assert ring_attn_utils.select_xpu_ring_attn_kwargs(torch.zeros(1, 4, 2, 8), None, _SP_GROUP) is None


def test_xe3p_keeps_the_deepsymm_default(monkeypatch):
    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: True)
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEPSYMM_RING_ATTN", True)
    monkeypatch.delenv("VLLM_OMNI_RING_ATTN_TYPE", raising=False)

    kwargs = ring_attn_utils.select_xpu_ring_attn_kwargs(torch.zeros(1, 4, 2, 8), None, _SP_GROUP)

    assert kwargs is not None and kwargs["attn_type"].value == "sycl_tla"


def _xpu_query():
    return SimpleNamespace(dtype=torch.bfloat16, shape=(1, 16, 4, 128), device=SimpleNamespace(type="xpu", index=0))


@pytest.mark.parametrize("pref", ["sage_attn", "sage_attn_3"])
def test_xe2_explicit_sage_ring_raises_as_before(xe2, pref):
    strategy = ring.RingParallelAttention(
        SimpleNamespace(ring_group=None), attn_backend_pref=pref, attn_backend_explicit=True
    )

    with pytest.raises(ValueError, match="ring sequence parallelism"):
        strategy.run_attention(_xpu_query(), "key", "value", None)


def test_xe2_auto_sage_ring_uses_sdpa(xe2, monkeypatch):
    calls = []

    def fake_ring_sdpa(*args, **kwargs):
        calls.append(kwargs)
        return "sdpa"

    monkeypatch.setattr(
        "vllm_omni.diffusion.attention.backends.ring_pytorch_attn.ring_pytorch_attn_func", fake_ring_sdpa
    )
    strategy = ring.RingParallelAttention(SimpleNamespace(ring_group=None), attn_backend_pref="sage_attn_3")

    assert strategy.run_attention(_xpu_query(), "key", "value", None) == "sdpa"
    assert calls


def test_xe3p_sage_ring_uses_the_xpu_ring_kernel(xpu_ring_hooks, monkeypatch):
    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: True)
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEPSYMM_RING_ATTN", True)
    monkeypatch.delenv("VLLM_OMNI_RING_ATTN_TYPE", raising=False)
    calls = []
    monkeypatch.setattr(ring_attn_utils, "xpu_ring_attn_func", lambda *args, **kwargs: calls.append(kwargs) or "xpu")
    strategy = ring.RingParallelAttention(
        SimpleNamespace(ring_group="ring", ring_world_size=2),
        attn_backend_pref="sage_attn_3",
        attn_backend_explicit=True,
    )
    key = SimpleNamespace(shape=(1, 4, 2, 8), device=SimpleNamespace(type="xpu"))

    assert strategy.run_attention(_xpu_query(), key, "value", None) == "xpu"
    assert calls[0]["attn_type"].value == "sycl_tla" and calls[0]["group"] == "ring"


def test_xpu_ring_hook_ignores_non_xpu_tensors(monkeypatch):
    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: True)

    assert XPUOmniPlatform.get_ring_attention_impl(torch.zeros(1, 4, 2, 8), None, _SP_GROUP) is None


@pytest.mark.parametrize(("xe3p", "has_deepsymm"), [(True, True), (True, False), (False, True)])
def test_xpu_padded_ring_needs_xe3p_and_the_deepsymm_ring(monkeypatch, xe3p, has_deepsymm):
    from vllm_omni.platforms.xpu.attention.ring import probes

    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: xe3p)
    monkeypatch.setattr(probes, "HAS_DEEPSYMM_RING_ATTN", has_deepsymm)

    assert XPUOmniPlatform.supports_padded_ring_attention() is (xe3p and has_deepsymm)
    assert XPUOmniPlatform.supports_ring_attention_backend("sage_attn") is xe3p
    assert XPUOmniPlatform.supports_ring_attention_backend("flash_attn") is False


def test_xpu_serves_the_sage_backend_names():
    from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum

    path = "vllm_omni.platforms.xpu.attention.sage_attn3.XPUSageAttention3Backend"
    assert XPUOmniPlatform.get_attn_backend_impl_path("SAGE_ATTN_3") == path
    assert XPUOmniPlatform.get_attn_backend_impl_path("TORCH_SDPA") is None
    # Off XPU the registry keeps the generic class.
    assert DiffusionAttentionBackendEnum.SAGE_ATTN_3.get_path().startswith("vllm_omni.diffusion.")


def test_registry_asks_the_platform_after_user_overrides(monkeypatch):
    from vllm_omni.diffusion.attention.backends import registry

    platform = current_omni_platform
    monkeypatch.setattr(platform, "get_attn_backend_impl_path", XPUOmniPlatform.get_attn_backend_impl_path)
    backend = registry.DiffusionAttentionBackendEnum.SAGE_ATTN_3
    assert backend.get_path() == "vllm_omni.platforms.xpu.attention.sage_attn3.XPUSageAttention3Backend"
    monkeypatch.setitem(registry._DIFFUSION_ATTN_OVERRIDES, backend, "user.Backend")
    assert backend.get_path() == "user.Backend"


@pytest.mark.parametrize(
    ("version", "expected"), [("20.2.0", False), ("12.60.7", False), ("35.0.0", True), (None, False)]
)
def test_xe3p_falls_back_to_the_ip_version(monkeypatch, version, expected):
    xpu_utils._is_xe3p_device.cache_clear()
    monkeypatch.setattr(torch.ops, "_xpu_C", SimpleNamespace(), raising=False)  # no is_xe3p_arch op
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda _index=None: {"version": version})
    try:
        assert xpu_utils._is_xe3p_device(0) is expected
    finally:
        xpu_utils._is_xe3p_device.cache_clear()


@pytest.mark.parametrize("arch", [True, False])
def test_xe3p_prefers_the_vllm_xpu_kernels_probe(monkeypatch, arch):
    xpu_utils._is_xe3p_device.cache_clear()

    def capability(_index=None):
        raise AssertionError("the is_xe3p_arch op is authoritative")

    monkeypatch.setattr(torch.ops, "_xpu_C", SimpleNamespace(is_xe3p_arch=lambda: arch), raising=False)
    monkeypatch.setattr(torch.xpu, "get_device_capability", capability)
    try:
        assert xpu_utils._is_xe3p_device(0) is arch
    finally:
        xpu_utils._is_xe3p_device.cache_clear()


def test_xe3p_without_device_is_false(monkeypatch):
    xpu_utils._is_xe3p_device.cache_clear()

    def no_device(_index=None):
        raise RuntimeError("no XPU device")

    monkeypatch.setattr(torch.ops, "_xpu_C", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.xpu, "get_device_capability", no_device)
    try:
        assert xpu_utils._is_xe3p_device(0) is False
    finally:
        xpu_utils._is_xe3p_device.cache_clear()


def test_non_xpu_platform_is_never_xe3p(monkeypatch):
    def probe(_index):
        raise AssertionError("must not probe off XPU")

    monkeypatch.setattr(current_omni_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(xpu_utils, "_is_xe3p_device", probe)

    assert xpu_utils.is_xe3p() is False


def test_is_xe3p_is_a_constant_under_torch_compile(monkeypatch):
    # Ring attention calls is_xe3p() inside compiled transformer blocks: it must not be traced.
    calls = []

    def probe(index):
        calls.append(index)
        return True

    monkeypatch.setattr(current_omni_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(torch.xpu, "current_device", lambda: 0)
    monkeypatch.setattr(xpu_utils, "_is_xe3p_device", probe)
    torch._dynamo.reset()

    @torch.compile(backend="eager", fullgraph=True)
    def step(x):
        return x + 1 if xpu_utils.is_xe3p() else x - 1

    assert torch.equal(step(torch.zeros(2)), torch.ones(2))
    assert calls == [0]
    torch._dynamo.reset()


def test_xpu_creates_device_communicators_at_startup():
    assert XPUOmniPlatform.eager_device_communicator_init() is True


@pytest.mark.parametrize(
    ("message", "expected"),
    [("requires CRI hardware", True), ("only supported on Xe3P", True), ("failed to load script", False)],
)
def test_xpu_classifies_only_deepklox_device_errors_as_unsupported(message, expected):
    assert xpu_utils.is_deepklox_unsupported_device_error(RuntimeError(message)) is expected

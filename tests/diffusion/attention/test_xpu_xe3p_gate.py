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

from vllm_omni.diffusion.attention.backends.ring import ring_attn_utils
from vllm_omni.diffusion.attention.parallel import ring
from vllm_omni.diffusion.distributed.ring_pull_comm import RING_COMM_TRANSPORT_ENV
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def xe2(monkeypatch):
    monkeypatch.setattr(current_omni_platform, "is_xe3p", lambda: False)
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
    monkeypatch.setattr(current_omni_platform, "is_xe3p", lambda: True)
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


@pytest.mark.parametrize(
    ("version", "expected"), [("20.2.0", False), ("12.60.7", False), ("35.0.0", True), (None, False)]
)
def test_xpu_platform_detects_xe3p_from_ip_version(monkeypatch, version, expected):
    platform_mod = pytest.importorskip("vllm_omni.platforms.xpu.platform")
    platform_mod._is_xe3p_device.cache_clear()
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda _index=None: {"version": version})
    try:
        assert platform_mod._is_xe3p_device(0) is expected
    finally:
        platform_mod._is_xe3p_device.cache_clear()


def test_xpu_platform_without_device_is_not_xe3p(monkeypatch):
    platform_mod = pytest.importorskip("vllm_omni.platforms.xpu.platform")
    platform_mod._is_xe3p_device.cache_clear()

    def no_device(_index=None):
        raise RuntimeError("no XPU device")

    monkeypatch.setattr(torch.xpu, "get_device_capability", no_device)
    try:
        assert platform_mod._is_xe3p_device(0) is False
    finally:
        platform_mod._is_xe3p_device.cache_clear()


def test_non_xpu_platforms_are_never_xe3p():
    from vllm_omni.platforms.interface import OmniPlatform

    assert OmniPlatform.is_xe3p(SimpleNamespace()) is False

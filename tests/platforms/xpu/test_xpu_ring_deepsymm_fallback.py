# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Without the DeepSymm ring kernel the XPU ring must still run, over an IPC transport.

``select_xpu_ring_attn_kwargs`` used to answer ``sycl_tla`` with a kernel call
that raised when deep_symm was absent (or built without ring attention). It now
hands the call to the generic ring and makes ``auto`` (``ipc_ce``, else
``xccl``) the K/V transport, unless the transport was chosen explicitly.
"""

import os
import types

import pytest
import torch

from vllm_omni.platforms.xpu.attention.ring import select as ring_attn_utils
from vllm_omni.platforms.xpu.attention.ring.ring_attn import XPURingAttnType as AttnType
from vllm_omni.platforms.xpu.distributed.ring_pull_comm import RING_COMM_TRANSPORT_ENV

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture(autouse=True)
def _xe3p_platform(monkeypatch):
    """These tests cover the Xe3P (DeepSymm / deepklox) ring; Xe2 keeps the generic ring."""
    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: True)


class _FakeSpGroup:
    ring_world_size = 2
    ring_group = None


class _XpuKey:
    """A CPU tensor that claims device.type == 'xpu' for the device gate."""

    def __init__(self) -> None:
        object.__setattr__(self, "_t", torch.randn(1, 4, 2, 8))

    @property
    def device(self):
        return types.SimpleNamespace(type="xpu")

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_t"), name)


@pytest.fixture
def no_deepsymm(monkeypatch):
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEPSYMM_RING_ATTN", False)
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEP_SYMM", False)
    monkeypatch.setattr(ring_attn_utils, "HAS_KLOX_SAGE_V3", True)
    monkeypatch.delenv(RING_COMM_TRANSPORT_ENV, raising=False)
    monkeypatch.delenv("SAGE_ATTN_PRECISION", raising=False)
    yield
    # select_xpu_ring_attn_kwargs sets this process-wide default when deep_symm's
    # ring kernel is missing; clear it so later tests see their own environment.
    os.environ.pop(RING_COMM_TRANSPORT_ENV, None)


def test_requested_sycl_tla_falls_back_to_the_generic_ring_over_ipc(no_deepsymm, monkeypatch):
    monkeypatch.setenv("SAGE_ATTN_PRECISION", "mxfp8")

    kwargs = ring_attn_utils.select_xpu_ring_attn_kwargs(_XpuKey(), None, _FakeSpGroup())

    assert kwargs is None
    assert ring_attn_utils.os.environ[RING_COMM_TRANSPORT_ENV] == "auto"


def test_default_without_deepsymm_uses_an_ipc_transport(no_deepsymm):
    kwargs = ring_attn_utils.select_xpu_ring_attn_kwargs(_XpuKey(), None, _FakeSpGroup())

    assert kwargs is None
    assert ring_attn_utils.os.environ[RING_COMM_TRANSPORT_ENV] == "auto"


def test_an_explicit_transport_is_kept(no_deepsymm, monkeypatch):
    monkeypatch.setenv("SAGE_ATTN_PRECISION", "mxfp8")
    monkeypatch.setenv(RING_COMM_TRANSPORT_ENV, "xccl")

    assert ring_attn_utils.select_xpu_ring_attn_kwargs(_XpuKey(), None, _FakeSpGroup()) is None
    assert ring_attn_utils.os.environ[RING_COMM_TRANSPORT_ENV] == "xccl"


def test_klox_request_is_not_touched_by_the_fallback(no_deepsymm, monkeypatch):
    monkeypatch.setenv("SAGE_ATTN_PRECISION", "mxfp_hybrid")

    kwargs = ring_attn_utils.select_xpu_ring_attn_kwargs(torch.randn(1, 4, 2, 8), None, _FakeSpGroup())

    assert kwargs is not None and kwargs["attn_type"] == AttnType.KLOX_SAGE_V3_HYBRID
    assert RING_COMM_TRANSPORT_ENV not in ring_attn_utils.os.environ


def test_with_the_kernel_sycl_tla_is_still_selected(monkeypatch):
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEPSYMM_RING_ATTN", True)
    monkeypatch.delenv(RING_COMM_TRANSPORT_ENV, raising=False)
    monkeypatch.setenv("SAGE_ATTN_PRECISION", "mxfp8")

    kwargs = ring_attn_utils.select_xpu_ring_attn_kwargs(_XpuKey(), None, _FakeSpGroup())

    assert kwargs is not None and kwargs["attn_type"] == AttnType.SYCL_TLA
    assert RING_COMM_TRANSPORT_ENV not in ring_attn_utils.os.environ


@pytest.mark.parametrize("precision", ["mxfp4", "mxfp_hybrid"])
def test_deep_symm_without_its_ring_keeps_the_generic_ring(no_deepsymm, monkeypatch, precision):
    """The deepklox ring is the fallback only when deep_symm is not installed at all."""
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEP_SYMM", True)
    monkeypatch.setattr(ring_attn_utils, "HAS_KLOX_SAGE_V3_PURE", True)
    monkeypatch.setenv("SAGE_ATTN_PRECISION", precision)

    assert ring_attn_utils.select_xpu_ring_attn_kwargs(_XpuKey(), None, _FakeSpGroup()) is None
    assert ring_attn_utils.os.environ[RING_COMM_TRANSPORT_ENV] == "auto"


def test_mxfp8_forced_block_without_deepsymm_raises(no_deepsymm, monkeypatch):
    monkeypatch.setattr(ring_attn_utils, "HAS_KLOX_SAGE_V3_PURE", True)
    monkeypatch.setattr(ring_attn_utils, "_SAGE_FORCE_FLASH_BLOCKS", frozenset({3}))
    monkeypatch.setenv("SAGE_ATTN_PRECISION", "mxfp4")

    with pytest.raises(RuntimeError, match="at mxfp8"):
        ring_attn_utils.select_xpu_ring_attn_kwargs(_XpuKey(), None, _FakeSpGroup(), layer_idx=3)

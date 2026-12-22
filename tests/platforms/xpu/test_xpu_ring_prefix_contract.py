# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The XPU ring entry points must honor, or loudly reject, the model's packed
valid prefix on every entry -- not only on the selector-preconverted one.

* ``xpu_ring_attn_func`` documents a global ``valid_kv_length``; the
  SYCL/TLA branch used to accept it and silently drop it, so the kernel
  attended to the packed suffix padding.
* ``select_xpu_ring_attn_kwargs`` for KLOX_SAGE_V3_HYBRID guarded only the
  sequence-parallel padding; a packed valid prefix (which the kernel has no
  valid_kv_lens argument to honor) slipped through the same way.
"""

import types
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.platforms.xpu.attention.ring import ring_attn
from vllm_omni.platforms.xpu.attention.ring import select as ring_attn_utils
from vllm_omni.platforms.xpu.attention.ring.ring_attn import XPURingAttnType as AttnType

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture(autouse=True)
def _xe3p_platform(monkeypatch):
    """These tests cover the Xe3P (DeepSymm / deepklox) ring; Xe2 keeps the generic ring."""
    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: True)


@dataclass(frozen=True)
class _FakeSpGroup:
    ring_world_size: int = 2
    ring_group: object = None


class _XpuProxy:
    """A CPU tensor that claims device.type == 'xpu' for the device gate."""

    def __init__(self, t: torch.Tensor) -> None:
        object.__setattr__(self, "_t", t)

    @property
    def device(self):
        return types.SimpleNamespace(type="xpu")

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_t"), name)


@pytest.fixture
def sycl_kernel_spy(monkeypatch):
    calls: list[dict[str, Any]] = []

    def fake_kernel(**kwargs):
        calls.append(kwargs)
        q = kwargs["q"]
        return torch.zeros(tuple(q.shape)), torch.zeros(q.shape[0], q.shape[2], q.shape[1])

    monkeypatch.setattr(ring_attn, "HAS_DEEPSYMM_RING_ATTN", True)
    monkeypatch.setattr(ring_attn, "deepsymm_ring_attn_forward", fake_kernel)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    return calls


def _local_qkv(block_len=4):
    t = torch.randn(1, block_len, 2, 8)
    return _XpuProxy(t), _XpuProxy(t), _XpuProxy(t)


def test_sycl_direct_call_converts_the_global_prefix(sycl_kernel_spy):
    q, k, v = _local_qkv()

    ring_attn.xpu_ring_attn_func(
        q,
        k,
        v,
        group=object(),
        softmax_scale=0.25,
        causal=False,
        attn_type=AttnType.SYCL_TLA,
        valid_kv_length=7,
    )

    assert sycl_kernel_spy[0]["valid_kv_lens"] == [4, 3]


def test_sycl_direct_call_accepts_a_consistent_pair(sycl_kernel_spy):
    q, k, v = _local_qkv()

    ring_attn.xpu_ring_attn_func(
        q,
        k,
        v,
        group=object(),
        softmax_scale=0.25,
        causal=False,
        attn_type=AttnType.SYCL_TLA,
        valid_kv_lens=[4, 3],
        valid_kv_length=7,
    )

    assert sycl_kernel_spy[0]["valid_kv_lens"] == [4, 3]


def test_sycl_direct_call_rejects_an_inconsistent_pair(sycl_kernel_spy):
    q, k, v = _local_qkv()

    with pytest.raises(ValueError, match="disagree"):
        ring_attn.xpu_ring_attn_func(
            q,
            k,
            v,
            group=object(),
            softmax_scale=0.25,
            causal=False,
            attn_type=AttnType.SYCL_TLA,
            valid_kv_lens=[4, 4],
            valid_kv_length=7,
        )

    assert not sycl_kernel_spy


def _klox_ring_only(monkeypatch):
    """No deep_symm installed: the deepklox Sage V3 ring is the XPU ring kernel."""
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEPSYMM_RING_ATTN", False)
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEP_SYMM", False)
    monkeypatch.setattr(ring_attn_utils, "HAS_KLOX_SAGE_V3", True)
    monkeypatch.setattr(ring_attn_utils, "HAS_KLOX_SAGE_V3_PURE", True)


def test_klox_selector_rejects_a_packed_suffix_padding(monkeypatch):
    _klox_ring_only(monkeypatch)
    monkeypatch.setenv("SAGE_ATTN_PRECISION", "mxfp_hybrid")
    metadata = AttentionMetadata(extra={"valid_kv_length": 7})
    key = torch.randn(1, 4, 2, 8)

    with pytest.raises(ValueError, match="valid_kv_length"):
        ring_attn_utils.select_xpu_ring_attn_kwargs(key, metadata, _FakeSpGroup())


def test_klox_selector_accepts_a_full_valid_length(monkeypatch):
    _klox_ring_only(monkeypatch)
    monkeypatch.setenv("SAGE_ATTN_PRECISION", "mxfp_hybrid")
    metadata = AttentionMetadata(extra={"valid_kv_length": 8})
    key = torch.randn(1, 4, 2, 8)

    kwargs = ring_attn_utils.select_xpu_ring_attn_kwargs(key, metadata, _FakeSpGroup())

    assert kwargs is not None
    assert kwargs["attn_type"] == AttnType.KLOX_SAGE_V3_HYBRID


def test_sycl_tla_precision_defaults_to_bf16(sycl_kernel_spy):
    q, k, v = _local_qkv()

    ring_attn.xpu_ring_attn_func(q, k, v, softmax_scale=0.25, group=object(), attn_type=AttnType.SYCL_TLA)
    ring_attn.xpu_ring_attn_func(
        q, k, v, softmax_scale=0.25, group=object(), attn_type=AttnType.SYCL_TLA, sycl_tla_precision="fp8_pertensor"
    )

    assert [call["precision"] for call in sycl_kernel_spy] == ["bf16", "fp8_pertensor"]


@pytest.mark.parametrize(
    ("precision", "expected"),
    [
        (None, None),
        ("auto", None),
        ("mxfp_hybrid", "fp8_mixed"),
        ("mxfp4", "mxfp4"),
        ("mxfp8", "mxfp8"),
    ],
)
def test_xpu_selector_derives_the_deepsymm_ring_precision(monkeypatch, precision, expected):
    if precision is None:
        monkeypatch.delenv("SAGE_ATTN_PRECISION", raising=False)
    else:
        monkeypatch.setenv("SAGE_ATTN_PRECISION", precision)
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEPSYMM_RING_ATTN", True)
    key = torch.zeros(1, 4, 2, 8)

    kwargs = ring_attn_utils.select_xpu_ring_attn_kwargs(key, None, _FakeSpGroup())

    assert kwargs["attn_type"] == AttnType.SYCL_TLA
    assert kwargs["sycl_tla_precision"] == expected


@pytest.mark.parametrize(
    ("precision", "forced"),
    [("auto", None), ("mxfp_hybrid", "mxfp8"), ("mxfp4", "mxfp8"), ("mxfp8", "mxfp8")],
)
def test_xpu_selector_runs_forced_blocks_at_the_forced_precision(monkeypatch, precision, forced):
    monkeypatch.setenv("SAGE_ATTN_PRECISION", precision)
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEPSYMM_RING_ATTN", True)
    monkeypatch.setattr(ring_attn_utils, "DEEPSYMM_RING_HAS_MXFP8", True)
    monkeypatch.setattr(ring_attn_utils, "_SAGE_FORCE_FLASH_BLOCKS", frozenset({3}))
    key = torch.zeros(1, 4, 2, 8)

    kwargs = ring_attn_utils.select_xpu_ring_attn_kwargs(key, None, _FakeSpGroup(), layer_idx=3)

    assert kwargs["attn_type"] == AttnType.SYCL_TLA
    assert kwargs["sycl_tla_precision"] == forced


def test_klox_prequant_ring_returns_only_the_output(monkeypatch):
    out, lse = torch.zeros(1, 4, 2, 8), torch.zeros(1, 2, 4)
    monkeypatch.setattr(ring_attn, "_sage_v3_ring_prequant_enabled", lambda pure=False: True)
    monkeypatch.setattr(ring_attn, "get_ring_pull_comm", lambda group: object())
    monkeypatch.setattr(ring_attn, "_ring_sage_v3_prequant", lambda *args, **kwargs: (out, lse))
    q, k, v = _local_qkv()

    result = ring_attn.xpu_ring_attn_func(
        q, k, v, softmax_scale=0.25, group=object(), attn_type=AttnType.KLOX_SAGE_V3_HYBRID
    )

    assert result is out

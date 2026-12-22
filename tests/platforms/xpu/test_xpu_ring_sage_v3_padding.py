# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests: the prequantized sage v3 ring masks a padded K/V tail instead of refusing it.

MiniMax-H3 pads its joint sequence (720p on 8 cards: 35554 valid of 35584), so the last ring
rank's block is short. deepklox's prequant accumulate takes the logical ``kv_seq_len`` but
requires the packed buffers of exactly that length, rounded up to 64 tokens. deepklox is faked
here with the same buffer-size formula, so the tests check what the ring hands the kernel:
which bytes, how many, and which ``kv_seq_len``, for every block in ring order.
"""

import types
from typing import Any

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.platforms.xpu.attention.ring import kernels as ring_kernels
from vllm_omni.platforms.xpu.attention.ring import ring_attn as rfa
from vllm_omni.platforms.xpu.attention.ring import select as ring_attn_utils

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture(autouse=True)
def _xe3p_platform(monkeypatch):
    """These tests cover the Xe3P (DeepSymm / deepklox) ring; Xe2 keeps the generic ring."""
    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: True)


H, D = 2, 128


def _pad(n):
    return -(-n // 64) * 64


def _fake_quantize(q, k, v, tensor_layout="NHD"):
    """Same six buffers and sizes as deepklox sageattn_v3_quantize; K/V bytes carry a marker
    (the first key's value) so a test can tell which block a payload came from."""
    sq, skv = q.shape[1], k.shape[1]
    q_el, kv_el = H * _pad(sq) * D, H * _pad(skv) * D
    mark = int(k[0, 0, 0, 0].item()) & 0xFF
    sizes = (q_el // 2, q_el // 32, kv_el // 2, kv_el // 32, kv_el // 2, kv_el // 32)
    return tuple(torch.full((n,), mark if i >= 2 else 0, dtype=torch.uint8) for i, n in enumerate(sizes))


class _FakeAccumulate:
    def __init__(self):
        self.calls = []

    def __call__(
        self,
        q_quant,
        q_scale,
        k_quant,
        k_scale,
        v_quant,
        v_scale,
        acc,
        acc_lse,
        first,
        tensor_layout="NHD",
        out=None,
        kv_seq_len=None,
    ):
        skv = acc.shape[1] if kv_seq_len is None else kv_seq_len
        # deepklox's checked_prep: every buffer must be exactly the size quantize gives for Skv.
        want = _fake_quantize(torch.zeros(1, acc.shape[1], H, D), torch.zeros(1, skv, H, D), torch.zeros(1, skv, H, D))
        for got, w in zip((k_quant, k_scale, v_quant, v_scale), want[2:]):
            assert got.numel() == w.numel(), (got.numel(), w.numel())
        self.calls.append((kv_seq_len, int(k_quant[0]), first, out is not None))
        return out


@pytest.fixture
def fake_deepklox(monkeypatch: pytest.MonkeyPatch):
    accumulate = _FakeAccumulate()
    iface: Any = types.ModuleType("deepklox.sageattn_interface")
    iface.sageattn_v3_quantize = _fake_quantize
    iface.sageattn_v3_prequant_accumulate = accumulate
    pkg: Any = types.ModuleType("deepklox")
    pkg.sageattn_interface = iface
    monkeypatch.setitem(__import__("sys").modules, "deepklox", pkg)
    monkeypatch.setitem(__import__("sys").modules, "deepklox.sageattn_interface", iface)
    monkeypatch.setattr(ring_kernels, "HAS_KLOX_SAGE_V3_PURE_PREQUANT", True)
    monkeypatch.setattr(ring_kernels, "_check_klox_sage_v3_args", lambda *a, **k: None)
    return accumulate


class _LoopbackComm:
    """One rank's view of the ring: what it receives at hop h is the block of rank r - h - 1,
    taken from `payloads` (every rank's quantized K/V)."""

    def __init__(self, rank, world, payloads):
        self.rank, self.world_size, self._payloads, self._hop, self._n = rank, world, payloads, 0, 0

    def send_recv(self, t):
        src = (self.rank - self._hop - 1) % self.world_size
        out = self._payloads[src][self._n]
        self._n += 1
        return out

    def commit(self):
        pass

    def wait(self):
        self._hop += 1
        self._n = 0


@pytest.mark.parametrize(
    "block, valid",
    [
        (4448, 35554),  # H3 720p on 8 cards: 30 pad tokens, same 64-token panel count
        (4448, 35584 - 100),  # 100 pad tokens: the last block needs one panel fewer
        (4448, 35584 - 4448 + 1),  # the last rank keeps a single valid token
    ],
)
def test_prequant_ring_masks_the_padded_tail(fake_deepklox, block, valid):
    world = 8
    qs = [torch.full((1, block, H, D), float(r)) for r in range(world)]
    lens = [max(0, min(block, valid - r * block)) for r in range(world)]
    payloads = []
    for r in range(world):
        _, kv = ring_kernels.klox_sage_v3_hybrid_quantize(qs[r], qs[r], qs[r], pure=True, kv_valid_len=lens[r])
        # Every rank's payload has the full-block shape, so the ring transports stay uniform.
        assert [t.numel() for t in kv] == [t.numel() for t in _fake_quantize(qs[0], qs[0], qs[0])[2:]]
        payloads.append(kv)

    for r in range(world):
        fake_deepklox.calls.clear()
        comm = _LoopbackComm(r, world, payloads)
        rfa._ring_sage_v3_prequant(comm, qs[r], qs[r], qs[r], pure=True, valid_kv_length=valid)
        seen = [(c[0], c[1]) for c in fake_deepklox.calls]
        want = []
        for step in range(world):
            src = (r - step) % world
            want.append((lens[src] if lens[src] < block else None, src))
        assert seen == want, (r, seen, want)
        assert [c[2] for c in fake_deepklox.calls] == [True] + [False] * (world - 1)
        assert [c[3] for c in fake_deepklox.calls] == [False] * (world - 1) + [True]


def test_prequant_ring_rejects_a_rank_without_tokens(fake_deepklox):
    world, block = 4, 128
    q = torch.zeros(1, block, H, D)
    comm = _LoopbackComm(0, world, [])
    with pytest.raises(ValueError, match="holds no valid K/V"):
        rfa._ring_sage_v3_prequant(comm, q, q, q, pure=True, valid_kv_length=2 * block)


class _FakeSpGroup:
    ring_world_size = 8
    ring_group = None


@pytest.mark.parametrize("prequant", [True, False])
def test_selector_passes_the_valid_length_only_with_prequant(monkeypatch: pytest.MonkeyPatch, prequant):
    monkeypatch.setenv("SAGE_ATTN_PRECISION", "mxfp4")
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEPSYMM_RING_ATTN", False)
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEP_SYMM", False)
    monkeypatch.setattr(ring_attn_utils, "HAS_KLOX_SAGE_V3_PURE", True)
    monkeypatch.setattr(ring_attn_utils, "_sage_v3_ring_prequant_enabled", lambda pure=False: prequant)
    key = torch.zeros(1, 4448, H, D)
    meta = AttentionMetadata(extra={"valid_kv_length": 35554})
    if prequant:
        kwargs = ring_attn_utils.select_xpu_ring_attn_kwargs(key, meta, _FakeSpGroup())
        assert kwargs["valid_kv_length"] == 35554
    else:
        with pytest.raises(ValueError, match="cannot mask the padded K/V tail"):
            ring_attn_utils.select_xpu_ring_attn_kwargs(key, meta, _FakeSpGroup())


def test_selector_unpadded_has_no_valid_length(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SAGE_ATTN_PRECISION", "mxfp4")
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEPSYMM_RING_ATTN", False)
    monkeypatch.setattr(ring_attn_utils, "HAS_DEEP_SYMM", False)
    monkeypatch.setattr(ring_attn_utils, "HAS_KLOX_SAGE_V3_PURE", True)
    monkeypatch.setattr(ring_attn_utils, "_sage_v3_ring_prequant_enabled", lambda pure=False: True)
    kwargs = ring_attn_utils.select_xpu_ring_attn_kwargs(torch.zeros(1, 4448, H, D), None, _FakeSpGroup())
    assert "valid_kv_length" not in kwargs

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The opt-in DeepKLOX conv dispatcher of the Wan VAE fast path (``VLLM_OMNI_XPU_DEEPKLOX_CONV3D``)."""

from __future__ import annotations

import importlib

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import xpu_conv

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def fresh_state(monkeypatch):
    monkeypatch.setattr(xpu_conv, "_EXACT", {})
    monkeypatch.setattr(xpu_conv, "_SEEN", {})
    return xpu_conv


@torch.no_grad()
def test_disabled_dispatcher_is_plain_torch_conv(monkeypatch) -> None:
    monkeypatch.setattr(xpu_conv, "_ENABLED", False)
    torch.manual_seed(0)
    x = torch.randn(1, 4, 3, 8, 8)
    conv = nn.Conv3d(4, 6, 3, padding=(0, 1, 1))
    assert not xpu_conv.enabled()
    assert torch.equal(
        xpu_conv.conv3d(x, conv.weight, conv.bias, 1, (0, 1, 1)), F.conv3d(x, conv.weight, conv.bias, 1, (0, 1, 1))
    )
    assert torch.equal(xpu_conv.module_conv3d(conv, x), conv(x))
    w2 = torch.randn(6, 4, 3, 3)
    assert torch.equal(xpu_conv.conv2d(x[:, :, 0], w2, None, 1, 1), F.conv2d(x[:, :, 0], w2, None, 1, 1))
    assert xpu_conv.causal_conv3d(conv, x, None, conv.bias, 2) is None


def test_enabled_without_deepklox_still_falls_back(monkeypatch) -> None:
    monkeypatch.setattr(xpu_conv, "_ENABLED", True)
    monkeypatch.setattr(xpu_conv, "_dk", None)
    monkeypatch.setattr(xpu_conv, "_dkci", None)
    x = torch.randn(1, 4, 3, 8, 8, dtype=torch.bfloat16)
    w = torch.randn(6, 4, 3, 3, 3, dtype=torch.bfloat16)
    assert not xpu_conv.enabled()
    assert torch.equal(xpu_conv.conv3d(x, w, None, 1, (0, 1, 1)), F.conv3d(x, w, None, 1, (0, 1, 1)))


@pytest.mark.parametrize(
    ("padding", "dims", "expected"),
    [
        (0, 3, 0),
        (1, 3, None),  # a 3-D int padding pads time too
        ((0, 1, 1), 3, 1),
        ((0, 0, 0), 3, 0),
        ((1, 1, 1), 3, None),  # temporal padding is not the op's
        ((0, 2, 2), 3, None),  # only 0 / 1 spatially
        ((0, 1, 0), 3, None),  # unequal spatial padding
        (1, 2, 1),
        ((0, 0), 2, 0),
        ("same", 2, None),
    ],
)
def test_spatial_pad_maps_only_the_ops_padding(padding, dims, expected) -> None:
    assert xpu_conv._spatial_pad(padding, dims) == expected


def test_checked_keeps_a_shape_only_while_bitwise_equal(fresh_state) -> None:
    mod = fresh_state
    a, b = torch.ones(3), torch.full((3,), 2.0)
    calls = {"run": 0, "ref": 0}

    def run(v):
        def f():
            calls["run"] += 1
            return v

        return f

    def ref():
        calls["ref"] += 1
        return a

    # Equal on the first call: verified once, then the reference is not run again.
    assert mod._checked("same", run(a.clone()), ref) is not None
    assert mod._EXACT["same"] is True
    assert torch.equal(mod._checked("same", run(a.clone()), ref), a)
    assert calls == {"run": 2, "ref": 1}
    # Different on the first call: that call returns the reference bytes, later calls decline (the caller falls back).
    assert torch.equal(mod._checked("diff", run(b), ref), a)
    assert mod._EXACT["diff"] is False
    assert mod._checked("diff", run(b), ref) is None
    assert calls == {"run": 3, "ref": 2}


class _FakeDeepklox:
    """A deepklox stand-in whose kernels return wrong bytes, so only the bitwise check keeps the output right."""

    @staticmethod
    def conv3d_cl_prepare_weight(w):
        assert w.dim() == 5
        return w

    @staticmethod
    def conv3d_cf_prepare_weight(w):
        assert w.dim() == 5
        return w

    @staticmethod
    def conv3d_cl(x, w, bias=None, **kwargs):
        dims = 2 if x.dim() == 4 else 3
        out = (F.conv2d if dims == 2 else F.conv3d)(x, w if dims == 3 else w[:, :, 0], bias, 1, kwargs["padding"])
        return out + 1

    conv3d_cf = conv3d_cl


@torch.no_grad()
@pytest.mark.parametrize(
    "make_input",
    [
        pytest.param(lambda: torch.randn(2, 4, 3, 8, 8), id="batch2_channels_first"),
        pytest.param(lambda: torch.randn(1, 4, 3, 8, 16)[..., :8], id="strided_view"),
        pytest.param(lambda: torch.randn(1, 4, 3, 8, 8).contiguous(memory_format=torch.channels_last_3d), id="cl"),
        pytest.param(lambda: torch.randn(1, 4, 3, 8, 8), id="channels_first"),
    ],
)
def test_every_deepklox_route_is_checked_against_onednn(fresh_state, monkeypatch, make_input) -> None:
    mod = fresh_state
    monkeypatch.setattr(mod, "_ENABLED", True)
    monkeypatch.setattr(mod, "_dk", _FakeDeepklox)
    monkeypatch.setattr(mod, "_dkci", _FakeDeepklox)
    monkeypatch.setattr(mod, "_eligible", lambda *args: 1)
    torch.manual_seed(0)
    x = make_input()
    w = torch.randn(6, 4, 3, 3, 3)
    expected = F.conv3d(x, w, None, 1, (0, 1, 1))
    for _ in range(2):  # the first call finds the mismatch, later calls fall back
        assert torch.equal(mod.conv3d(x, w, None, 1, (0, 1, 1)), expected)
    w2 = torch.randn(6, 4, 3, 3)
    frame = x[:, :, 0]
    expected2 = F.conv2d(frame, w2, None, 1, 1)
    for _ in range(2):
        assert torch.equal(mod.conv2d(frame, w2, None, 1, 1), expected2)
    assert mod._EXACT and not any(mod._EXACT.values())


def _deepklox_conv3d():
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return None
    try:
        dk = importlib.import_module("deepklox")
        dkci = importlib.import_module("deepklox.conv3d_interface")
    except ImportError:
        return None
    return (dk, dkci) if hasattr(dk, "conv3d_cl") and hasattr(dkci, "conv3d_cf") else None


@pytest.mark.skipif(_deepklox_conv3d() is None, reason="needs an XPU with deepklox conv3d (Xe3P)")
@torch.no_grad()
@pytest.mark.parametrize("kd", [1, 3])
def test_deepklox_channels_first_conv_is_bitwise_onednn(fresh_state, monkeypatch, kd: int) -> None:
    mod = fresh_state
    dk, dkci = _deepklox_conv3d()
    monkeypatch.setattr(mod, "_ENABLED", True)
    monkeypatch.setattr(mod, "_dk", dk)
    monkeypatch.setattr(mod, "_dkci", dkci)
    torch.manual_seed(0)
    x = torch.randn(1, 96, 4, 45, 80, device="xpu", dtype=torch.bfloat16)
    w = (torch.randn(96, 96, kd, 3, 3, device="xpu") * 0.05).to(torch.bfloat16)
    b = torch.randn(96, device="xpu", dtype=torch.bfloat16)
    expected = F.conv3d(x, w, b, 1, (0, 1, 1))
    for _ in range(2):  # the first call verifies the shape, the second runs on the verified route
        assert torch.equal(mod.conv3d(x, w, b, 1, (0, 1, 1)), expected)


@pytest.mark.skipif(_deepklox_conv3d() is None, reason="needs an XPU with deepklox conv3d (Xe3P)")
@torch.no_grad()
def test_deepklox_channels_last_conv_matches_onednn(fresh_state, monkeypatch) -> None:
    mod = fresh_state
    dk, dkci = _deepklox_conv3d()
    monkeypatch.setattr(mod, "_ENABLED", True)
    monkeypatch.setattr(mod, "_dk", dk)
    monkeypatch.setattr(mod, "_dkci", dkci)
    torch.manual_seed(0)
    x = torch.randn(1, 96, 4, 45, 80, device="xpu", dtype=torch.bfloat16).contiguous(
        memory_format=torch.channels_last_3d
    )
    w = (torch.randn(96, 96, 3, 3, 3, device="xpu") * 0.05).to(torch.bfloat16)
    expected = F.conv3d(x, w, None, 1, (0, 1, 1))
    actual = mod.conv3d(x, w, None, 1, (0, 1, 1))
    assert torch.equal(actual, expected)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import importlib
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.attention.backends.ring import ring_globals, ring_kernels
from vllm_omni.diffusion.attention.parallel import ring

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("error", [None, TypeError, ValueError])
def test_sail_fa3_detection_handles_unusable_signatures(monkeypatch, error):
    class Forward:
        @property
        def __signature__(self):
            if error is not None:
                raise error("cannot inspect SDK forward")
            return None

        def __call__(self, q, k, v, *, softmax_scale, causal, window_size, softcap, unknown_required_arg):
            pytest.fail("Probing the ABI must not launch the kernel")

    interface = SimpleNamespace(_flash_attn_forward=Forward(), flash_attn_func=lambda: None)
    try:
        with monkeypatch.context() as context:
            context.setitem(sys.modules, "flash_attn_interface", interface)
            context.setattr("vllm_omni.platforms._current_omni_platform", SimpleNamespace(is_ppu=lambda: True))
            reloaded = importlib.reload(ring_globals)
            assert reloaded.IS_PPU
            assert not reloaded.HAS_PPU_FA3
            assert not reloaded.HAS_FA3
            assert reloaded.fa3_fwd_func is None
    finally:
        importlib.reload(ring_globals)


@pytest.mark.parametrize(
    ("is_ppu", "has_ppu_fa3", "expected"),
    [(False, False, ring.AttnType.VLLM_FA), (True, True, ring.AttnType.FA3)],
)
def test_ring_flash_attention_priority(monkeypatch, is_ppu, has_ppu_fa3, expected):
    monkeypatch.setattr(ring, "_can_use_vllm_flash_attn", lambda _device: True)
    monkeypatch.setattr(ring, "_can_use_fa4", lambda _device: True)
    monkeypatch.setattr(ring, "_can_use_fa2", lambda _device: True)
    monkeypatch.setattr(ring, "IS_PPU", is_ppu)
    monkeypatch.setattr(ring, "HAS_FA3", True)
    monkeypatch.setattr(ring, "HAS_PPU_FA3", has_ppu_fa3)
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.diffusion.attention.backends.ring_flash_attn",
        SimpleNamespace(ring_flash_attn_func=lambda *args, **kwargs: kwargs["attn_type"]),
    )
    query = SimpleNamespace(dtype=torch.bfloat16, shape=(1, 16, 4, 128), device=torch.device("cuda:0"))
    strategy = ring.RingParallelAttention(SimpleNamespace(ring_group=object()))

    assert strategy.run_attention(query, query, query, None) is expected


@pytest.mark.parametrize("explicit", [False, True])
def test_sail_ring_without_compatible_fa3(monkeypatch, explicit):
    def unexpected_probe(_device):
        pytest.fail("SAIL must bypass NVIDIA Ring kernel probes")

    monkeypatch.setattr(ring, "_can_use_vllm_flash_attn", unexpected_probe)
    monkeypatch.setattr(ring, "_can_use_fa4", unexpected_probe)
    monkeypatch.setattr(ring, "_can_use_fa2", unexpected_probe)
    monkeypatch.setattr(ring, "IS_PPU", True)
    monkeypatch.setattr(ring, "HAS_PPU_FA3", False)
    monkeypatch.setattr(ring, "HAS_AITER", True)
    sentinel = object()
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.diffusion.attention.backends.ring_pytorch_attn",
        SimpleNamespace(ring_pytorch_attn_func=lambda *args, **kwargs: sentinel),
    )
    query = SimpleNamespace(dtype=torch.bfloat16, shape=(1, 16, 4, 128), device=torch.device("cuda:0"))
    strategy = ring.RingParallelAttention(
        SimpleNamespace(ring_group=object()), attn_backend_pref="FLASH_ATTN", attn_backend_explicit=explicit
    )
    if explicit:
        with pytest.raises(RuntimeError, match="no compatible ring kernel"):
            strategy.run_attention(query, query, query, None)
    else:
        assert strategy.run_attention(query, query, query, None) is sentinel


@pytest.mark.parametrize("uses_tuple_window", [False, True])
@pytest.mark.parametrize("window", [None, (7, 2)])
def test_fa3_forward_passes_window_and_returns_lse(monkeypatch, uses_tuple_window, window):
    query, key, value = object(), object(), object()
    output, lse = object(), object()
    left, right = window or (-1, -1)

    def check_forward(q, k, v, softmax_scale, causal, softcap):
        assert (q, k, v) == (query, key, value)
        assert softmax_scale == 0.125
        assert causal is True
        assert softcap == 0.0
        return output, lse, None, None

    def tuple_forward(q, k, v, *, window_size, softmax_scale, causal, softcap, out_):
        assert window_size == (left, right)
        assert out_ is None
        return check_forward(q, k, v, softmax_scale, causal, softcap)

    def split_forward(q, k, v, *, window_size_left, window_size_right, softmax_scale, causal, softcap):
        assert (window_size_left, window_size_right) == (left, right)
        return check_forward(q, k, v, softmax_scale, causal, softcap)

    forward = ring_globals._sail_fa3_forward(tuple_forward if uses_tuple_window else split_forward)
    monkeypatch.setattr(ring_kernels, "HAS_FA3", True)
    monkeypatch.setattr(ring_kernels, "fa3_fwd_func", forward)

    assert ring_kernels.fa3_forward(query, key, value, 0.0, 0.125, True, window, None, None, False) == (output, lse)

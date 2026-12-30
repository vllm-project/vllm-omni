# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import importlib
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_omni.diffusion.attention.backends.ring import ring_globals, ring_kernels
from vllm_omni.diffusion.attention.parallel import factory, ring

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _xpu_attention_input(dtype=torch.bfloat16):
    return SimpleNamespace(
        dtype=dtype,
        shape=(1, 16, 4, 128),
        device=SimpleNamespace(type="xpu", index=0),
    )


@pytest.fixture(autouse=True)
def disable_vllm_fa_ring_path(monkeypatch):
    """Keep fallback-selection tests independent of the installed vLLM wheel."""
    monkeypatch.setattr(ring, "_can_use_vllm_flash_attn", lambda _device: False)
    monkeypatch.setattr(ring, "IS_PPU", False)


def test_source_build_fa3_is_hopper_only(monkeypatch):
    fake_interface = SimpleNamespace(
        _flash_attn_forward=lambda *args, **kwargs: None,
        flash_attn_func=lambda *args, **kwargs: None,
    )
    try:
        with monkeypatch.context() as context:
            context.setitem(sys.modules, "flash_attn_interface", fake_interface)
            context.setattr("vllm_omni.platforms._current_omni_platform", SimpleNamespace(is_ppu=lambda: False))
            reloaded = importlib.reload(ring_globals)
            assert reloaded.HAS_FA3
            assert reloaded.FA3_SUPPORTED_CUDA_MAJORS == frozenset({9})
    finally:
        importlib.reload(ring_globals)


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        ((8, 0), True),
        ((8, 9), True),
        ((9, 0), True),
        ((10, 0), False),
        ((10, 3), False),
        ((12, 0), False),
    ],
)
def test_can_use_fa3_checks_device_arch(monkeypatch, capability, expected):
    monkeypatch.setattr(ring, "HAS_FA3", True)
    monkeypatch.setattr(ring, "FA3_SUPPORTED_CUDA_MAJORS", frozenset({8, 9}))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: capability)

    assert ring._can_use_fa3(torch.device("cuda")) is expected


def test_can_use_fa3_preserves_unknown_extension_contract(monkeypatch):
    monkeypatch.setattr(ring, "HAS_FA3", True)
    monkeypatch.setattr(ring, "FA3_SUPPORTED_CUDA_MAJORS", None)

    assert ring._can_use_fa3(torch.device("cuda"))


def test_ring_prefers_vllm_flash_attention(monkeypatch):
    captured = {}

    def fake_ring_flash_attn_func(*args, **kwargs):
        captured.update(kwargs)
        return "output"

    monkeypatch.setattr(ring, "_can_use_vllm_flash_attn", lambda _device: True)
    monkeypatch.setattr(ring, "_can_use_fa4", lambda _device: True)
    monkeypatch.setattr(ring, "_can_use_fa3", lambda _device: True)
    monkeypatch.setattr(ring, "_can_use_fa2", lambda _device: True)
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.diffusion.attention.backends.ring_flash_attn",
        SimpleNamespace(ring_flash_attn_func=fake_ring_flash_attn_func),
    )
    query = SimpleNamespace(
        dtype=torch.bfloat16,
        shape=(1, 16, 4, 128),
        device=torch.device("cuda:0"),
    )

    strategy = ring.RingParallelAttention(SimpleNamespace(ring_group=object()))

    assert strategy.run_attention(query, "key", "value", None) == "output"
    assert captured["attn_type"].value == "vllm_fa"


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        ((8, 0), True),
        ((9, 0), True),
        ((10, 0), False),
        ((10, 3), False),
        ((12, 0), False),
    ],
)
def test_can_use_fa2_checks_device_arch(monkeypatch, capability, expected):
    monkeypatch.setattr(ring, "HAS_FLASH_ATTN", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: capability)

    assert ring._can_use_fa2(torch.device("cuda")) is expected


def test_ring_falls_back_to_sdpa_when_fa3_extension_has_no_device_kernel(monkeypatch):
    monkeypatch.setattr(ring, "HAS_FA3", True)
    monkeypatch.setattr(ring, "HAS_FA4", False)
    monkeypatch.setattr(ring, "HAS_FLASH_ATTN", False)
    monkeypatch.setattr(ring, "HAS_AITER", False)
    monkeypatch.setattr(ring, "_can_use_fa3", lambda _device: False)

    expected = torch.randn(1, 2, 1, 8)

    def fake_ring_sdpa(*args, **kwargs):
        return expected

    module_name = "vllm_omni.diffusion.attention.backends.ring_pytorch_attn"
    monkeypatch.setitem(sys.modules, module_name, SimpleNamespace(ring_pytorch_attn_func=fake_ring_sdpa))

    strategy = ring.RingParallelAttention(SimpleNamespace(ring_group=object()))
    query = torch.randn(1, 2, 1, 8, dtype=torch.bfloat16)
    actual = strategy.run_attention(query, query, query, attn_metadata=None)

    assert actual is expected


def test_explicit_ring_backend_does_not_fallback_to_sdpa(monkeypatch):
    monkeypatch.setattr(ring, "HAS_FA3", True)
    monkeypatch.setattr(ring, "HAS_FA4", False)
    monkeypatch.setattr(ring, "HAS_FLASH_ATTN", False)
    monkeypatch.setattr(ring, "HAS_AITER", False)
    monkeypatch.setattr(ring, "_can_use_fa3", lambda _device: False)

    strategy = ring.RingParallelAttention(
        SimpleNamespace(ring_group=object()),
        attn_backend_pref="FLASH_ATTN",
        attn_backend_explicit=True,
    )
    query = torch.randn(1, 2, 1, 8, dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="explicitly selected"):
        strategy.run_attention(query, query, query, attn_metadata=None)


@pytest.mark.parametrize(
    "backend_pref",
    [
        "CUDNN_ATTN",
        "FLASH_ATTN_HUB",
        "FLASH_ATTN_3_HUB",
    ],
)
def test_explicit_non_ring_backend_is_rejected(monkeypatch, backend_pref):
    # Local FA is available so a missing rejection would silently run FA4/FA3/FA2
    # instead of the requested Hub/cuDNN backend.
    monkeypatch.setattr(ring, "HAS_FA4", True)
    monkeypatch.setattr(ring, "_can_use_fa4", lambda _device: True)
    module_name = "vllm_omni.diffusion.attention.backends.ring_pytorch_attn"
    monkeypatch.setitem(
        sys.modules,
        module_name,
        SimpleNamespace(ring_pytorch_attn_func=lambda *args, **kwargs: pytest.fail("unexpected SDPA fallback")),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.diffusion.attention.backends.ring_flash_attn",
        SimpleNamespace(ring_flash_attn_func=lambda *args, **kwargs: pytest.fail("unexpected local FA ring")),
    )
    strategy = ring.RingParallelAttention(
        SimpleNamespace(ring_group=object()),
        attn_backend_pref=backend_pref,
        attn_backend_explicit=True,
    )
    query = torch.randn(1, 2, 1, 8, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="ring sequence parallelism has no implementation"):
        strategy.run_attention(query, query, query, attn_metadata=None)


@pytest.mark.parametrize("backend_explicit", [False, True])
def test_xpu_sdpa_selection_uses_sdpa_ring(monkeypatch, backend_explicit):
    monkeypatch.setattr(
        ring.current_omni_platform,
        "get_ring_attention_impl",
        lambda *args, **kwargs: pytest.fail("SDPA selection must not select a platform ring kernel"),
    )
    expected = object()
    seen: dict[str, Any] = {}

    def fake_sdpa(*args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return expected

    module_name = "vllm_omni.diffusion.attention.backends.ring_pytorch_attn"
    monkeypatch.setitem(sys.modules, module_name, SimpleNamespace(ring_pytorch_attn_func=fake_sdpa))
    strategy = ring.RingParallelAttention(
        SimpleNamespace(ring_group=object()),
        attn_backend_pref="TORCH_SDPA",
        attn_backend_explicit=backend_explicit,
    )
    query = _xpu_attention_input()

    assert strategy.run_attention(query, query, query, attn_metadata=None) is expected
    assert seen["args"][:3] == (query, query, query)
    assert seen["kwargs"]["group"] is strategy._sp_group.ring_group


@pytest.mark.parametrize("backend_pref", ["CUDNN_ATTN", "FLASHINFER_ATTN", "TRTLLM_ATTN", "FLASH_ATTN_HUB"])
def test_xpu_explicit_non_ring_backend_is_rejected(monkeypatch, backend_pref):
    monkeypatch.setattr(
        ring.current_omni_platform,
        "get_ring_attention_impl",
        lambda *args, **kwargs: pytest.fail("explicit non-ring backend must not select a platform ring kernel"),
    )
    strategy = ring.RingParallelAttention(
        SimpleNamespace(ring_group=object()),
        attn_backend_pref=backend_pref,
        attn_backend_explicit=True,
    )
    query = _xpu_attention_input()

    with pytest.raises(ValueError, match="ring sequence parallelism has no implementation"):
        strategy.run_attention(query, query, query, attn_metadata=None)


def test_platform_ring_kernel_serves_a_local_only_preference(monkeypatch):
    platform = ring.current_omni_platform
    monkeypatch.setattr(platform, "supports_ring_attention_backend", lambda name: name == "sage_attn_3")
    expected = object()
    selected = {}

    def fake_impl(*args, **kwargs):
        selected["impl_kwargs"] = kwargs
        return expected

    def fake_get_ring_attention_impl(key, metadata, sp_group, layer_idx):
        selected["key"], selected["layer_idx"] = key, layer_idx
        return fake_impl

    monkeypatch.setattr(platform, "get_ring_attention_impl", fake_get_ring_attention_impl)
    strategy = ring.RingParallelAttention(
        SimpleNamespace(ring_group=object()),
        attn_backend_pref="SAGE_ATTN_3",
        attn_backend_explicit=True,
    )
    query = _xpu_attention_input()

    assert strategy.run_attention(query, query, query, attn_metadata=None, layer_idx=7) is expected
    assert selected["key"] is query and selected["layer_idx"] == 7
    assert selected["impl_kwargs"]["group"] is strategy._sp_group.ring_group


def test_local_only_preference_without_platform_ring_kernel_raises(monkeypatch):
    monkeypatch.setattr(ring.current_omni_platform, "supports_ring_attention_backend", lambda name: False)
    strategy = ring.RingParallelAttention(
        SimpleNamespace(ring_group=object()),
        attn_backend_pref="SAGE_ATTN_3",
        attn_backend_explicit=True,
    )
    query = _xpu_attention_input()

    with pytest.raises(ValueError, match="ring sequence parallelism has no implementation"):
        strategy.run_attention(query, query, query, attn_metadata=None)


def test_xpu_auto_float32_ring_uses_sdpa_before_xpu_kernel(monkeypatch):
    monkeypatch.setattr(
        ring.current_omni_platform,
        "get_ring_attention_impl",
        lambda *args, **kwargs: pytest.fail("float32 must not select a platform ring kernel"),
    )
    expected = object()
    module_name = "vllm_omni.diffusion.attention.backends.ring_pytorch_attn"
    monkeypatch.setitem(
        sys.modules,
        module_name,
        SimpleNamespace(ring_pytorch_attn_func=lambda *args, **kwargs: expected),
    )
    strategy = ring.RingParallelAttention(
        SimpleNamespace(ring_group=object()),
        attn_backend_pref="FLASH_ATTN",
        attn_backend_explicit=False,
    )
    query = _xpu_attention_input(dtype=torch.float32)

    assert strategy.run_attention(query, query, query, attn_metadata=None) is expected


@pytest.mark.parametrize("backend_pref", ["FLASH_ATTN", "SAGE_ATTN_3"])
def test_xpu_explicit_float32_ring_rejects_before_xpu_kernel(monkeypatch, backend_pref):
    monkeypatch.setattr(ring.current_omni_platform, "supports_ring_attention_backend", lambda name: True)
    monkeypatch.setattr(
        ring.current_omni_platform,
        "get_ring_attention_impl",
        lambda *args, **kwargs: pytest.fail("float32 must not select a platform ring kernel"),
    )
    strategy = ring.RingParallelAttention(
        SimpleNamespace(ring_group=object()),
        attn_backend_pref=backend_pref,
        attn_backend_explicit=True,
    )
    query = _xpu_attention_input(dtype=torch.float32)

    with pytest.raises(ValueError, match="does not support float32"):
        strategy.run_attention(query, query, query, attn_metadata=None)


def test_explicit_flash_ring_rejects_float32_instead_of_falling_back(monkeypatch):
    module_name = "vllm_omni.diffusion.attention.backends.ring_pytorch_attn"
    monkeypatch.setitem(
        sys.modules,
        module_name,
        SimpleNamespace(ring_pytorch_attn_func=lambda *args, **kwargs: pytest.fail("unexpected SDPA fallback")),
    )
    strategy = ring.RingParallelAttention(
        SimpleNamespace(ring_group=object()),
        attn_backend_pref="FLASH_ATTN",
        attn_backend_explicit=True,
    )
    query = torch.randn(1, 2, 1, 8, dtype=torch.float32)

    with pytest.raises(ValueError, match="does not support float32"):
        strategy.run_attention(query, query, query, attn_metadata=None)


def test_pytorch_ring_flash_op_rejects_float32():
    query = torch.randn(1, 2, 1, 8, dtype=torch.float32)

    with pytest.raises(ValueError, match="does not support float32"):
        ring_kernels.pytorch_attn_forward(query, query, query, op_type="flash")


def test_configured_sp_does_not_fallback_when_group_is_unavailable(monkeypatch):
    parallel_config = SimpleNamespace(ulysses_degree=2, ring_degree=1, allgather_degree=1)
    forward_context = SimpleNamespace(omni_diffusion_config=SimpleNamespace(parallel_config=parallel_config))
    monkeypatch.setattr(factory, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(factory, "get_forward_context", lambda: forward_context)
    monkeypatch.setattr(
        factory,
        "get_sp_group",
        lambda: (_ for _ in ()).throw(RuntimeError("SP group is not initialized")),
    )

    with pytest.raises(RuntimeError, match="SP is configured"):
        factory.build_parallel_attention_strategy(scatter_idx=2, gather_idx=1, use_sync=False)


def test_configured_sp_rejects_single_rank_group(monkeypatch):
    parallel_config = SimpleNamespace(ulysses_degree=2, ring_degree=1, allgather_degree=1)
    forward_context = SimpleNamespace(omni_diffusion_config=SimpleNamespace(parallel_config=parallel_config))
    monkeypatch.setattr(factory, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(factory, "get_forward_context", lambda: forward_context)
    monkeypatch.setattr(factory, "get_sp_group", lambda: SimpleNamespace())
    monkeypatch.setattr(factory, "get_sequence_parallel_world_size", lambda: 1)

    with pytest.raises(RuntimeError, match="world size is not greater than one"):
        factory.build_parallel_attention_strategy(scatter_idx=2, gather_idx=1, use_sync=False)

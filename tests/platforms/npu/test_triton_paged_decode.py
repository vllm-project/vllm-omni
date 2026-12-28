# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for the Ascend Triton paged-decode attention module."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _load_triton_paged_decode(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_310p: bool = False,
    is_950: bool = False,
):
    triton_mod = types.ModuleType("vllm.triton_utils")

    class _DummyTL:
        constexpr = int

        @staticmethod
        def load(*_args, **_kwargs):
            return None

    class _DummyTriton:
        @staticmethod
        def jit(fn):
            return fn

    triton_mod.tl = _DummyTL  # type: ignore[attr-defined]
    triton_mod.triton = _DummyTriton  # type: ignore[attr-defined]

    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda _name: SimpleNamespace(info=lambda *_a, **_k: None)  # type: ignore[attr-defined]

    asc_ctx_mod = types.ModuleType("vllm_ascend.ascend_forward_context")
    asc_ctx_mod._EXTRA_CTX = SimpleNamespace(is_draft_model=False)  # type: ignore[attr-defined]

    asc_attn_mod = types.ModuleType("vllm_ascend.attention.attention_v1")
    asc_attn_mod.AscendAttentionState = SimpleNamespace(DecodeOnly="decode")  # type: ignore[attr-defined]

    asc_utils_mod = types.ModuleType("vllm_ascend.utils")
    asc_utils_mod.is_950 = lambda: is_950  # type: ignore[attr-defined]

    p310_mod = types.ModuleType("vllm_omni.platforms.npu._310p")
    p310_mod.is_310p = lambda: is_310p  # type: ignore[attr-defined]

    for name, mod in (
        ("vllm.triton_utils", triton_mod),
        ("vllm.logger", logger_mod),
        ("vllm_ascend.ascend_forward_context", asc_ctx_mod),
        ("vllm_ascend.attention.attention_v1", asc_attn_mod),
        ("vllm_ascend.utils", asc_utils_mod),
        ("vllm_omni.platforms.npu._310p", p310_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    path = Path(__file__).resolve().parents[3] / "vllm_omni/platforms/npu/attention/triton_paged_decode.py"
    spec = importlib.util.spec_from_file_location("_test_triton_paged_decode", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_capability_guards_and_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_triton_paged_decode(monkeypatch)
    assert mod.is_enabled() is True
    assert mod._DEFAULT_SPLITS == 4
    assert mod._q_pad_for(4) == 16
    assert mod._q_pad_for(8) == 16
    assert mod._q_pad_for(24) == 32
    assert mod._uniform_single_token_count([1, 2, 3]) == 3
    assert mod._uniform_single_token_count([2, 4]) == 0
    assert mod._uniform_single_token_count([]) == 0
    assert _load_triton_paged_decode(monkeypatch, is_950=True).is_enabled() is False
    assert _load_triton_paged_decode(monkeypatch, is_310p=True).is_enabled() is False


def test_install_if_applicable_respects_context_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_triton_paged_decode(monkeypatch)
    install_calls: list[str] = []
    ssd_mod = types.ModuleType("vllm_omni.platforms.npu.attention.static_shape_decode")
    ssd_mod.capacity_for = lambda max_len, bs: 0 if max_len > 8192 else max_len  # type: ignore[attr-defined]
    ssd_mod.install_into_ascend_backend = lambda: install_calls.append("installed")  # type: ignore[attr-defined]
    attn_pkg = types.ModuleType("vllm_omni.platforms.npu.attention")
    attn_pkg.static_shape_decode = ssd_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm_omni.platforms.npu.attention", attn_pkg)
    monkeypatch.setitem(sys.modules, "vllm_omni.platforms.npu.attention.static_shape_decode", ssd_mod)

    short_cfg = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=4096),
        cache_config=SimpleNamespace(block_size=128),
    )
    long_cfg = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=32768),
        cache_config=SimpleNamespace(block_size=128),
    )
    assert mod.install_if_applicable(short_cfg) is False
    assert mod.install_if_applicable(SimpleNamespace(model_config=None, cache_config=None)) is False
    assert install_calls == []
    assert mod.install_if_applicable(long_cfg) is True
    assert install_calls == ["installed"]


def test_maybe_full_graph_decode_guards_and_scratch_retirement(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_triton_paged_decode(monkeypatch)
    impl = SimpleNamespace(
        use_bnsd_kv_cache=True,
        sinks=None,
        sliding_window=None,
        enable_c8_quant=False,
        enable_hamming_sparse=False,
        key_cache=None,
        value_cache=None,
        num_heads=16,
        num_kv_heads=2,
        head_size=128,
        scale=0.088,
    )
    meta = SimpleNamespace(
        attn_state="decode",
        causal=True,
        fia_inputs_persistent=True,
        block_tables=torch.zeros((1, 4), dtype=torch.int32),
        seq_lens_gpu=torch.ones((1,), dtype=torch.int32),
        actual_seq_lengths_q=[1],
    )
    q = torch.zeros((1, 16, 128), dtype=torch.bfloat16)
    out = torch.zeros_like(q)
    assert mod.maybe_full_graph_decode(impl, q, meta, out) is None

    impl.use_bnsd_kv_cache = False
    impl.sinks = torch.zeros(1)
    assert mod.maybe_full_graph_decode(impl, q, meta, out) is None

    impl.sinks = None
    impl.key_cache = torch.zeros((4, 128, 2, 128), dtype=torch.bfloat16)
    impl.value_cache = torch.zeros_like(impl.key_cache)
    meta.fia_inputs_persistent = False
    assert mod.maybe_full_graph_decode(impl, q, meta, out) is None

    meta.fia_inputs_persistent = True
    assert mod.maybe_full_graph_decode(impl, q, meta, out) is None

    class _FakeNpuTensor:
        def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, device: str = "npu:0") -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = device
            self.is_npu = True

        def stride(self, dim: int = -1) -> int:
            return 1

    impl.head_size = 8
    impl.key_cache = _FakeNpuTensor((4, 128, 2, 8), torch.bfloat16)
    impl.value_cache = _FakeNpuTensor((4, 128, 2, 8), torch.bfloat16)
    meta.block_tables = _FakeNpuTensor((1, 4), torch.int32)
    meta.seq_lens_gpu = _FakeNpuTensor((1,), torch.int32)
    assert (
        mod.maybe_full_graph_decode(
            impl,
            _FakeNpuTensor((1, 16, 8), torch.bfloat16),
            meta,
            _FakeNpuTensor((1, 16, 8), torch.bfloat16),
        )
        is None
    )

    meta.block_tables = _FakeNpuTensor((1, 4), torch.int32, device="npu:1")
    impl.head_size = 128
    impl.key_cache = _FakeNpuTensor((4, 128, 2, 128), torch.bfloat16)
    impl.value_cache = _FakeNpuTensor((4, 128, 2, 128), torch.bfloat16)
    assert (
        mod.maybe_full_graph_decode(
            impl,
            _FakeNpuTensor((1, 16, 128), torch.bfloat16),
            meta,
            _FakeNpuTensor((1, 16, 128), torch.bfloat16),
        )
        is None
    )

    monkeypatch.setattr(mod.torch, "empty", lambda shape, dtype, device: torch.zeros(shape, dtype=dtype))
    dev = SimpleNamespace(index=0)
    mod.prewarm_scratch(2, 16, 128, torch.bfloat16, dev)
    first_buf = mod._scratch_cache[(0, 16, 128, torch.bfloat16)]
    mod.prewarm_scratch(4, 16, 128, torch.bfloat16, dev)
    assert first_buf in mod._retired_scratch

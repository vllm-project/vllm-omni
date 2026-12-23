# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU dispatch contracts for the Ascend MindIE-SD VSA block-sparse path."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_omni.diffusion.attention.ops import block_sparse
from vllm_omni.diffusion.attention.ops.block_sparse import (
    _mindiesd_block_sparse_attention_bshd,
    block_sparse_attn_bshd,
    build_prefix_dense_block_map,
    resolve_block_sparse_provider,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@dataclass(frozen=True)
class _Device:
    type: str


@pytest.fixture(autouse=True)
def _clear_provider_cache():
    resolve_block_sparse_provider.cache_clear()
    yield
    resolve_block_sparse_provider.cache_clear()


def _with_mindiesd(monkeypatch):
    monkeypatch.setattr(
        block_sparse.importlib.util,
        "find_spec",
        lambda name: object() if name == "mindiesd" else None,
    )


@pytest.mark.parametrize("provider", ["auto", "mindiesd"])
def test_npu_provider_resolves_to_mindiesd(monkeypatch, provider):
    _with_mindiesd(monkeypatch)
    resolved = resolve_block_sparse_provider(
        provider,
        "bf16",
        _Device("npu"),
        torch.bfloat16,
        128,
        block_size=64,
    )
    assert resolved == "mindiesd"


def test_npu_provider_rejects_unsupported_provider(monkeypatch):
    _with_mindiesd(monkeypatch)
    with pytest.raises(ValueError, match="unsupported VSA provider on NPU"):
        resolve_block_sparse_provider(
            "fastvideo",
            "bf16",
            _Device("npu"),
            torch.bfloat16,
            128,
            block_size=64,
        )


@pytest.mark.parametrize(
    ("precision", "dtype", "match"),
    [
        ("sage", torch.bfloat16, "BF16 precision"),
        ("bf16", torch.float32, "BF16/FP16 inputs"),
    ],
)
def test_npu_provider_validates_precision_and_dtype(monkeypatch, precision, dtype, match):
    _with_mindiesd(monkeypatch)
    with pytest.raises(ValueError, match=match):
        resolve_block_sparse_provider(
            "auto",
            precision,
            _Device("npu"),
            dtype,
            128,
            block_size=64,
        )


def test_npu_provider_requires_mindiesd(monkeypatch):
    monkeypatch.setattr(block_sparse.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="requires MindIE-SD"):
        resolve_block_sparse_provider(
            "auto",
            "bf16",
            _Device("npu"),
            torch.bfloat16,
            128,
            block_size=64,
        )


def test_mindiesd_provider_is_rejected_outside_npu():
    with pytest.raises(ValueError, match="requires an Ascend NPU"):
        resolve_block_sparse_provider(
            "mindiesd",
            "bf16",
            _Device("cuda"),
            torch.bfloat16,
            128,
            block_size=64,
        )


@pytest.mark.parametrize(("block_size", "blocks"), [(64, 2), (64, 3), (128, 2), (128, 3)])
@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.int8])
def test_mindiesd_block_sparse_bnsd_int8_mask_and_odd_block_padding(monkeypatch, block_size, blocks, mask_dtype):
    captured: dict[str, Any] = {}

    def execute(**kwargs):
        captured.update(kwargs)
        return kwargs["query"].clone(), None

    monkeypatch.setitem(sys.modules, "mindiesd", types.ModuleType("mindiesd"))
    monkeypatch.setattr(
        torch,
        "ops",
        SimpleNamespace(
            mindiesd=SimpleNamespace(block_sparse_attention=execute),
        ),
    )

    seq_len = blocks * block_size
    query = torch.randn(1, seq_len, 2, 8, dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    block_map = torch.ones(1, 2, blocks, blocks, dtype=mask_dtype)

    output = _mindiesd_block_sparse_attention_bshd(query, key, value, block_map, 0.5, block_size)

    padded_blocks = blocks + (blocks % 2)
    assert output.shape == query.shape
    assert captured["query"].shape == (1, 2, padded_blocks * block_size, 8)
    assert captured["query"].dtype == torch.bfloat16
    assert captured["block_sparse_mask"].dtype == torch.int8
    assert captured["block_sparse_mask"].shape == (1, 2, padded_blocks, padded_blocks)
    if blocks % 2:
        assert torch.count_nonzero(captured["block_sparse_mask"][:, :, -1, :]) == 0
        assert torch.count_nonzero(captured["block_sparse_mask"][:, :, :, -1]) == 0
        assert torch.count_nonzero(captured["query"][:, :, -block_size:, :]) == 0
    assert captured["q_input_layout"] == "BNSD"
    assert captured["kv_input_layout"] == "BNSD"
    assert captured["block_shape"] == [block_size, block_size]
    assert captured["num_key_value_heads"] == 2
    assert captured["scale_value"] == 0.5
    assert captured["inner_precise"] == 0


@pytest.mark.parametrize(
    ("query_shape", "mask_shape", "scale", "match"),
    [
        ((64, 2, 8), (1, 2, 1, 1), 0.5, "matching nonempty BSHD"),
        ((1, 64, 2, 8), (1, 2, 1, 2), 0.5, "block_map"),
        ((1, 65, 2, 8), (1, 2, 2, 2), 0.5, "complete tiles"),
        ((1, 64, 2, 8), (1, 2, 1, 1), float("nan"), "softmax_scale"),
    ],
)
def test_mindiesd_block_sparse_rejects_invalid_inputs(monkeypatch, query_shape, mask_shape, scale, match):
    monkeypatch.setitem(sys.modules, "mindiesd", types.ModuleType("mindiesd"))
    query = torch.zeros(query_shape, dtype=torch.bfloat16)
    block_map = torch.ones(mask_shape, dtype=torch.int8)
    with pytest.raises(ValueError, match=match):
        _mindiesd_block_sparse_attention_bshd(query, query, query, block_map, scale, 64)


def test_block_sparse_dispatch_rejects_sage_precision():
    query = torch.zeros(1, 64, 2, 8, dtype=torch.bfloat16)
    block_map = torch.ones(1, 2, 1, 1, dtype=torch.int8)
    with pytest.raises(ValueError, match="BF16 precision"):
        block_sparse_attn_bshd(
            query,
            query,
            query,
            block_map,
            None,
            0.5,
            provider="mindiesd",
            precision="sage",
            block_size=64,
        )


def test_build_prefix_dense_block_map_supports_int8():
    scores = torch.randn(1, 2, 4, 4)
    mask = build_prefix_dense_block_map(scores, 1, 3, 2, dtype=torch.int8)
    assert mask.dtype == torch.int8
    assert mask.shape == scores.shape
    assert bool((mask[..., :1] == 1).all())
    assert bool((mask[..., :, :1] == 1).all())
    assert build_prefix_dense_block_map(scores, 1, 3, 2).dtype == torch.bool

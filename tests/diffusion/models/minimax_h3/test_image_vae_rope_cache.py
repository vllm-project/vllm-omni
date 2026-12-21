# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for 2D RoPE caching in MiniMax-H3 Image VAE _ViT2dDecoder."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import nn

_VAE_FILE = Path(__file__).resolve().parents[4] / "vllm_omni/diffusion/models/minimax_h3/image_vae.py"

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _load_vit_decoder_namespace() -> dict[str, Any]:
    source = _VAE_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_VAE_FILE))
    wanted = {
        "_token_ids_2d",
        "_RotaryEmbedding2d",
        "_rotate_half",
        "_apply_rope",
        "_fp32_norm",
        "_Attention",
        "_FeedForward",
        "_TransformerBlock",
        "_ViT2dDecoder",
    }
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted)
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id in {"MINIMAX_H3_IMAGE_VAE_RATIO", "_MAX_ROPE_CACHE_ENTRIES"}
                for t in node.targets
            )
        )
    ]
    ns: dict[str, Any] = {"math": math, "torch": torch, "F": F, "nn": nn, "Any": Any}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(_VAE_FILE), "exec"), ns)
    return ns


def _make_tiny_decoder(ns: dict[str, Any]):
    config = {
        "heads": 2,
        "dim_head": 16,
        "rope_dim_ratio": 0.5,
        "rope_theta": 10000.0,
        "num_register_tokens": 2,
        "num_layers": 1,
        "eps": 1e-5,
    }
    return ns["_ViT2dDecoder"](config, in_channels=4, out_channels=3).eval()


def test_rope_cache_hits_and_matches_uncached_bit_exact() -> None:
    ns = _load_vit_decoder_namespace()
    decoder = _make_tiny_decoder(ns)
    x = torch.randn(2, 4, 3, 5, dtype=torch.float32)

    calls = 0
    orig_forward = decoder.pos_embed.forward

    def _counting_forward(ids: torch.Tensor):
        nonlocal calls
        calls += 1
        return orig_forward(ids)

    decoder.pos_embed.forward = _counting_forward  # type: ignore[method-assign]

    with torch.no_grad():
        out1 = decoder(x)
        out2 = decoder(x)
        out3 = decoder(torch.randn(1, 4, 3, 5, dtype=torch.float32))

    assert calls == 1
    assert torch.equal(out1, out2)
    assert out3.shape == (1, 3, 3 * 16, 5 * 16)
    assert len(decoder._rope_cache) == 1

    # Compare against freshly recomputed RoPE tables.
    with torch.no_grad():
        ids = ns["_token_ids_2d"](3, 5, x.device, x.dtype)
        ids = torch.cat([ids, ids.new_zeros(1, 3, 2)], dim=1)
        cos_ref, sin_ref = orig_forward(ids)
        cached_cos, cached_sin = next(iter(decoder._rope_cache.values()))
        assert torch.equal(cached_cos, cos_ref)
        assert torch.equal(cached_sin, sin_ref)


def test_rope_cache_respects_distinct_keys_and_bound() -> None:
    ns = _load_vit_decoder_namespace()
    max_entries = ns["_MAX_ROPE_CACHE_ENTRIES"]
    decoder = _make_tiny_decoder(ns)

    with torch.no_grad():
        r_f32 = decoder._get_rope(2, 2, 3, torch.device("cpu"), torch.float32, torch.float32)
        r_bf16 = decoder._get_rope(2, 2, 3, torch.device("cpu"), torch.float32, torch.bfloat16)
        assert r_f32[0].dtype == torch.float32
        assert r_bf16[0].dtype == torch.bfloat16
        assert len(decoder._rope_cache) == 2

        for h in range(1, max_entries + 10):
            decoder._get_rope(h, 2, 3, torch.device("cpu"), torch.float32, torch.float32)

    assert len(decoder._rope_cache) == max_entries
    # Oldest entry evicted.
    assert (2, 2, 3, torch.device("cpu"), torch.float32, torch.float32) not in decoder._rope_cache


def test_rope_cache_skips_when_grad_enabled() -> None:
    ns = _load_vit_decoder_namespace()
    decoder = _make_tiny_decoder(ns)
    with torch.enable_grad():
        decoder._get_rope(2, 2, 3, torch.device("cpu"), torch.float32, torch.float32)
    assert len(decoder._rope_cache) == 0

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for 2D RoPE caching lifecycle and bounds in MiniMax-H3 Image VAE."""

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
    wanted_consts = {"MINIMAX_H3_IMAGE_VAE_RATIO", "_MAX_ROPE_CACHE_ENTRIES", "_MAX_ROPE_CACHE_BYTES"}
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted)
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in wanted_consts for t in node.targets)
        )
    ]
    ns: dict[str, Any] = {"math": math, "torch": torch, "F": F, "nn": nn, "Any": Any}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(_VAE_FILE), "exec"), ns)
    return ns


def _load_prepare_decoder_weights():
    source = _VAE_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_VAE_FILE))
    vae_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3ImageVAE")
    method = next(
        node for node in vae_cls.body if isinstance(node, ast.FunctionDef) and node.name == "prepare_decoder_weights"
    )
    ns = _load_vit_decoder_namespace()
    wrapper = ast.ClassDef(name="_StubVAE", bases=[], keywords=[], body=[method], decorator_list=[])
    mod = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
    exec(compile(mod, str(_VAE_FILE), "exec"), ns)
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

    decoder.pos_embed.forward = _counting_forward

    with torch.no_grad():
        out1 = decoder(x)
        out2 = decoder(x)
        out3 = decoder(torch.randn(1, 4, 3, 5, dtype=torch.float32))

    assert calls == 1
    assert torch.equal(out1, out2)
    assert out3.shape == (1, 3, 3 * 16, 5 * 16)
    assert len(decoder._rope_cache) == 1
    assert decoder._rope_cache_bytes > 0

    with torch.no_grad():
        ids = ns["_token_ids_2d"](3, 5, x.device, x.dtype)
        ids = torch.cat([ids, ids.new_zeros(1, 3, 2)], dim=1)
        cos_ref, sin_ref = orig_forward(ids)
        cached_cos, cached_sin = next(iter(decoder._rope_cache.values()))
        assert torch.equal(cached_cos, cos_ref)
        assert torch.equal(cached_sin, sin_ref)


def test_rope_cache_clears_on_module_conversion_and_refills() -> None:
    ns = _load_vit_decoder_namespace()
    decoder = _make_tiny_decoder(ns)
    with torch.no_grad():
        decoder._get_rope(2, 2, 3, torch.device("cpu"), torch.float32, torch.float32)
    assert len(decoder._rope_cache) == 1

    decoder.to(dtype=torch.bfloat16)
    assert len(decoder._rope_cache) == 0
    assert decoder._rope_cache_bytes == 0

    with torch.no_grad():
        cos, sin = decoder._get_rope(2, 2, 3, torch.device("cpu"), torch.bfloat16, torch.bfloat16)
    assert cos.dtype == torch.bfloat16
    assert sin.dtype == torch.bfloat16
    assert len(decoder._rope_cache) == 1


def test_prepare_decoder_weights_invalidates_rope_cache() -> None:
    ns = _load_prepare_decoder_weights()
    vae = ns["_StubVAE"]()
    vae.post_quant_conv = nn.Conv2d(4, 4, 1)
    vae.decoder = _make_tiny_decoder(ns)
    vae._decode_graphs = object()

    with torch.no_grad():
        stale_cos, stale_sin = vae.decoder._get_rope(2, 2, 3, torch.device("cpu"), torch.float32, torch.float32)
    assert len(vae.decoder._rope_cache) == 1

    vae.prepare_decoder_weights(torch.bfloat16)
    assert vae._decode_graphs is None
    assert len(vae.decoder._rope_cache) == 0
    assert vae.decoder._rope_cache_bytes == 0

    with torch.no_grad():
        fresh_cos, fresh_sin = vae.decoder._get_rope(2, 2, 3, torch.device("cpu"), torch.float32, torch.float32)
        ids = ns["_token_ids_2d"](2, 2, torch.device("cpu"), torch.float32)
        ids = torch.cat([ids, ids.new_zeros(1, 3, 2)], dim=1)
        ref_cos, ref_sin = vae.decoder.pos_embed(ids)
    assert torch.equal(fresh_cos, ref_cos)
    assert torch.equal(fresh_sin, ref_sin)
    assert stale_cos.shape == fresh_cos.shape
    assert stale_sin.shape == fresh_sin.shape


def test_rope_cache_respects_entry_and_byte_bounds() -> None:
    ns = _load_vit_decoder_namespace()
    decoder = _make_tiny_decoder(ns)

    with torch.no_grad():
        sample_cos, sample_sin = decoder._get_rope(2, 2, 3, torch.device("cpu"), torch.float32, torch.float32)
        single_bytes = sample_cos.numel() * sample_cos.element_size() + sample_sin.numel() * sample_sin.element_size()

        decoder.clear_rope_cache()
        ns["_MAX_ROPE_CACHE_BYTES"] = single_bytes * 2
        decoder._get_rope(2, 2, 3, torch.device("cpu"), torch.float32, torch.float32)
        decoder._get_rope(2, 2, 3, torch.device("cpu"), torch.float32, torch.bfloat16)
        decoder._get_rope(2, 2, 3, torch.device("cpu"), torch.float32, torch.float16)
        assert decoder._rope_cache_bytes <= ns["_MAX_ROPE_CACHE_BYTES"]

        decoder.clear_rope_cache()
        ns["_MAX_ROPE_CACHE_BYTES"] = single_bytes - 1
        decoder._get_rope(2, 2, 3, torch.device("cpu"), torch.float32, torch.float32)
        assert len(decoder._rope_cache) == 0
        assert decoder._rope_cache_bytes == 0

        decoder.clear_rope_cache()
        ns["_MAX_ROPE_CACHE_BYTES"] = 16 * 1024 * 1024
        max_entries = ns["_MAX_ROPE_CACHE_ENTRIES"]
        for h in range(1, max_entries + 10):
            decoder._get_rope(h, 2, 3, torch.device("cpu"), torch.float32, torch.float32)
    assert len(decoder._rope_cache) == max_entries


def test_rope_cache_skips_when_grad_enabled() -> None:
    ns = _load_vit_decoder_namespace()
    decoder = _make_tiny_decoder(ns)
    with torch.enable_grad():
        decoder._get_rope(2, 2, 3, torch.device("cpu"), torch.float32, torch.float32)
    assert len(decoder._rope_cache) == 0
    assert decoder._rope_cache_bytes == 0

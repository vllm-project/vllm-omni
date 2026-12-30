# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""VSA2 against an independent FP32 token-level oracle of FastVideo's ``vsa2_train/reference.py`` semantics."""

import math

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.ops.vsa2 import (
    load_fused_vsa2,
    vsa2_attention,
    vsa2_attention_fused,
    vsa2_geometry,
    vsa2_router_scores,
    vsa2_select,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

SCALE = 128**-0.5


@pytest.fixture(autouse=True)
def runtime():
    """Run on SM80+ with the Triton provider and exact FP32 oracle matmuls."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires SM80+")
    pytest.importorskip("fastvideo_kernel.block_sparse_attn")
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(precision)


def _token_layout(text_len, grid, first_time_tile):
    """Each token's block and each video token's router window, from token positions alone."""
    num_t, num_h, num_w = grid
    t, h, w = torch.meshgrid(*(torch.arange(n) for n in grid), indexing="ij")
    if first_time_tile:
        t = num_t - 1 - t
    tiles_h, tiles_w = math.ceil(num_h / 4), math.ceil(num_w / 8)
    tile = (((t // 4) * tiles_h + h // 4) * tiles_w + w // 8).reshape(-1)
    window = tile * 16 + (((t % 4) // 2 * 2 + (h % 4) // 2) * 4 + (w % 8) // 2).reshape(-1)
    prefix_blocks = math.ceil(text_len / 128)
    blocks = torch.cat([torch.arange(text_len) // 128, prefix_blocks + tile])
    return blocks, window, prefix_blocks, math.ceil(num_t / 4) * tiles_h * tiles_w


def _group_means(x, groups, count):
    """Means of ``x`` [S, D] over each group's rows -> [count, D], with the rows' group membership."""
    onehot = torch.nn.functional.one_hot(groups, count).double().T
    return (onehot @ x.double()) / onehot.sum(1, keepdim=True).clamp(min=1), onehot.sum(1) > 0


def _oracle_scores(q_video, k_video, window, num_tiles):
    """Router scores [H, N_v, N_v] of one batch: windows' softmax over live key windows, pooled to tile pairs."""
    scores = []
    for head in range(q_video.shape[1]):
        qw, live = _group_means(q_video[:, head], window, num_tiles * 16)
        kw, _ = _group_means(k_video[:, head], window, num_tiles * 16)
        logits = (qw @ kw.T * SCALE).masked_fill(~live[None], float("-inf"))
        probs = torch.softmax(logits, -1) * live[:, None]
        scores.append(probs.view(num_tiles, 16, num_tiles, 16).sum((1, 3)) / 256)
    return torch.stack(scores).float()


def _oracle(q, k, v, gate, blocks, prefix_blocks, text_len, selection):
    """FP32 VSA2 of one batch over ``[text; video]`` token rows, under a given [H, N_v, N_v] tile selection."""
    num_blocks = int(blocks.max()) + 1
    out = []
    for head in range(q.shape[1]):
        qc, _ = _group_means(q[:, head], blocks, num_blocks)
        kc, _ = _group_means(k[:, head], blocks, num_blocks)
        vc, _ = _group_means(v[:, head], blocks, num_blocks)
        coarse = (torch.softmax(qc @ kc.T * SCALE, -1) @ vc)[blocks]
        kept = torch.ones(num_blocks, num_blocks, dtype=torch.bool)
        kept[prefix_blocks:, prefix_blocks:] = selection[head]
        allowed = kept[blocks][:, blocks]
        logits = (q[:, head].double() @ k[:, head].double().T * SCALE).masked_fill(~allowed, float("-inf"))
        fine = torch.softmax(logits, -1) @ v[:, head].double()
        out.append(fine + torch.cat([torch.zeros(text_len, q.shape[-1]), gate[:, head].double()]) * coarse)
    return torch.stack(out, 1).float()


@hardware_test(res={"cuda": ["L4", "B200"]})
@pytest.mark.parametrize("first_time_tile", [True, False])
@pytest.mark.parametrize(
    "grid,text_len,sparsity", [((6, 9, 13), 200, 0.75), ((5, 8, 16), 128, 0.5), ((3, 4, 8), 1, 0.0)]
)
def test_vsa2_matches_token_oracle(grid, text_len, sparsity, first_time_tile):
    """Router scores, selection and output with a partial text block, partial tiles on every axis and both policies."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    heads, num_video = 2, math.prod(grid)
    q, k, v = (torch.randn(1, text_len + num_video, heads, 128, device=device).bfloat16() for _ in range(3))
    gate = torch.randn(1, num_video, heads, 128, device=device).bfloat16()
    blocks, window, prefix_blocks, num_tiles = _token_layout(text_len, grid, first_time_tile)

    geometry = vsa2_geometry(text_len, grid, first_time_tile, device)
    scores = vsa2_router_scores(q[:, text_len:], k[:, text_len:], geometry, SCALE)
    expected_scores = _oracle_scores(q[0, text_len:].cpu(), k[0, text_len:].cpu(), window, num_tiles)
    torch.testing.assert_close(scores[0].cpu(), expected_scores, rtol=2e-2, atol=1e-5)
    topk = max(1, min(math.ceil((1 - sparsity) * num_tiles), num_tiles))
    selection = vsa2_select(scores, topk)[0].cpu()
    counts = selection.sum((-1, -2))
    assert bool((counts >= topk * num_tiles).all() and (counts <= min((topk + 1) * num_tiles, num_tiles**2)).all())
    assert bool(selection.diagonal(dim1=-2, dim2=-1).all())
    if topk < num_tiles:
        threshold = expected_scores.flatten(1).topk(topk * num_tiles).values[:, -1:, None]
        off_diagonal = ~torch.eye(num_tiles, dtype=torch.bool)
        assert bool(selection[expected_scores > threshold * 1.05].all())
        assert not bool(selection[(expected_scores < threshold * 0.95) & off_diagonal].any())

    video_out, text_out = vsa2_attention(
        q[:, text_len:],
        k[:, text_len:],
        v[:, text_len:],
        gate,
        q[:, :text_len],
        k[:, :text_len],
        v[:, :text_len],
        video_grid=grid,
        sparsity=sparsity,
        first_time_tile=first_time_tile,
        softmax_scale=SCALE,
        provider="triton",
    )
    expected = _oracle(q[0].cpu(), k[0].cpu(), v[0].cpu(), gate[0].cpu(), blocks, prefix_blocks, text_len, selection)
    torch.testing.assert_close(text_out[0].float().cpu(), expected[:text_len], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(video_out[0].float().cpu(), expected[text_len:], rtol=2e-2, atol=2e-2)


@hardware_test(res={"cuda": ["L4", "B200"]})
def test_vsa2_router_chunks_do_not_change_scores(monkeypatch):
    """A small router chunk budget gives the same scores as one chunk."""
    import vllm_omni.diffusion.attention.ops.vsa2 as vsa2

    torch.manual_seed(1)
    device = torch.device("cuda")
    grid = (9, 8, 16)
    q, k = (torch.randn(1, math.prod(grid), 2, 128, device=device).bfloat16() for _ in range(2))
    geometry = vsa2_geometry(0, grid, True, device)
    whole = vsa2_router_scores(q, k, geometry, SCALE)
    monkeypatch.setattr(vsa2, "ROUTER_CHUNK_ELEMENTS", 2 * 16 * geometry.live_windows.numel())
    torch.testing.assert_close(vsa2_router_scores(q, k, geometry, SCALE), whole, rtol=0, atol=0)


@hardware_test(res={"cuda": "B200"})
@pytest.mark.parametrize("first_time_tile", [True, False])
def test_fused_vsa2_matches_portable_path(first_time_tile):
    """FastVideo's fused kernels, when present (FASTVIDEO_VSA2_TRAIN_DIR on sm_100a / sm_103a), match the portable path.

    Elementwise, a pair picked differently at the top-K threshold may move a few rows, so the bound is relative L2.
    """
    fused_forward = load_fused_vsa2(torch.device("cuda", torch.accelerator.current_device_index()))
    if fused_forward is None:
        pytest.skip("FastVideo vsa2_train kernels are not available")
    torch.manual_seed(2)
    grid, text_len = (9, 22, 39), 300
    q, k, v = (torch.randn(1, text_len + math.prod(grid), 2, 128, device="cuda").bfloat16() for _ in range(3))
    gate = torch.randn(1, math.prod(grid), 2, 128, device="cuda").bfloat16()
    args = (q[:, text_len:], k[:, text_len:], v[:, text_len:], gate, q[:, :text_len], k[:, :text_len], v[:, :text_len])
    options = dict(video_grid=grid, sparsity=0.9, first_time_tile=first_time_tile)
    fused = vsa2_attention_fused(fused_forward, *args, **options)
    portable = vsa2_attention(*args, **options, softmax_scale=SCALE, provider="triton")
    for got, expected in zip(fused, portable, strict=True):
        assert ((got.float() - expected.float()).norm() / expected.float().norm()).item() < 5e-2

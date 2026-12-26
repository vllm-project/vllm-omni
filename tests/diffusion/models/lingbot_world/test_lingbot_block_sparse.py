# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for LingBot's paged read plan and per-head BSA masks."""

import math
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention.ops import block_sparse as sparse_ops
from vllm_omni.diffusion.attention.ops.block_sparse import block_map_to_indices, build_protected_block_map
from vllm_omni.diffusion.models.lingbot_world.block_sparse import parse_keep_ratio, plan_bsa, prepare_bsa

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("value", [False, True, 0, -0.1, 1.1, float("inf"), float("nan"), None, "0.5"])
def test_invalid_ratio(value):
    with pytest.raises(ValueError, match="keep_ratio"):
        parse_keep_ratio(value)


@pytest.mark.parametrize(
    "width,height,extra,expected",
    [
        (832, 480, 0, (13, 37, 60)),
        (832, 480, 8, (13, 37, 60)),
        (832, 480, 16, (13, 37, 60)),
        (480, 832, 8, (13, 37, 60)),
        (1280, 768, 0, (30, 90, 150)),
        (1280, 720, 0, (29, 86, 139)),
        (1024, 576, 0, (18, 54, 90)),
        (768, 768, 0, (18, 54, 90)),
        (960, 544, 8, (16, 48, 80)),
        (1920, 1088, 0, (64, 192, 318)),
        (640, 384, 0, (8, 23, 37)),
        (848, 512, 0, (14, 41, 65)),
    ],
)
def test_protection_matches_token_ids_in_shuffled_pages(width, height, extra, expected):
    frame = width // 16 * (height // 16)
    page = frame if frame % 16 == 0 else 16
    length = 18 * frame + extra
    pages = math.ceil(length / page)
    ids = torch.randperm(pages, generator=torch.Generator().manual_seed(123))
    pool = torch.empty(pages, page, dtype=torch.long)
    pool[ids] = torch.arange(pages * page).view(pages, page)
    table = torch.cat((ids, torch.tensor([-1, -1]))).view(1, -1).int()
    before = table.clone()
    read, plan = plan_bsa(
        table, page_size=page, tokens_per_frame=frame, query_len=3 * frame, kv_len=length, keep_ratio=(1, 2)
    )
    assert plan == expected
    assert torch.equal(table, before)
    assert torch.equal(read[:, pages:], before[:, pages:])
    positions = pool[read[0, :pages].long()].flatten()[:length]
    assert torch.equal(positions.sort().values, torch.arange(length))
    protected = (positions < frame) | (positions >= length - 3 * frame)
    prefix, suffix, dynamic = expected
    blocks = math.ceil(length / 128)
    intersection = torch.unique(torch.where(protected)[0] // 128)
    assert intersection.tolist() == [*range(prefix), *range(blocks - suffix, blocks)]
    assert dynamic + intersection.numel() == math.ceil(blocks / 2)
    if page == frame:
        assert read is table


@pytest.mark.parametrize(
    "ratio,keep",
    [(0.01, 0), (0.2, 0), (0.25, 5), (0.3, 16), (0.5, 60), (0.55, 71), (0.7, 104), (0.9, 148), (0.999, None)],
)
def test_total_budget_includes_protected_blocks(ratio, keep):
    assert parse_keep_ratio(1) is None
    parsed = parse_keep_ratio(ratio)
    assert parsed is not None
    table = torch.arange(1755).view(1, -1)
    read, plan = plan_bsa(table, page_size=16, tokens_per_frame=1560, query_len=4680, kv_len=28080, keep_ratio=parsed)
    if keep is None:
        assert plan is None and read is table
    else:
        assert plan == (13, 37, keep)


def test_per_head_per_row_topk_and_partial_query():
    q = torch.ones(1, 129, 2, 1)
    q[:, -1] = -1
    k = torch.zeros(1, 513, 2, 1)
    k[:, 128:256, 0] = 2
    k[:, 128:256, 1] = -2
    k[:, 384:512] = -k[:, 128:256]
    mask = build_protected_block_map(q, k, 1, 1, 1, block_size=128)
    assert mask.dtype == torch.bool
    assert mask.tolist() == [[[[1, 1, 0, 0, 1], [1, 0, 0, 1, 1]], [[1, 0, 0, 1, 1], [1, 1, 0, 0, 1]]]]


@pytest.mark.parametrize("plan", [(0, 1, 1), (1, 0, 1)])
def test_sparse_plan_requires_both_protected_ends(plan):
    with pytest.raises(ValueError, match="Invalid protected columns"):
        build_protected_block_map(torch.zeros(1, 128, 1, 1), torch.zeros(1, 384, 1, 1), *plan, block_size=128)


def test_protected_ends_can_cover_the_entire_window():
    q = torch.zeros(1, 65, 2, 4)
    k = torch.zeros(1, 257, 2, 4)
    mask = build_protected_block_map(q, k, 1, 2, 0, block_size=128)
    assert mask.shape == (1, 2, 1, 3) and mask.all()


@pytest.mark.parametrize("middle", [0, 1, 2, 3])
def test_ties_preserve_exact_budget(middle):
    q = torch.zeros(1, 65, 2, 4, dtype=torch.bfloat16)
    k = torch.zeros(1, 7 * 128, 2, 4, dtype=torch.bfloat16)
    mask = build_protected_block_map(q, k, 2, 2, middle, block_size=128)
    assert mask[..., :2].all() and mask[..., -2:].all()
    assert (mask.sum(-1) == 4 + middle).all()


@pytest.mark.parametrize("commit", [False, True])
def test_window_activation_and_incompatible_geometry(commit):
    context = Mock(
        block_table=torch.arange(19).view(1, -1),
        query_len=11520,
        block_size=3840,
        sink_tokens=9 * 3840,
        max_video_tokens=18 * 3840,
        commit_current=commit,
    )
    context.kv_cache.superpage_size = 0
    context.kv_cache.spec.reset_at_boundary = False
    for chunk in range(40):
        context.kv_len = min(chunk + 1, 6) * context.query_len
        read, plan = prepare_bsa(
            context,
            tokens_per_frame=3840,
            current_start=chunk * context.query_len,
            sink_tokens=9 * 3840,
            window_frames=18,
            keep_ratio=(1, 2),
        )
        assert read is context.block_table
        assert plan == (None if chunk < 5 else (30, 90, 150))
    context.kv_cache.spec.reset_at_boundary = True
    with pytest.raises(ValueError, match="sliding window"):
        prepare_bsa(
            context,
            tokens_per_frame=3840,
            current_start=15 * 3840,
            sink_tokens=9 * 3840,
            window_frames=18,
            keep_ratio=(1, 2),
        )


@pytest.mark.parametrize(
    "frame,length,page,rows,columns,kept",
    [
        (1560, 28080, 16, 37, 220, 110),
        (1560, 28088, 16, 37, 220, 110),
        (1560, 28096, 16, 37, 220, 110),
        (3840, 69120, 3840, 90, 540, 270),
    ],
)
def test_full_window_mask(frame, length, page, rows, columns, kept):
    table = torch.arange(math.ceil(length / page)).view(1, -1)
    _, plan = plan_bsa(
        table, page_size=page, tokens_per_frame=frame, query_len=3 * frame, kv_len=length, keep_ratio=(1, 2)
    )
    assert plan is not None
    rng = torch.Generator().manual_seed(42)
    query = torch.randn(1, 3 * frame, 5, 4, generator=rng, dtype=torch.bfloat16)
    key = torch.randn(1, length, 5, 4, generator=rng, dtype=torch.bfloat16)
    mask = build_protected_block_map(query, key, *plan, block_size=128, dtype=torch.int8)
    assert mask.shape == (1, 5, rows, columns)
    assert (mask.sum(-1) == kept).all()
    assert mask.is_contiguous() and mask.dtype == torch.int8
    prefix, suffix, middle_keep = plan
    middle = key[:, prefix * 128 : (columns - suffix) * 128]
    scores = sparse_ops.mean_pool_tiles(query, None, 128) @ sparse_ops.mean_pool_tiles(middle, None, 128).transpose(
        -1, -2
    )
    expected = torch.zeros_like(mask, dtype=torch.bool)
    expected[..., :prefix] = True
    expected[..., -suffix:] = True
    expected.scatter_(-1, scores.topk(middle_keep, dim=-1, sorted=False).indices + prefix, True)
    assert torch.equal(mask, expected.to(torch.int8))


@pytest.mark.parametrize("tile", [64, 128])
def test_plan_produces_a_provider_independent_block_map(tile):
    q = torch.ones(1, 3 * 128, 1, 4)
    k = torch.arange(18 * 128, dtype=torch.float32).view(1, -1, 1, 1).expand(-1, -1, 1, 4)
    _, plan = plan_bsa(
        torch.arange(18).view(1, -1),
        page_size=128,
        tokens_per_frame=128,
        query_len=q.size(1),
        kv_len=k.size(1),
        keep_ratio=(1, 2),
        block_size=tile,
    )
    assert plan is not None
    mask = build_protected_block_map(q, k, *plan, block_size=tile)
    indices, counts = block_map_to_indices(mask)
    scale = 128 // tile
    assert (counts == 9 * scale).all()
    assert indices[0, 0, 0, : 9 * scale].tolist() == [*range(scale), *range(10 * scale, 18 * scale)]

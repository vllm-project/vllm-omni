# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Contract and CUDA end-to-end tests for FastVideoVSASparseAdapter (BlockSparseAdapter)."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends.fastvideo_vsa import (
    FastVideoVSABackend,
    FastVideoVSASparseAdapter,
)
from vllm_omni.diffusion.attention.block_selection.abstract import BlockSelection
from vllm_omni.diffusion.attention.capabilities import CompilationMode

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@pytest.mark.cpu
def test_backend_exposes_block_sparse_adapter():
    assert FastVideoVSABackend.get_block_sparse_adapter() is FastVideoVSASparseAdapter
    adapter = FastVideoVSASparseAdapter()
    assert adapter.provider == "FASTVIDEO_VSA"
    assert adapter.compilation_mode is CompilationMode.EAGER_ONLY


@pytest.mark.cpu
def test_validate_selection_checks_implementation_and_head_size():
    FastVideoVSASparseAdapter.validate_selection("auto", 128)
    FastVideoVSASparseAdapter.validate_selection("auto", -1)

    with pytest.raises(ValueError, match="implementation='auto'"):
        FastVideoVSASparseAdapter.validate_selection("custom_id", 128)

    with pytest.raises(ValueError, match="head_size=128"):
        FastVideoVSASparseAdapter.validate_selection("auto", 64)


@pytest.mark.cpu
def test_prepare_rejects_invalid_geometry_and_non_cuda():
    adapter = FastVideoVSASparseAdapter()

    with pytest.raises(ValueError, match="square block_size"):
        adapter.prepare("auto", 128, 4, 4, torch.device("cpu"), (64, 128))

    with pytest.raises(ValueError, match="square block_size"):
        adapter.prepare("auto", 128, 4, 4, torch.device("cpu"), (32, 32))

    with pytest.raises(ValueError, match="equal Q and KV heads"):
        adapter.prepare("auto", 128, 4, 2, torch.device("cpu"), (64, 64))

    with pytest.raises(ValueError, match="requires CUDA"):
        adapter.prepare("auto", 128, 4, 4, torch.device("cpu"), (64, 64))


@pytest.mark.cpu
def test_validate_inputs_rejects_non_bf16_gqa_and_wrong_head_dim():
    adapter = FastVideoVSASparseAdapter()
    q_fp16 = torch.zeros(1, 64, 2, 128, dtype=torch.float16)
    with pytest.raises(ValueError, match="bfloat16"):
        adapter.validate_inputs(q_fp16, q_fp16, q_fp16)

    q_4h = torch.zeros(1, 64, 4, 128, dtype=torch.bfloat16)
    k_2h = torch.zeros(1, 64, 2, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="equal Q and KV heads"):
        adapter.validate_inputs(q_4h, k_2h, k_2h)

    q_bad_dim = torch.zeros(1, 64, 2, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="head_size=128"):
        adapter.validate_inputs(q_bad_dim, q_bad_dim, q_bad_dim)


@pytest.mark.cpu
def test_selection_to_block_map_respects_counts():
    # Batch=1, Heads=1, Q_blocks=2, max_k=3, key_blocks=4
    indices = torch.tensor([[[[0, 2, 3], [1, 3, 0]]]], dtype=torch.int32)
    counts = torch.tensor([[[2, 1]]], dtype=torch.int32)
    selection = BlockSelection(indices=indices, counts=counts)

    block_map = FastVideoVSASparseAdapter._selection_to_block_map(selection, key_blocks=4)
    expected = torch.tensor(
        [[[[True, False, True, False], [False, True, False, False]]]],
        dtype=torch.bool,
    )
    assert torch.equal(block_map, expected)


@pytest.mark.cpu
def test_selection_to_block_map_ignores_colliding_duplicate_negative_and_oob_padding():
    # Regression test: inactive slots beyond `counts` must never overwrite
    # selected blocks even when padding duplicates block 0, uses negative
    # sentinels (-1) that would clamp to 0, or uses out-of-range positive IDs
    # that would clamp to key_blocks - 1.
    indices = torch.tensor(
        [
            [
                [
                    [0, 0, 0],  # count=1: duplicate 0 padding colliding with selected block 0
                    [0, -1, -7],  # count=1: negative padding colliding with selected block 0
                    [3, 99, 3],  # count=1: OOB + duplicate padding colliding with last block 3
                    [0, 2, 2],  # count=2: duplicate padding colliding with selected block 2
                    [0, -1, 3],  # count=0: empty row must stay all False
                ]
            ]
        ],
        dtype=torch.int32,
    )
    counts = torch.tensor([[[1, 1, 1, 2, 0]]], dtype=torch.int32)
    selection = BlockSelection(indices=indices, counts=counts)

    block_map = FastVideoVSASparseAdapter._selection_to_block_map(selection, key_blocks=4)
    expected = torch.tensor(
        [
            [
                [
                    [True, False, False, False],
                    [True, False, False, False],
                    [False, False, False, True],
                    [True, False, True, False],
                    [False, False, False, False],
                ]
            ]
        ],
        dtype=torch.bool,
    )
    assert block_map.is_contiguous()
    assert torch.equal(block_map, expected)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("block_size", "q_len", "kv_len", "expected_padded_q", "expected_padded_kv", "expected_kernel_sizes"),
    [
        ((64, 64), 70, 100, 128, 128, [64, 36]),
        ((128, 128), 135, 150, 256, 256, [64, 64, 22, 0]),
    ],
)
def test_execute_exercises_real_triton_op_validation_tile_split_and_empty_row_mask(
    monkeypatch,
    block_size,
    q_len,
    kv_len,
    expected_padded_q,
    expected_padded_kv,
    expected_kernel_sizes,
):
    """Wrap only the Triton kernel loader so the real triton_block_sparse_attention op runs."""
    captured: dict[str, Any] = {}

    def _fake_kernel(query, key, value, indices, counts, block_sizes):
        captured["q_shape"] = tuple(query.shape)
        captured["k_shape"] = tuple(key.shape)
        captured["indices"] = indices.clone()
        captured["counts"] = counts.clone()
        captured["block_sizes"] = block_sizes.clone()
        out = torch.ones_like(query)
        # Simulate upstream Triton kernel returning NaN on empty rows (counts == 0).
        empty_mask = (counts == 0).repeat_interleave(64, -1).unsqueeze(-1)
        out = out.masked_fill(empty_mask, float("nan"))
        return out, None

    monkeypatch.setattr(
        "vllm_omni.diffusion.attention.ops.triton_block_sparse.require_triton_sparse",
        lambda _device: _fake_kernel,
    )

    adapter = FastVideoVSASparseAdapter()
    q = torch.zeros(1, q_len, 2, 128, dtype=torch.bfloat16)
    k = torch.zeros(1, kv_len, 2, 128, dtype=torch.bfloat16)
    v = torch.zeros(1, kv_len, 2, 128, dtype=torch.bfloat16)
    # Head 0: block 0 selects [0, 1], block 1 selects [0] (with duplicate 0 padding).
    # Head 1: block 0 selects [0] (with -1 padding), block 1 is empty (count=0).
    indices = torch.tensor([[[[0, 1], [0, 0]], [[0, -1], [0, 1]]]], dtype=torch.int32)
    counts = torch.tensor([[[2, 1], [1, 0]]], dtype=torch.int32)
    selection = BlockSelection(indices=indices, counts=counts)

    out = adapter.execute(q, k, v, selection, scale=128**-0.5, block_size=block_size)
    assert out.shape == q.shape
    assert out.is_contiguous()
    assert torch.isfinite(out).all()
    # Active rows return 1.0 from _fake_kernel; empty row (head 1, query tokens >= block_size[0]) is zeroed.
    assert torch.allclose(out[:, :, 0, :], torch.ones_like(out[:, :, 0, :]))
    assert torch.allclose(out[:, : block_size[0], 1, :], torch.ones_like(out[:, : block_size[0], 1, :]))
    assert torch.count_nonzero(out[:, block_size[0] :, 1, :]) == 0

    assert captured["q_shape"] == (1, 2, expected_padded_q, 128)
    assert captured["k_shape"] == (1, 2, expected_padded_kv, 128)
    assert captured["block_sizes"].tolist() == expected_kernel_sizes
    if block_size == (128, 128):
        # split_tile128_map splits 2 logical KV tiles ([128, 22]) into 4x64 sub-blocks ([64, 64, 22, 0])
        # and must mask out the empty 4th sub-block (index 3) so head 0 block 0 routes only 3 sub-blocks.
        assert captured["counts"][0, 0, :2].tolist() == [3, 3]
        assert captured["counts"][0, 0, 2:].tolist() == [2, 2]
        assert captured["counts"][0, 1, :2].tolist() == [2, 2]
        assert captured["counts"][0, 1, 2:].tolist() == [0, 0]

    # Real triton_block_sparse_attention must still enforce its own softmax_scale check.
    with pytest.raises(ValueError, match="head_size\\*\\*-0.5"):
        adapter.execute(q, k, v, selection, scale=0.5, block_size=block_size)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.nvidia_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("block_size", "q_len", "kv_len"),
    [
        ((64, 64), 70, 100),
        ((128, 128), 135, 150),
        ((128, 128), 135, 200),
    ],
)
@torch.inference_mode()
def test_execute_cuda_matches_dense_sdpa_unaligned(block_size, q_len, kv_len):
    """End-to-end CUDA test calling the real FastVideo Triton op for tile64 and tile128."""
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("FastVideo Triton VSA requires SM80 or newer")
    pytest.importorskip("fastvideo_kernel")

    device = torch.device("cuda")
    torch.manual_seed(42)
    b, h, d = 1, 2, 128
    q = torch.randn(b, q_len, h, d, device=device, dtype=torch.bfloat16)
    k = torch.randn(b, kv_len, h, d, device=device, dtype=torch.bfloat16)
    v = torch.randn(b, kv_len, h, d, device=device, dtype=torch.bfloat16)
    scale = d**-0.5

    adapter = FastVideoVSASparseAdapter()
    adapter.prepare("auto", d, h, h, device, block_size)

    tile = block_size[0]
    q_blocks = (q_len + tile - 1) // tile
    kv_blocks = (kv_len + tile - 1) // tile

    # 1. Full selection: must match dense SDPA exactly (verifies block_sizes tail masking).
    full_indices = torch.arange(kv_blocks, device=device, dtype=torch.int32).view(1, 1, 1, kv_blocks)
    full_indices = full_indices.expand(b, h, q_blocks, kv_blocks).contiguous()
    full_counts = torch.full((b, h, q_blocks), kv_blocks, device=device, dtype=torch.int32)
    full_out = adapter.execute(q, k, v, BlockSelection(full_indices, full_counts), scale=scale, block_size=block_size)
    dense_ref = F.scaled_dot_product_attention(
        q.transpose(1, 2).float(),
        k.transpose(1, 2).float(),
        v.transpose(1, 2).float(),
        scale=scale,
    ).transpose(1, 2)
    assert full_out.shape == q.shape
    assert full_out.dtype == torch.bfloat16
    torch.testing.assert_close(full_out.float(), dense_ref, atol=0.02, rtol=0.02)

    # 2. Partial selection with colliding padding + empty row: must match block-masked SDPA.
    part_indices = torch.tensor(
        [[[[0, 1], [0, 0]], [[1, -1], [0, 1]]]],
        device=device,
        dtype=torch.int32,
    )
    part_counts = torch.tensor([[[2, 1], [1, 0]]], device=device, dtype=torch.int32)
    part_out = adapter.execute(q, k, v, BlockSelection(part_indices, part_counts), scale=scale, block_size=block_size)

    # Build exact token-level attention mask for the active rows.
    attn_mask = torch.zeros(b, h, q_len, kv_len, device=device, dtype=torch.bool)
    # Head 0, Q-block 0 -> KV blocks 0, 1; Head 0, Q-block 1 -> KV block 0.
    attn_mask[0, 0, :tile, :] = True
    attn_mask[0, 0, tile:, :tile] = True
    # Head 1, Q-block 0 -> KV block 1 (the unaligned tail block!); Head 1, Q-block 1 -> empty.
    attn_mask[0, 1, :tile, tile:] = True

    masked_ref = torch.zeros_like(dense_ref)
    for head_idx, valid_q_end in ((0, q_len), (1, tile)):
        masked_ref[:, :valid_q_end, head_idx : head_idx + 1, :] = F.scaled_dot_product_attention(
            q[:, :valid_q_end, head_idx : head_idx + 1, :].transpose(1, 2).float(),
            k[:, :, head_idx : head_idx + 1, :].transpose(1, 2).float(),
            v[:, :, head_idx : head_idx + 1, :].transpose(1, 2).float(),
            attn_mask=attn_mask[:, head_idx : head_idx + 1, :valid_q_end, :],
            scale=scale,
        ).transpose(1, 2)

    assert part_out.shape == q.shape
    assert torch.isfinite(part_out).all()
    torch.testing.assert_close(part_out.float(), masked_ref, atol=0.02, rtol=0.02)
    assert torch.count_nonzero(part_out[:, tile:, 1, :]) == 0

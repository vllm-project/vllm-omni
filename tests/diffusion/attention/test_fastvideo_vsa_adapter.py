# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contract tests for FastVideoVSASparseAdapter (BlockSparseAdapter)."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.attention.backends.fastvideo_vsa import (
    FastVideoVSABackend,
    FastVideoVSASparseAdapter,
)
from vllm_omni.diffusion.attention.block_selection.abstract import BlockSelection
from vllm_omni.diffusion.attention.capabilities import CompilationMode

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, pytest.mark.cpu]


def test_backend_exposes_block_sparse_adapter():
    assert FastVideoVSABackend.get_block_sparse_adapter() is FastVideoVSASparseAdapter
    adapter = FastVideoVSASparseAdapter()
    assert adapter.provider == "FASTVIDEO_VSA"
    assert adapter.compilation_mode is CompilationMode.EAGER_ONLY


def test_validate_selection_checks_implementation_and_head_size():
    FastVideoVSASparseAdapter.validate_selection("auto", 128)
    FastVideoVSASparseAdapter.validate_selection("auto", -1)

    with pytest.raises(ValueError, match="implementation='auto'"):
        FastVideoVSASparseAdapter.validate_selection("custom_id", 128)

    with pytest.raises(ValueError, match="head_size=128"):
        FastVideoVSASparseAdapter.validate_selection("auto", 64)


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


def test_execute_pads_unaligned_lengths_and_unpads_output(monkeypatch):
    captured: dict[str, object] = {}

    def _fake_triton_sparse(query, key, value, block_map, block_sizes, softmax_scale, block_size):
        captured["q_shape"] = tuple(query.shape)
        captured["k_shape"] = tuple(key.shape)
        captured["block_map"] = block_map
        captured["block_sizes"] = block_sizes
        captured["softmax_scale"] = softmax_scale
        captured["block_size"] = block_size
        return query + 1.0

    monkeypatch.setattr(
        "vllm_omni.diffusion.attention.ops.triton_block_sparse.triton_block_sparse_attention",
        _fake_triton_sparse,
    )

    adapter = FastVideoVSASparseAdapter()
    q = torch.zeros(1, 70, 2, 128, dtype=torch.bfloat16)
    k = torch.zeros(1, 100, 2, 128, dtype=torch.bfloat16)
    v = torch.zeros(1, 100, 2, 128, dtype=torch.bfloat16)
    indices = torch.tensor([[[[0, 1], [0, 0]], [[0, -1], [0, 1]]]], dtype=torch.int32)
    counts = torch.tensor([[[2, 1], [1, 2]]], dtype=torch.int32)
    selection = BlockSelection(indices=indices, counts=counts)

    out = adapter.execute(q, k, v, selection, scale=128**-0.5, block_size=(64, 64))
    assert out.shape == q.shape
    assert out.is_contiguous()
    assert torch.allclose(out, torch.ones_like(q))
    assert captured["q_shape"] == (1, 128, 2, 128)
    assert captured["k_shape"] == (1, 128, 2, 128)
    expected_map = torch.tensor(
        [[[[True, True], [True, False]], [[True, False], [True, True]]]],
        dtype=torch.bool,
    )
    assert torch.equal(captured["block_map"], expected_map)
    assert torch.equal(captured["block_sizes"], torch.tensor([64, 36], dtype=torch.int32))
    assert captured["block_size"] == 64

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Device-independent checks for the compact selection to ARK LUT conversion."""

import itertools
import math
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.attention.backends.xpu_block_sparse import selection_to_lut

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, pytest.mark.cpu]


def _reference_lut(indices, counts, key_blocks):
    lut = torch.zeros((*indices.shape[:3], key_blocks), dtype=torch.int32)
    for batch, head, row in itertools.product(*(range(size) for size in indices.shape[:3])):
        previous = 0
        for rank in range(int(counts[batch, head, row])):
            block = int(indices[batch, head, row, rank])
            lut[batch, head, row, rank] = block - previous
            previous = block
    return lut


def test_lut_uses_active_prefix_and_ignores_padding():
    indices = torch.tensor(
        [
            [[0, 1, 2, 9, 17, 40]],
            [[0, 3, 4, 5, 31, 63]],
        ],
        dtype=torch.int32,
    ).reshape(1, 2, 1, 6)
    counts = torch.tensor([[[4], [6]]], dtype=torch.int32)

    lut, valid = selection_to_lut(indices, counts, key_blocks=64)

    expected = _reference_lut(indices, counts, 64)
    assert lut.shape == (1, 2, 1, 64)
    assert valid.dtype == torch.int32
    torch.testing.assert_close(valid, counts)
    torch.testing.assert_close(lut, expected)
    assert lut[0, 0, 0, 4:].eq(0).all()


def test_lut_handles_single_block_zero_and_full_rows():
    indices = torch.zeros(1, 1, 2, 4, dtype=torch.int32)
    indices[0, 0, 1] = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    counts = torch.tensor([[[1, 4]]], dtype=torch.int32)

    lut, valid = selection_to_lut(indices, counts, key_blocks=8)

    torch.testing.assert_close(lut, _reference_lut(indices, counts, 8))
    assert lut[0, 0, 0, 0].item() == 0
    torch.testing.assert_close(valid, counts)


def test_lut_gap_encoding_sums_to_last_block():
    indices = torch.tensor([[[[0, 1, 2, 5, 6, 7, 18, 19, 30, 31]]]], dtype=torch.int32)
    counts = torch.tensor([[[10]]], dtype=torch.int32)
    lut, _ = selection_to_lut(indices, counts, key_blocks=32)
    torch.testing.assert_close(lut[..., :10].sum(dim=-1, dtype=torch.int32), indices[..., -1])


@pytest.mark.parametrize(
    "indices,counts,key_blocks,message",
    [
        (torch.zeros(1, 1, 1, 5, dtype=torch.int32), torch.zeros(1, 1, 1, dtype=torch.int32), 4, "at most"),
        (torch.zeros(1, 1, 1, 5, dtype=torch.int32), torch.zeros(1, 1, dtype=torch.int32), 8, "matching counts"),
        (torch.zeros(1, 1, 1, 0, dtype=torch.int32), torch.zeros(1, 1, 1, dtype=torch.int32), 8, "positive"),
        (torch.zeros(1, 1, 1, 2, dtype=torch.int64), torch.zeros(1, 1, 1, dtype=torch.int32), 8, "int32"),
    ],
)
def test_lut_rejects_invalid_selections(indices, counts, key_blocks, message):
    with pytest.raises(ValueError, match=message):
        selection_to_lut(indices, counts, key_blocks)


def test_lut_shape_matches_block_ceil():
    for kv_len, block_kv in ((64, 64), (65, 64), (577, 64), (512, 256)):
        key_blocks = math.ceil(kv_len / block_kv)
        indices = torch.zeros(1, 1, 1, 1, dtype=torch.int32)
        counts = torch.ones(1, 1, 1, dtype=torch.int32)
        lut, _ = selection_to_lut(indices, counts, key_blocks)
        assert lut.shape == (1, 1, 1, key_blocks)


def test_adapter_rejects_incomplete_ark_install(monkeypatch):
    from vllm_omni.diffusion.attention.backends import xpu_block_sparse as backend

    monkeypatch.setattr(backend, "current_omni_platform", SimpleNamespace(is_xpu=lambda: True, device_name="XPU"))
    monkeypatch.setattr(backend, "supports_ark_block_sparse", lambda: True)
    monkeypatch.setattr(backend, "_load_ark_kernel", lambda: (_ for _ in ()).throw(ImportError("missing kernel")))

    with pytest.raises(ImportError, match="missing kernel"):
        backend.XPUBlockSparseSDPAAdapter.validate_selection("auto", 128)


def test_adapter_rejects_old_ark(monkeypatch):
    from vllm_omni.diffusion.attention.backends import xpu_block_sparse as backend

    monkeypatch.setattr(backend, "current_omni_platform", SimpleNamespace(is_xpu=lambda: True, device_name="XPU"))
    monkeypatch.setattr(backend, "supports_ark_block_sparse", lambda: True)
    monkeypatch.setattr(backend, "_load_ark_kernel", lambda: None)
    monkeypatch.setattr(backend, "_dependency_version", lambda: "0.16.0")

    with pytest.raises(ImportError, match="auto-round-lib >= 0.17.0"):
        backend.XPUBlockSparseSDPAAdapter.validate_selection("auto", 128)

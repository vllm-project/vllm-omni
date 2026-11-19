# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for PinnedPieces and the opt-in layerwise host copy built on it."""

from __future__ import annotations

import pytest
import torch
from torch import nn

import vllm_omni.diffusion.offloader.layerwise_backend as layerwise_backend_module
import vllm_omni.diffusion.offloader.pinned_pieces as pinned_pieces_module
from tests.diffusion.offloader.helpers import DummyStream, patch_offload_runtime
from vllm_omni.diffusion.offloader.layerwise_backend import LayerwiseOffloadHook
from vllm_omni.diffusion.offloader.pinned_pieces import PinnedPieces, piece_counts

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]

MiB = 1 << 20


def _rounding_waste(counts: list[int], unit_bytes: int) -> int:
    return sum((1 << (count * unit_bytes - 1).bit_length()) - count * unit_bytes for count in counts)


@pytest.fixture
def small_pieces(monkeypatch):
    """Split host buffers into fixed-size pieces without pinning, so CPU tests cross boundaries."""

    def use(size: int) -> None:
        def counts(count, unit_bytes, max_waste):
            return [min(size, count - start) for start in range(0, count, size)]

        monkeypatch.setattr(pinned_pieces_module, "piece_counts", counts)
        monkeypatch.setattr(
            pinned_pieces_module,
            "_empty_piece",
            lambda shape, dtype, device, pinned: torch.empty(shape, dtype=dtype, device=device),
        )

    return use


@pytest.mark.parametrize("nbytes", [736 * MiB, 4 * MiB + 4096, 3 * MiB + 2 * 4096 + 6, 1 << 30, 12_345_678])
@pytest.mark.parametrize("max_waste", [0.0, 1 / 64, 1 / 8])
def test_piece_counts_cover_size_within_waste_budget(nbytes: int, max_waste: float) -> None:
    count = nbytes // 2
    counts = piece_counts(count, 2, max_waste)
    assert sum(counts) == count
    # Only a sub-page tail may exceed the budget.
    assert _rounding_waste(counts, 2) <= int(count * 2 * max_waste) + 4096


def test_piece_counts_power_of_two_split_is_exact() -> None:
    counts = piece_counts(736 * MiB // 2, 2, 1 / 64)
    assert [count * 2 for count in counts] == [512 * MiB, 128 * MiB, 64 * MiB, 32 * MiB]
    assert _rounding_waste(counts, 2) == 0


def test_piece_counts_larger_budget_uses_fewer_pieces() -> None:
    count = (1 << 30) // 2 - 4096
    assert len(piece_counts(count, 2, 1 / 8)) < len(piece_counts(count, 2, 0.0))


def test_piece_counts_non_power_of_two_unit() -> None:
    counts = piece_counts(1000, 3 * 4096, 1 / 64)
    assert sum(counts) == 1000 and all(count > 0 for count in counts)


def test_unpinned_buffer_is_one_piece() -> None:
    buffer = PinnedPieces((3, 7, 5), torch.float16, dim=1, pin_memory=False)
    assert len(buffer.pieces) == 1 and buffer.pieces[0].shape == (3, 7, 5)
    assert buffer.shape == (3, 7, 5)


@pytest.mark.parametrize("dim", [0, 1])
def test_write_and_read_across_piece_boundaries(small_pieces, dim: int) -> None:
    small_pieces(3)
    shape = (11, 4) if dim == 0 else (2, 11, 4)
    reference = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
    buffer = PinnedPieces(shape, torch.float32, dim=dim)
    assert [piece.shape[dim] for piece in buffer.pieces] == [3, 3, 3, 2]

    for start, stop in [(0, 4), (4, 9), (9, 11)]:
        buffer.write(start, reference.narrow(dim, start, stop - start))
    for start, stop in [(0, 11), (2, 7), (3, 6), (10, 11), (5, 5)]:
        assert torch.equal(buffer.read(start, stop), reference.narrow(dim, start, stop - start))


def test_read_is_a_view_only_inside_one_piece(small_pieces) -> None:
    small_pieces(4)
    buffer = PinnedPieces((10,), torch.float32)
    buffer.write(0, torch.arange(10.0))
    inside, across = buffer.read(4, 7), buffer.read(2, 6)
    assert inside.data_ptr() == buffer.pieces[1].data_ptr()
    assert all(across.data_ptr() != piece.data_ptr() for piece in buffer.pieces)
    assert torch.equal(across, torch.arange(2.0, 6.0))


def test_out_of_range_access_raises() -> None:
    buffer = PinnedPieces((4,), torch.float32, pin_memory=False)
    with pytest.raises(IndexError):
        buffer.read(2, 5)
    with pytest.raises(IndexError):
        buffer.write(3, torch.zeros(2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for pinned memory")
def test_pinned_buffer_reads_onto_device() -> None:
    buffer = PinnedPieces(((736 * MiB) // 2,), torch.bfloat16)
    assert len(buffer.pieces) == 4 and all(piece.is_pinned() for piece in buffer.pieces)
    values = torch.randn(buffer.shape[0], dtype=torch.bfloat16)
    buffer.write(0, values)
    on_device = buffer.read(0, buffer.shape[0], device="cuda", non_blocking=True)
    torch.accelerator.synchronize()
    assert torch.equal(on_device.cpu(), values)


class _Block(nn.Module):
    def __init__(self, start: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.arange(start, start + 12).reshape(3, 4).t(), requires_grad=False)
        self.bias = nn.Parameter(torch.arange(start, start + 5), requires_grad=False)
        self.register_buffer("scale", torch.full((7,), start))


def test_unsplit_buffer_is_one_pinned_piece(small_pieces) -> None:
    small_pieces(3)
    buffer = PinnedPieces((10,), torch.float32, split=False)
    assert len(buffer.pieces) == 1 and buffer.pieces[0].shape == (10,)


def test_layerwise_host_copy_is_one_tensor_by_default(monkeypatch, small_pieces) -> None:
    patch_offload_runtime(monkeypatch, layerwise_backend_module.current_omni_platform)
    small_pieces(5)
    assert not layerwise_backend_module.PINNED_PIECES
    hook = LayerwiseOffloadHook(
        next_block=_Block(100.0), device=torch.device("cpu"), stream=DummyStream(), pin_memory=True
    )
    hook.initialize_hook(_Block(1.0))
    assert all(len(buffer.pieces) == 1 for buffer in hook.dtype_cpu_flattened_weights.values())


def test_layerwise_host_copy_split_into_pieces_round_trips(monkeypatch, small_pieces) -> None:
    patch_offload_runtime(monkeypatch, layerwise_backend_module.current_omni_platform)
    monkeypatch.setattr(layerwise_backend_module, "PINNED_PIECES", True)
    # Boundaries that cut through every tensor of the block.
    small_pieces(5)
    current_block, next_block = _Block(1.0), _Block(100.0)
    expected = {name: tensor.detach().clone() for name, tensor in next_block.state_dict().items()}
    expected_stride = next_block.weight.stride()

    hook = LayerwiseOffloadHook(
        next_block=next_block, device=torch.device("cpu"), stream=DummyStream(), pin_memory=True
    )
    hook.initialize_hook(current_block)
    assert len(hook.dtype_cpu_flattened_weights[torch.float32].pieces) > 1

    hook.prefetch_layer(non_blocking=False)
    assert next_block.weight.stride() == expected_stride
    for name, tensor in next_block.state_dict().items():
        assert torch.equal(tensor, expected[name]), name

    hook.restore_next_block()
    for name, tensor in next_block.state_dict().items():
        assert torch.equal(tensor, expected[name]), name

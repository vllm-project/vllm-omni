# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import ctypes
import json
import mmap
import os
import struct
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from vllm_omni.diffusion.model_loader.direct_io import DirectCheckpointReader

_ALIGNMENT = max(4096, mmap.PAGESIZE)


pytestmark = [
    pytest.mark.diffusion,
    pytest.mark.cpu,
    pytest.mark.core_model,
    pytest.mark.skipif(
        not hasattr(os, "O_DIRECT") or not hasattr(os, "preadv"),
        reason="O_DIRECT checkpoint loading is Linux-only",
    ),
]


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "weights.safetensors"
    weights = {
        "large_bf16": torch.arange(3 * _ALIGNMENT + 101, dtype=torch.float32).to(torch.bfloat16).reshape(-1, 1),
        "scalar": torch.tensor(3.5, dtype=torch.float64),
        "empty": torch.empty((0, 3), dtype=torch.bfloat16),
        "int8": torch.arange(-25, 26, dtype=torch.int8),
        "bool": torch.tensor([True, False, True]),
    }
    save_file(weights, path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    except OSError as exc:
        pytest.skip(f"test filesystem does not support O_DIRECT: {exc}")
    os.close(fd)
    return path, weights


def test_direct_read_unaligned_entries_and_eof(checkpoint, monkeypatch):
    path, weights = checkpoint
    opens = []
    reads = []
    real_open, real_preadv = os.open, os.preadv

    def tracked_open(filename, flags, *args, **kwargs):
        if Path(filename) == path:
            opens.append(flags)
        return real_open(filename, flags, *args, **kwargs)

    def tracked_preadv(fd, buffers, offset):
        address = ctypes.addressof(ctypes.c_char.from_buffer(buffers[0]))
        reads.append((address, len(buffers[0]), offset))
        return real_preadv(fd, buffers, offset)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", tracked_open)
        patch.setattr(os, "preadv", tracked_preadv)
        with DirectCheckpointReader(scratch_bytes=_ALIGNMENT) as reader:
            assert set(reader.keys(path)) == set(weights)
            for key, weight in weights.items():
                source = reader.source(path, key)
                assert source.shape == weight.shape
                assert source.dtype == weight.dtype
                assert torch.equal(source.materialize(), weight)
            source = reader.source(path, "large_bf16")
            destination = torch.empty(weights["large_bf16"].numel(), dtype=torch.bfloat16)
            assert source.copy_to(destination) is destination
            assert torch.equal(destination.reshape(source.shape), weights["large_bf16"])

    assert len(opens) == 1
    assert opens[0] & os.O_DIRECT
    assert len(reads) > 10
    assert all(
        address % _ALIGNMENT == offset % _ALIGNMENT == 0 and length == _ALIGNMENT for address, length, offset in reads
    )
    assert len({address for address, _, _ in reads}) == 1


def test_direct_read_destination_checks_and_reader_lifecycle(checkpoint):
    path, weights = checkpoint
    with DirectCheckpointReader() as reader:
        source = reader.source(path, "large_bf16")
        with pytest.raises(ValueError, match="contiguous CPU storage"):
            source.copy_to(torch.empty(weights["large_bf16"].shape, dtype=torch.float32))
        with pytest.raises(ValueError, match="contiguous CPU storage"):
            source.copy_to(torch.empty(source.shape[0] * 2, dtype=source.dtype)[::2])
        with pytest.raises(ValueError, match="contiguous CPU storage"):
            source.copy_to(torch.empty(source.shape[0] + 1, dtype=source.dtype))
        with pytest.raises(KeyError):
            reader.source(path, "missing")
    reader.close()
    with pytest.raises(RuntimeError, match="reader is closed"):
        reader.keys(path)
    with pytest.raises(RuntimeError, match="reader is closed"):
        source.materialize()


def test_direct_read_detects_truncated_payload(checkpoint):
    path, weights = checkpoint
    with DirectCheckpointReader() as reader:
        source = reader.source(path, "large_bf16")
        os.truncate(path, source.offset + source.nbytes - 1)
        with pytest.raises(EOFError, match="Truncated direct checkpoint read"):
            source.materialize()


@pytest.mark.parametrize(
    ("document", "error"),
    [
        ({"x": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 2]}}, "Invalid safetensors byte size"),
        ({"x": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]}}, "Invalid safetensors entry"),
        ({"x": {"dtype": "BF16", "shape": [1], "data_offsets": [1, 2]}}, "Non-contiguous safetensors payload"),
    ],
)
def test_direct_read_rejects_invalid_metadata(checkpoint, document, error):
    path, _ = checkpoint
    header = json.dumps(document).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0")

    with DirectCheckpointReader() as reader:
        with pytest.raises(ValueError, match=error):
            reader.source(path, "x")


def test_direct_read_never_falls_back_to_buffered_io(checkpoint, monkeypatch):
    path, _ = checkpoint
    real_open = os.open
    opens = []

    def unsupported_direct(filename, flags, *args, **kwargs):
        if Path(filename) == path:
            opens.append(flags)
            raise OSError(22, "Invalid argument")
        return real_open(filename, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", unsupported_direct)
    with DirectCheckpointReader() as reader:
        with pytest.raises(OSError, match="Unable to open checkpoint with O_DIRECT"):
            reader.keys(path)
    assert len(opens) == 1
    assert opens[0] & os.O_DIRECT

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contract checks for the optional, source-built MiniMax-H3 kernel."""

import ctypes
import shutil
import struct
from dataclasses import dataclass, replace

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
from vllm_omni.diffusion.models.minimax_h3.attention import rocm_sp8
from vllm_omni.diffusion.models.minimax_h3.rocm_kernels import build as builder

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@dataclass
class _Properties:
    gcnArchName: str = "gfx950:sramecc+:xnack-"  # noqa: N815


@dataclass
class _Backend:
    capturing: bool = False

    def is_current_stream_capturing(self) -> bool:
        return self.capturing

    def get_device_properties(self, device: torch.device) -> _Properties:
        return _Properties()


def _metadata(cut=37750):
    bounds = torch.tensor([0, cut, 37760], dtype=torch.int32)
    return AttentionMetadata(
        extra={"cu_seqlens_q": bounds, "cu_seqlens_k": bounds, "max_seqlen_q": cut, "max_seqlen_k": cut},
        packed_padding=PackedPaddingMetadata(cut, cut, bounds[:2], bounds[:2]),
    )


@pytest.mark.parametrize("cut", sorted(rocm_sp8._CUTS))
def test_published_full_bounds_and_matching_prefix_views(cut):
    metadata = _metadata(cut)
    assert rocm_sp8._matching_bounds(metadata, torch.device("cpu")) is metadata.extra["cu_seqlens_q"]


@pytest.mark.parametrize("change", ["mask", "prefix_copy", "full_copy", "quant", "no_padding", "tensor_length"])
def test_unqualified_metadata_retains_public_backend(change):
    metadata = _metadata()
    if change == "mask":
        metadata.attn_mask = torch.ones(1)
    elif change == "prefix_copy":
        metadata.packed_padding = replace(
            metadata.packed_padding, cu_seqlens_q=metadata.packed_padding.cu_seqlens_q.clone()
        )
    elif change == "full_copy":
        metadata.extra["cu_seqlens_k"] = metadata.extra["cu_seqlens_k"].clone()
    elif change == "quant":
        metadata.extra["kv_cache_dtype"] = "fp8"
    elif change == "no_padding":
        metadata.packed_padding = None
    elif change == "tensor_length":
        metadata.extra["max_seqlen_q"] = torch.tensor(37750)
    assert rocm_sp8._matching_bounds(metadata, torch.device("cpu")) is None


def test_consumed_argument_abi_and_launch_constants():
    args = rocm_sp8._arguments()
    assert ctypes.sizeof(args) == 512
    assert rocm_sp8._Args.q_bounds.offset == 432
    assert rocm_sp8._Args.padded_k_bounds.offset == 496
    assert args.seq_len.integer == args.kv_seq_len.integer == 37760
    assert args.seq_stride.integer == args.out_seq_stride.integer == 1792
    assert args.options.integer == 5
    assert args.heads.integer == 7
    assert args.gqa.integer == 1


def test_module_load_failure_falls_back_but_does_not_retry(monkeypatch, tmp_path):
    monkeypatch.setattr(rocm_sp8, "_MODULES", {})
    monkeypatch.setattr(builder, "default_output", lambda: tmp_path / "attention.co")
    monkeypatch.setattr(builder, "validate_code_object", lambda path: None)
    calls = []

    def unavailable(path):
        calls.append(path)
        raise RuntimeError("hipModuleLoad test failure")

    monkeypatch.setattr(rocm_sp8, "_Module", unavailable)
    backend = _Backend()
    for _ in range(2):
        assert rocm_sp8._module(torch.device("cuda:0"), backend) is None
    assert len(calls) == 1


def test_uncached_graph_capture_does_not_load(monkeypatch):
    monkeypatch.setattr(rocm_sp8, "_MODULES", {})
    backend = _Backend(capturing=True)
    assert rocm_sp8._module(torch.device("cuda:0"), backend) is None
    assert rocm_sp8._MODULES == {}


def test_source_build_and_reject_changed_instruction_or_metadata(tmp_path, monkeypatch):
    try:
        clang = shutil.which("amdclang") or builder.find_clang()
    except FileNotFoundError:
        pytest.skip("ROCm LLVM with gfx950 assembler support is not installed")
    output = builder.build(tmp_path / "attention.co", clang=clang)
    assert builder.validate_code_object(output) == builder.SECTION_HASHES
    monkeypatch.setattr(builder.subprocess, "run", lambda *a, **k: pytest.fail("recompiled valid cache"))
    assert builder.build(output, clang=clang) == output
    data = bytearray(output.read_bytes())
    table = struct.unpack_from("<Q", data, 40)[0]
    count, names_index = struct.unpack_from("<HH", data, 60)
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, table + 64 * index) for index in range(count)]
    names_header = headers[names_index]
    names = data[names_header[4] : names_header[4] + names_header[5]]
    offsets = [
        header[4]
        for header in headers
        if names[header[0] : names.index(b"\0", header[0])].decode() in builder.SECTION_HASHES
    ]
    assert len(offsets) == 3
    for offset in offsets:
        changed = tmp_path / f"changed-{offset}.co"
        altered = data.copy()
        altered[offset] ^= 1
        changed.write_bytes(altered)
        with pytest.raises(ValueError):
            builder.validate_code_object(changed)

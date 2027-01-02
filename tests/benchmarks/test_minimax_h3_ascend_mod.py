# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for the standalone Ascend C MiniMax-H3 modulation benchmark."""

from __future__ import annotations

import importlib.util
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
KERNEL_DIR = REPO_ROOT / "benchmarks" / "kernels" / "minimax_h3_ascend_mod"


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("minimax_h3_ascend_mod_bench", str(KERNEL_DIR / "bench.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["minimax_h3_ascend_mod_bench"] = mod
    spec.loader.exec_module(mod)
    return mod


bench = _load_bench_module()


@pytest.mark.parametrize("total_rows", [0, 1, 39, 40, 41, 16431, 16528])
@pytest.mark.parametrize("num_cores", [1, 40, 48])
def test_partition_rows_covers_all_rows_without_overlap(total_rows: int, num_cores: int) -> None:
    spans = bench.partition_rows(total_rows, num_cores)
    assert len(spans) == num_cores
    cursor = 0
    counts = []
    for begin, count in spans:
        assert begin == cursor
        assert count >= 0
        cursor += count
        counts.append(count)
    assert cursor == total_rows
    assert max(counts) - min(counts) <= 1


@pytest.mark.parametrize("row_begin,row_count", [(0, 1), (1, 41), (413, 414), (16000, 528)])
def test_aligned_index_copy_slice_is_32_byte_aligned(row_begin: int, row_count: int) -> None:
    copy_from, lead, copy_len = bench.aligned_index_copy_slice(row_begin, row_count)
    # 8 int32 elements == 32 bytes (Ascend DataCopy alignment requirement)
    assert copy_from % 8 == 0
    assert copy_len % 8 == 0
    assert 0 <= lead < 8
    assert copy_from + lead == row_begin * 2
    assert lead + row_count * 2 <= copy_len


@pytest.mark.parametrize("seq_len", [0, 1, 3, 4, 41, 16431, 16528])
def test_pad_indices_32b_prevents_tail_overread(seq_len: int) -> None:
    idx = torch.arange(seq_len, dtype=torch.int64)
    padded = bench.pad_indices_32b(idx)
    assert padded.numel() % 4 == 0
    assert padded.numel() >= seq_len
    assert padded.numel() - seq_len < 4
    if seq_len > 0:
        assert torch.equal(padded[:seq_len], idx)
    # Verify the last core's aligned DataCopy stays within padded int32 buffer bounds
    if seq_len > 0:
        spans = bench.partition_rows(seq_len, 40)
        for begin, count in spans:
            if count > 0:
                copy_from, _, copy_len = bench.aligned_index_copy_slice(begin, count)
                assert copy_from + copy_len <= padded.numel() * 2


def test_ub_residency_budget_fits_192kb_and_aligns_512b() -> None:
    budget = bench.ub_residency_bytes(hidden_dim=5376, mod_rows=3)
    assert budget["row_512b_aligned"] is True
    assert budget["total_ub_bytes"] == 184384
    assert budget["total_ub_bytes"] < 192 * 1024
    cpp = (KERNEL_DIR / "h3_mod.cpp").read_text(encoding="utf-8")
    constants = {key: int(value) for key, value in re.findall(r"constexpr int32_t (\w+) = (\d+);", cpp)}
    buffers = re.findall(r"pipe_\.InitBuffer\((\w+), (.*)\);", cpp)
    assert [name for name, _ in buffers] == ["qx_", "qy_", "bTab_", "bW_", "bA_", "bB_", "bRed_", "bIdx_"]
    # The expressions are fixed allocation declarations. Substitute only known
    # names and size types; reject unknown expressions rather than guessing.
    total = 0
    for _, expr in buffers:
        expr = expr.replace(", ", " * ")
        for key, value in constants.items():
            expr = re.sub(r"\b" + key + r"\b", str(value), expr)
        expr = expr.replace("sizeof(bfloat16_t)", "2").replace("sizeof(float)", "4").replace("sizeof(int32_t)", "4")
        assert re.fullmatch(r"[0-9+*() ]+", expr)
        total += eval(expr, {"__builtins__": {}}, {})
    assert total == budget["total_ub_bytes"]


def test_fp64_reference_and_accuracy_comparison() -> None:
    torch.manual_seed(0)
    t, h, m = 17, 64, 3
    x = torch.randn(t, h, dtype=torch.bfloat16)
    w = torch.randn(h, dtype=torch.bfloat16)
    sh = torch.randn(m, h, dtype=torch.bfloat16)
    sc = torch.randn(m, h, dtype=torch.bfloat16)
    idx = torch.randint(0, m, (t,), dtype=torch.int64)

    ref = bench.fp64_reference_norm_affine(x, w, sh, sc, idx)
    rounded = bench.fp64_reference_norm_affine(x, w, sh, sc, idx, round_norm_bf16=True)
    assert not torch.equal(ref, rounded)
    expected_norm = (x.double() * torch.rsqrt(x.double().pow(2).mean(-1, keepdim=True) + bench.DEFAULT_EPS)) * w.double()
    expected = expected_norm.to(torch.bfloat16).double() * (1 + sc[idx].double()) + sh[idx].double()
    torch.testing.assert_close(rounded, expected)
    exact_bf16 = ref.to(torch.bfloat16)
    noisy_bf16 = (ref + 0.05).to(torch.bfloat16)

    exact_stats = bench.compare_against_fp64(exact_bf16, ref, baseline=noisy_bf16)
    noisy_stats = bench.compare_against_fp64(noisy_bf16, ref)

    assert exact_stats["rel_rms_vs_fp64"] < noisy_stats["rel_rms_vs_fp64"]
    assert exact_stats["mine_closer_to_fp64"] > exact_stats["baseline_closer_to_fp64"]


def test_cli_parse_args_and_source_hygiene() -> None:
    args = bench.parse_args(["--cores", "48", "--rows", "1", "41", "16528", "--rounds", "6"])
    assert args.cores == 48
    assert args.rows == [1, 41, 16528]
    assert args.rounds == 6

    cpp_src = (KERNEL_DIR / "h3_mod.cpp").read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: Apache-2.0" in cpp_src
    assert "rms_norm_indexed_checked_launch" in cpp_src
    assert "AscendC::Sqrt" in cpp_src

    build_sh = (KERNEL_DIR / "build.sh").read_text(encoding="utf-8")
    assert "--cce-aicore-arch=dav-c220-vec" in build_sh
    assert "-std=c++17" in build_sh
    assert "-DH3_SCALAR_MEAN" in build_sh
    assert re.search(r"/opt/atomgit|/Users/", build_sh) is None

    svg_tree = ET.parse(KERNEL_DIR / "h3_mod_ub_benchmark.svg")
    assert svg_tree.getroot().tag.endswith("svg")

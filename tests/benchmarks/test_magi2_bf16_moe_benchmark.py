# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for the benchmark, independent of GPU availability."""

import argparse
import json
import sys
from types import SimpleNamespace

import pytest

from benchmarks.kernels import _magi2_gpu_bench as gpu_bench
from benchmarks.kernels import benchmark_magi2_bf16_moe as bench

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_shape_sweep_and_cli_validation():
    assert bench.parse_args(["--tokens", "2", "10000"]).tokens == [2, 10000]
    assert bench.parse_args(["--top-k", "32"]).top_k == 32
    for args in (
        ["--iters", "0"],
        ["--warmup", "-1"],
        ["--top-k", "33"],
        ["--experts", "257"],
        ["--experts", "8", "--top-k", "9"],
        ["--tokens", "0"],
        ["--mode", "routed"],
    ):
        with pytest.raises(SystemExit):
            bench.parse_args(args)


def test_rocm_runs_shared_gpu_benchmarks_and_skips_flashinfer(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["benchmark"])
    cuda = SimpleNamespace(is_available=lambda: True, manual_seed_all=lambda seed: None)
    torch = SimpleNamespace(cuda=cuda, manual_seed=lambda seed: None, __version__="test")
    platform = SimpleNamespace(is_cuda=lambda: False, is_rocm=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "vllm_omni.platforms", SimpleNamespace(current_omni_platform=platform))

    parser = argparse.ArgumentParser()
    gpu_bench.add_arguments(parser)
    assert gpu_bench.load_cuda(parser.parse_args([]), parser) is torch
    bench.main()

    assert json.loads(capsys.readouterr().out)["status"] == "skip"


@pytest.mark.parametrize("values", [[], [0], [-1], [float("nan")], [float("inf")]])
def test_invalid_timings_are_not_reported(values):
    with pytest.raises(ValueError):
        bench.stats(values)


def test_stats_preserve_all_samples():
    result = bench.stats([1.0, 4.0, 2.0, 3.0])
    assert result["p50_us"] == 2.5
    assert result["p90_us"] == 4.0
    assert result["samples_us"] == [1.0, 4.0, 2.0, 3.0]

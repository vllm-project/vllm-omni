# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for the Vidu S3 local GEMM workload and cross-device selection."""

import pytest

from benchmarks.kernels.analyze_vidu_s3_gemm import analyze, minimum_cover, summarize
from benchmarks.kernels.benchmark_vidu_s3_gemm import Case, matrix

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]


def test_pro_matrix():
    cases = matrix(4, [1032], [127], ["random"], ["avatar", "editing"])
    assert Case("projection", 3096, 3072, 4096) in cases
    assert Case("projection", 774, 4096, 4096) in cases
    assert Case("dense", 25, 4096, 1024) in cases
    assert Case("dense", 3096, 6144, 4096) in cases
    assert Case("dense", 516, 24576, 4096) in cases
    assert Case("dense", 2064, 4096, 24576) in cases
    assert Case("refiner", 4128, 21760, 4096, 128) in cases
    assert Case("refiner", 2064, 4096, 10880, 64) in cases
    assert Case("refiner", 27, 12288, 4096, 64) in cases
    for kernel in ("grouped", "expert"):
        assert Case(kernel, 24768, 512, 4096, layout="random") in cases
        assert Case(kernel, 16512, 4096, 512, layout="random") in cases


def test_tp1_and_uneven_split():
    cases = matrix(1, [1032], [64], ["uniform"], ["avatar"])
    assert Case("dense", 64, 16320, 4096) in cases
    assert Case("dense", 64, 4096, 16384) in cases
    assert Case("expert", 24768, 4096, 1920, layout="uniform") in cases
    cases = matrix(4, [1025], [], [], ["avatar"])
    for m in (256, 257, 768, 769):
        assert Case("projection", m, 4096, 4096) in cases


def row(m, a, b):
    return dict(
        kernel="dense",
        m=m,
        n=4096,
        k=4096,
        group=0,
        layout="",
        results=[
            dict(tile=[16, 64, 128, 4, 3], median_us=a, baseline=True),
            dict(tile=[32, 64, 128, 4, 3], median_us=b, baseline=False),
        ],
    )


def test_cover_and_bucket_conflict():
    assert minimum_cover([{"a", "b"}, {"b", "c"}, {"c", "d"}, {"d"}]) == ["b", "d"]
    report = summarize([("gpu", row(100, 10, 11)), ("gpu", row(128, 12, 10))], 0.03)
    assert len(report["oracle_tiles"]) == 2
    assert report["bucket_tiles"] == []
    assert report["bucket_conflicts"][0]["min_regret"] == pytest.approx(0.1)
    assert report["max_regret"] == 0


def test_cross_gpu_selection():
    def data(name, a, b):
        return dict(
            version=1,
            meta=dict(
                count=1, gpu=name, sm="90", source_sha256="abc", options=dict(tp=4, seed=42, warmup_ms=10, rep_ms=40)
            ),
            cases=[row(128, a, b)],
        )

    reports = {"a": data("card-a", 100, 103), "b": data("card-b", 120, 100)}
    all_cards = analyze(reports, 0.03)["summary"]["all"]["dense"]
    assert all_cards["oracle_tiles"] == ["32x64x128-w4s3"]
    assert all_cards["max_regret"] == pytest.approx(0.03)
    reports["a"]["meta"]["options"]["seed"] = 43
    with pytest.raises(ValueError, match="seed"):
        analyze(reports, 0.03)
    reports["b"]["meta"]["count"] = 2
    with pytest.raises(ValueError, match="incomplete"):
        analyze(reports, 0.03)


def test_mismatch_disqualifies_tile_and_missing_rows_are_visible():
    bad = row(128, 12, 10)
    bad["results"][1]["error"] = "bit mismatch"
    missing = dict(row(256, 12, 10), results=[], error="OOM")
    result = summarize([("a", bad), ("b", row(128, 12, 10)), ("b", missing)], 0.03)
    assert result["missing"] == 1
    assert result["mismatches"] == ["32x64x128-w4s3"]
    assert result["oracle_tiles"] == ["16x64x128-w4s3"]


def test_launch_signatures_match_production():
    """Check raw kernel launch arity without importing Triton or allocating a GPU."""
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    from benchmarks.kernels.benchmark_vidu_s3_gemm import launcher

    root = Path(__file__).resolve().parents[2] / "vllm_omni/diffusion/models/vidu_s3/kernels"

    class Check:
        def __init__(self, nargs):
            self.nargs = nargs

        def __getitem__(self, grid):
            assert all(dim > 0 for dim in grid)

            def launch(*args, **kwargs):
                assert len(args) == self.nargs
                assert not kwargs["enable_fp_fusion"]
                return True

            return launch

    def kernels(name):
        tree = ast.parse((root / name).read_text())
        return SimpleNamespace(**{n.name: Check(len(n.args.args)) for n in tree.body if isinstance(n, ast.FunctionDef)})

    gemm = kernels("gemm.py")
    moe = kernels("moe_gemm.py")
    for case in matrix(4, [1032], [127], ["random"], ["avatar", "editing"]):
        count = {"projection": 5, "dense": 6, "refiner": 5, "expert": 7, "grouped": 8}[case.kernel]
        fake = SimpleNamespace(_int_mm=lambda x, w: None, t=lambda: None)
        run = launcher(case, (64, 128, 128, 4, 3), [fake] * count, fake, gemm, moe)
        assert run()

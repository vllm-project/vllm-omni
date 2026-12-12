# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare BF16 SM120 providers, including map conversion, on identical H3-style masks.

Run with python -m tests.diffusion.attention.bench_cluster_vsa.
"""

import statistics

import torch

from vllm_omni.diffusion.attention.ops.block_sparse import (
    block_map_to_indices,
    block_sparse_attn_bshd,
    build_prefix_dense_block_map,
)


@torch.inference_mode()
def benchmark(heads: int, blocks: int, prefix: int, topk: int, tile: int, prefix_only: bool = False) -> None:
    torch.manual_seed(7415)
    q_blocks = prefix if prefix_only else blocks
    q = torch.randn(1, q_blocks * tile, heads, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, blocks * tile, heads, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    sizes = torch.full((blocks,), tile, device="cuda", dtype=torch.int32)
    sizes[-1] = 17
    scores = torch.randn(1, heads, q_blocks, blocks, device="cuda")
    mask = build_prefix_dense_block_map(scores, prefix, blocks - prefix, topk)
    del scores
    print(f"{heads=} {blocks=} {prefix=} {topk=} {tile=} {prefix_only=}")
    cases: tuple[str, ...] = ("flashinfer", "one_cta", "clustervsa")
    if tile == 64:
        cases += ("map_only",)

    def run(case: str) -> torch.Tensor:
        if case == "map_only":
            return block_map_to_indices(mask)[0]
        return block_sparse_attn_bshd(
            q,
            k,
            v,
            mask,
            sizes,
            128**-0.5,
            block_size=tile,
            provider="flashinfer" if case == "flashinfer" else "clustervsa",
            prefix_blocks=prefix if case == "clustervsa" else 0,
        )

    for _ in range(3):
        for case in cases:
            run(case)
    torch.accelerator.synchronize()
    times: dict[str, list[float]] = {case: [] for case in cases}
    peaks = {}
    for i in range(12):
        for case in cases if i % 2 == 0 else cases[::-1]:
            torch.accelerator.reset_peak_memory_stats()
            start, end = torch.Event(enable_timing=True), torch.Event(enable_timing=True)
            start.record()
            run(case)
            end.record()
            end.synchronize()
            times[case].append(start.elapsed_time(end))
            peaks[case] = torch.accelerator.max_memory_allocated() / 2**20
    for case, samples in times.items():
        print(
            f"{case}: {statistics.median(samples):.4f} ms "
            f"[{min(samples):.4f}, {max(samples):.4f}], {peaks[case]:.1f} MiB"
        )
        print("samples (ms)", " ".join(f"{value:.4f}" for value in samples))
    ref = run("flashinfer").float()
    for case in ("one_cta", "clustervsa"):
        result = run(case).float()
        rel = (result - ref).norm() / ref.norm()
        print(f"{case} relative L2 vs FlashInfer: {rel.item():.6f}")
        assert rel < 0.005


if __name__ == "__main__":
    benchmark(7, 512, 2, 64, 64, prefix_only=True)
    benchmark(14, 512, 4, 64, 64)
    benchmark(56, 256, 4, 51, 64)
    benchmark(56, 384, 5, 64, 64)
    benchmark(56, 512, 6, 64, 64)
    benchmark(56, 192, 3, 19, 128)

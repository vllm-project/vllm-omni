# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure MiniMax-H3's packed AITER baseline and SP8 perm210 route on eight MI350X ranks.

Run with torchrun --standalone --nproc-per-node=8 benchmarks/kernels/bench_minimax_h3_perm210.py
"""

import os
from statistics import median

import torch
import torch.distributed as dist

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.models.minimax_h3.attention.perm210 import (
    CUTS,
    SHAPE,
    MiniMaxH3TileFirstFlashImpl,
    try_grouped_attention,
)


@torch.inference_mode()
def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo")
    try:
        assert dist.get_world_size() == 8
        seed = torch.Generator(device=device).manual_seed(1130 + rank)
        q, k, v = [torch.randn(SHAPE, dtype=torch.bfloat16, device=device, generator=seed) for _ in range(3)]
        stock = FlashAttentionImpl(7, 128, 128**-0.5, num_kv_heads=7, qkv_layout="BSND")
        scheduled = MiniMaxH3TileFirstFlashImpl(7, 128, 128**-0.5, num_kv_heads=7, qkv_layout="BSND")
        if stock._kernel_variant != "aiter":
            raise RuntimeError("Requires the ROCm AITER backend")
        for cut in CUTS:
            bounds = torch.tensor([0, cut, SHAPE[1]], device=device, dtype=torch.int32)
            meta = AttentionMetadata(
                attn_mask=(torch.arange(SHAPE[1], device=device) < cut).unsqueeze(0),
                extra=dict(
                    cu_seqlens_q=bounds, cu_seqlens_k=bounds, max_seqlen_q=cut, max_seqlen_k=cut, valid_kv_length=cut
                ),
            )

            def run(which):
                if which == "stock":
                    return stock.forward_hip(q, k, v, meta)
                return scheduled.forward_hip(q, k, v, meta)

            if try_grouped_attention(q, k, v, bounds, cut) is None:
                raise RuntimeError("The qualified gfx950 AITER kernel is unavailable")
            assert torch.equal(run("perm210").view(torch.int16), run("stock").view(torch.int16))
            timings = {"stock": [], "perm210": []}
            for trial in range(6):
                for name in ("stock", "perm210") if trial % 2 == 0 else ("perm210", "stock"):
                    dist.barrier()
                    start, end = (torch.Event(device=device, enable_timing=True) for _ in range(2))
                    start.record()
                    for _ in range(7):
                        run(name)
                    end.record()
                    end.synchronize()
                    elapsed = torch.tensor(start.elapsed_time(end) / 7, dtype=torch.float64)
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                    timings[name].append(elapsed.item())
            if rank == 0:
                print(
                    f"{cut} tokens: stock {median(timings['stock']):.3f} ms, "
                    f"perm210 {median(timings['perm210']):.3f} ms",
                    flush=True,
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

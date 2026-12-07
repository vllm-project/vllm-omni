# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure native and single-group CUDA Ulysses using the same BF16 attention.

Run this script against both revisions with two scheduler-allocated GPUs:
    torchrun --standalone --nproc-per-node=2 benchmarks/diffusion/bench_ulysses_ce.py --local-tokens 2048 --heads 32

Wall times include both exchanges and an owned output. Each sample uses the
slowest rank's time per call. Initialization and warmup are excluded.
"""

import argparse
import json
import os
import time

import torch
import torch.distributed as dist
from torch.nn.functional import scaled_dot_product_attention

from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention
from vllm_omni.diffusion.attention.parallel.ulysses_ce_overlap import run_ulysses_ce_overlap
from vllm_omni.diffusion.distributed.a2a_permute import clear_a2a_permute_workspaces
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_env,
    get_sp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.platforms import current_omni_platform


def attention(q, k, v):
    result = scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return result.transpose(1, 2).contiguous()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-tokens", type=int, default=512)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--calls-per-round", type=int, default=8)
    args = parser.parse_args()
    world = int(os.environ["WORLD_SIZE"])
    if world < 2 or min(vars(args).values()) <= 0 or args.heads % world:
        parser.error("Use at least two GPUs, positive dimensions and counts, and heads divisible by world size.")
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    current_omni_platform.set_device(device)
    init_distributed_environment(
        world_size=world, rank=int(os.environ["RANK"]), local_rank=local_rank, distributed_init_method="env://"
    )
    initialize_model_parallel(data_parallel_size=1, sequence_parallel_size=world, ulysses_degree=world)
    try:
        group = get_sp_group()
        pg = group.ulysses_group
        strategy = UlyssesParallelAttention(group, 2, 1, False, ulysses_a2a_permute=True)
        torch.manual_seed(42 + local_rank)
        shape = (1, args.local_tokens, args.heads, args.head_dim)
        q, k, v = [torch.randn(shape, device=device, dtype=torch.bfloat16) for _ in range(3)]

        def native():
            qs, ks, vs, _, ctx = strategy.pre_attention(q, k, v, None)
            return strategy.post_attention(attention(qs, ks, vs), ctx)

        def single_group():
            return run_ulysses_ce_overlap(pg, q, k, v, attention, chunks=1).clone()

        torch.testing.assert_close(single_group(), native(), rtol=0, atol=0)
        paths = (("native", native), ("single_group", single_group))
        samples: dict[str, list[float]] = {name: [] for name, _ in paths}
        for _, fn in paths:
            for _ in range(5):
                fn()
        for index in range(args.rounds):
            for name, fn in paths if index % 2 == 0 else reversed(paths):
                torch.accelerator.synchronize(device)
                dist.barrier(group=pg)
                start = time.perf_counter()
                for _ in range(args.calls_per_round):
                    fn()
                torch.accelerator.synchronize(device)
                elapsed = torch.tensor((time.perf_counter() - start) * 1000 / args.calls_per_round, device=device)
                dist.all_reduce(elapsed, dist.ReduceOp.MAX, group=pg)
                samples[name].append(elapsed.item())
        if dist.get_rank() == 0:
            print(json.dumps({"parameters": vars(args), "world_size": world, "ms_per_call": samples}))
    finally:
        clear_a2a_permute_workspaces()
        destroy_distributed_env()


if __name__ == "__main__":
    main()

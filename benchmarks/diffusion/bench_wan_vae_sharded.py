# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Spatially sharded Wan VAE decode / encode at ``channels_last`` and ``wino``, timed with CUPTI on every rank.

Launch one process per GPU with ``torchrun``. Each level gets its own ``DistributedAutoencoderKLWan`` (the same
weights) in ``spatial_shard_height`` / ``spatial_shard_width`` mode with the level installed through the registry,
both resident. Rounds alternate the levels (rotating which goes first) with L2 flushed and a barrier before every
call; a call's time is rank 0's GPU span (first kernel start to last kernel end, CUPTI activity records).

    torchrun --nproc-per-node 2 benchmarks/diffusion/bench_wan_vae_sharded.py --model /path/to/Cosmos3-Nano \\
        --split height --op decode --size 1280x720 --frames 189
"""

from __future__ import annotations

import argparse
import copy
import os
import statistics
from types import SimpleNamespace

import torch
import torch.distributed as dist

from benchmarks.diffusion.bench_wan_vae_levels import Cupti, flush_l2, make_input, metrics, run_fn
from vllm_omni.diffusion import vae_fast_path as vfp
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import DistributedAutoencoderKLWan
from vllm_omni.diffusion.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
from vllm_omni.platforms import current_omni_platform

LEVELS = ("channels_last", "wino")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--subfolder", default="vae")
    parser.add_argument("--split", choices=("height", "width"), default="height")
    parser.add_argument("--op", choices=("decode", "encode"), default="decode")
    parser.add_argument("--size", default="1280x720")
    parser.add_argument("--frames", type=int, default=189)
    parser.add_argument("--video")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    world, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    torch.accelerator.set_device_index(int(os.environ.get("LOCAL_RANK", rank)))
    init_distributed_environment(world_size=world, rank=rank, local_rank=int(os.environ.get("LOCAL_RANK", rank)))
    initialize_model_parallel(sequence_parallel_size=world, ulysses_degree=world)
    device = torch.device("cuda", torch.accelerator.current_device_index())

    base = DistributedAutoencoderKLWan.from_pretrained(args.model, subfolder=args.subfolder, torch_dtype=torch.bfloat16)
    # from_pretrained attached a distributed executor (process groups do not deepcopy); each copy gets its own.
    del base.distributed_executor
    base = base.to(device).eval().requires_grad_(False)
    x_cpu = make_input(base, args)
    x = x_cpu.to(device, torch.bfloat16)
    vaes = {}
    for level in LEVELS:
        vae = copy.deepcopy(base)
        vae.init_distributed()
        vae.set_parallel_size(world, mode=f"spatial_shard_{args.split}")
        pipeline = torch.nn.Module()
        pipeline.vae = vae
        key = "vae_fast_path" if args.op == "decode" else "vae_encode_fast_path"
        other = "vae_encode_fast_path" if args.op == "decode" else "vae_fast_path"
        config = SimpleNamespace(**{key: level, other: "off"})
        vfp.apply_vae_fast_paths(pipeline, config, platform=current_omni_platform)
        vaes[level] = vae
    del base

    outputs = {}
    with torch.inference_mode():
        for level, vae in vaes.items():
            outputs[level] = run_fn(vae, args.op, x)().float().cpu()
    l2 = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=device)
    cupti = Cupti()
    spans = {level: [] for level in LEVELS}
    with torch.inference_mode():
        for r in range(args.warmup + args.iters):
            order = list(LEVELS[r % 2 :] + LEVELS[: r % 2])
            for level in order:
                flush_l2(l2)
                dist.barrier()
                span = cupti.span_us(run_fn(vaes[level], args.op, x))
                if r >= args.warmup:
                    spans[level].append(span)
    cupti.finalize()

    if rank == 0:
        reference = DistributedAutoencoderKLWan.from_pretrained(
            args.model, subfolder=args.subfolder, torch_dtype=torch.float32
        ).to(device)
        for vae in vaes.values():
            vae.to("cpu")
        with torch.inference_mode():
            expected = run_fn(reference.eval(), args.op, x_cpu.to(device, torch.float32))().float().cpu()
        width, height = args.size.split("x")
        print(
            f"\n{args.op} {width}x{height} {args.frames} frames, {world}x {torch.cuda.get_device_name(device)}, "
            f"spatial_shard_{args.split}, bf16, {args.iters} timed rounds, CUPTI span on rank 0"
        )
        base_ms = statistics.median(spans[LEVELS[0]])
        for level in LEVELS:
            med = statistics.median(spans[level])
            acc = metrics(outputs[level], expected)
            lo, hi = min(spans[level]) / 1e3, max(spans[level]) / 1e3
            print(
                f"{level:14} {med / 1e3:9.1f} ms  (min {lo:.1f}, max {hi:.1f})"
                f"  {base_ms / med:5.2f}x  rel L2 fp32 {acc['rel_l2']:.2e}  PSNR {acc['psnr_db']:.1f} dB"
            )
    dist.barrier()


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Spatially sharded Wan VAE decode / encode at ``channels_last`` and ``wino``, timed with ``torch.profiler``.

Launch one process per GPU with ``torchrun``. Each level gets its own ``DistributedAutoencoderKLWan`` (the same
weights) in ``spatial_shard_height`` / ``spatial_shard_width`` mode with the level installed through the registry,
both resident. Rounds alternate the levels (rotating which goes first) with L2 flushed and a barrier before every
call; a call's time is rank 0's GPU span (first kernel start to last kernel end, from ``torch.profiler``). A level's
peak memory is the most one call allocates on rank 0 above what was allocated before it.

    torchrun --nproc-per-node 2 -m benchmarks.diffusion.bench_wan_vae_sharded --model /path/to/Cosmos3-Nano \\
        --split height --op decode --size 1280x720 --frames 189
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import os
import statistics

import torch
import torch.distributed as dist

from benchmarks.diffusion.bench_wan_vae_levels import (
    call_peak_gib,
    environment,
    flush_l2,
    make_input,
    metrics,
    nonnegative_int,
    positive_int,
    run_fn,
    size_text,
    span_us,
    video_size,
)
from vllm_omni.diffusion import vae_fast_path as vfp
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import DistributedAutoencoderKLWan
from vllm_omni.diffusion.distributed.autoencoders.wino_vae import entry as wino_entry
from vllm_omni.diffusion.distributed.autoencoders.wino_vae.sharding import WinoVaeSharding
from vllm_omni.diffusion.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
from vllm_omni.platforms import current_omni_platform

LEVELS = ("channels_last", "wino")


@contextlib.contextmanager
def _counting(cls: type, name: str):
    """The calls to ``cls.name`` inside the block, as a list that is empty when there were none."""
    original = getattr(cls, name)
    calls: list[None] = []

    def counted(self, *args, **kwargs):
        calls.append(None)
        return original(self, *args, **kwargs)

    setattr(cls, name, counted)
    try:
        yield calls
    finally:
        setattr(cls, name, original)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--subfolder", default="vae")
    parser.add_argument("--split", choices=("height", "width"), default="height")
    parser.add_argument("--op", choices=("decode", "encode"), default="decode")
    parser.add_argument("--size", type=video_size, default="1280x720", help="Video WxH")
    parser.add_argument("--frames", type=positive_int, default=189, help="Pixel frames (1 + 4k)")
    parser.add_argument("--video")
    parser.add_argument("--warmup", type=nonnegative_int, default=2)
    parser.add_argument("--iters", type=positive_int, default=5)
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
        config = OmniDiffusionConfig(**{key: level, other: "off"})
        vfp.apply_vae_fast_paths(pipeline, config, platform=current_omni_platform)
        vaes[level] = vae
    del base
    component = "decoder" if args.op == "decode" else "encoder"
    if not wino_entry.is_wino_installed(vaes["wino"], component):
        # The ranks agree on the install, so every rank stops here together.
        raise SystemExit(f"wino is not installed on the {component} (see the warning above); no wino row to measure")

    outputs = {}
    with torch.inference_mode():
        for level, vae in vaes.items():
            if level == "wino":
                with _counting(WinoVaeSharding, args.op) as sharded:
                    outputs[level] = run_fn(vae, args.op, x)().float().cpu()
                if not sharded:
                    # Same shapes on every rank, so the same route: every rank stops here together.
                    raise SystemExit(
                        f"the sharded WinoVae did not serve this {args.op} (the shape takes the reference "
                        "spatial-shard path); the wino row would measure the reference"
                    )
            else:
                outputs[level] = run_fn(vae, args.op, x)().float().cpu()
    l2 = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=device)
    spans = {level: [] for level in LEVELS}
    with torch.inference_mode():
        for r in range(args.warmup + args.iters):
            order = list(LEVELS[r % 2 :] + LEVELS[: r % 2])
            for level in order:
                flush_l2(l2)
                dist.barrier()
                span = span_us(run_fn(vaes[level], args.op, x))
                if r >= args.warmup:
                    spans[level].append(span)
        peaks = {}
        for level in LEVELS:
            dist.barrier()
            peaks[level] = call_peak_gib(run_fn(vaes[level], args.op, x), device)

    if rank == 0:
        env = environment(args.model, args.subfolder)
        reference = DistributedAutoencoderKLWan.from_pretrained(
            args.model, subfolder=args.subfolder, torch_dtype=torch.float32
        ).to(device)
        for vae in vaes.values():
            vae.to("cpu")
        with torch.inference_mode():
            expected = run_fn(reference.eval(), args.op, x_cpu.to(device, torch.float32))().float().cpu()
        print(
            f"\n{args.op} {size_text(args.size)} {args.frames} frames, {world}x {torch.cuda.get_device_name(device)}, "
            f"spatial_shard_{args.split}, bf16, {args.iters} timed rounds, profiler GPU span on rank 0"
        )
        print("  " + ", ".join(f"{k} {v}" for k, v in env.items()))
        base_ms = statistics.median(spans[LEVELS[0]])
        for level in LEVELS:
            med = statistics.median(spans[level])
            acc = metrics(outputs[level], expected)
            lo, hi = min(spans[level]) / 1e3, max(spans[level]) / 1e3
            print(
                f"{level:14} {med / 1e3:9.1f} ms  (min {lo:.1f}, max {hi:.1f})  {base_ms / med:5.2f}x  "
                f"peak {peaks[level]:.2f} GiB  rel L2 fp32 {acc['rel_l2']:.2e}  PSNR {acc['psnr_db']:.1f} dB"
            )
    dist.barrier()


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Spatially sharded Wan VAE decode / encode at ``channels_last`` and ``wino``, timed with ``torch.profiler``.

Launch one process per GPU with ``torchrun``. Each level gets its own ``DistributedAutoencoderKLWan`` (the same
weights) in ``spatial_shard_height`` / ``spatial_shard_width`` mode with the level installed through the registry,
both resident. Rounds alternate the levels (rotating which goes first) with L2 flushed and a barrier before every
call; a call's time is rank 0's GPU span (first kernel start to last kernel end, from ``torch.profiler``). A level's
peak memory is the most one call allocates on rank 0 above what was allocated before it.

The ``wino`` call is captured as a CUDA graph on every rank and the timed calls replay it: the call without the
host work of launching its kernels one by one. When it does not capture on every rank the script reports it and
runs it eagerly on all of them; ``--no-cuda-graph`` times it eagerly. The ``channels_last`` call always runs eagerly:
a graph of its NCCL collectives does not survive a WinoVae call that trades halo lines through symmetric memory in
the same process (the replay faults). A captured call's peak is its capture's, the allocations every replay reuses,
and its output is a replay's. An eager call's span includes the host work per kernel launch, the profiler's own too,
which shows where the launching thread is the bottleneck.

    torchrun --nproc-per-node 2 -m benchmarks.diffusion.bench_wan_vae_sharded --model /path/to/Cosmos3-Nano \\
        --split height --op decode --size 1280x720 --frames 189
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import os
import statistics
from collections.abc import Callable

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
    retire,
    run_fn,
    size_text,
    span_us,
    try_graph,
    video_size,
)
from vllm_omni.diffusion import vae_fast_path as vfp
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import DistributedAutoencoderKLWan
from vllm_omni.diffusion.distributed.autoencoders.wino_vae import entry as wino_entry
from vllm_omni.diffusion.distributed.autoencoders.wino_vae.sharding import WinoVaeSharding
from vllm_omni.diffusion.distributed.autoencoders.wino_vae.wino_vae_shard import all_ranks_agree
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


def parse_args() -> argparse.Namespace:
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
    parser.add_argument(
        "--cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Time replays of a CUDA graph of the wino call, captured on every rank; --no-cuda-graph times it eagerly",
    )
    return parser.parse_args()


def build_levels(
    base: DistributedAutoencoderKLWan, op: str, split: str, world: int
) -> dict[str, DistributedAutoencoderKLWan]:
    """One spatially sharded VAE per level, each a copy of ``base`` with the level installed through the registry
    for ``op``'s component only. Stops every rank when wino did not install (the ranks agree on the install)."""
    key = "vae_fast_path" if op == "decode" else "vae_encode_fast_path"
    other = "vae_encode_fast_path" if op == "decode" else "vae_fast_path"
    vaes = {}
    for level in LEVELS:
        vae = copy.deepcopy(base)
        vae.init_distributed()
        vae.set_parallel_size(world, mode=f"spatial_shard_{split}")
        pipeline = torch.nn.Module()
        pipeline.vae = vae
        vfp.apply_vae_fast_paths(
            pipeline, OmniDiffusionConfig(**{key: level, other: "off"}), platform=current_omni_platform
        )
        vaes[level] = vae
    component = "decoder" if op == "decode" else "encoder"
    if not wino_entry.is_wino_installed(vaes["wino"], component):
        raise SystemExit(f"wino is not installed on the {component} (see the warning above); no wino row to measure")
    return vaes


def first_calls(
    vaes: dict[str, DistributedAutoencoderKLWan], op: str, x: torch.Tensor, graph: bool, device: torch.device
) -> tuple[dict[str, Callable[[], object]], dict[str, torch.Tensor], dict[str, float], dict[str, str]]:
    """Each level's first call, then: the call the timed rounds repeat, its output (on the CPU), the peak allocation
    of a captured call, and why a level that was to replay a graph runs eagerly. Stops every rank when the wino call
    did not go through the sharded WinoVae (same shapes on every rank, so the same route), so the wino row cannot
    measure the reference path.

    With ``graph`` every rank captures the wino call as a CUDA graph. A capture records the collectives without
    running them, so the ranks vote after it: they replay only when every rank captured through the sharded
    WinoVae; otherwise every rank keeps the eager call."""
    calls: dict[str, Callable[[], object]] = {}
    outputs: dict[str, torch.Tensor] = {}
    peaks: dict[str, float] = {}
    notes: dict[str, str] = {}
    with torch.inference_mode():
        for level, vae in vaes.items():
            fn = run_fn(vae, op, x)
            with _counting(WinoVaeSharding, op) as sharded:
                out = fn()
            if level == "wino" and not sharded:
                raise SystemExit(
                    f"the sharded WinoVae did not serve this {op} (the shape takes the reference "
                    "spatial-shard path); the wino row would measure the reference"
                )
            outputs[level] = out.float().cpu()
            del out
            calls[level] = fn
            if not graph or level != "wino":
                continue
            with _counting(WinoVaeSharding, op) as sharded:
                replay, graph_out, peak, why = try_graph(fn, device)
            if why is None and level == "wino" and not sharded:
                why = "the capture did not go through the sharded WinoVae"
            if not all_ranks_agree(why is None, dist.group.WORLD):
                notes[level] = f"graph capture failed ({why or 'on another rank'}); eager"
                continue
            assert graph_out is not None
            replay()
            torch.accelerator.synchronize()
            calls[level], outputs[level], peaks[level] = replay, graph_out.float().cpu(), peak
    return calls, outputs, peaks, notes


def timed_rounds(
    calls: dict[str, Callable[[], object]], warmup: int, iters: int, device: torch.device, peaks: dict[str, float]
) -> dict[str, list[float]]:
    """Rank 0's GPU spans (us) per level over ``iters`` rounds after ``warmup`` (the levels alternate which goes
    first; L2 flushed and a barrier before every call). Then ``peaks`` gets the call peak (GiB) of each level it
    does not hold yet (the eager ones)."""
    l2 = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=device)
    spans: dict[str, list[float]] = {level: [] for level in LEVELS}
    with torch.inference_mode():
        for r in range(warmup + iters):
            for level in LEVELS[r % 2 :] + LEVELS[: r % 2]:
                flush_l2(l2)
                dist.barrier()
                span = span_us(calls[level])
                if r >= warmup:
                    spans[level].append(span)
        for level in LEVELS:
            if level not in peaks:
                dist.barrier()
                peaks[level] = call_peak_gib(calls[level], device)
    return spans


def report(
    args: argparse.Namespace,
    world: int,
    device: torch.device,
    x_cpu: torch.Tensor,
    outputs: dict[str, torch.Tensor],
    spans: dict[str, list[float]],
    peaks: dict[str, float],
    notes: dict[str, str],
) -> None:
    """Rank 0: accuracy against a fresh fp32 load (the measured VAEs are already retired), then the table."""
    env = environment(args.model, args.subfolder)
    reference = DistributedAutoencoderKLWan.from_pretrained(
        args.model, subfolder=args.subfolder, torch_dtype=torch.float32
    ).to(device)
    with torch.inference_mode():
        expected = run_fn(reference.eval(), args.op, x_cpu.to(device, torch.float32))().float().cpu()
    mode = "wino as a CUDA graph" if args.cuda_graph else "eager"
    print(
        f"\n{args.op} {size_text(args.size)} {args.frames} frames, {world}x {torch.cuda.get_device_name(device)}, "
        f"spatial_shard_{args.split}, bf16, {mode}, {args.iters} timed rounds, profiler GPU span on rank 0"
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
    for level, note in notes.items():
        print(f"  {level}: {note}")


def main() -> None:
    args = parse_args()
    world, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.accelerator.set_device_index(local_rank)
    init_distributed_environment(world_size=world, rank=rank, local_rank=local_rank)
    initialize_model_parallel(sequence_parallel_size=world, ulysses_degree=world)
    device = torch.device("cuda", torch.accelerator.current_device_index())

    base = DistributedAutoencoderKLWan.from_pretrained(args.model, subfolder=args.subfolder, torch_dtype=torch.bfloat16)
    # from_pretrained attached a distributed executor (process groups do not deepcopy); each copy gets its own.
    del base.distributed_executor
    base = base.to(device).eval().requires_grad_(False)
    x_cpu = make_input(base, args)
    x = x_cpu.to(device, torch.bfloat16)
    vaes = build_levels(base, args.op, args.split, world)
    del base

    calls, outputs, peaks, notes = first_calls(vaes, args.op, x, args.cuda_graph, device)
    spans = timed_rounds(calls, args.warmup, args.iters, device, peaks)
    # Every rank frees the measured VAEs (symmetric halo buffers and graph pools included) before rank 0 loads the
    # reference.
    del x, calls
    left = retire(vaes, device)
    if rank == 0:
        print(f"after retiring the measured VAEs: {left:.3f} GiB allocated on rank 0")
    dist.barrier()
    if rank == 0:
        report(args, world, device, x_cpu, outputs, spans, peaks, notes)
    dist.barrier()


if __name__ == "__main__":
    main()

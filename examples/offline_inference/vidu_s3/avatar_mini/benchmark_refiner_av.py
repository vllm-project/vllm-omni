# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run with torchrun on four Ascend NPUs to compare Refiner AV exchanges."""

import argparse
import json
import os
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu

from vllm_omni.diffusion.models.vidu_s3 import dense_refiner
from vllm_omni.diffusion.models.vidu_s3.dense_refiner import ViduS3DenseRefiner
from vllm_omni.diffusion.models.vidu_s3.refiner_collectives import RefinerAsyncAudioExchange, RefinerPackedAVExchange
from vllm_omni.diffusion.models.vidu_s3.utils import ViduS3AvatarRefinerRequest, ascend_avatar_acceleration
from vllm_omni.platforms.npu.models.vidu_s3 import fast_runtime_settings


@torch.inference_mode()
def profile_exchange(model, inputs, device, rank):
    """Measure serialized stream spans separately from the latency benchmark."""
    events = defaultdict(list)

    def timed(name, fn):
        def call(*args, **kwargs):
            modality = "video" if args[0].numel() >= 1_000_000 else "audio"
            start, end = (torch_npu.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            output = fn(*args, **kwargs)
            end.record()
            events[f"{modality}_{name}"].append((start, end))
            return output

        return call

    model.reset()
    for inp in inputs[:-1]:
        model.infer(replace(inp, upscaled_latent=inp.upscaled_latent.clone()))
    torch_npu.npu.synchronize(device)
    inp = replace(inputs[-1], upscaled_latent=inputs[-1].upscaled_latent.clone())
    with (
        patch.object(dense_refiner, "sequence_to_heads", timed("qkv_with_pack", dense_refiner.sequence_to_heads)),
        patch.object(dense_refiner, "heads_to_sequence", timed("output_with_unpack", dense_refiner.heads_to_sequence)),
        patch.object(dist, "all_to_all_single", timed("all_to_all", dist.all_to_all_single)),
    ):
        model.infer(inp)
    torch_npu.npu.synchronize(device)
    result = {
        name: {"calls": len(pairs), "time_ms": sum(start.elapsed_time(end) for start, end in pairs)}
        for name, pairs in events.items()
    }
    print(json.dumps({"profile_rank": rank, "exchange": result}), flush=True)


@torch.inference_mode()
def profile_components(model, inputs, device, rank):
    from vllm_omni.platforms.npu.models import vidu_s3 as ops

    events = defaultdict(list)

    def timed(name, fn, modality=True):
        def call(*args, **kwargs):
            key = name
            if modality:
                key += "_video" if args[0].numel() >= 1_000_000 else "_audio"
            start = torch_npu.npu.Event(enable_timing=True)
            end = torch_npu.npu.Event(enable_timing=True)
            start.record()
            output = fn(*args, **kwargs)
            end.record()
            events[key].append((start, end))
            return output

        return call

    model.reset()
    for inp in inputs[:-1]:
        model.infer(replace(inp, upscaled_latent=inp.upscaled_latent.clone()))
    torch_npu.npu.synchronize(device)
    with ExitStack() as stack:
        for module, name, split in (
            (dense_refiner, "refiner_affine", True),
            (dense_refiner, "vidu_attention", False),
            (ops, "native_int8_linear", True),
            (ops, "fused_swiglu", True),
            (dense_refiner.RefinerAttention, "rotate_video", False),
        ):
            stack.enter_context(patch.object(module, name, timed(name, getattr(module, name), split)))
        inp = replace(inputs[-1], upscaled_latent=inputs[-1].upscaled_latent.clone())
        torch_npu.npu.synchronize(device)
        start = perf_counter()
        model.infer(inp)
        torch_npu.npu.synchronize(device)
        wall = (perf_counter() - start) * 1000
    summaries = {name: (len(pairs), sum(start.elapsed_time(end) for start, end in pairs)) for name, pairs in events.items()}
    print(json.dumps({"profile_rank": rank, "instrumented_window_ms": wall, "component_spans": summaries}), flush=True)


@torch.inference_mode()
def measure(checkpoint: Path, windows: int, modes: list[str], profile_collectives: bool, profile_ops: bool) -> None:
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", rank)
    torch_npu.npu.set_device(device)
    dist.init_process_group("hccl", timeout=timedelta(seconds=45))
    try:
        group = dist.group.WORLD
        assert dist.get_world_size(group) == 4
        generator = torch.Generator(device="cpu").manual_seed(42)

        def rand(*shape: int):
            return torch.randn(shape, generator=generator).to(device)

        with ascend_avatar_acceleration(), fast_runtime_settings():
            print(f"rank {rank}: loading Refiner from {checkpoint}", flush=True)
            model = ViduS3DenseRefiner(
                path=checkpoint,
                device=device,
                cp_group=group,
                compact_avatar_modulation=True,
                native_avatar_norm=True,
                tiled_avatar_rope=True,
                transposed_avatar_int8=True,
            )
            torch_npu.npu.synchronize(device)
            print(f"rank {rank}: Refiner resident", flush=True)
            inputs, position, previous = [], 0, None
            for i in range(windows):
                lr = rand(1, 48, 4 if i == 0 else 3, 43, 24)
                region = lr if previous is None else torch.cat((previous, lr), dim=2)
                inputs.append(
                    ViduS3AvatarRefinerRequest(
                        video_latent=lr,
                        reference_latent=rand(1, 48, 1, 86, 48),
                        audio_ref=rand(1, 64, 25),
                        seed=42,
                        latent_start=position,
                        upscaled_latent=model.upscaler(region),
                    )
                )
                previous = lr[:, :, -1:]
                position += lr.size(2)

            baseline = []
            for mi, mode in enumerate(modes):
                packed = mode in ("qkv", "output", "both")
                model.packed_av = RefinerPackedAVExchange(group, mode) if packed else None
                async_mode = mode.removeprefix("async-").removesuffix("-last")
                if mode.startswith("overlap-bsnd"):
                    async_mode = "video-qkv"
                model.async_audio = (
                    RefinerAsyncAudioExchange(group, async_mode) if mode.startswith(("async-", "overlap-")) else None
                )
                model.prune_last_audio = mode.endswith("last")
                model.equal_video_splits = mode.startswith("equal")
                for block in model.vidu_blocks:
                    block.self_attention.gather_video_qkv_input = mode.startswith("gather")
                    block.self_attention.sequence_major_attention = "bsnd" in mode
                    block.self_attention.joint_qkv_buffer = "joint" in mode
                    projections = (
                        block.self_attention.x_qkv, block.self_attention.x_proj,
                        block.x_mlp.linear_fc1, block.x_mlp.linear_fc2,
                    )
                    for index, layer in enumerate(projections):
                        layer.experimental_predequant = "bf16-all" in mode or ("fc2" in mode and index == 3)
                        if layer.experimental_predequant and layer._predequant_weight is None:
                            layer.prepare_predequant_weight()
                model.reset()
                dist.barrier()
                torch_npu.npu.reset_peak_memory_stats(device)
                if rank == 0:
                    print(f"Measuring {mode}: {windows} windows", flush=True)
                times, mismatch = [], []
                for i, inp in enumerate(inputs):
                    # infer() modifies the supplied upscaled latent; restore the exact same input for each arm.
                    event_input = replace(inp, upscaled_latent=inp.upscaled_latent.clone())
                    torch_npu.npu.synchronize(device)
                    start = perf_counter()
                    result = model.infer(event_input)
                    torch_npu.npu.synchronize(device)
                    times.append((perf_counter() - start) * 1000)
                    if mi == 0:
                        baseline.append(result.clone())
                    else:
                        mismatch.append((result.view(torch.int32) != baseline[i].view(torch.int32)).count_nonzero())
                worst_rank_ms = torch.tensor(times, device=device)
                dist.all_reduce(worst_rank_ms, op=dist.ReduceOp.MAX)
                mismatches = torch.stack(mismatch) if mismatch else torch.zeros(windows, device=device, dtype=torch.long)
                dist.all_reduce(mismatches, op=dist.ReduceOp.SUM)
                times = worst_rank_ms.tolist()
                if rank == 0:
                    print(
                        json.dumps(
                            {
                                "mode": mode,
                                "shape": "768x1376",
                                "windows": windows,
                                "steady_p50_ms": median(times[2:]),
                                "steady_p95_ms": quantiles(times[2:], n=20, method="inclusive")[-1],
                                "worst_rank_ms_by_window": times,
                                "bitwise_mismatches_across_ranks_by_window": mismatches.tolist(),
                                "rank0_peak_allocated_gib": torch_npu.npu.max_memory_allocated(device) / (1 << 30),
                            }
                        ),
                        flush=True,
                    )
            if profile_collectives:
                profile_exchange(model, inputs, device, rank)
            if profile_ops:
                profile_components(model, inputs, device, rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=10)
    parser.add_argument("--profile-collectives", action="store_true", help="Time exchange spans in an extra baseline window")
    parser.add_argument("--profile-ops", action="store_true", help="Measure disjoint kernel families in a baseline window")
    parser.add_argument(
        "--modes", nargs="+",
        choices=("off", "qkv", "output", "both", "async-qkv", "async-output", "async-both", "last",
                 "async-qkv-last", "async-output-last", "async-both-last", "async-video-output", "async-video-output-last",
                 "async-video-qkv", "equal", "equal-last", "gather", "gather-last",
                 "bsnd", "overlap-bsnd", "overlap-bsnd-last", "overlap-bsnd-joint",
                 "overlap-bsnd-fc2", "overlap-bsnd-joint-fc2", "overlap-bsnd-bf16-all"),
        default=["off", "async-qkv", "async-output", "async-both", "last", "async-both-last", "off"],
    )
    args = parser.parse_args()
    if args.windows < 4 or args.modes[0] not in ("off", "overlap-bsnd", "overlap-bsnd-joint-fc2"):
        parser.error("Provide at least four windows and start with a baseline as the parity reference.")
    if (args.profile_collectives or args.profile_ops) and args.modes[-1] != "off":
        parser.error("End with off when profiling the baseline.")
    measure(args.checkpoint, args.windows, args.modes, args.profile_collectives, args.profile_ops)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Benchmark and exactness check for the MiniMax-H3 video VAE stitched tile merge.

Loads the native MiniMax-H3 video VAE from a local checkpoint directory and
decodes one latent with the stitched merge off and on in the same process.
The off arm removes the instance binding, which is the state of a VAE built
without ``stitch_tiles``. For each decoder tile configuration the script
reports the wall time of ``decode_latent`` (maximum across ranks), peak
allocated memory, and whether the outputs are bit-identical. It compares the
uint8 frames of every timed call and the pre-quantization FP32 frames of an
untimed call. With ``--save-video-dir`` it also writes the uint8 output of
each arm as a video-only MP4. The record ends with the memory still allocated
after the latent is released and the VAE is offloaded; the cached blend
weights are part of that remainder.

Device counters come from ``torch.get_device_module`` because torch_npu has no
``DeviceAllocator``, so the ``torch.accelerator`` memory helpers do not reach
its allocator.

One accelerator::

    torchrun --nproc-per-node 1 benchmarks/diffusion/bench_minimax_h3_vae_decode_stitch.py --device npu \\
        --video-vae /models/MiniMax-H3/FL2VA/video_vae --latents latent.pt

Eight accelerators with the checkpoint's tile parallelism (launch one process
per accelerator with ``torchrun``; only rank 0 prints)::

    torchrun --nproc-per-node 8 benchmarks/diffusion/bench_minimax_h3_vae_decode_stitch.py --device npu \\
        --video-vae /models/MiniMax-H3/FL2VA/video_vae --latents latent.pt \\
        --decoder-tile 256:64 --decoder-tile 256:16 --decoder-tile 192:64

``--latents`` is a saved ``[B, C, T, H, W]`` tensor in the space
``MiniMaxH3VideoVAE.decode_latent`` takes; a saved ``(tensor, metadata)`` pair
is also accepted. Without it a seeded random latent of shape ``--latent-shape``
is decoded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE
from vllm_omni.diffusion.utils.media_utils import count_mp4_frames, mux_video_audio_bytes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cuda", "npu"), required=True)
    parser.add_argument("--video-vae", required=True, help="Local path of the native video_vae component")
    parser.add_argument("--latents", help="Saved latent tensor (.pt) for decode_latent")
    parser.add_argument(
        "--latent-shape",
        type=int,
        nargs=5,
        default=(1, 24, 87, 30, 54),
        help="Random latent B C T H W, used when --latents is not given",
    )
    parser.add_argument(
        "--decoder-tile",
        action="append",
        default=[],
        metavar="SIZE:OVERLAP",
        help="Decoder tile size and minimum overlap in pixels; repeatable. Default keeps the checkpoint config",
    )
    parser.add_argument("--warmup", type=int, default=2, help="Untimed calls per arm")
    parser.add_argument("--pairs", type=int, default=10, help="Timed off/on pairs per decoder tile configuration")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--save-video-dir", type=Path, help="Write the uint8 output of each arm as an MP4 here on rank 0"
    )
    parser.add_argument("--fps", type=int, default=24, help="Frame rate of the saved videos")
    parser.add_argument("--output", help="Write the JSON record to this path on rank 0")
    return parser.parse_args()


def _schedule(warmup: int, pairs: int) -> list[tuple[str, int, bool]]:
    stages = [("warmup", index, enabled) for index in range(warmup) for enabled in (False, True)]
    order = ((False, True), (True, False))
    stages += [("formal", index, enabled) for index in range(pairs) for enabled in order[index % 2]]
    return stages


def _digest(frames: torch.Tensor) -> str:
    return hashlib.sha256(frames.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def _load_latent(args: argparse.Namespace) -> torch.Tensor:
    if args.latents:
        saved = torch.load(args.latents, map_location="cpu", weights_only=True)
        return saved[0] if isinstance(saved, tuple) else saved
    generator = torch.Generator().manual_seed(args.seed)
    return torch.randn(args.latent_shape, generator=generator)


def _sd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _summarize(rows: list[dict]) -> dict:
    formal = [row for row in rows if row["phase"] == "formal"]
    off = [row["max_rank_s"] for row in formal if not row["stitch"]]
    on = [row["max_rank_s"] for row in formal if row["stitch"]]
    pairs: dict[int, dict[bool, float]] = {}
    for row in formal:
        pairs.setdefault(row["pair"], {})[row["stitch"]] = row["max_rank_s"]
    saved = [times[False] - times[True] for times in pairs.values()]
    error = _sd(saved) / math.sqrt(len(saved))
    return {
        "pairs": len(saved),
        "off_mean_s": statistics.fmean(off),
        "off_sd_s": _sd(off),
        "on_mean_s": statistics.fmean(on),
        "on_sd_s": _sd(on),
        "saved_mean_s": statistics.fmean(saved),
        "saved_sd_s": _sd(saved),
        "saved_plus_minus_3se_s": 3 * error,
        "saved_percent_of_off": 100 * statistics.fmean(saved) / statistics.fmean(off),
        "pairs_faster": sum(delta > 0 for delta in saved),
    }


def _max_across_ranks(value: float, world: int, device: torch.device, dtype: torch.dtype) -> float:
    if world == 1:
        return value
    tensor = torch.tensor([value], dtype=dtype, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.item()


def _save_video(frames: torch.Tensor, path: Path, fps: int, stitch: bool) -> dict:
    """Write the uint8 ``[B, C, T, H, W]`` output of ``decode_latent`` as a video-only MP4."""
    video = frames[0].permute(1, 2, 3, 0).contiguous().cpu().numpy()
    data = mux_video_audio_bytes(video, fps=fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {
        "stitch": stitch,
        "path": path.name,
        "frames": count_mp4_frames(data),
        "fps": fps,
        "duration_s": video.shape[0] / fps,
        "width": video.shape[2],
        "height": video.shape[1],
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def run(args: argparse.Namespace) -> None:
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device_module = torch.get_device_module(args.device)
    device_module.set_device(rank)
    device = torch.device(args.device, rank)
    dist.init_process_group("hccl" if args.device == "npu" else "nccl", timeout=timedelta(minutes=10))
    latent = _load_latent(args).to(device)
    vae = MiniMaxH3VideoVAE(
        args.video_vae,
        device=device,
        load_device=torch.device("cpu"),
        decode_only=True,
        trust_remote_code=True,
        stitch_tiles=True,
    )
    vae.set_parallel_size(world, process_group=dist.group.WORLD)
    vae._load_part_to_device("decoder")
    stitched = vae.model.tiled_decode

    def select(enabled: bool) -> None:
        """Bind the fork, or restore the checkpoint method of a VAE built without the switch.

        Adjacent pairs run in opposite orders, so two calls in a row can select
        the same arm and a repeated removal must do nothing.
        """
        if enabled:
            vae.model.tiled_decode = stitched
        elif "tiled_decode" in vae.model.__dict__:
            del vae.model.tiled_decode

    configs = [tuple(int(part) for part in spec.split(":")) for spec in args.decoder_tile]
    if not configs:
        configs = [(vae.model.decoder_tile_size, vae.model.decoder_tile_overlap_min)]
    records = []
    for tile, overlap in configs:
        vae.model.decoder_tile_size, vae.model.decoder_tile_overlap_min = tile, overlap
        rows = []
        for phase, pair, enabled in _schedule(args.warmup, args.pairs):
            select(enabled)
            dist.barrier()
            device_module.synchronize()
            device_module.reset_peak_memory_stats()
            started = time.perf_counter()
            with torch.inference_mode(), torch.autocast(args.device, dtype=torch.float16):
                frames = vae.decode_latent(latent=latent)
            device_module.synchronize()
            elapsed = time.perf_counter() - started
            row = {
                "phase": phase,
                "pair": pair,
                "stitch": enabled,
                "rank_s": elapsed,
                "max_rank_s": _max_across_ranks(elapsed, world, device, torch.float32),
                "peak_allocated_bytes": device_module.max_memory_allocated(),
            }
            rows.append(row)
            if rank == 0:
                row["uint8_sha256"] = _digest(frames)
                row["uint8_bit_equal"] = row["uint8_sha256"] == rows[0]["uint8_sha256"]
            del frames
        captures = []
        for enabled in (False, True, True):
            select(enabled)
            chunks = []
            with torch.inference_mode(), torch.autocast(args.device, dtype=torch.float16):
                vae.decode_with_chunks(z=latent, on_chunk=lambda part: chunks.append(part.contiguous().cpu()))
            if rank == 0:
                full = torch.cat(chunks, dim=2)
                captures.append({"stitch": enabled, "dtype": str(full.dtype), "shape": list(full.shape)})
                captures[-1]["sha256"] = _digest(full)
                captures[-1]["bit_equal"] = captures[-1]["sha256"] == captures[0]["sha256"]
                del full
            dist.barrier()
        videos = []
        for enabled in (False, True):
            select(enabled)
            with torch.inference_mode(), torch.autocast(args.device, dtype=torch.float16):
                frames = vae.decode_latent(latent=latent)
            if rank == 0 and args.save_video_dir:
                name = f"tile{tile}-overlap{overlap}-{'on' if enabled else 'off'}.mp4"
                videos.append(_save_video(frames, args.save_video_dir / name, args.fps, enabled))
            del frames
            dist.barrier()
        peaks = {
            str(enabled): _max_across_ranks(
                max(row["peak_allocated_bytes"] for row in rows if row["stitch"] == enabled),
                world,
                device,
                torch.int64,
            )
            for enabled in (False, True)
        }
        record = {
            "decoder_tile_size": tile,
            "decoder_tile_overlap_min": overlap,
            "world_size": world,
            "warmup": args.warmup,
            "rows": rows,
            "summary": _summarize(rows),
            "peak_allocated_bytes": peaks,
            "prequantization_fp32": captures,
            "videos": videos,
        }
        records.append(record)
        if rank == 0:
            print(json.dumps(record, indent=2), flush=True)
    provenance = {
        "device": args.device,
        "world_size": world,
        "torch": torch.__version__,
        "autocast_dtype": "torch.float16",
        "video_vae": args.video_vae,
        "latent_sha256": _digest(latent),
    }
    del latent
    vae.offload_to_cpu()
    device_module.synchronize()
    after_offload = {"allocated_bytes": device_module.memory_allocated()}
    if rank == 0 and args.output:
        report = {"provenance": provenance, "records": records, "after_offload": after_offload}
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    run(parse_args())

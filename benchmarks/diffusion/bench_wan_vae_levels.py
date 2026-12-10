# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Wan VAE decode / encode at each ``--fast-path`` level, timed with ``torch.profiler``, in one process on one GPU.

Every level gets its own copy of the VAE (the same weights) and all of them stay resident. Each timed round runs one
call per level, rotating which level goes first, with L2 flushed before every call, so clock and power drift land on
every level alike. A call's time is its GPU span: first kernel start to last kernel end, over the device events
``torch.profiler`` records for that call. Each level's call is captured as a CUDA graph and the timed calls replay it:
the call without the host work of launching its kernels one by one. A level whose call does not capture reports it
and runs eagerly; ``--no-cuda-graph`` times eager calls for every level. An eager call's span includes the host work
per kernel launch, the profiler's own too, which shows where the launching thread is the bottleneck.

A level's peak memory is the most a single call of it allocates above what was allocated before the call: its
activations and per-call workspaces. Allocated before the call, so not counted: the weights and what the level keeps
from one call to the next (WinoVae's transformed filters, cuDNN workspaces), warmed by the earlier calls. For a
captured call it is the capture's, the allocations every replay reuses.

Accuracy is against the same VAE in fp32 with the reference forwards (``off``), decoding the same latents and
encoding the same pixels: relative L2 and PSNR. For a captured call the output compared is a replay's.

    python benchmarks/diffusion/bench_wan_vae_levels.py --model /path/to/Cosmos3-Nano \\
        --fast-path channels_last,wino --op decode --size 1280x720 --frames 189
    python benchmarks/diffusion/bench_wan_vae_levels.py --model /path/to/Cosmos3-Nano \\
        --fast-path channels_last,wino --op encode --size 1280x720 --frames 121 --video clip.mp4
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib.metadata
import json
import math
import statistics
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import torch
from diffusers.models.autoencoders import AutoencoderKLWan
from torch.profiler import ProfilerActivity, profile

from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import (
    install_wan_vae_encoder_fastpath,
    install_wan_vae_fastpath,
)
from vllm_omni.diffusion.distributed.autoencoders.wino_vae.entry import install_wino_vae
from vllm_omni.diffusion.vae_fast_path import release_vae_fast_path_caches, vae_fast_paths

LEVELS = ("off", "lossless", "channels_last", "wino")
_L2_FLUSH_BYTES = 128 * 1024 * 1024


def video_size(text: str) -> tuple[int, int]:
    """``WxH`` (either case of x) as positive ``(width, height)``; an argparse type, so a bad value stops the run
    before anything loads."""
    parts = text.lower().split("x")
    try:
        width, height = (int(part) for part in parts)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected WxH, got {text!r}") from None
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError(f"width and height must be positive, got {text!r}")
    return width, height


def positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {value}")
    return value


def nonnegative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must not be negative, got {value}")
    return value


def size_text(size: tuple[int, int]) -> str:
    return f"{size[0]}x{size[1]}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Pipeline directory (the VAE is read from --subfolder)")
    parser.add_argument("--subfolder", default="vae")
    parser.add_argument("--fast-path", default="channels_last,wino", help=f"Comma-separated levels of {LEVELS}")
    parser.add_argument("--op", choices=("decode", "encode"), default="decode")
    parser.add_argument("--size", type=video_size, default="1280x720", help="Video WxH")
    parser.add_argument("--frames", type=positive_int, default=189, help="Pixel frames (1 + 4k)")
    parser.add_argument("--video", help="Encode the first --frames frames of this clip (resized) instead of noise")
    parser.add_argument("--warmup", type=nonnegative_int, default=2, help="Untimed rounds after the first call")
    parser.add_argument("--iters", type=positive_int, default=5, help="Timed rounds")
    parser.add_argument(
        "--cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Time replays of a CUDA graph captured per level; --no-cuda-graph times eager calls",
    )
    parser.add_argument("--no-accuracy", action="store_true", help="Skip the fp32 reference")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="Write the results here")
    args = parser.parse_args()
    args.levels = [level.strip() for level in args.fast_path.split(",") if level.strip()]
    unknown = [level for level in args.levels if level not in LEVELS]
    if unknown or not args.levels:
        parser.error(f"--fast-path levels must be in {LEVELS}, got {args.fast_path!r}")
    if len(set(args.levels)) != len(args.levels):
        parser.error(f"--fast-path names a level twice: {args.fast_path!r}")
    return args


def install(vae: AutoencoderKLWan, level: str, op: str) -> str | None:
    """Install ``level`` on the component ``op`` uses; the reason it did not install, else None."""
    component = "decoder" if op == "decode" else "encoder"
    if level == "off":
        return None
    if level == "wino":
        report = install_wino_vae(vae, component)
    elif op == "decode":
        report = install_wan_vae_fastpath(vae, level=level)
    else:
        report = install_wan_vae_encoder_fastpath(vae, level=level)
    return None if report.installed else (report.reason or "not installed")


def make_input(vae: AutoencoderKLWan, args: argparse.Namespace) -> torch.Tensor:
    width, height = args.size
    spatial, temporal = vae.config.scale_factor_spatial, vae.config.scale_factor_temporal
    if width % spatial or height % spatial or (args.frames - 1) % temporal:
        raise SystemExit(f"--size must be a multiple of {spatial} and --frames of the form 1 + {temporal}k")
    gen = torch.Generator().manual_seed(args.seed)
    if args.op == "decode":
        shape = (1, vae.config.z_dim, (args.frames - 1) // temporal + 1, height // spatial, width // spatial)
        mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
        return torch.randn(shape, generator=gen) * std + mean
    if args.video:
        return read_video(args.video, args.frames, height, width)
    return torch.rand((1, 3, args.frames, height, width), generator=gen) * 2 - 1


def read_video(path: str, frames: int, height: int, width: int) -> torch.Tensor:
    import av
    import numpy as np

    images = []
    with av.open(path) as container:
        for frame in container.decode(video=0):
            images.append(frame.to_ndarray(format="rgb24"))
            if len(images) == frames:
                break
    if len(images) < frames:
        raise SystemExit(f"{path} has {len(images)} frames, --frames is {frames}")
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 127.5 - 1
    x = torch.nn.functional.interpolate(x, size=(height, width), mode="bilinear", antialias=True)
    return x.permute(1, 0, 2, 3).unsqueeze(0).contiguous()


def run_fn(vae: AutoencoderKLWan, op: str, x: torch.Tensor) -> Callable[[], torch.Tensor]:
    if op == "decode":
        return lambda: vae.decode(x, return_dict=False)[0]
    return lambda: vae.encode(x).latent_dist.mode()


def span_us(fn: Callable[[], object]) -> float:
    """GPU span of the device work ``fn`` launches: first start to last end, from ``torch.profiler``."""
    torch.accelerator.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.accelerator.synchronize()
    events = [e for e in prof.events() if e.device_type.name == "CUDA"]
    if not events:
        raise RuntimeError("torch.profiler recorded no device work for the call")
    return max(e.time_range.end for e in events) - min(e.time_range.start for e in events)


def flush_l2(buffer: torch.Tensor) -> None:
    buffer.fill_(0.0)
    torch.accelerator.synchronize()


def try_graph(
    fn: Callable[[], torch.Tensor], device: torch.device
) -> tuple[Callable[[], object], torch.Tensor | None, float, str | None]:
    """A replay of ``fn`` captured as a CUDA graph, its output tensor (what every replay writes) and the capture's peak
    allocation (:func:`call_peak_gib`); or ``fn`` itself with the reason it did not capture."""
    graph = torch.cuda.CUDAGraph()
    out: torch.Tensor | None = None

    def capture() -> None:
        nonlocal out
        with torch.inference_mode(), torch.cuda.graph(graph):
            out = fn()

    try:
        peak = call_peak_gib(capture, device)
    except RuntimeError as exc:
        torch.accelerator.synchronize()
        return fn, None, math.nan, str(exc).splitlines()[0]
    return graph.replay, out, peak, None


def metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    a, e = actual.float(), expected.float()
    rel = ((a - e).norm() / e.norm().clamp_min(1e-12)).item()
    mse = ((a - e) ** 2).mean().item()
    return {"rel_l2": rel, "psnr_db": math.inf if mse == 0 else 10 * math.log10(4.0 / mse)}


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def environment(model: str, subfolder: str) -> dict[str, str]:
    """What a result depends on besides the workload: the code, the libraries and the checkpoint."""
    versions = {}
    for package in ("torch", "diffusers", "vllm", "nvidia-cutlass-dsl", "nvidia-cudnn-frontend"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    config = Path(model) / subfolder / "config.json"
    weights = sorted((Path(model) / subfolder).glob("*.safetensors"))
    digest = hashlib.sha256()
    for path in [config, *weights]:
        if path.is_file():
            # The name, size and first MiB identify a checkpoint file without reading all of it.
            digest.update(path.name.encode())
            digest.update(str(path.stat().st_size).encode())
            with path.open("rb") as f:
                digest.update(f.read(1 << 20))
    return {
        "sha": git_sha(),
        **versions,
        "cuda": str(torch.version.cuda),
        "cudnn": str(torch.backends.cudnn.version()),
        "checkpoint": f"{model}/{subfolder} ({digest.hexdigest()[:12]})",
    }


def call_peak_gib(fn: Callable[[], object], device: torch.device) -> float:
    """The most ``fn`` allocates on ``device`` above what was allocated before it, in GiB."""
    torch.accelerator.synchronize()
    before = torch.accelerator.memory_allocated(device)
    torch.accelerator.reset_peak_memory_stats(device)
    fn()
    torch.accelerator.synchronize()
    return (torch.accelerator.max_memory_allocated(device) - before) / 2**30


def fmt_ms(us: float) -> str:
    return f"{us / 1e3:9.1f}"


def build_levels(
    base: AutoencoderKLWan, levels: list[str], op: str
) -> tuple[dict[str, AutoencoderKLWan], dict[str, str]]:
    """One VAE per level, each a copy of the untouched load with that level installed (a copy of a patched VAE
    would carry the earlier level's forwards, and closures over that VAE, into this one); and per level the reason
    it did not install."""
    vaes: dict[str, AutoencoderKLWan] = {}
    notes: dict[str, str] = {}
    for level in levels:
        vae = copy.deepcopy(base)
        reason = install(vae, level, op)
        if reason is not None:
            notes[level] = f"not installed: {reason}"
        vaes[level] = vae
    return vaes, notes


def first_calls(
    vaes: dict[str, AutoencoderKLWan],
    op: str,
    x: torch.Tensor,
    graph: bool,
    notes: dict[str, str],
    device: torch.device,
) -> tuple[dict[str, Callable[[], object]], dict[str, torch.Tensor], dict[str, float], dict[str, float]]:
    """Each level's first call (wall time), the call the timed rounds replay, its output (kept on the CPU) and its
    peak allocation: eager calls, or with ``graph`` the captured CUDA graph, its replayed output and the capture's
    peak (a failed capture is noted and the level measured eagerly)."""
    calls: dict[str, Callable[[], object]] = {}
    outputs: dict[str, torch.Tensor] = {}
    first_ms: dict[str, float] = {}
    peaks: dict[str, float] = {}
    with torch.inference_mode():
        for level, vae in vaes.items():
            fn = run_fn(vae, op, x)
            torch.accelerator.synchronize()
            start = time.perf_counter()
            out = fn()
            torch.accelerator.synchronize()
            first_ms[level] = (time.perf_counter() - start) * 1e3
            del out
            calls[level] = fn
            if graph:
                replay, graph_out, peak, why = try_graph(fn, device)
                if why is None:
                    assert graph_out is not None
                    replay()
                    torch.accelerator.synchronize()
                    calls[level], outputs[level], peaks[level] = replay, graph_out.detach().float().cpu(), peak
                    continue
                notes[level] = f"{notes.get(level, '')} graph capture failed ({why}); eager".strip()
            # Measured on a warmed call, like the timed ones: what the level keeps between calls already exists.
            peaks[level] = call_peak_gib(fn, device)
            outputs[level] = fn().detach().float().cpu()
        torch.accelerator.synchronize()
    return calls, outputs, first_ms, peaks


def timed_rounds(
    calls: dict[str, Callable[[], object]], levels: list[str], warmup: int, iters: int, device: torch.device
) -> dict[str, list[float]]:
    """GPU spans (us) per level over ``iters`` rounds after ``warmup``; every round runs each level once, rotating
    which goes first, with L2 flushed before every call."""
    l2 = torch.empty(_L2_FLUSH_BYTES // 4, dtype=torch.float32, device=device)
    spans: dict[str, list[float]] = {level: [] for level in levels}
    with torch.inference_mode():
        for round_index in range(warmup + iters):
            order = levels[round_index % len(levels) :] + levels[: round_index % len(levels)]
            for level in order:
                flush_l2(l2)
                span = span_us(calls[level])
                if round_index >= warmup:
                    spans[level].append(span)
    return spans


def retire(vaes: dict, device: torch.device) -> float:
    """Free the measured VAEs' device memory before the fp32 reference loads: each fast path's memory outside the
    parameters (weight-derived tensors, frame buffers, cuDNN workspaces) through the registry's release hooks (the
    levels were installed directly, so the registry is loaded here first: an unloaded one releases nothing), then the
    parameters,
    moved to the CPU (an installed wrapper and its VAE reference each other, so dropping the dict alone would leave
    them to the cycle collector). The caller drops its own references (inputs, graph replays) first. Returns what is
    still allocated on ``device``, in GiB."""
    vae_fast_paths()
    for vae in vaes.values():
        holder = torch.nn.Module()
        holder.vae = vae
        release_vae_fast_path_caches(holder)
        vae.to("cpu")
    del holder, vae
    vaes.clear()
    gc.collect()
    torch.accelerator.synchronize()
    torch.accelerator.empty_cache()
    return torch.accelerator.memory_allocated(device) / 2**30


def reference_accuracy(
    args: argparse.Namespace, x_cpu: torch.Tensor, outputs: dict[str, torch.Tensor], device: torch.device
) -> dict[str, dict[str, float]]:
    """Each level's output against a fresh fp32 load with the reference forwards."""
    reference = AutoencoderKLWan.from_pretrained(args.model, subfolder=args.subfolder, torch_dtype=torch.float32)
    reference = reference.to(device).eval().requires_grad_(False)
    with torch.inference_mode():
        expected = run_fn(reference, args.op, x_cpu.to(device, torch.float32))().float().cpu()
    return {level: metrics(out, expected) for level, out in outputs.items()}


def result_rows(
    levels: list[str],
    spans: dict[str, list[float]],
    first_ms: dict[str, float],
    peaks: dict[str, float],
    accuracy: dict[str, dict[str, float]],
    notes: dict[str, str],
) -> list[dict]:
    """One result per level; speedups are against the first level."""
    baseline = levels[0]
    base_us = statistics.median(spans[baseline])
    rows = []
    for level in levels:
        times = spans[level]
        median = statistics.median(times)
        rows.append(
            {
                "level": level,
                "median_us": median,
                "min_us": min(times),
                "max_us": max(times),
                "speedup_vs_" + baseline: base_us / median,
                "first_call_ms": first_ms[level],
                "call_peak_gib": peaks[level],
                **accuracy.get(level, {}),
                "note": notes.get(level),
            }
        )
    return rows


def print_table(args: argparse.Namespace, gpu: str, env: dict[str, str], rows: list[dict]) -> None:
    baseline = rows[0]["level"]
    mode = "CUDA graph" if args.cuda_graph else "eager"
    print(
        f"\n{args.op} {size_text(args.size)} {args.frames} frames, {gpu}, bf16, "
        f"{mode}, {args.iters} timed rounds (interleaved, L2 flushed), profiler GPU span"
    )
    print("  " + ", ".join(f"{k} {v}" for k, v in env.items()))
    header = f"{'level':14} {'median ms':>9} {'min ms':>9} {'max ms':>9} {'vs ' + baseline:>12} {'first ms':>9}"
    header += f" {'peak GiB':>9} {'rel L2 fp32':>12} {'PSNR dB':>8}"
    print(header)
    for row in rows:
        print(
            f"{row['level']:14} {fmt_ms(row['median_us'])} {fmt_ms(row['min_us'])} {fmt_ms(row['max_us'])} "
            f"{row['speedup_vs_' + baseline]:11.2f}x {row['first_call_ms']:9.0f} {row['call_peak_gib']:9.2f} "
            f"{row.get('rel_l2', float('nan')):12.2e} {row.get('psnr_db', float('nan')):8.1f}"
        )
    for row in rows:
        if row["note"]:
            print(f"  {row['level']}: {row['note']}")


def write_json(args: argparse.Namespace, gpu: str, env: dict[str, str], rows: list[dict]) -> None:
    args.json.parent.mkdir(parents=True, exist_ok=True)
    workload = {"op": args.op, "size": size_text(args.size), "frames": args.frames, "gpu": gpu}
    run = {"cuda_graph": args.cuda_graph, "iters": args.iters}
    args.json.write_text(json.dumps({**workload, **env, **run, "results": rows}, indent=1))


def main() -> None:
    args = parse_args()
    device = torch.device("cuda", torch.accelerator.current_device_index())
    base = AutoencoderKLWan.from_pretrained(args.model, subfolder=args.subfolder, torch_dtype=torch.bfloat16)
    base = base.to(device).eval().requires_grad_(False)
    x_cpu = make_input(base, args)
    x = x_cpu.to(device, torch.bfloat16)
    vaes, notes = build_levels(base, args.levels, args.op)
    del base

    calls, outputs, first_ms, peaks = first_calls(vaes, args.op, x, args.cuda_graph, notes, device)
    spans = timed_rounds(calls, args.levels, args.warmup, args.iters, device)
    env = environment(args.model, args.subfolder)
    accuracy = {}
    if not args.no_accuracy:
        # The reference gets the device to itself: no graph pools, measured VAEs or bf16 input left resident.
        del calls, x
        print(f"after retiring the measured VAEs: {retire(vaes, device):.3f} GiB allocated")
        accuracy = reference_accuracy(args, x_cpu, outputs, device)

    gpu = torch.cuda.get_device_name(device)
    rows = result_rows(args.levels, spans, first_ms, peaks, accuracy, notes)
    print_table(args, gpu, env, rows)
    if args.json:
        write_json(args, gpu, env, rows)


if __name__ == "__main__":
    main()

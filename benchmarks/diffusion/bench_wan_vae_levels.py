# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Wan VAE decode / encode at each ``--fast-path`` level, timed with CUPTI, in one process on one GPU.

Every level gets its own copy of the VAE (the same weights) and all of them stay resident. Each timed round runs one
call per level, rotating which level goes first, with L2 flushed before every call, so clock and power drift land on
every level alike. A call's time is its GPU span: first kernel start to last kernel end, from CUPTI activity records
(not CUDA events), over the kernels launched by that call. ``--graph`` replays a captured CUDA graph per level
instead of eager calls (levels whose call does not capture report it and run eagerly).

Accuracy is against the same VAE in fp32 with the reference forwards (``off``), decoding the same latents and
encoding the same pixels: relative L2 and PSNR.

    python benchmarks/diffusion/bench_wan_vae_levels.py --model /path/to/Cosmos3-Nano \\
        --fast-path channels_last,wino --op decode --size 1280x720 --frames 189
    python benchmarks/diffusion/bench_wan_vae_levels.py --model /path/to/Cosmos3-Nano \\
        --fast-path channels_last,wino --op encode --size 1280x720 --frames 121 --video clip.mp4
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

import torch
from diffusers.models.autoencoders import AutoencoderKLWan

from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import (
    install_wan_vae_encoder_fastpath,
    install_wan_vae_fastpath,
)
from vllm_omni.diffusion.distributed.autoencoders.wino_vae import entry as wino_entry
from vllm_omni.diffusion.distributed.autoencoders.wino_vae.entry import install_wino_vae

LEVELS = ("off", "lossless", "channels_last", "wino", "wino_pdl")
_L2_FLUSH_BYTES = 128 * 1024 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Pipeline directory (the VAE is read from --subfolder)")
    parser.add_argument("--subfolder", default="vae")
    parser.add_argument(
        "--fast-path",
        default="channels_last,wino",
        help=f"Comma-separated levels of {LEVELS}; wino_pdl is wino with programmatic dependent launch on",
    )
    parser.add_argument("--op", choices=("decode", "encode"), default="decode")
    parser.add_argument("--size", default="1280x720", help="Video WxH")
    parser.add_argument("--frames", type=int, default=189, help="Pixel frames (1 + 4k)")
    parser.add_argument("--video", help="Encode the first --frames frames of this clip (resized) instead of noise")
    parser.add_argument("--warmup", type=int, default=2, help="Untimed rounds after the first call")
    parser.add_argument("--iters", type=int, default=5, help="Timed rounds")
    parser.add_argument("--graph", action="store_true", help="Replay a captured CUDA graph per level")
    parser.add_argument("--no-accuracy", action="store_true", help="Skip the fp32 reference")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="Write the results here")
    args = parser.parse_args()
    args.levels = [level.strip() for level in args.fast_path.split(",") if level.strip()]
    unknown = [level for level in args.levels if level not in LEVELS]
    if unknown or not args.levels:
        parser.error(f"--fast-path levels must be in {LEVELS}, got {args.fast_path!r}")
    return args


def install(vae: AutoencoderKLWan, level: str, op: str) -> str | None:
    """Install ``level`` on the component ``op`` uses; the reason it did not install, else None."""
    component = "decoder" if op == "decode" else "encoder"
    if level == "off":
        return None
    if level in ("wino", "wino_pdl"):
        report = install_wino_vae(vae, component)
        if report.installed:
            vae.__dict__[wino_entry._ATTR].model.set_pdl(level == "wino_pdl")
    elif op == "decode":
        report = install_wan_vae_fastpath(vae, level=level)
    else:
        report = install_wan_vae_encoder_fastpath(vae, level=level)
    return None if report.installed else (report.reason or "not installed")


def make_input(vae: AutoencoderKLWan, args: argparse.Namespace) -> torch.Tensor:
    width, height = (int(v) for v in args.size.lower().split("x"))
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


class Cupti:
    """Kernel activity records, collected per call. ``finalize`` once per process."""

    def __init__(self) -> None:
        from cupti import cupti

        self.cupti = cupti
        self.records: list[tuple[int, int, int]] = []  # (start, end, correlation id)
        self.launches: list[tuple[int, int]] = []  # (start, correlation id)
        self.kinds = (
            cupti.ActivityKind.CONCURRENT_KERNEL,
            cupti.ActivityKind.MEMCPY,
            cupti.ActivityKind.MEMSET,
            cupti.ActivityKind.RUNTIME,
            cupti.ActivityKind.DRIVER,
        )
        for kind in self.kinds:
            cupti.activity_enable(kind)
        cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), self._completed)

    def _completed(self, activities) -> None:
        device_kinds = self.kinds[:3]
        for a in activities:
            if a.kind in device_kinds:
                self.records.append((a.start, a.end, a.correlation_id))
            else:
                self.launches.append((a.start, a.correlation_id))

    def span_us(self, fn: Callable[[], object]) -> float:
        """GPU span of the kernels ``fn`` launches."""
        cupti = self.cupti
        torch.accelerator.synchronize()
        t0 = cupti.get_timestamp()
        fn()
        torch.accelerator.synchronize()
        t1 = cupti.get_timestamp()
        cupti.activity_flush_all(0)
        ids = {cid for start, cid in self.launches if t0 <= start <= t1}
        mine = [(s, e) for s, e, cid in self.records if cid in ids]
        if not mine:
            mine = [(s, e) for s, e, _ in self.records if t0 <= s and e <= t1]
        self.records.clear()
        self.launches.clear()
        if not mine:
            raise RuntimeError("CUPTI recorded no kernels for the call")
        return (max(e for _, e in mine) - min(s for s, _ in mine)) / 1e3

    def finalize(self) -> None:
        for kind in self.kinds:
            self.cupti.activity_disable(kind)
        self.cupti.finalize()


class Telemetry:
    """SM clock, power and throttle reasons, sampled every 250 ms while a level's call runs."""

    def __init__(self) -> None:
        self.samples: dict[str, list[tuple[float, float, int]]] = {}
        self._level: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(torch.accelerator.current_device_index())
        except Exception:  # noqa: BLE001 - telemetry is optional
            self._nvml = None

    def start(self) -> None:
        if self._nvml is None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        nvml, handle = self._nvml, self._handle
        while not self._stop.wait(0.25):
            level = self._level
            if level is None:
                continue
            clock = nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_SM)
            power = nvml.nvmlDeviceGetPowerUsage(handle) / 1000
            reasons = nvml.nvmlDeviceGetCurrentClocksEventReasons(handle)
            self.samples.setdefault(level, []).append((clock, power, reasons))

    def during(self, level: str | None) -> None:
        self._level = level

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def summary(self, level: str) -> dict:
        samples = self.samples.get(level, [])
        if not samples:
            return {}
        reasons = 0
        for *_, r in samples:
            reasons |= r
        return {
            "sm_clock_mhz_median": statistics.median(s[0] for s in samples),
            "power_w_median": statistics.median(s[1] for s in samples),
            "clock_event_reasons": hex(reasons),
            "samples": len(samples),
        }


def flush_l2(buffer: torch.Tensor) -> None:
    buffer.fill_(0.0)
    torch.accelerator.synchronize()


def try_graph(fn: Callable[[], torch.Tensor]) -> tuple[Callable[[], object], torch.Tensor | None, str | None]:
    """A replay of ``fn`` captured as a CUDA graph and its output, or ``fn`` itself with the reason it did not."""
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.inference_mode(), torch.cuda.graph(graph):
            out = fn()
    except RuntimeError as exc:
        torch.accelerator.synchronize()
        return fn, None, str(exc).splitlines()[0]
    torch.accelerator.synchronize()
    return graph.replay, out, None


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


def fmt_ms(us: float) -> str:
    return f"{us / 1e3:9.1f}"


def main() -> None:
    args = parse_args()
    device = torch.device("cuda", torch.accelerator.current_device_index())
    base = AutoencoderKLWan.from_pretrained(args.model, subfolder=args.subfolder, torch_dtype=torch.bfloat16)
    base = base.to(device).eval().requires_grad_(False)
    x_cpu = make_input(base, args)
    x = x_cpu.to(device, torch.bfloat16)

    vaes: dict[str, AutoencoderKLWan] = {}
    notes: dict[str, str] = {}
    for level in args.levels:
        vae = base if not vaes else copy.deepcopy(base)
        reason = install(vae, level, args.op)
        if reason is not None:
            notes[level] = f"not installed: {reason}"
        vaes[level] = vae

    calls: dict[str, Callable[[], object]] = {}
    outputs: dict[str, torch.Tensor] = {}
    first_ms: dict[str, float] = {}
    with torch.inference_mode():
        for level, vae in vaes.items():
            fn = run_fn(vae, args.op, x)
            torch.accelerator.synchronize()
            start = time.perf_counter()
            out = fn()
            torch.accelerator.synchronize()
            first_ms[level] = (time.perf_counter() - start) * 1e3
            outputs[level] = out.detach().float().cpu()
            calls[level] = fn
            if args.graph:
                replay, _, why = try_graph(fn)
                calls[level] = replay
                if why is not None:
                    notes[level] = f"{notes.get(level, '')} graph capture failed ({why}); eager".strip()
        torch.accelerator.synchronize()

    l2 = torch.empty(_L2_FLUSH_BYTES // 4, dtype=torch.float32, device=device)
    telemetry = Telemetry()
    telemetry.start()
    cupti = Cupti()
    spans: dict[str, list[float]] = {level: [] for level in args.levels}
    with torch.inference_mode():
        for round_index in range(args.warmup + args.iters):
            order = args.levels[round_index % len(args.levels) :] + args.levels[: round_index % len(args.levels)]
            for level in order:
                flush_l2(l2)
                telemetry.during(level)
                span = cupti.span_us(calls[level])
                telemetry.during(None)
                if round_index >= args.warmup:
                    spans[level].append(span)
    cupti.finalize()
    telemetry.stop()
    peak_gib = torch.accelerator.max_memory_allocated(device) / 2**30

    accuracy: dict[str, dict[str, float]] = {}
    if not args.no_accuracy:
        for vae in vaes.values():
            vae.to("cpu")
        torch.accelerator.empty_cache()
        # A fresh fp32 load with the reference forwards (no level installed on it).
        reference = AutoencoderKLWan.from_pretrained(args.model, subfolder=args.subfolder, torch_dtype=torch.float32)
        reference = reference.to(device).eval().requires_grad_(False)
        with torch.inference_mode():
            expected = run_fn(reference, args.op, x_cpu.to(device, torch.float32))().float().cpu()
        for level, out in outputs.items():
            accuracy[level] = metrics(out, expected)

    gpu = torch.cuda.get_device_name(device)
    width, height = args.size.split("x")
    print(
        f"\n{args.op} {width}x{height} {args.frames} frames, {gpu}, bf16, sha {git_sha()}, "
        f"{'graph' if args.graph else 'eager'}, {args.iters} timed rounds (interleaved, L2 flushed), CUPTI span"
    )
    baseline = args.levels[0]
    base_ms = statistics.median(spans[baseline])
    header = f"{'level':14} {'median ms':>9} {'min ms':>9} {'max ms':>9} {'vs ' + baseline:>12} {'first ms':>9}"
    header += f" {'rel L2 fp32':>12} {'PSNR dB':>8} {'SM MHz':>7} {'W':>6}"
    print(header)
    rows = []
    for level in args.levels:
        times = spans[level]
        median = statistics.median(times)
        tel = telemetry.summary(level)
        acc = accuracy.get(level, {})
        row = {
            "level": level,
            "median_us": median,
            "min_us": min(times),
            "max_us": max(times),
            "speedup_vs_" + baseline: base_ms / median,
            "first_call_ms": first_ms[level],
            **acc,
            **tel,
            "note": notes.get(level),
        }
        rows.append(row)
        print(
            f"{level:14} {fmt_ms(median)} {fmt_ms(min(times))} {fmt_ms(max(times))} {base_ms / median:11.2f}x "
            f"{first_ms[level]:9.0f} {acc.get('rel_l2', float('nan')):12.2e} {acc.get('psnr_db', float('nan')):8.1f} "
            f"{tel.get('sm_clock_mhz_median', float('nan')):7.0f} {tel.get('power_w_median', float('nan')):6.0f}"
        )
    for level, note in notes.items():
        print(f"  {level}: {note}")
    reasons = {level: telemetry.summary(level).get("clock_event_reasons") for level in args.levels}
    print(f"  clock event reasons (OR over samples): {reasons}")
    print(f"  peak allocated (all levels resident): {peak_gib:.2f} GiB")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(
                {
                    "op": args.op,
                    "size": args.size,
                    "frames": args.frames,
                    "gpu": gpu,
                    "sha": git_sha(),
                    "graph": args.graph,
                    "iters": args.iters,
                    "results": rows,
                },
                indent=1,
            )
        )


if __name__ == "__main__":
    main()

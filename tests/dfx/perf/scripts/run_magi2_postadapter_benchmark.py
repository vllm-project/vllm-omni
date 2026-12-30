# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare MAGI-2 Base PostAdapter with a local, unmodified modeling.py on the same CUDA device."""

import argparse
import hashlib
import importlib.util
import json
import statistics
from collections.abc import Callable
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import TypedDict

import torch

from vllm_omni.diffusion.models.magi2 import modeling
from vllm_omni.diffusion.models.magi2.configuration import (
    MAGI2_CONFIG,
    MAGI2_GENERATION_CONFIG,
    MAGI2_SIZES_BY_RESOLUTION,
)
from vllm_omni.diffusion.models.magi2.layers.cuda import row_kernels
from vllm_omni.platforms import current_omni_platform


class Measurement(TypedDict):
    ms: list[float]
    extra_peak_bytes: int


def measure(call: Callable[[], torch.Tensor], repeats: int) -> Measurement:
    torch.accelerator.synchronize()
    torch.accelerator.reset_peak_memory_stats()
    baseline = torch.accelerator.memory_allocated()
    events = [
        (
            torch.Event(device="cuda", enable_timing=True),
            torch.Event(device="cuda", enable_timing=True),
        )
        for _ in range(repeats)
    ]
    for a, b in events:
        a.record()
        call()
        b.record()
    torch.accelerator.synchronize()
    return {
        "ms": [a.elapsed_time(b) for a, b in events],
        "extra_peak_bytes": torch.accelerator.max_memory_allocated() - baseline,
    }


def paired(
    name: str, base: Callable[[], torch.Tensor], patch: Callable[[], torch.Tensor], args: argparse.Namespace
) -> None:
    a, b = base(), patch()
    if not (a.shape == b.shape and a.dtype == b.dtype == torch.float32 and torch.isfinite(a).all()):
        raise AssertionError(name)
    if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
        raise AssertionError((name, "bit mismatch", (a - b).abs().max().item()))
    del a, b
    for _ in range(args.warmup):
        base()
        patch()
    paths = {"base": base, "patch": patch}
    results: dict[str, list[Measurement]] = {key: [] for key in paths}
    for i in range(args.rounds):
        for key in reversed(paths) if i % 2 else paths:
            results[key].append(measure(paths[key], args.iters))
    summary = {}
    for key, records in results.items():
        times = [t for row in records for t in row["ms"]]
        summary[key] = {
            "median_ms": statistics.median(times),
            "std_ms": statistics.pstdev(times),
            "extra_peak_mib": max(row["extra_peak_bytes"] for row in records) / 2**20,
            "rounds": records,
        }
    print(json.dumps({"case": name, "byte_equal": True, **summary}), flush=True)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Trusted modeling.py from the base revision",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.warmup < 0 or min(args.rounds, args.iters) < 1:
        parser.error("Use nonnegative warmup and positive rounds and iters.")
    spec = importlib.util.spec_from_file_location(f"{modeling.__package__}.baseline", args.baseline)
    if spec is None or spec.loader is None:
        parser.error("--baseline must be a local Python source file.")
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    assert current_omni_platform.is_cuda() and modeling.HAS_TRITON
    assert not modeling.execution_policy.deterministic()
    print(
        json.dumps(
            {
                "gpu": current_omni_platform.get_device_name(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "vllm": version("vllm"),
                "triton": version("triton"),
                "precision": torch.get_float32_matmul_precision(),
                "device_bytes": current_omni_platform.get_device_total_memory(),
                "settings": vars(args),
                "sha256": {
                    str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest()
                    for path in (args.baseline, modeling.__file__, row_kernels.__file__)
                },
            },
            default=str,
        )
    )
    torch.manual_seed(args.seed)
    before = base.Magi2PostAdapter(MAGI2_CONFIG).cuda().eval()
    after = modeling.Magi2PostAdapter(MAGI2_CONFIG).cuda().eval()
    after.load_state_dict(before.state_dict())
    width = MAGI2_CONFIG.virtual_width
    for rows in (431, 16384):
        x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
        paired(
            f"rms_{rows}",
            partial(base.rms_norm, x, None, [], 1e-6, torch.float32),
            partial(modeling._post_adapter_norm, x),
            args,
        )
        del x
    for res, seconds in (("720p", 2), ("540p", 4), ("720p", 10), ("720p", 30)):
        gen = MAGI2_GENERATION_CONFIG
        t, audio = gen.latent_lengths(seconds)
        w, h = MAGI2_SIZES_BY_RESOLUTION[res]["16:9"]
        video = t * (w // gen.video_vae_stride[2]) * (h // gen.video_vae_stride[1])
        total = video + audio + 128
        modality = torch.full((total,), modeling.TEXT, device="cuda", dtype=torch.long)
        modality[:video] = modeling.VIDEO
        modality[video : video + audio] = modeling.AUDIO
        ctx = modeling.ForwardContext(modality, total, [total])
        x = torch.randn(total, width, device="cuda", dtype=torch.bfloat16)
        paired(
            f"{res}_{seconds}s_v{video}_a{audio}_t128",
            partial(before, x, ctx),
            partial(after, x, ctx),
            args,
        )
        del x, ctx
    print(json.dumps({"complete": True}))


if __name__ == "__main__":
    main()

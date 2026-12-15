# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Compare MAGI-2 TurboVAE paths on one Ascend NPU with the same resident weights."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch
from vllm.triton_utils import HAS_TRITON

from vllm_omni.diffusion.models.magi2.turbo_vae import Magi2TurboVAEDecoder, _RMSNorm


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="MAGI-2 Preview model directory")
    parser.add_argument("--latent", type=Path, help="Optional trusted BF16 video latent saved before video decoding")
    parser.add_argument("--width", type=int, choices=[28, 56], default=56, help="Latent width")
    args = parser.parse_args()
    if not HAS_TRITON or not hasattr(torch, "npu") or not torch.npu.is_available():
        raise RuntimeError("This benchmark requires an Ascend NPU and Triton-Ascend")
    from vllm_omni.diffusion.models.magi2.layers.npu import turbo_vae_norm

    torch.npu.set_device(0)
    root = args.weights / "turbo_vae"
    model = (
        Magi2TurboVAEDecoder(
            root / "TurboV3-Wan22-TinyShallow_7_7.json", root / "checkpoint.ckpt", dtype=torch.bfloat16
        )
        .eval()
        .to("npu:0")
    )
    shape = (1, 48, 32, args.width * 4 // 7, args.width)
    if args.latent:
        z = torch.load(args.latent, map_location="cpu", weights_only=True)
    else:
        z = torch.randn(shape, generator=torch.Generator().manual_seed(42), dtype=torch.bfloat16)
    if z.shape != shape or z.dtype != torch.bfloat16:
        raise ValueError(f"Expected a BF16 latent with shape {shape}")
    z = z.to("npu:0")
    norms = [m for m in model.modules() if isinstance(m, _RMSNorm)]

    def decode(fused: bool) -> tuple[torch.Tensor, float, int]:
        for module in norms:
            module.use_triton = fused
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        start = time.perf_counter()
        output = model.decode(z, output_offload=True)
        torch.npu.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        return output, elapsed, torch.npu.max_memory_allocated()

    ref, _, _ = decode(False)
    kernel = turbo_vae_norm.rmsnorm_activation
    calls = 0

    def counted(x: torch.Tensor, eps: float, activation: torch.nn.Module | None) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return kernel(x, eps, activation)

    # Do not retain the inputs of all decoder layers for call counting.
    with patch.object(turbo_vae_norm, "rmsnorm_activation", new=counted):
        result, _, _ = decode(True)
    if calls == 0 or not torch.isfinite(result).all() or result.shape != ref.shape:
        raise RuntimeError("Fusion was not exercised or the result is invalid")
    rel = (ref.float() - result.float()).norm() / ref.float().norm().clamp_min(1e-12)
    delta = (
        result.float().mul(0.5).add(0.5).clamp_(0, 1).mul_(255).byte().float()
        - ref.float().mul(0.5).add(0.5).clamp_(0, 1).mul_(255).byte().float()
    )
    mse = delta.square().mean().item()
    print(
        json.dumps(
            {
                "input": "capture" if args.latent else "synthetic",
                "shape": shape,
                "fused_calls": calls,
                "relative_l2": rel.item(),
                "rgb_mae": delta.abs().mean().item(),
                "rgb_mse": mse,
                "rgb_psnr_db": 10 * math.log10(65025 / mse) if mse else None,
                "rgb_max": delta.abs().max().item(),
            }
        )
    )
    del ref, result, delta
    for fused in (False, True):
        decode(fused)
    times: dict[bool, list[float]] = {False: [], True: []}
    peaks: dict[bool, list[int]] = {False: [], True: []}
    for i in range(8):
        for fused in (True, False) if i % 2 else (False, True):
            out, elapsed, peak = decode(fused)
            times[fused].append(elapsed)
            peaks[fused].append(peak)
            del out
    for fused in (False, True):
        print(
            json.dumps(
                {
                    "fused": fused,
                    "ms": times[fused],
                    "median_ms": statistics.median(times[fused]),
                    "peak_allocated_bytes": max(peaks[fused]),
                }
            )
        )


if __name__ == "__main__":
    main()

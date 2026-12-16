# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replay one saved normalized Iris latent stream through matched decoders."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import time
from collections.abc import Sequence
from pathlib import Path

import torch

DEFAULT_AR_BLOCK_SIZE = 3


def parse_arrivals(spec: str) -> list[int]:
    """Parse a comma-separated list of positive latent arrival sizes."""
    parts = [part.strip() for part in spec.split(",") if part.strip()]
    if not parts:
        raise ValueError("Arrival sizes must be a comma-separated list of positive integers.")
    arrivals = [int(part) for part in parts]
    if any(size < 1 for size in arrivals):
        raise ValueError("Every arrival size must be positive.")
    return arrivals


def resolve_arrivals(
    total_latents: int,
    *,
    group_size: int,
    block_size: int = DEFAULT_AR_BLOCK_SIZE,
    arrivals: Sequence[int] | None = None,
    aligned_groups: bool = False,
) -> list[int]:
    """Resolve latent chunk arrival sizes matching live Iris serving by default.

    Iris serving prepends one source-frame latent to the opening AR block of
    ``block_size`` latents (default 3, matching ``ABotWorldCausalPipeline``),
    producing live arrivals of ``[block_size + 1, block_size, ...]`` whenever
    ``(T - 1) % block_size == 0`` (e.g., ``[4, 3]`` for ``T = 7``), independent
    of the checkpoint's internal attention ``group_size``. Passing
    ``aligned_groups=True`` splits strictly by ``group_size`` (e.g., ``[3, 3, 1]``).
    """
    if group_size < 1:
        raise ValueError("group_size must be positive.")
    if block_size < 1:
        raise ValueError("block_size must be positive.")
    if total_latents < 1:
        raise ValueError("total_latents must be positive.")
    if arrivals is not None:
        resolved = [int(size) for size in arrivals]
        if any(size < 1 for size in resolved):
            raise ValueError("Every arrival size must be positive.")
        if sum(resolved) != total_latents:
            raise ValueError(f"Arrival sizes {resolved} sum to {sum(resolved)}, expected {total_latents}.")
    elif aligned_groups:
        full, rem = divmod(total_latents, group_size)
        resolved = [group_size] * full + ([rem] if rem else [])
    elif total_latents >= block_size + 1 and (total_latents - 1) % block_size == 0:
        blocks = (total_latents - 1) // block_size
        resolved = [block_size + 1] + [block_size] * (blocks - 1)
    else:
        full, rem = divmod(total_latents, block_size)
        resolved = [block_size] * full + ([rem] if rem else [])
    if len(resolved) < 2:
        raise ValueError("Cross-chunk continuity requires latents spanning at least two arrivals.")
    return resolved


def internal_groups(arrivals: Sequence[int], group_size: int) -> list[int]:
    """Return the internal FantasyDecoder attention group sizes executed for each arrival."""
    groups: list[int] = []
    for size in arrivals:
        full, rem = divmod(size, group_size)
        groups.extend([group_size] * full)
        if rem:
            groups.append(rem)
    return groups


def make_wan_stats(
    mean_val: Sequence[float] | None,
    std_val: Sequence[float] | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Materialize Wan latent stats in the captured input dtype on device."""
    if mean_val is None or std_val is None:
        return None
    mean = torch.as_tensor(mean_val, device=device, dtype=dtype).view(1, -1, 1, 1, 1)
    std = torch.as_tensor(std_val, device=device, dtype=dtype).view(1, -1, 1, 1, 1)
    return mean, std


def prepare_wan_chunk(
    latents: torch.Tensor,
    stats: tuple[torch.Tensor, torch.Tensor] | None,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """Denormalize Wan latents in the captured dtype before casting, matching pipeline_abot_world."""
    if stats is not None:
        mean, std = stats
        latents = latents * std + mean
    return latents.to(dtype=target_dtype)


def load_decoder(name, args, dtype, device, latent_hw, *, latent_dtype=None):
    """Return a fresh-stream factory and its declared cache budget, when available."""
    if name == "upstream":
        from abot_world.iris.fantasydecoder import FantasyDecoder

        model = FantasyDecoder(args.fantasy_checkpoint).eval().to(device=device, dtype=dtype)

        def start():
            model.reset_streaming_state()

            def decode(z):
                return model.decode_to_pixel(z.to(dtype=dtype).transpose(1, 2), use_cache=True).transpose(1, 2)

            return decode, None, model.reset_streaming_state

        return start, None

    if name == "wan":
        from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import OmniAutoencoderKLWan
        from vllm_omni.diffusion.distributed.autoencoders.wan_streaming_decode import WanStreamingDecoder

        weights = torch.load(args.wan_checkpoint, map_location="cpu", weights_only=True)
        vae = OmniAutoencoderKLWan.from_wan22_state_dict(weights.get("state_dict", weights)).eval().to(device, dtype)
        stats_dtype = dtype if latent_dtype is None else latent_dtype
        stats = make_wan_stats(
            vae.config.latents_mean,
            vae.config.latents_std,
            device=device,
            dtype=stats_dtype,
        )
        decoder = WanStreamingDecoder(vae)

        def start():
            state = decoder.new_decode_state("benchmark")
            return (lambda z: decoder.decode_chunk(prepare_wan_chunk(z, stats, dtype), state)), state, state.release

        return start, None

    from vllm_omni.diffusion.models.abot_world.fantasydecoder import FantasyStreamingDecoder

    decoder = FantasyStreamingDecoder(args.fantasy_checkpoint, dtype).eval().to(device)

    def start():
        state = decoder.new_decode_state("benchmark")
        return (lambda z: decoder.decode_chunk(z.to(dtype=dtype), state)), state, state.release

    return start, decoder.persistent_state_bytes(*latent_hw, dtype)


def measure(start, chunks, repeats):
    """Measure warm decode with weights and input resident, including them in allocator peaks."""
    decode, state, release = start()
    state_bytes = []
    reference = []
    for i, z in enumerate(chunks):
        pixels = decode(z)
        expected = (1, 3, z.shape[2] * 4 - (3 if i == 0 else 0), z.shape[3] * 16, z.shape[4] * 16)
        if pixels.shape != expected or pixels.device != z.device:
            raise ValueError(f"Arrival {i}: expected {expected} on {z.device}, got {pixels.shape} on {pixels.device}")
        pixels = pixels.cpu().float()
        if not torch.isfinite(pixels).all() or pixels.abs().max() > 1:
            raise ValueError(f"Invalid RGB values in arrival {i}")
        reference.append(pixels)
        if state is not None:
            state_bytes.append(state.nbytes())
    release()
    del decode, state, release
    torch.accelerator.reset_peak_memory_stats()

    durations = []
    for _ in range(repeats):
        decode, state, release = start()
        torch.accelerator.synchronize()
        begin = time.perf_counter()
        for z in chunks:
            decode(z)
        torch.accelerator.synchronize()
        durations.append(time.perf_counter() - begin)
        release()
        del decode, state, release
    frames = sum(group.shape[2] for group in reference)
    return reference, {
        "frames": frames,
        "frames_by_arrival": [group.shape[2] for group in reference],
        "seconds": durations,
        "fps": frames / statistics.median(durations),
        "peak_allocated_bytes": torch.accelerator.max_memory_allocated(),
        "peak_reserved_bytes": torch.accelerator.max_memory_reserved(),
        "session_cache_bytes_by_group": state_bytes or None,
    }


def errors(delta, peak):
    mse = delta.square().mean().item()
    return {
        "mae": delta.abs().mean().item(),
        "max_abs": delta.abs().max().item(),
        "mse": mse,
        "psnr_db": 10 * math.log10(peak**2 / mse) if mse else "inf",
    }


def compare(candidate, reference):
    """Compare RGB errors per frame and changes across chunk boundaries."""
    frames, boundaries = [], []
    previous = None
    for group, (ours, theirs) in enumerate(zip(candidate, reference, strict=True)):
        if ours.shape != theirs.shape:
            raise ValueError(f"RGB shape mismatch in group {group}")
        for i in range(ours.shape[2]):
            delta = ours[:, :, i] - theirs[:, :, i]
            if i == 0 and previous is not None:
                boundaries.append({"first_frame": len(frames), "temporal_delta": errors(delta - previous, 4)})
            frames.append(errors(delta, 2))
            previous = delta
    return {"frames": frames, "boundaries": boundaries}


@torch.inference_mode()
def run(args):
    from vllm_omni.platforms import current_omni_platform

    z = torch.load(args.latents, map_location="cpu", weights_only=True)
    if not isinstance(z, torch.Tensor) or z.ndim != 5 or z.shape[:2] != (1, 48) or min(z.shape) < 1:
        raise ValueError("Expected one normalized NCTHW tensor [1,48,T,H,W]")
    if not z.is_floating_point() or not torch.isfinite(z).all():
        raise ValueError("Latents must be finite floating-point values")
    config = torch.load(args.fantasy_checkpoint, map_location="cpu", mmap=True, weights_only=True)["config"]
    group_size = int(config.get("training", {}).get("latent_chunk_size", 1))
    if group_size < 1:
        raise ValueError("Invalid latent_chunk_size in checkpoint")
    explicit_arrivals = parse_arrivals(args.arrivals) if getattr(args, "arrivals", None) else None
    block_size = int(getattr(args, "block_size", DEFAULT_AR_BLOCK_SIZE))
    arrivals = resolve_arrivals(
        z.shape[2],
        group_size=group_size,
        block_size=block_size,
        arrivals=explicit_arrivals,
        aligned_groups=bool(getattr(args, "aligned_groups", False)),
    )
    dtype = getattr(torch, args.dtype)
    device = torch.accelerator.current_accelerator(check_available=True)
    if device is None:
        raise RuntimeError("Decoder replay requires an accelerator.")
    # Retain captured latent dtype on device so Wan denormalization matches pipeline_abot_world.
    chunks = z.to(device=device).split(arrivals, dim=2)
    report = {
        "dtype": args.dtype,
        "latent_dtype": str(z.dtype).removeprefix("torch."),
        "gpu": current_omni_platform.get_device_name(torch.accelerator.current_device_index()),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "latent_shape": list(z.shape),
        "arrival_sizes": arrivals,
        "latent_groups": internal_groups(arrivals, group_size),
        "inputs": {},
        "timing": {},
        "quality": {},
    }
    for key in ("latents", "fantasy_checkpoint", "wan_checkpoint"):
        path = getattr(args, key)
        with path.open("rb") as fp:
            report["inputs"][key] = {"path": str(path), "sha256": hashlib.file_digest(fp, "sha256").hexdigest()}

    outputs = {}
    for name in ["fantasy", "wan", "upstream"] if args.upstream else ["fantasy", "wan"]:
        start, budget = load_decoder(name, args, dtype, device, z.shape[-2:], latent_dtype=z.dtype)
        outputs[name], timing = measure(start, chunks, args.repeats)
        timing["declared_session_cache_bytes"] = budget
        del start
        gc.collect()
        torch.accelerator.empty_cache()
        report["timing"][name] = timing
        if name != "fantasy":
            report["quality"][f"fantasy_vs_{name}"] = compare(outputs["fantasy"], outputs.pop(name))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latents", type=Path, required=True)
    parser.add_argument("--fantasy-checkpoint", type=Path, required=True)
    parser.add_argument("--wan-checkpoint", type=Path, required=True)
    parser.add_argument("--upstream", action="store_true", help="Also replay the pinned upstream FantasyDecoder")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--block-size",
        type=int,
        default=DEFAULT_AR_BLOCK_SIZE,
        help="Serving AR block size in latent frames for default live Iris arrivals (default: 3).",
    )
    arrival_group = parser.add_mutually_exclusive_group()
    arrival_group.add_argument(
        "--arrivals",
        type=str,
        default=None,
        help="Comma-separated latent arrival sizes (e.g. '4,3' or '3,3,1'); defaults to live Iris arrivals.",
    )
    arrival_group.add_argument(
        "--aligned-groups",
        action="store_true",
        help="Split strictly by checkpoint latent_chunk_size instead of live Iris arrival boundaries.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.block_size < 1:
        parser.error("--block-size must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = run(args)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

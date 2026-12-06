# SPDX-License-Identifier: Apache-2.0
"""Replay one saved normalized Iris latent stream through matched decoders."""

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch


def load_decoder(name, args, dtype):
    """Return a factory for starting a fresh stream on the resident decoder."""
    if name == "upstream":
        from abot_world.iris.fantasydecoder import FantasyDecoder

        model = FantasyDecoder(args.fantasy_checkpoint).eval().to(device="cuda", dtype=dtype)

        def start():
            model.reset_streaming_state()

            def decode(z):
                pixels = model.decode_to_pixel(z.transpose(1, 2), use_cache=True, return_in_cpu=False)
                return pixels.transpose(1, 2)

            return decode

        return start

    if name == "wan":
        from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import OmniAutoencoderKLWan
        from vllm_omni.experimental.ar_diffusion.streaming_decode import WanStreamingDecoder

        weights = torch.load(args.wan_checkpoint, map_location="cpu", weights_only=True)
        vae = OmniAutoencoderKLWan.from_wan22_state_dict(weights.get("state_dict", weights)).eval().to("cuda", dtype)
        mean, std = [
            torch.tensor(stat, device="cuda", dtype=dtype).view(1, 48, 1, 1, 1)
            for stat in (vae.config.latents_mean, vae.config.latents_std)
        ]
        decoder = WanStreamingDecoder(vae)

        def start():
            state = decoder.new_decode_state("benchmark")
            return lambda z: decoder.decode_chunk(z * std + mean, state)

        return start

    from vllm_omni.diffusion.models.abot_world.fantasydecoder import FantasyStreamingDecoder

    decoder = FantasyStreamingDecoder(args.fantasy_checkpoint, dtype).eval().to("cuda")

    def start():
        state = decoder.new_decode_state("benchmark")
        return lambda z: decoder.decode_chunk(z, state)

    return start


def measure(start, chunks, repeats):
    # Use the warmup to collect comparison frames. Measured calls keep outputs on device.
    decode = start()
    reference = []
    for i, z in enumerate(chunks):
        pixels = decode(z)
        expected = (1, 3, z.shape[2] * 4 - (3 if i == 0 else 0), z.shape[3] * 16, z.shape[4] * 16)
        if pixels.shape != expected or pixels.device != z.device:
            raise ValueError(f"Group {i}: expected {expected} on {z.device}, got {pixels.shape} on {pixels.device}")
        pixels = pixels.cpu().float()
        if not torch.isfinite(pixels).all() or pixels.abs().max() > 1:
            raise ValueError(f"Invalid RGB values in group {i}")
        reference.append(pixels)
    del decode

    durations = []
    for _ in range(repeats):
        decode = start()
        torch.accelerator.synchronize()
        begin = time.perf_counter()
        for z in chunks:
            decode(z)
        torch.accelerator.synchronize()
        durations.append(time.perf_counter() - begin)
        del decode
    frames = sum(group.shape[2] for group in reference)
    return reference, {"frames": frames, "seconds": durations, "fps": frames / statistics.median(durations)}


def errors(delta, peak):
    mse = delta.square().mean().item()
    return {
        "mae": delta.abs().mean().item(),
        "max_abs": delta.abs().max().item(),
        "mse": mse,
        "psnr_db": 10 * math.log10(peak**2 / mse) if mse else "inf",
    }


def compare(candidate, reference):
    frames, boundaries = [], []
    previous = None
    for group, (ours, theirs) in enumerate(zip(candidate, reference, strict=True)):
        if ours.shape != theirs.shape:
            raise ValueError(f"RGB shape mismatch in group {group}")
        for i in range(ours.shape[2]):
            delta = ours[:, :, i] - theirs[:, :, i]
            if i == 0 and previous is not None:
                # Difference between the two decoders' RGB changes across the seam.
                boundaries.append({"first_frame": len(frames), "temporal_delta": errors(delta - previous, 4)})
            frames.append(errors(delta, 2))
            previous = delta
    return {"frames": frames, "boundaries": boundaries}


@torch.inference_mode()
def run(args):
    z = torch.load(args.latents, map_location="cpu", weights_only=True)
    if not isinstance(z, torch.Tensor) or z.ndim != 5 or z.shape[:2] != (1, 48) or min(z.shape) < 1:
        raise ValueError("Expected one normalized NCTHW tensor [1,48,T,H,W]")
    if not z.is_floating_point() or not torch.isfinite(z).all():
        raise ValueError("Latents must be finite floating-point values")
    config = torch.load(args.fantasy_checkpoint, map_location="cpu", mmap=True, weights_only=True)["config"]
    group_size = int(config.get("training", {}).get("latent_chunk_size", 1))
    if group_size < 1:
        raise ValueError("Invalid latent_chunk_size in checkpoint")
    if z.shape[2] <= group_size:
        raise ValueError("Cross-chunk continuity requires latents spanning at least two decoder groups.")
    dtype = getattr(torch, args.dtype)
    chunks = z.to("cuda", dtype).split(group_size, dim=2)
    names = ["fantasy", "wan"]
    if args.upstream:
        names.append("upstream")
    report = {
        "dtype": args.dtype,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "latent_shape": list(z.shape),
        "latent_groups": [chunk.shape[2] for chunk in chunks],
        "inputs": {},
        "timing": {},
        "quality": {},
    }
    for key in ("latents", "fantasy_checkpoint", "wan_checkpoint"):
        path = getattr(args, key)
        with path.open("rb") as fp:
            report["inputs"][key] = {"path": str(path), "sha256": hashlib.file_digest(fp, "sha256").hexdigest()}

    fantasy = None
    for name in names:
        groups, timing = measure(load_decoder(name, args, dtype), chunks, args.repeats)
        report["timing"][name] = timing
        if name == "fantasy":
            fantasy = groups
        else:
            report["quality"][f"fantasy_vs_{name}"] = compare(fantasy, groups)
        del groups
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latents", type=Path, required=True)
    parser.add_argument("--fantasy-checkpoint", type=Path, required=True)
    parser.add_argument("--wan-checkpoint", type=Path, required=True)
    parser.add_argument("--upstream", action="store_true", help="Also compare to ABot-World on PYTHONPATH")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    report = run(args)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

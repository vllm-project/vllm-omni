# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compute reference outputs with the original ``kandinsky_image_sr`` pipeline.

Usage::

    python -m tests.e2e.accuracy.kandinsky_image_sr.run_reference --out NEW_DIR [--model-dir DIR] [--poster PNG]

Every parity case of ``cases.CASES`` runs. The reference runs eagerly in BF16 on CUDA with native SDPA attention and one tile per transformer call, without
PyTorch's cuDNN SDPA backend: vLLM's CUDA platform disables it at import, so the parity reference uses the kernels
vLLM-Omni can use. Every case also runs with cuDNN SDPA allowed, as plain diffusers runs by default;
the PSNR between the two outputs goes to the manifest as ``cudnn_sdpa_spread``, the model's own sensitivity to its
attention kernel. Every file is created exclusively: an existing ``--out`` is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from io import BytesIO
from pathlib import Path

import diffusers
import kandinsky_image_sr
import torch
from kandinsky_image_sr import KandinskyImageSRPipeline
from PIL import Image
from safetensors.torch import save

from tests.e2e.accuracy.kandinsky_image_sr.cases import (
    CASES,
    ParityCase,
    build_inputs,
    max_level_diff,
    psnr,
    quantize,
)

PNG_MAX_PIXELS = 2048 * 2048


def _parse_args() -> argparse.Namespace:
    """Parse the command line; model and poster default to the task environment variables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, default=os.environ.get("KANDINSKY_IMAGE_SR_MODEL_DIR") or None)
    parser.add_argument("--poster", type=Path, default=os.environ.get("KANDINSKY_IMAGE_SR_POSTER") or None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_dir is None or args.poster is None:
        parser.error("--model-dir and --poster are required when the environment does not provide them")
    return args


def _write_new(path: Path, data: bytes) -> str:
    """Write ``data`` to a file that must not exist yet and return its SHA-256."""
    with open(path, "xb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def _png_bytes(image: Image.Image) -> bytes:
    """Encode an image as PNG in memory."""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _to_png(tensor: torch.Tensor) -> bytes:
    """Truncate a ``(1, 3, H, W)`` float image to 8 bits and encode it as PNG."""
    return _png_bytes(Image.fromarray(quantize(tensor[0]).permute(1, 2, 0).numpy()))


def _timed(run: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, float]:
    """Run one pipeline call between device synchronizations and return its output and wall time."""
    torch.accelerator.synchronize()
    start = time.perf_counter()
    output = run()
    torch.accelerator.synchronize()
    return output.float().contiguous(), time.perf_counter() - start


@contextmanager
def _cudnn_sdpa(enabled: bool) -> Iterator[None]:
    """Allow or forbid PyTorch's cuDNN SDPA backend inside the block."""
    previous = torch.backends.cuda.cudnn_sdp_enabled()
    torch.backends.cuda.enable_cudnn_sdp(enabled)
    try:
        yield
    finally:
        torch.backends.cuda.enable_cudnn_sdp(previous)


def _spread(candidate: torch.Tensor, reference: torch.Tensor) -> dict[str, float | int]:
    """PSNR and largest 8-bit level difference, compared as in ``test_reference_parity``: as floats up to
    2048x2048, as truncated 8-bit images above."""
    level = max_level_diff(candidate, reference)
    _, _, height, width = reference.shape
    if height * width > PNG_MAX_PIXELS:
        candidate, reference = quantize(candidate).float() / 255.0, quantize(reference).float() / 255.0
    return {"psnr": round(psnr(candidate, reference), 3), "max_level_diff": level}


def _upscale(pipe: KandinskyImageSRPipeline, image: Image.Image, case: ParityCase) -> torch.Tensor:
    """Run one parity case with one tile per transformer call."""
    return pipe(
        image,
        upscale_factor=case.upscale_factor,
        creativity=case.creativity,
        one_step_t=case.one_step_t,
        tile_batch_size=1,
        output_type="pt",
    ).images


def _run_cases(pipe: KandinskyImageSRPipeline, args: argparse.Namespace, manifest: dict[str, object]) -> None:
    """Write the parity inputs, then a float tensor (and a PNG up to 2048x2048) for every case."""
    inputs_dir = args.out / "inputs"
    inputs_dir.mkdir()
    for name, image in build_inputs(args.poster).items():
        _write_new(inputs_dir / f"{name}.png", _png_bytes(image))
    for case in CASES:
        with Image.open(inputs_dir / f"{case.input_name}.png") as opened:
            image = opened.convert("RGB")
        run = partial(_upscale, pipe, image, case)
        tensor, seconds = _timed(run)
        with _cudnn_sdpa(True):
            as_shipped, _ = _timed(run)
        spread = _spread(as_shipped, tensor)
        del as_shipped
        digest = _write_new(args.out / f"{case.case_id}.safetensors", save({"image": tensor}))
        _, _, height, width = tensor.shape
        if height * width <= PNG_MAX_PIXELS:
            _write_new(args.out / f"{case.case_id}.png", _to_png(tensor))
        manifest[case.case_id] = {
            "sha256": digest,
            "seconds": round(seconds, 4),
            "shape": list(tensor.shape),
            "cudnn_sdpa_spread": spread,
        }
        print(f"{case.case_id}: {tuple(tensor.shape)} {seconds:.3f}s, cuDNN SDPA spread {spread}", flush=True)


def main() -> int:
    """Generate the requested reference outputs and the manifest."""
    args = _parse_args()
    if args.out.exists():
        print(f"refusing to write into existing {args.out}", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    pipe = KandinskyImageSRPipeline.from_pretrained(str(args.model_dir), torch_dtype=torch.bfloat16).to("cuda")
    sdpa = torch.backends.cuda
    manifest: dict[str, object] = {
        "versions": {
            "torch": torch.__version__,
            "diffusers": diffusers.__version__,
            "kandinsky_image_sr": kandinsky_image_sr.__version__,
            "snapshot": args.model_dir.resolve().name,
        },
        "attention": {
            "cudnn_sdpa": sdpa.cudnn_sdp_enabled(),
            "flash_sdpa": sdpa.flash_sdp_enabled(),
            "mem_efficient_sdpa": sdpa.mem_efficient_sdp_enabled(),
            "math_sdpa": sdpa.math_sdp_enabled(),
            "vllm_imported": "vllm" in sys.modules,
        },
    }
    _run_cases(pipe, args, manifest)
    _write_new(args.out / "manifest.json", json.dumps(manifest, indent=2).encode())
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

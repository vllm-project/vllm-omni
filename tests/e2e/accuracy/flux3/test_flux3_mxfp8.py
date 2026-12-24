# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare online MXFP8 FLUX.3 with a fresh BF16 run on RTX 5090."""

import math
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from PIL import Image
from vllm.platforms import current_platform

from tests.e2e.accuracy.helpers import assert_similarity_metrics, compute_image_ssim_psnr, write_json_artifact
from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.full_model, pytest.mark.diffusion]

MODEL = "black-forest-labs/flux-3-image-klein"


@hardware_test(res={"cuda": "RTX5090"}, num_cards=1)
def test_flux3_online_mxfp8_matches_bf16(accuracy_artifact_root: Path):
    """Generate calibration artifacts; no quality gate is active without supplied bounds."""
    if not current_platform.is_cuda() or "RTX 5090" not in current_platform.get_device_name():
        pytest.skip("RTX 5090 calibration device required")
    model = os.environ.get("FLUX3_MODEL", MODEL)
    output_dir = accuracy_artifact_root / "flux3_mxfp8" / uuid4().hex
    output_dir.mkdir(parents=True)
    runner = Path(__file__).with_name("generate.py")
    for mode in ("bf16", "mxfp8"):
        command = [sys.executable, str(runner), "--model", model, "--output", str(output_dir / f"{mode}.png")]
        if mode == "mxfp8":
            command.append("--quantized")
        with (output_dir / f"{mode}.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
    with Image.open(output_dir / "bf16.png") as baseline, Image.open(output_dir / "mxfp8.png") as quantized:
        assert baseline.mode == quantized.mode == "RGB"
        assert baseline.size == quantized.size == (512, 512)
        ssim, psnr = compute_image_ssim_psnr(prediction=quantized, reference=baseline, compare_mode="RGB")
    thresholds = {"ssim": os.environ.get("FLUX3_MXFP8_MIN_SSIM"), "psnr": os.environ.get("FLUX3_MXFP8_MIN_PSNR")}
    write_json_artifact(
        output_dir / "metrics.json",
        {
            "model": model,
            "device": current_platform.get_device_name(),
            "seed": 42,
            "steps": 16,
            "size": [512, 512],
            "ssim": ssim,
            "psnr": psnr if psnr != float("inf") else "inf",
            "thresholds": thresholds,
        },
    )
    if all(value is None for value in thresholds.values()):
        pytest.skip(f"Calibration complete; thresholds not selected. Artifacts: {output_dir}")
    if any(value is None for value in thresholds.values()):
        raise ValueError("Both SSIM and PSNR bounds must be supplied together")
    ssim_bound, psnr_bound = thresholds["ssim"], thresholds["psnr"]
    assert ssim_bound is not None and psnr_bound is not None
    min_ssim = float(ssim_bound)
    min_psnr = float(psnr_bound)
    if not (math.isfinite(min_ssim) and 0 <= min_ssim <= 1 and math.isfinite(min_psnr) and min_psnr >= 0):
        raise ValueError("Invalid SSIM or PSNR bounds")
    assert_similarity_metrics(
        model_name=f"FLUX.3 MXFP8 ({output_dir})",
        ssim_score=ssim,
        psnr_score=psnr,
        ssim_threshold=min_ssim,
        psnr_threshold=min_psnr,
    )

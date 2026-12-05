# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Parity of vLLM-Omni with the reference ``kandinsky_image_sr`` outputs of ``run_reference`` on every case.

Environment:
    KANDINSKY_IMAGE_SR_MODEL_DIR: local snapshot of the checkpoint.
    KANDINSKY_IMAGE_SR_REFERENCE_DIR: output folder of ``run_reference`` (cases mode).
    KANDINSKY_IMAGE_SR_PARITY_PROFILE: one of ``cases.PROFILES`` (default ``eager_sdpa``).
    KANDINSKY_IMAGE_SR_PARITY_OUT: new folder for ``metrics.json`` and candidate PNG files up to 2048x2048.

Outputs up to 2048x2048 are compared as float tensors; larger ones as truncated 8-bit images. Every output must have
the requested type, shape and dtype and finite values (``cases.compare_output``). The reference must come without
cuDNN SDPA (``run_reference`` records it in the manifest); the per-case threshold is ``cases.parity_threshold``:
identical values for ``eager_sdpa``, the reference's own kernel spread for compiled profiles. Each case's failure
reason, if any, goes to ``metrics.json`` (``cases.case_failure``).
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from tests.e2e.accuracy.kandinsky_image_sr.cases import (
    CASES,
    PROFILES,
    case_failure,
    compare_output,
    parity_threshold,
    quantize,
)
from tests.helpers.mark import hardware_test
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.local_model, pytest.mark.diffusion]

PNG_MAX_PIXELS = 2048 * 2048


def _write_png(path: Path, pixels: np.ndarray) -> None:
    with open(path, "xb") as handle:
        Image.fromarray(pixels).save(handle, format="PNG")


def _compare(result, expected: torch.Tensor, png_path: Path) -> dict[str, object]:
    """Check and measure one candidate against its reference; save the candidate PNG when it is a valid float."""
    _, _, height, width = expected.shape
    as_uint8 = height * width > PNG_MAX_PIXELS
    entry = compare_output(result, expected, as_uint8=as_uint8)
    if "error" not in entry and not as_uint8:
        _write_png(png_path, quantize(result[0].cpu()).permute(1, 2, 0).numpy())
    return entry


def _run_profile(cards: int) -> None:
    model_dir = os.environ.get("KANDINSKY_IMAGE_SR_MODEL_DIR", "")
    reference_dir = os.environ.get("KANDINSKY_IMAGE_SR_REFERENCE_DIR", "")
    out_dir = os.environ.get("KANDINSKY_IMAGE_SR_PARITY_OUT", "")
    profile = os.environ.get("KANDINSKY_IMAGE_SR_PARITY_PROFILE", "eager_sdpa")
    if not (model_dir and reference_dir and out_dir):
        pytest.skip("set KANDINSKY_IMAGE_SR_MODEL_DIR, _REFERENCE_DIR and _PARITY_OUT")
    assert profile in PROFILES, f"unknown profile {profile!r}"
    if (2 if profile == "tp2" else 1) != cards:
        pytest.skip(f"profile {profile} runs in the other test")
    reference = Path(reference_dir)
    manifest = json.loads((reference / "manifest.json").read_text())
    assert manifest.get("attention", {}).get("cudnn_sdpa") is False, (
        f"{reference} was computed with cuDNN SDPA, which vLLM disables; regenerate it with run_reference"
    )
    out = Path(out_dir)
    out.mkdir(parents=True)
    metrics: dict[str, dict[str, object]] = {}
    omni = Omni(model=model_dir, **PROFILES[profile])
    try:
        for case in CASES:
            with Image.open(reference / "inputs" / f"{case.input_name}.png") as opened:
                image = opened.convert("RGB")
            expected = load_file(reference / f"{case.case_id}.safetensors")["image"]
            _, _, height, width = expected.shape
            output_type = "pt" if height * width <= PNG_MAX_PIXELS else "pil"
            params = OmniDiffusionSamplingParams(output_type=output_type, extra_args=case.extra_args())
            result = omni.generate({"prompt": "", "multi_modal_data": {"image": image}}, params)[0].images[0]
            threshold = parity_threshold(profile, manifest[case.case_id])
            entry = _compare(result, expected, out / f"{case.case_id}.png")
            failure = case_failure(entry, threshold)
            psnr_value = entry.get("psnr")
            if isinstance(psnr_value, float):
                entry["psnr"] = round(psnr_value, 3)
            metrics[case.case_id] = {
                **entry,
                "threshold": None if threshold is None else round(threshold, 3),
                "failure": failure,
            }
            print(f"{profile} {case.case_id}: {metrics[case.case_id]}", flush=True)
    finally:
        omni.close()
    with open(out / "metrics.json", "x") as handle:
        json.dump({"profile": profile, "cases": metrics}, handle, indent=2)
    failures = {case_id: entry["failure"] for case_id, entry in metrics.items() if entry["failure"] is not None}
    assert not failures, f"{profile}: {len(failures)} of {len(metrics)} cases fail: {failures}"


@hardware_test(res={"cuda": "H100"}, num_cards=1)
def test_matches_reference():
    _run_profile(1)


@hardware_test(res={"cuda": "H100"}, num_cards=2)
def test_matches_reference_tp2():
    _run_profile(2)

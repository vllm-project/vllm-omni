# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Calibrate P-Image-OSS text-to-image similarity against the pinned Diffusers pipeline.

Covers prompt encoding, the connector, the 8-step packed DiT sampling and the
tiled VAE decode. Image editing is not supported yet, so it is not covered.

Run from the repository root in the serving environment:
    source tests/e2e/accuracy/p_image_oss/setup_reference.sh
    pytest -sv tests/e2e/accuracy/p_image_oss/test_diffusers_similarity.py --run-level full_model
"""

import base64
import io
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest
from huggingface_hub import constants
from PIL import Image

from tests.e2e.accuracy.helpers import (
    SimilarityThresholds,
    assert_similarity_metrics,
    baseline_from_similarity_thresholds,
    compute_image_ssim_psnr,
    resolve_similarity_thresholds,
    write_accuracy_result,
    write_json_artifact,
)
from tests.helpers.client import OnlineOmniClient
from tests.helpers.mark import hardware_marks
from tests.helpers.runtime import OmniServer
from vllm_omni.transformers_utils.repo_utils import hf_api

pytestmark = [pytest.mark.full_model, pytest.mark.diffusion]

MODEL_ID = "PrunaAI/P-Image-OSS"
REVISION = "e6030847022639fea1ca0a52cf7f945ba5ae8d07"
CASE = {
    "size": "1024x1024",
    "seed": 42,
    "prompt": 'Documentary photograph of a bakery storefront at dawn, a chalkboard sign reading "OPEN", Kodak Portra 400',
}
REFERENCE_PREFLIGHT_TIMEOUT_S = 180
REFERENCE_GENERATION_TIMEOUT_S = 1200
OMNI_INIT_TIMEOUT_S = 600
OMNI_STARTUP_TIMEOUT_S = 900
IMAGE_REQUEST_TIMEOUT_S = 300


@pytest.mark.parametrize("profile", [pytest.param("tp1", marks=hardware_marks(res={"cuda": "H100"}, num_cards=1))])
def test_diffusers_similarity(accuracy_artifact_root, profile):
    calibration = os.environ.get("P_IMAGE_CALIBRATE", "1")
    assert calibration in {"0", "1"}, "P_IMAGE_CALIBRATE must be 0 or 1"
    policy = json.loads(Path(__file__).with_name("thresholds.json").read_text(encoding="utf-8"))
    table = None
    if calibration == "0":
        assert policy["status"] == "selected", "Select bounds in thresholds.json before setting P_IMAGE_CALIBRATE=0"
        table = {name: SimilarityThresholds(**row) for name, row in policy["t2i"].items()}
    python = os.environ.get("P_IMAGE_REFERENCE_PYTHON")
    assert python and Path(python).is_file(), "Source setup_reference.sh first"

    model = hf_api().snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=[
            "modular_model_index.json",
            "scheduler/*",
            "audio_scheduler/*",
            "text_encoder/*",
            "text_connector/*",
            "tokenizer/*",
            "processor/*",
            "transformer/*",
            "vae/*",
        ],
        local_files_only=constants.HF_HUB_OFFLINE,
    )
    assert Path(model).name == REVISION, model
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    artifact_dir = Path(os.environ.get("P_IMAGE_ARTIFACT_DIR", accuracy_artifact_root / "p_image_oss"))
    output = (artifact_dir / run_id).resolve()
    output.mkdir(parents=True)

    request_file = output / "request.json"
    write_json_artifact(request_file, {"model": model, "revision": REVISION, "case": CASE})
    command = [python, str(Path(__file__).with_name("run_reference.py")), str(request_file)]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    for preflight in (True, False):
        with (output / ("reference-preflight.log" if preflight else "reference.log")).open("w") as log:
            subprocess.run(
                [*command, *(["--preflight"] if preflight else [])],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=REFERENCE_PREFLIGHT_TIMEOUT_S if preflight else REFERENCE_GENERATION_TIMEOUT_S,
            )

    request = {
        **CASE,
        "generator_device": "cpu",
        "response_format": "b64_json",
        "output_format": "png",
    }
    args = ["--num-gpus", "1", "--init-timeout", str(OMNI_INIT_TIMEOUT_S)]
    with OmniServer(model, args, startup_timeout=OMNI_STARTUP_TIMEOUT_S) as server:
        client = OnlineOmniClient(host=server.host, port=server.port)
        response = client.send_images_generations_http_request({"json": request, "timeout": IMAGE_REQUEST_TIMEOUT_S})[0]
    payload = response.json_body
    assert isinstance(payload, dict), response.error_message
    images = payload["data"]
    assert len(images) == 1
    with Image.open(io.BytesIO(base64.b64decode(images[0]["b64_json"], validate=True))) as image:
        assert image.format == "PNG" and f"{image.width}x{image.height}" == CASE["size"]
        rgb = image.convert("RGB")
        assert any(low != high for low, high in rgb.getextrema())
        rgb.save(output / "native-t2i.png")

    with Image.open(output / "native-t2i.png") as prediction, Image.open(output / "diffusers-t2i.png") as baseline:
        ssim, psnr = compute_image_ssim_psnr(prediction=prediction, reference=baseline)
    write_json_artifact(output / "metrics.json", {"ssim": ssim, "psnr_db": "inf" if psnr == math.inf else psnr})
    write_accuracy_result(
        model_id=MODEL_ID,
        dataset="image_similarity_t2i",
        metrics={"ssim": ssim, "psnr": psnr},
        baseline=baseline_from_similarity_thresholds(table) if table else None,
        result_dir=output,
        extra={
            "profile": profile,
            "size": CASE["size"],
            "seed": CASE["seed"],
            "revision": REVISION,
            "calibration_only": calibration == "1",
            "threshold_status": policy["status"],
        },
    )
    if calibration == "1":
        pytest.skip(f"Diffusers calibration collected at {output}; accuracy thresholds were not enforced.")

    floors = resolve_similarity_thresholds(table)
    assert_similarity_metrics(
        model_name=f"P-Image-OSS {profile} t2i",
        ssim_score=ssim,
        psnr_score=psnr,
        ssim_threshold=floors.ssim,
        psnr_threshold=floors.psnr,
    )

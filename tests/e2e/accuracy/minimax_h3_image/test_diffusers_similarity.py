# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Calibrate H3-Image output similarity against the official Diffusers pipeline."""

import base64
import io
import json
import math
import os
import shutil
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
from vllm_omni.platforms import current_omni_platform
from vllm_omni.transformers_utils.repo_utils import hf_api

pytestmark = [pytest.mark.full_model, pytest.mark.diffusion]

MODEL_ID = "MiniMaxAI/MiniMax-H3-Image"
CASES = {
    "t2i": {
        "size": "1024x1024",
        "extra_params": {"min_generation_area": 1024 * 1024},
        "seed": 42,
        "prompt": "Documentary photograph of a lighthouse keeper on a cliff at dawn, Kodak Portra 400",
    },
    "edit": {"size": "2048x2048", "seed": 1234},
}
# The configured timeouts budget 39 minutes on CUDA and 62 on NPU, leaving time
# for environment setup, snapshot resolution, and artifact handling.
REFERENCE_PREFLIGHT_TIMEOUT_S = 180
REFERENCE_GENERATION_TIMEOUT_S = 1200
NPU_REFERENCE_GENERATION_TIMEOUT_S = 2100
OMNI_INIT_TIMEOUT_S = 480
OMNI_STARTUP_TIMEOUT_S = 600
NPU_OMNI_INIT_TIMEOUT_S = 1200
NPU_OMNI_STARTUP_TIMEOUT_S = 1260
IMAGE_REQUEST_TIMEOUT_S = 180

PROFILE_CASES = [
    pytest.param(
        "default-dlo",
        ["--num-gpus", "1"],
        id="default-dlo",
        marks=hardware_marks(res={"cuda": "H100", "rocm": "MI325", "npu": "A3"}, num_cards=1),
    ),
    pytest.param(
        "cuda-tp1-nightly",
        [
            "--num-gpus",
            "1",
            "--enable-distributed-layerwise-offload",
            "--dlo-no-use-allgather",
            "--cache-config",
            '{"minimax_h3_adaln_cache":true}',
            "--additional-config",
            (
                '{"minimax_h3_vae_decode_tile_batch_size":128,'
                '"minimax_h3_reuse_refined_text":true,'
                '"minimax_h3_adaln_online":true,'
                '"minimax_h3_dlo_pack_bf16":true}'
            ),
        ],
        id="cuda-tp1-nightly",
        marks=hardware_marks(res={"cuda": "H100"}, num_cards=1),
    ),
    pytest.param(
        "cuda-tp4-nightly",
        [
            "--num-gpus",
            "4",
            "--tensor-parallel-size",
            "4",
            "--usp",
            "1",
            "--text-encoder-tp-size",
            "4",
            "--cache-config",
            '{"minimax_h3_adaln_cache":false}',
            "--additional-config",
            '{"minimax_h3_vae_decode_tile_batch_size":32,"minimax_h3_reuse_refined_text":true}',
        ],
        id="cuda-tp4-nightly",
        marks=hardware_marks(res={"cuda": "H100"}, num_cards=4),
    ),
]


@pytest.fixture(scope="module")
def diffusers_reference(accuracy_artifact_root):
    device_type = current_omni_platform.device_type
    cases = CASES.copy()
    if device_type == "npu":
        cases.pop("edit")
    calibration = os.environ.get("H3_IMAGE_CALIBRATE", "1")
    assert calibration in {"0", "1"}, "H3_IMAGE_CALIBRATE must be 0 or 1"
    policy = json.loads(Path(__file__).with_name("thresholds.json").read_text(encoding="utf-8"))
    tables = {}
    thresholds = {}
    if calibration == "0":
        assert policy["status"] == "selected", (
            "Select device-specific bounds in thresholds.json after calibration before setting H3_IMAGE_CALIBRATE=0"
        )
        for task in cases:
            tables[task] = {profile: SimilarityThresholds(**row) for profile, row in policy[task].items()}
            floors = resolve_similarity_thresholds(tables[task])
            assert type(floors.ssim) in (float, int) and -1 <= floors.ssim <= 1, f"Invalid SSIM floor for {task}"
            assert type(floors.psnr) in (float, int) and math.isfinite(floors.psnr) and floors.psnr >= 0, (
                f"Invalid PSNR floor for {task}"
            )
            thresholds[task] = floors
    python = os.environ.get("H3_IMAGE_REFERENCE_PYTHON")
    assert python and Path(python).is_file(), "Source setup_reference.sh first"
    allow_patterns = [
        "model_index.json",
        "modular_model_index.json",
        "pdd_*",
        "transformer/*",
        "transformer_diffusers/*",
        "vae/*",
        "vae_diffusers/*",
        "scheduler/*",
        "text_encoder/*",
        "tokenizer/*",
        "processor/*",
    ]
    if "edit" in cases:
        allow_patterns.extend(["examples/reference1.png", "examples/prompt.edit.txt"])
    model = hf_api().snapshot_download(
        MODEL_ID,
        allow_patterns=allow_patterns,
        local_files_only=constants.HF_HUB_OFFLINE,
    )
    revision = Path(model).name  # The Hub returns a snapshots/<commit> directory.
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    artifact_dir = Path(os.environ.get("H3_IMAGE_ARTIFACT_DIR", accuracy_artifact_root / "minimax_h3_image"))
    ref_dir = (artifact_dir / run_id).resolve()
    ref_dir.mkdir(parents=True)
    edit_input = ref_dir / "edit-input.png"
    if "edit" in cases:
        examples = Path(model) / "examples"
        shutil.copyfile(examples / "reference1.png", edit_input)
        cases["edit"] = {**cases["edit"], "prompt": (examples / "prompt.edit.txt").read_text(encoding="utf-8").strip()}
    common = {
        "model": model,
        "generator_device": "cpu",
        "num_inference_steps": 6,
        "response_format": "b64_json",
        "output_format": "png",
    }
    request_file = ref_dir / "request.json"
    write_json_artifact(request_file, {**common, "cases": cases, "revision": revision, "device_type": device_type})
    command = [python, str(Path(__file__).with_name("run_reference.py")), str(request_file)]
    env = dict(os.environ)
    pythonpath = env.pop("PYTHONPATH", "")
    reference_timeout = REFERENCE_GENERATION_TIMEOUT_S
    init_timeout = OMNI_INIT_TIMEOUT_S
    startup_timeout = OMNI_STARTUP_TIMEOUT_S
    if device_type == "npu":
        reference_timeout = NPU_REFERENCE_GENERATION_TIMEOUT_S
        # Cold checkpoint reads and first-op compilation extend Ascend startup.
        init_timeout = NPU_OMNI_INIT_TIMEOUT_S
        startup_timeout = NPU_OMNI_STARTUP_TIMEOUT_S
        env["PATH"] = f"{Path(python).parent}{os.pathsep}{env.get('PATH', os.defpath)}"
        # Keep the CANN compiler modules visible without inheriting serving packages.
        cann_home = env.get("ASCEND_HOME_PATH") or env.get("ASCEND_TOOLKIT_HOME")
        if cann_home:
            cann_root = Path(cann_home).resolve()
            cann_paths = [p for p in pythonpath.split(os.pathsep) if p and Path(p).resolve().is_relative_to(cann_root)]
            if cann_paths:
                env["PYTHONPATH"] = os.pathsep.join(cann_paths)
    for preflight in (True, False):
        log_name = "reference-preflight.log" if preflight else "reference.log"
        with (ref_dir / log_name).open("w") as log:
            subprocess.run(
                [*command, *(["--preflight"] if preflight else [])],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=REFERENCE_PREFLIGHT_TIMEOUT_S if preflight else reference_timeout,
            )
    return {
        "device_type": device_type,
        "cases": cases,
        "calibration": calibration,
        "policy": policy,
        "tables": tables,
        "thresholds": thresholds,
        "model": model,
        "revision": revision,
        "ref_dir": ref_dir,
        "edit_input": edit_input,
        "common": common,
        "init_timeout": init_timeout,
        "startup_timeout": startup_timeout,
    }


@pytest.mark.parametrize(("profile", "profile_args"), PROFILE_CASES)
def test_diffusers_similarity(diffusers_reference, profile, profile_args):
    device_type = diffusers_reference["device_type"]
    cases = diffusers_reference["cases"]
    calibration = diffusers_reference["calibration"]
    policy = diffusers_reference["policy"]
    tables = diffusers_reference["tables"]
    thresholds = diffusers_reference["thresholds"]
    model = diffusers_reference["model"]
    revision = diffusers_reference["revision"]
    ref_dir = diffusers_reference["ref_dir"]
    edit_input = diffusers_reference["edit_input"]
    common = diffusers_reference["common"]
    init_timeout = diffusers_reference["init_timeout"]
    startup_timeout = diffusers_reference["startup_timeout"]

    output = (ref_dir / profile).resolve()
    output.mkdir(parents=True, exist_ok=True)
    args = [*profile_args, "--init-timeout", str(init_timeout)]
    if profile == "default-dlo" and not current_omni_platform.is_rocm():
        # MI300-class GPUs hold the whole model, and layerwise offload of both
        # components exceeds the 150 GiB host memory of the one-GPU AMD CI pod.
        args += ["--diffusion-offload-config", '{"mode":"layer","components":["dit","text_encoder"]}']
    if device_type == "npu":
        args.append("--enforce-eager")
    with OmniServer(model, args, startup_timeout=startup_timeout) as server:
        client = OnlineOmniClient(host=server.host, port=server.port)
        for task, case in cases.items():
            request = {**common, **case}
            if task == "edit":
                response = client.send_images_edits_http_request(
                    {
                        "data": request,
                        "files": [("image", ("reference1.png", edit_input.read_bytes(), "image/png"))],
                        "timeout": IMAGE_REQUEST_TIMEOUT_S,
                    }
                )[0]
                assert response.status_code == 200, response.error_message
            else:
                response = client.send_images_generations_http_request(
                    {"json": request, "timeout": IMAGE_REQUEST_TIMEOUT_S}
                )[0]
            payload = response.json_body
            assert isinstance(payload, dict), response.error_message
            images = payload["data"]
            assert len(images) == 1
            with Image.open(io.BytesIO(base64.b64decode(images[0]["b64_json"], validate=True))) as image:
                assert image.format == "PNG" and f"{image.width}x{image.height}" == case["size"]
                rgb = image.convert("RGB")
                assert any(low != high for low, high in rgb.getextrema())
                rgb.save(output / f"native-{task}.png")

    metrics: dict[str, dict[str, float | str]] = {}
    for task in cases:
        with (
            Image.open(output / f"native-{task}.png") as prediction,
            Image.open(ref_dir / f"diffusers-{task}.png") as baseline,
        ):
            ssim, psnr = compute_image_ssim_psnr(prediction=prediction, reference=baseline)
        metrics[task] = {"ssim": ssim, "psnr_db": "inf" if psnr == math.inf else psnr}
    write_json_artifact(output / "metrics.json", metrics)
    for task, scores in metrics.items():
        write_accuracy_result(
            model_id=MODEL_ID,
            dataset=f"image_similarity_{task}",
            metrics={"ssim": float(scores["ssim"]), "psnr": float(scores["psnr_db"])},
            baseline=baseline_from_similarity_thresholds(tables[task]) if task in tables else None,
            result_dir=output,
            extra={
                "profile": profile,
                "case": task,
                "size": cases[task]["size"],
                "seed": cases[task]["seed"],
                "revision": revision,
                "device_type": device_type,
                "calibration_only": calibration == "1",
                "threshold_status": policy["status"],
            },
        )
    if calibration == "1":
        pytest.skip(f"Diffusers calibration collected at {output}; accuracy thresholds were not enforced.")

    for task, floors in thresholds.items():
        scores = metrics[task]
        assert_similarity_metrics(
            model_name=f"MiniMax-H3-Image {profile} {task}",
            ssim_score=float(scores["ssim"]),
            psnr_score=float(scores["psnr_db"]),
            ssim_threshold=floors.ssim,
            psnr_threshold=floors.psnr,
        )

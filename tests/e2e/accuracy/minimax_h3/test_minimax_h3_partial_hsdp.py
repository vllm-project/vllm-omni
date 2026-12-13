# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniMax-H3 Ref2VA accuracy gate for the partial-HSDP serving recipe.

Runs the same 50-step comparison against the official reference video as the
baseline case in ``test_minimax_h3_i2va_ref2va_similarity.py``, using the
argument list from ``h3_recipe.server_args`` plus one extra flag. Sharing the
argument list means a difference in the result is attributable to that flag,
not to a re-typed serving configuration.

The case data (prompt, digests, dimensions, thresholds) is imported from
``h3_reference_cases`` rather than copied, so both cases stay on the same
assets.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests
import torch

from tests.e2e.accuracy.helpers import (
    assert_video_metadata,
    assert_video_similarity_metrics,
    measure_video_similarity_metrics,
    probe_binary,
    probe_video,
    reset_artifact_dir,
    write_accuracy_result,
)
from tests.e2e.accuracy.minimax_h3.asset_download import download_reference_asset
from tests.e2e.accuracy.minimax_h3.h3_recipe import (
    MODEL_REPO_ID,
    SERVER_STARTUP_TIMEOUT_SECONDS,
    model_name,
    server_args,
)
from tests.e2e.accuracy.minimax_h3.h3_reference_cases import (
    AUDIO_FLOW_SHIFT,
    DETERMINISTIC_INDUCTOR_ENV,
    FLOW_SHIFT,
    FPS,
    HEIGHT,
    NUM_INFERENCE_STEPS,
    REF2VA_DURATION_SECONDS,
    REF2VA_INPUT_AUDIO_SHA256,
    REF2VA_INPUT_AUDIO_URL,
    REF2VA_INPUT_VIDEO_SHA256,
    REF2VA_INPUT_VIDEO_URL,
    REF2VA_MODEL_ENV_VAR,
    REF2VA_NUM_FRAMES,
    REF2VA_PROMPT,
    REF2VA_PSNR_THRESHOLD,
    REF2VA_REFERENCE_VIDEO_SHA256,
    REF2VA_REFERENCE_VIDEO_URL,
    REF2VA_SSIM_THRESHOLD,
    REQUEST_TIMEOUT_SECONDS,
    SEED,
    WIDTH,
    probe_audio,
)
from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServer

pytestmark = [pytest.mark.benchmark, pytest.mark.diffusion, pytest.mark.full_model]

# Shard the first 18 of the 50 DiT blocks and keep the remaining 32 resident.
RECIPE_ARGS = ["--hsdp-shard-layers", "18"]


def _assert_reference_parity(generated_path: Path, reference_path: Path) -> None:
    label = "minimax_h3_ref2va_partial_hsdp"
    reference_metadata = probe_video(reference_path)
    generated_metadata = probe_video(generated_path)
    assert reference_metadata == generated_metadata
    assert_video_metadata(
        generated_metadata,
        width=WIDTH,
        height=HEIGHT,
        fps=FPS,
        frame_count=REF2VA_NUM_FRAMES,
    )

    expected_audio = {"codec_name": "aac", "sample_rate": 32000, "channels": 2}
    assert probe_audio(reference_path) == expected_audio
    assert probe_audio(generated_path) == expected_audio

    ssim, psnr = measure_video_similarity_metrics(
        label=label,
        online_path=generated_path,
        offline_path=reference_path,
    )
    write_accuracy_result(
        model_id=MODEL_REPO_ID,
        dataset="video_similarity",
        metrics={"ssim": ssim, "psnr": psnr},
        baseline={"ssim": REF2VA_SSIM_THRESHOLD, "psnr": REF2VA_PSNR_THRESHOLD},
        extra={
            "label": label,
            "recipe": " ".join(RECIPE_ARGS),
            "online_video": str(generated_path),
            "offline_video": str(reference_path),
        },
    )
    assert_video_similarity_metrics(
        label=label,
        online_path=generated_path,
        offline_path=reference_path,
        ssim_threshold=REF2VA_SSIM_THRESHOLD,
        psnr_threshold=REF2VA_PSNR_THRESHOLD,
        ssim_score=ssim,
        psnr_score=psnr,
    )


# CUDA only: the shared recipe does not enable HSDP on ROCm, so a shard count has
# no meaning there.
@hardware_test(res={"cuda": ["H100", "B200"]}, num_cards=4)
def test_minimax_h3_ref2va_partial_hsdp(
    accuracy_artifact_root: Path,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("MiniMax H3 Ref2VA accuracy test requires CUDA.")

    probe_binary("ffmpeg")
    probe_binary("ffprobe")
    output_dir = reset_artifact_dir(accuracy_artifact_root / "minimax_h3_ref2va_partial_hsdp")
    reference_path = download_reference_asset(
        output_dir,
        filename="reference.mp4",
        url=REF2VA_REFERENCE_VIDEO_URL,
        sha256=REF2VA_REFERENCE_VIDEO_SHA256,
        label="Ref2VA",
    )
    input_video_path = download_reference_asset(
        output_dir,
        filename="input_video.mp4",
        url=REF2VA_INPUT_VIDEO_URL,
        sha256=REF2VA_INPUT_VIDEO_SHA256,
        label="Ref2VA input video",
    )
    input_audio_path = download_reference_asset(
        output_dir,
        filename="input_audio.mp3",
        url=REF2VA_INPUT_AUDIO_URL,
        sha256=REF2VA_INPUT_AUDIO_SHA256,
        label="Ref2VA input audio",
    )
    generated_path = output_dir / "vllm_omni.mp4"

    server_env = {
        "FLASHINFER_DISABLE_VERSION_CHECK": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_OMNI_VIDEO_SYNC_TIMEOUT": str(REQUEST_TIMEOUT_SECONDS),
        "VLLM_OMNI_DLO_DP_WAVE_TIMEOUT": str(REQUEST_TIMEOUT_SECONDS),
        "VLLM_OMNI_STORAGE_PATH": str(output_dir / "storage"),
        **DETERMINISTIC_INDUCTOR_ENV,
    }
    request_data = {
        "prompt": REF2VA_PROMPT,
        "width": str(WIDTH),
        "height": str(HEIGHT),
        "fps": str(FPS),
        "num_inference_steps": str(NUM_INFERENCE_STEPS),
        "flow_shift": str(FLOW_SHIFT),
        "seed": str(SEED),
        "extra_params": json.dumps(
            {
                "task": "ref2va",
                "duration": REF2VA_DURATION_SECONDS,
                "aspect_ratio": "auto",
                "audio_flow_shift": AUDIO_FLOW_SHIFT,
            }
        ),
    }

    with OmniServer(
        model_name(REF2VA_MODEL_ENV_VAR, "Ref2VA"),
        server_args(RECIPE_ARGS),
        env_dict=server_env,
        use_omni=True,
        startup_timeout=SERVER_STARTUP_TIMEOUT_SECONDS,
    ) as server:
        with input_video_path.open("rb") as video_file, input_audio_path.open("rb") as audio_file:
            response = requests.post(
                f"http://{server.host}:{server.port}/v1/videos/sync",
                data=request_data,
                files=[
                    ("input_references", ("input_video.mp4", video_file, "video/mp4")),
                    ("input_references", ("input_audio.mp3", audio_file, "audio/mpeg")),
                ],
                timeout=REQUEST_TIMEOUT_SECONDS,
            )

    response.raise_for_status()
    assert response.headers["content-type"].startswith("video/mp4")
    generated_path.write_bytes(response.content)
    _assert_reference_parity(generated_path, reference_path)

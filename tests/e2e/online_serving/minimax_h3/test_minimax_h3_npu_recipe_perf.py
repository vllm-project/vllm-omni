# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Branch-only ready CI latency measurements for MiniMax-H3."""

import io
import itertools
import json
import os
import statistics
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
from huggingface_hub import hf_hub_download, snapshot_download

from tests.helpers.mark import hardware_marks
from tests.helpers.media import generate_synthetic_image
from tests.helpers.runtime import OmniServer

from ._common import assert_h3_video, post_sync

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]
HARDWARE = [
    pytest.param(chip, cards, id=f"{chip}-{cards}card", marks=hardware_marks(res={"npu": chip}, num_cards=cards))
    for chip, cards in (*itertools.product(("A2", "A3"), (1, 4, 8)), ("A5", 4), ("A5", 8))
]
SIZES = [(832, 480), (1344, 768)]
PROMPT = "A small boat rocks gently as waves lap against a wooden dock. Include the sound of the waves."
BASE_MODEL = "MiniMaxAI/MiniMax-H3"
MODEL_INIT_TIMEOUT_S = 2 * 60 * 60
SERVER_STARTUP_TIMEOUT_S = MODEL_INIT_TIMEOUT_S + 10 * 60
TURBO_REPO = "lightx2v/Minimax-h3-Turbo"


def resolve_model(model, partition):
    root = Path(model).expanduser()
    if not root.is_dir():
        root = Path(snapshot_download(model, local_files_only=True))
    local_partition = root / partition
    return str(local_partition if local_partition.is_dir() else root)


def validate_output(video, width, height):
    assert_h3_video(video, width=width, height=height)
    with av.open(io.BytesIO(video)) as container:
        frames = 0
        first = None
        moving = False
        for frame in container.decode(video=0):
            frames += 1
            if frames % 12 == 1:
                pixels = frame.reformat(width=64, height=36, format="gray").to_ndarray()
                if first is None:
                    first = pixels
                else:
                    moving |= not np.array_equal(first, pixels)
    assert frames == 124 and moving, f"Invalid video: frames={frames}, moving={moving}"
    with av.open(io.BytesIO(video)) as container:
        audible = False
        for frame in container.decode(audio=0):
            samples = frame.to_ndarray().astype(np.float64)
            assert np.isfinite(samples).all()
            audible |= bool(np.any(samples))
    assert audible, "Silent audio"


@pytest.fixture(scope="session")
def image_references(tmp_path_factory):
    root = tmp_path_factory.mktemp("h3-image-references")
    images = []
    for index in range(5):
        image = generate_synthetic_image(1344, 768, seed=43 + index, cache_dir=root / f"image-{index}")
        payload = Path(image["file_path"]).read_bytes()
        images.append(("input_references", (f"reference-{index + 1}.jpg", payload, "image/jpeg")))

    return images


@pytest.fixture(scope="session")
def video_reference(tmp_path_factory):
    video = tmp_path_factory.mktemp("h3-video-reference") / "reference-15s.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1344x768:rate=24:duration=15",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=32000:duration=15",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ],
        check=True,
    )
    return [("input_references", (video.name, video.read_bytes(), "video/mp4"))]


@pytest.mark.parametrize(("chip", "cards"), HARDWARE)
@pytest.mark.parametrize("task", ["t2va", "ref2va"])
@pytest.mark.parametrize("mode", ["lossless", "lightx2v"])
def test_minimax_h3_npu_recipe_perf(chip, cards, task, mode, request):
    partition = "FL2VA" if task == "t2va" else "Ref2VA"
    model = (
        os.environ.get(f"VLLM_TEST_MINIMAX_H3_{partition.upper()}_MODEL")
        or os.environ.get("VLLM_TEST_MINIMAX_H3_MODEL")
        or BASE_MODEL
    )

    count = str(cards)
    serve_args = [
        "--trust-remote-code",
        "--task-type",
        partition.lower(),
        "--num-gpus",
        count,
        "--usp",
        count,
        "--ring",
        "1",
        "--text-encoder-tp-size",
        count,
        "--vae-parallel-mode",
        "tile",
        "--vae-use-tiling",
        "--vae-patch-parallel-size",
        count,
        "--enable-distributed-layerwise-offload",
        "--diffusion-attention-backend",
        "FLASH_ATTN",
        "--enable-diffusion-pipeline-profiler",
        "--stage-init-timeout",
        str(MODEL_INIT_TIMEOUT_S),
        "--init-timeout",
        str(MODEL_INIT_TIMEOUT_S),
    ]
    if cards == 1:
        serve_args.append("--dlo-no-use-allgather")
    os.environ.setdefault("VLLM_OMNI_VIDEO_SYNC_TIMEOUT", "3600")
    os.environ["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
    if chip in ("A2", "A3"):
        os.environ["MINDIE_SD_FA_TYPE"] = "ascend_laser_attention"

    artifacts = Path("h3-npu-perf")
    artifacts.mkdir(exist_ok=True)
    steps, shift = (8, 6) if mode == "lightx2v" else (50, 12)
    adapter = None
    if mode == "lightx2v":
        family = "fl2v" if task == "t2va" else "ref2v"
        adapter = f"minimax_h3_{family}_turbo_8step_v1.0_768p_bf16.safetensors"
    references = (None,) if task == "t2va" else ("single-image", "five-images", "long-video")
    selected_reference = os.environ.get("H3_PERF_REFERENCE")
    selected_height = os.environ.get("H3_PERF_HEIGHT")
    cases = [
        (reference, (width, height))
        for reference, (width, height) in itertools.product(references, SIZES)
        if (not selected_reference or reference == selected_reference)
        and (not selected_height or str(height) == selected_height)
    ]
    assert cases, "No H3 benchmark cases matched the requested reference and output height"
    failures = []
    with ExitStack() as stack:
        client, lora_path, startup_error = None, None, None
        try:
            model = resolve_model(model, partition)
            if adapter:
                lora_path = hf_hub_download(TURBO_REPO, adapter, local_files_only=True)
                serve_args.extend(("--lora-backend", "peft", "--lora-path", lora_path))
            server = stack.enter_context(OmniServer(model, serve_args, startup_timeout=SERVER_STARTUP_TIMEOUT_S))
            client = SimpleNamespace(base_url=f"http://{server.host}:{server.port}")
        except Exception as exc:
            startup_error = exc
        for reference, (width, height) in cases:
            try:
                run_case(
                    request,
                    client,
                    startup_error,
                    artifacts,
                    chip,
                    cards,
                    task,
                    reference,
                    mode,
                    width,
                    height,
                    steps,
                    shift,
                    model,
                    adapter,
                    lora_path,
                    serve_args,
                )
            except Exception as exc:
                failures.append(f"{reference or task}/{height}p: {str(exc).splitlines()[0]}")
    assert not failures, "\n".join(failures)


def run_case(
    request,
    client,
    startup_error,
    artifacts,
    chip,
    cards,
    task,
    reference,
    mode,
    width,
    height,
    steps,
    shift,
    model,
    adapter,
    lora_path,
    args,
):
    result = {
        "chip": chip,
        "cards": cards,
        "task": task,
        "reference": reference,
        "mode": mode,
        "width": width,
        "height": height,
        "fps": 24,
        "frames": 124,
        "steps": steps,
        "flow_shift": shift,
        "audio_flow_shift": 3,
        "model": model,
        "adapter": adapter,
        "adapter_path": lora_path,
        "serve_args": args,
        "commit": os.environ.get("BUILDKITE_COMMIT"),
        "warmup_s": None,
        "samples_s": [],
        "status": "failed",
    }
    workload = f"{task}-{reference}" if reference else task
    case = f"{chip}-{cards}card-{workload}-{height}p-{mode}"
    try:
        if startup_error is not None:
            raise RuntimeError(f"Shared server startup failed: {startup_error}") from startup_error
        files = None
        if reference == "long-video":
            files = request.getfixturevalue("video_reference")
        elif reference:
            image_count = 1 if reference == "single-image" else 5
            files = request.getfixturevalue("image_references")[:image_count]
        for index, seed in enumerate((42, 43, 44, 45)):
            form = {
                "model": model,
                "prompt": PROMPT,
                "width": str(width),
                "height": str(height),
                "fps": "24",
                "num_frames": "124",
                "num_inference_steps": str(steps),
                "flow_shift": str(shift),
                "seed": str(seed),
                "extra_params": json.dumps(
                    {
                        "task": task,
                        "duration": 5.0,
                        "aspect_ratio": "16:9",
                        "audio_flow_shift": 3.0,
                    }
                ),
            }
            if lora_path:
                form["lora"] = json.dumps({"name": "h3-turbo-8step", "path": lora_path, "scale": 1.0})
            start = time.perf_counter()
            video = post_sync(client, form, files, timeout=float(os.environ["VLLM_OMNI_VIDEO_SYNC_TIMEOUT"]))
            elapsed = round(time.perf_counter() - start, 3)
            validate_output(video, width, height)
            if index == 0:
                result["warmup_s"] = elapsed
            else:
                result["samples_s"].append(elapsed)
        result["median_s"] = statistics.median(result["samples_s"])
        result["status"] = "passed"
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        print(f"H3_NPU_PERF {json.dumps(result)}", flush=True)
        (artifacts / f"{case}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Branch-only ready CI video smoke test for MiniMax-H3."""

import io
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
from huggingface_hub import snapshot_download

from tests.helpers.mark import hardware_marks
from tests.helpers.runtime import OmniServer

from ._common import assert_h3_video, post_sync
from ._npu_observe import observe

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]
PROMPT = "A small boat rocks gently as waves lap against a wooden dock. Include the sound of the waves."
BASE_MODEL = "MiniMaxAI/MiniMax-H3"
MODEL_INIT_TIMEOUT_S = 2 * 60 * 60
SERVER_STARTUP_TIMEOUT_S = MODEL_INIT_TIMEOUT_S + 10 * 60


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


@pytest.mark.parametrize(
    "cards,encoder_tp,dlo",
    [
        pytest.param(cards, tp, dlo, marks=hardware_marks(res={"npu": "A5"}, num_cards=cards))
        for cards, tp, dlo in [(8, 1, False), (4, 4, True)]
    ],
)
def test_minimax_h3_npu_recipe_perf(cards, encoder_tp, dlo, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_VIDEO_SYNC_TIMEOUT", "3600")
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    root = Path("h3-npu-perf")
    root.mkdir(exist_ok=True)
    model = os.getenv("VLLM_TEST_MINIMAX_H3_FL2VA_MODEL") or os.getenv("VLLM_TEST_MINIMAX_H3_MODEL") or BASE_MODEL
    args = [
        "--trust-remote-code",
        "--task-type",
        "fl2va",
        "--num-gpus",
        str(cards),
        "--usp",
        str(cards),
        "--ring",
        "1",
        "--text-encoder-tp-size",
        str(encoder_tp),
        "--vae-parallel-mode",
        "tile",
        "--vae-use-tiling",
        "--vae-patch-parallel-size",
        str(cards),
        "--diffusion-attention-backend",
        "FLASH_ATTN",
        "--enable-diffusion-pipeline-profiler",
        "--stage-init-timeout",
        str(MODEL_INIT_TIMEOUT_S),
        "--init-timeout",
        str(MODEL_INIT_TIMEOUT_S),
    ]
    if dlo:
        args.append("--enable-distributed-layerwise-offload")
    name = f"h3-{cards}-tp{encoder_tp}"
    profile = dict(chip="A5", cards=cards, dlo=dlo, text_encoder_tp_size=encoder_tp, task="t2va")
    result = {**profile, "serve_args": args, "status": "failed", "phase": "load"}
    with observe(root / f"{name}.jsonl", **profile):
        try:
            model = resolve_model(model, "FL2VA")
            form = {
                "model": model,
                "prompt": PROMPT,
                "width": "832",
                "height": "480",
                "fps": "24",
                "num_frames": "124",
                "num_inference_steps": "50",
                "flow_shift": "12",
                "seed": "42",
                "extra_params": json.dumps(
                    {"task": "t2va", "duration": 5.0, "aspect_ratio": "16:9", "audio_flow_shift": 3.0}
                ),
            }
            result.update(request=form, phase="startup")
            with OmniServer(model, args, startup_timeout=SERVER_STARTUP_TIMEOUT_S) as server:
                result["phase"] = "request"
                start = time.perf_counter()
                video = post_sync(SimpleNamespace(base_url=f"http://{server.host}:{server.port}"), form, timeout=3600)
                result.update(phase="validate", seconds=round(time.perf_counter() - start, 3))
                (root / f"{name}.mp4").write_bytes(video)
                validate_output(video, 832, 480)
                result["phase"] = "shutdown"
            result.update(status="passed", phase="complete")
        except Exception as exc:
            result["error"] = repr(exc)
            raise
        finally:
            print("H3_CASE", json.dumps(result), flush=True)
            (root / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")

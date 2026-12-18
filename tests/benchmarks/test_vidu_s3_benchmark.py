# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import argparse
import hashlib
import json

import pytest

from vllm_omni.benchmarks.vidu_s3 import add_cli_args, prepare_inputs, summarize_trace

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]


def test_editing_inputs_require_references_and_hash_media(tmp_path):
    parser = argparse.ArgumentParser()
    add_cli_args(parser)
    video = tmp_path / "source.mp4"
    image = tmp_path / "ref.png"
    video.write_bytes(b"source fixture")
    image.write_bytes(b"reference fixture")
    args = [
        "--model",
        "snapshot",
        "--variant",
        "editing-mini",
        "--prompt",
        "edit",
        "--video",
        str(video),
        "--output-dir",
        str(tmp_path / "output"),
    ]
    with pytest.raises(ValueError, match="one or two"):
        prepare_inputs(parser.parse_args(args))
    task, media, hashes = prepare_inputs(parser.parse_args([*args, "--reference", str(image)]))
    assert task == "editing"
    assert media["reference_image_paths"] == [str(image)]
    assert hashes[str(video)] == hashlib.sha256(video.read_bytes()).hexdigest()


@pytest.mark.parametrize("variant,frames", [("avatar-mini", 26), ("avatar-mini", 1), ("editing-mini", 1)])
def test_reject_invalid_exact_frame_counts(tmp_path, variant, frames):
    parser = argparse.ArgumentParser()
    add_cli_args(parser)
    args = [
        "--model",
        "snapshot",
        "--variant",
        variant,
        "--prompt",
        "test",
        "--frames",
        str(frames),
        "--output-dir",
        str(tmp_path / "output"),
    ]
    if variant.startswith("avatar"):
        args += ["--image", "image.png", "--audio", "audio.wav"]
    else:
        args += ["--video", "video.mp4", "--reference", "image.png"]
    with pytest.raises(ValueError, match="frames"):
        prepare_inputs(parser.parse_args(args))


def test_trace_summary_uses_only_complete_host_annotations(tmp_path):
    path = tmp_path / "trace_rank0.json"
    path.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {"ph": "X", "cat": "user_annotation", "name": "vidu_s3.refiner", "dur": 1000},
                    {"ph": "X", "cat": "user_annotation", "name": "vidu_s3.refiner", "dur": 250},
                    {"ph": "X", "cat": "kernel", "name": "vidu_s3.refiner", "dur": 5000},
                    {"ph": "X", "cat": "user_annotation", "name": "unrelated", "dur": 9000},
                    {"ph": "B", "cat": "user_annotation", "name": "vidu_s3.refiner"},
                ]
            }
        )
    )
    assert summarize_trace(path) == {"vidu_s3.refiner": {"count": 2, "host_ms": 1.25}}

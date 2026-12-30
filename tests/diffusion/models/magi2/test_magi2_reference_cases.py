# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression checks for the inputs shared by the MAGI-2 encoder benchmarks."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from tests.dfx.perf.scripts.magi2_reference_cases import cases, prepare
from vllm_omni.diffusion.models.magi2 import references

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def test_existing_workloads_keep_their_first_frame_and_output_contract():
    by_id = {row["id"]: row for row in cases()}
    assert set(by_id) == {"A07", "A08", "A17", "A18", "R01", "R02", "R03", "R04", "R05"}
    assert by_id["A17"]["extra_params"] == {"aspect_ratio": "16:9"}
    assert by_id["A17"]["files"] == ["assets/sample_000.jpeg"]
    assert by_id["A18"]["extra_params"]["reference_groups"] == [{"image": 0}, {"image": 1}]
    assert by_id["A07"]["extra_params"]["reference_groups"][0] == {"image": 0}
    assert by_id["A08"]["extra_params"]["reference_groups"][0] == {"image": 1}
    assert by_id["A08"]["extra_params"]["first_frame"] == 0
    for name, expected in (
        ("A07", (10, 250, 441344)),
        ("A08", (10, 250, 441344)),
        ("A17", (4, 102, 180224)),
        ("A18", (3, 78, 138240)),
    ):
        c = by_id[name]
        assert (c["seconds"], c["frames"], c["samples_per_channel"]) == expected
        assert (c["width"], c["height"], c["seed"], c["decoder"]) == (1280, 720, 42, "turbo")


@pytest.fixture(scope="module")
def prepared(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("magi2")
    source = root / "original"
    source.mkdir()
    (source / "sample_000.txt").write_text("A red square.", encoding="utf-8")
    for i, color in enumerate(("red", "blue")):
        Image.new("RGB", (32, 32), color).save(source / f"sample_{i:03d}.jpeg")
    subprocess.run(
        [
            references.ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "color=size=64x64:duration=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(source / "motion.mp4"),
            "-map",
            "1:a",
            str(source / "tones.wav"),
        ],
        check=True,
    )
    out = root / "prepared"
    prepare(source, out, references.ffmpeg_exe())
    return out


def test_frozen_workload_manifest_and_no_overwrite(prepared):
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    assert json.loads((prepared / "cases.json").read_text(encoding="utf-8")) == cases()
    expected = {"cases.json"}
    for row in cases():
        expected.update(row["files"])
        expected.add(row["prompt_file"])
    assert set(manifest["sha256"]) == expected
    for filename, digest in manifest["sha256"].items():
        assert hashlib.sha256((prepared / filename).read_bytes()).hexdigest() == digest
    with pytest.raises(ValueError, match="empty"):
        prepare(prepared.parent / "original", prepared, references.ffmpeg_exe())


def test_manifest_reference_order_and_track_ownership(prepared):
    for row in cases():
        media = {kind: [str(prepared / p) for p in paths] for kind, paths in row["multi_modal_data"].items()}
        extra = row["extra_params"]
        groups = references.build_reference_groups(
            media.get("image", []),
            media.get("video", []),
            media.get("audio", []),
            spec=extra.get("reference_groups"),
            first_frame=0 if row["id"] == "A17" else extra.get("first_frame"),
        )
        images, videos, audios, parents, own = references.split_groups(groups)
        assert parents == row["expected_audio_parents"]
        if row["id"] == "R04":
            assert [Path(f).name for f in images] == ["grid.png", "sample_000.jpeg"]
            assert [Path(f).name for f in videos] == ["wide.mp4", "tall.mp4", "motion.mp4"]
            assert [Path(f).name for f in audios] == ["high.wav", "pulse.wav", "tones.wav", "motion.mp4"]
            assert own == [False, False, False, True]


def test_long_motion_exercises_temporal_padding(prepared, monkeypatch):
    video = str(prepared / "assets" / "long.mp4")
    assert references.video_size(video) == (896, 512)
    monkeypatch.setattr(references, "REFERENCE_VIDEO_PIXELS", 224 * 128)
    frames = references.prepare_reference_video(video)
    assert frames.shape == (153, 128, 224, 3)
    assert len({hashlib.sha256(frame).digest() for frame in frames[:150]}) == 150
    assert (frames[150:] == frames[149]).all()

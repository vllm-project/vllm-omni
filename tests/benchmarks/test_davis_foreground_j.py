# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import subprocess

import numpy as np
import pytest
import requests
from PIL import Image

from benchmarks.accuracy.video_segmentation.davis_foreground_j import (
    count_gt_objects,
    decode_rle,
    frame_instances,
    main,
    mask_iou,
    request_segmentation,
    save_overlay,
    score_sequence,
    select_top_objects,
)

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]


def _encode_rle(mask: np.ndarray) -> dict:
    flat = mask.flatten(order="F").astype(np.uint8)
    change = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate([[0], change, [flat.size]])
    counts = np.diff(bounds).tolist()
    if flat[0] == 1:
        counts = [0, *counts]
    return {"counts": counts, "size": list(mask.shape)}


def test_decode_rle_is_column_major_background_first():
    mask = decode_rle({"counts": [1, 2, 3], "size": [3, 2]}, 3, 2)
    expected = np.array([[False, False], [True, False], [True, False]])
    assert np.array_equal(mask, expected)


def test_decode_rle_roundtrip():
    rng = np.random.default_rng(0)
    original = rng.random((7, 5)) > 0.5
    assert np.array_equal(decode_rle(_encode_rle(original), 7, 5), original)


def test_mask_iou_empty_and_partial():
    empty = np.zeros((4, 4), dtype=bool)
    assert mask_iou(empty, empty) == 1.0
    a = np.zeros((4, 4), dtype=bool)
    b = np.zeros((4, 4), dtype=bool)
    a[:2] = True
    b[1:3] = True
    assert mask_iou(a, b) == pytest.approx(4 / 12)
    assert mask_iou(a, empty) == 0.0


def test_score_sequence_unions_instances(tmp_path):
    truth = np.zeros((4, 6), dtype=np.uint8)
    truth[:, :4] = 1
    Image.fromarray(truth).save(tmp_path / "00000.png")
    left = np.zeros((4, 6), dtype=bool)
    left[:, :2] = True
    right = np.zeros((4, 6), dtype=bool)
    right[:, 2:4] = True
    result = {
        "height": 4,
        "width": 6,
        "frames": [
            {
                "frame_index": 0,
                "instances": [
                    {"id": 0, "score": 0.9, "mask": _encode_rle(left)},
                    {"id": 1, "score": 0.8, "mask": _encode_rle(right)},
                ],
            },
        ],
    }
    assert score_sequence(result, tmp_path) == [1.0]
    result["frames"][0]["instances"] = [{"id": 0, "score": 0.9, "mask": _encode_rle(left)}]
    assert score_sequence(result, tmp_path) == [0.5]


def _two_object_case(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    truth = np.zeros((4, 6), dtype=np.uint8)
    truth[:, :2] = 1
    truth[:, 2:4] = 2
    palette_image = Image.fromarray(truth, mode="L")
    palette_image.save(tmp_path / "00000.png")
    Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(tmp_path / "00000.jpg")
    first = np.zeros((4, 6), dtype=bool)
    first[:, :2] = True
    second = np.zeros((4, 6), dtype=bool)
    second[:, 2:4] = True
    extra = np.zeros((4, 6), dtype=bool)
    extra[:, 4:] = True
    result = {
        "height": 4,
        "width": 6,
        "objects": [{"id": 0}, {"id": 1}, {"id": 2}],
        "frames": [
            {
                "frame_index": 0,
                "instances": [
                    {"id": 0, "score": 0.9, "mask": _encode_rle(first)},
                    {"id": 1, "score": 0.8, "mask": _encode_rle(second)},
                    {"id": 2, "score": 0.3, "mask": _encode_rle(extra)},
                ],
            }
        ],
    }
    return result


def test_count_gt_objects_ignores_background(tmp_path):
    _two_object_case(tmp_path)
    assert count_gt_objects(tmp_path) == 2


def test_select_top_objects_uses_first_detection_score():
    mask = {"size": [1, 1], "counts": [0, 1]}
    result = {
        "frames": [
            {"instances": [{"id": 5, "score": 0.4, "mask": mask}, {"id": 7, "score": 0.9, "mask": mask}]},
            {"instances": [{"id": 5, "score": 0.99, "mask": mask}, {"id": 8, "score": 0.6, "mask": mask}]},
        ]
    }
    assert select_top_objects(result, 2) == {7, 8}
    assert select_top_objects(result, 1) == {7}


def test_score_sequence_with_keep_ids_drops_extra_objects(tmp_path):
    result = _two_object_case(tmp_path)
    assert score_sequence(result, tmp_path) == [pytest.approx(4 / 6)]
    assert score_sequence(result, tmp_path, keep_ids={0, 1}) == [1.0]


def test_save_overlay_writes_image(tmp_path):
    result = _two_object_case(tmp_path)
    output = tmp_path / "out" / "overlay.jpg"
    save_overlay(result, tmp_path, tmp_path, output, num_frames=3)
    assert Image.open(output).size == (12, 4)


def _davis_tree(tmp_path, names):
    for name in names:
        frames = tmp_path / "JPEGImages" / "480p" / name
        annotations = tmp_path / "Annotations" / "480p" / name
        _two_object_case(annotations)
        frames.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(frames / "00000.jpg")
    return tmp_path


def test_main_prints_both_columns_and_summary(tmp_path, monkeypatch, capsys):
    from benchmarks.accuracy.video_segmentation import davis_foreground_j as module

    root = _davis_tree(tmp_path, ["blackswan"])
    monkeypatch.setattr(module.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        module, "request_segmentation", lambda *args, **kwargs: _two_object_case(tmp_path / "unused_dir")
    )
    overlays = tmp_path / "overlays"
    code = main(
        [
            "--davis",
            str(root),
            "--sequences",
            "blackswan",
            "--match-gt-count",
            "--save-overlays",
            str(overlays),
            "--overlay-threshold",
            "0.9",
        ]
    )
    lines = capsys.readouterr().out.strip().splitlines()
    assert code == 0
    assert lines[0].count("|") == lines[1].count("|") == lines[2].count("|") == lines[3].count("|") == 7
    assert lines[2] == "| blackswan (swan) | 1 | 2 | 3 | 0.667 | 1.000 |"
    assert lines[3] == "| **Mean of 1** | | | | **0.667** | **1.000** |"
    assert len(list(overlays.glob("*_oracle.jpg"))) == 1
    assert len(list(overlays.glob("*.jpg"))) == 2


def test_main_reports_failed_sequence_and_keeps_going(tmp_path, monkeypatch, capsys):
    from benchmarks.accuracy.video_segmentation import davis_foreground_j as module

    root = _davis_tree(tmp_path, ["blackswan", "camel"])
    monkeypatch.setattr(module.shutil, "which", lambda name: "/usr/bin/ffmpeg")

    def fake_request(base_url, frames_dir, prompt, timeout, api_key=None):
        if frames_dir.name == "blackswan":
            raise requests.ConnectionError("server down")
        return _two_object_case(tmp_path / "unused_dir")

    monkeypatch.setattr(module, "request_segmentation", fake_request)
    assert main(["--davis", str(root), "--sequences", "blackswan", "camel"]) == 1
    captured = capsys.readouterr()
    assert "| blackswan (swan) | failed | |" in captured.out
    assert "| camel (camel) | 1 | 0.667 |" in captured.out
    assert "| **Mean of 1, 1 failed** | | **0.667** |" in captured.out
    assert "failed sequences: blackswan" in captured.err


def test_main_requires_ffmpeg(tmp_path, monkeypatch, capsys):
    from benchmarks.accuracy.video_segmentation import davis_foreground_j as module

    monkeypatch.setattr(module.shutil, "which", lambda name: None)
    assert main(["--davis", str(tmp_path)]) == 2
    assert "ffmpeg is required" in capsys.readouterr().err


def _run_with_responses(tmp_path, monkeypatch, capsys, responses, extra_args=()):
    from benchmarks.accuracy.video_segmentation import davis_foreground_j as module

    names = list(responses)
    root = _davis_tree(tmp_path, names)
    monkeypatch.setattr(module.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        module, "request_segmentation", lambda base_url, frames_dir, *rest: responses[frames_dir.name]()
    )
    code = main(["--davis", str(root), "--sequences", *names, *extra_args])
    return code, capsys.readouterr()


def _good(tmp_path):
    return lambda: _two_object_case(tmp_path / "unused_dir")


def _mutated(tmp_path, mutate):
    def build():
        result = _two_object_case(tmp_path / "unused_dir")
        mutate(result)
        return result

    return build


@pytest.mark.parametrize(
    ("mutate", "expected_error"),
    [
        (lambda result: result.pop("frames"), KeyError),
        (lambda result: result["frames"][0]["instances"][0].update(mask=None), TypeError),
        (lambda result: result.update(frames=5), TypeError),
        (lambda result: result["frames"].append(dict(result["frames"][0])), ValueError),
        (lambda result: result.update(frames=[]), ValueError),
        (lambda result: result["frames"][0].update(frame_index=3), ValueError),
    ],
    ids=["no-frames", "null-mask", "frames-not-list", "extra-frame", "fewer-frames", "wrong-frame-index"],
)
def test_main_lets_structural_response_errors_propagate(tmp_path, monkeypatch, capsys, mutate, expected_error):
    with pytest.raises(expected_error):
        _run_with_responses(
            tmp_path,
            monkeypatch,
            capsys,
            {"blackswan": _mutated(tmp_path, mutate), "cows": _good(tmp_path)},
        )


def test_main_keeps_score_when_overlay_cannot_be_written(tmp_path, monkeypatch, capsys):
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("")
    code, captured = _run_with_responses(
        tmp_path,
        monkeypatch,
        capsys,
        {"blackswan": _good(tmp_path)},
        ("--save-overlays", str(blocker / "overlays"), "--overlay-threshold", "0.9", "--match-gt-count"),
    )
    assert code == 0
    assert "| blackswan (swan) | 1 | 2 | 3 | 0.667 | 1.000 |" in captured.out
    assert "| **Mean of 1** | | | | **0.667** | **1.000** |" in captured.out
    assert "blackswan: overlay not written" in captured.err
    assert "overlay: " not in captured.out


def test_main_rejects_empty_sequence_list(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(["--davis", str(tmp_path), "--sequences"])
    assert error.value.code == 2


DOCUMENTED_RESPONSE = {
    "created": 1793201902,
    "model": "facebook/sam3",
    "width": 6,
    "height": 4,
    "num_frames": 1,
    "fps": 30.0,
    "objects": [{"id": 0, "prompt": "person", "mask_video": None}],
    "frames": [
        {
            "frame_index": 0,
            "instances": [
                {"id": 0, "score": 0.93, "box": [0.0, 0.0, 2.0, 4.0], "mask": {"size": [4, 6], "counts": [0, 8, 16]}}
            ],
        }
    ],
}


def test_documented_http_response_shape_is_parsed(tmp_path):
    frame = DOCUMENTED_RESPONSE["frames"][0]
    assert frame_instances(frame) == [(0, 0.93, {"size": [4, 6], "counts": [0, 8, 16]})]
    assert select_top_objects(DOCUMENTED_RESPONSE, 1) == {0}
    truth = np.zeros((4, 6), dtype=np.uint8)
    truth[:, :2] = 1
    Image.fromarray(truth).save(tmp_path / "00000.png")
    assert score_sequence(DOCUMENTED_RESPONSE, tmp_path) == [1.0]


class _StubResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {"ok": True}


def _stub_transport(monkeypatch):
    from benchmarks.accuracy.video_segmentation import davis_foreground_j as module

    calls = {}

    def fake_run(argv, **kwargs):
        calls["argv"] = argv
        calls["run_kwargs"] = kwargs
        open(argv[-1], "wb").write(b"video-bytes")

    def fake_post(url, **kwargs):
        calls["url"] = url
        calls["post_kwargs"] = kwargs
        return _StubResponse()

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module.requests, "post", fake_post)
    return calls


def test_request_segmentation_packs_lossless_video_and_posts_documented_fields(tmp_path, monkeypatch):
    calls = _stub_transport(monkeypatch)
    frames = tmp_path / "frames"
    result = request_segmentation("http://host:8091", frames, "swan", 77, api_key="TOKEN")
    assert result == {"ok": True}
    assert calls["argv"][:-1] == [
        "ffmpeg",
        "-loglevel",
        "error",
        "-framerate",
        "24",
        "-i",
        str(frames / "%05d.jpg"),
        "-c:v",
        "libx264rgb",
        "-crf",
        "0",
    ]
    assert calls["argv"][-1].endswith("video.mp4")
    assert calls["run_kwargs"] == {"check": True, "timeout": 77}
    assert calls["url"] == "http://host:8091/v1/videos/segmentations"
    post = calls["post_kwargs"]
    assert set(post["files"]) == {"video"}
    assert post["data"] == {"prompt": "swan"}
    assert post["headers"] == {"Authorization": "Bearer TOKEN"}
    assert post["timeout"] == 77


def test_request_segmentation_sends_no_auth_header_without_api_key(tmp_path, monkeypatch):
    calls = _stub_transport(monkeypatch)
    request_segmentation("http://host:8091/v1", tmp_path, "swan", 5)
    assert calls["post_kwargs"]["headers"] is None
    assert calls["url"] == "http://host:8091/v1/videos/segmentations"


def test_main_reports_ffmpeg_timeout_as_failed(tmp_path, monkeypatch, capsys):
    from benchmarks.accuracy.video_segmentation import davis_foreground_j as module

    root = _davis_tree(tmp_path, ["blackswan"])
    monkeypatch.setattr(module.shutil, "which", lambda name: "/usr/bin/ffmpeg")

    def hung(*args, **kwargs):
        raise subprocess.TimeoutExpired("ffmpeg", 1)

    monkeypatch.setattr(module, "request_segmentation", hung)
    assert main(["--davis", str(root), "--sequences", "blackswan"]) == 1
    captured = capsys.readouterr()
    assert "| blackswan (swan) | failed | |" in captured.out
    assert "TimeoutExpired" in captured.err


def _frame_with(mask, frame_index):
    return {"frame_index": frame_index, "instances": [{"id": 0, "score": 0.9, "mask": _encode_rle(mask)}]}


def test_score_sequence_skips_frames_without_annotated_foreground(tmp_path):
    left = np.zeros((4, 6), dtype=bool)
    left[:, :2] = True
    nothing = np.zeros((4, 6), dtype=bool)
    Image.fromarray(np.zeros((4, 6), dtype=np.uint8)).save(tmp_path / "00000.png")
    Image.fromarray(left.astype(np.uint8)).save(tmp_path / "00001.png")
    Image.fromarray(np.zeros((4, 6), dtype=np.uint8)).save(tmp_path / "00002.png")
    result = {
        "height": 4,
        "width": 6,
        "frames": [_frame_with(nothing, 0), _frame_with(left, 1), _frame_with(left, 2)],
    }
    assert score_sequence(result, tmp_path) == [1.0]


def test_score_sequence_raises_when_no_frame_is_annotated(tmp_path):
    for index in range(2):
        Image.fromarray(np.zeros((4, 6), dtype=np.uint8)).save(tmp_path / f"{index:05d}.png")
    nothing = np.zeros((4, 6), dtype=bool)
    result = {"height": 4, "width": 6, "frames": [_frame_with(nothing, 0), _frame_with(nothing, 1)]}
    with pytest.raises(ValueError, match="no frame with annotated foreground"):
        score_sequence(result, tmp_path)


def test_void_pixels_are_ignored_on_both_masks(tmp_path):
    labels = np.zeros((4, 6), dtype=np.uint8)
    labels[:, :2] = 1
    labels[:, 2:4] = 255
    Image.fromarray(labels).save(tmp_path / "00000.png")
    object_and_void = np.zeros((4, 6), dtype=bool)
    object_and_void[:, :4] = True
    result = {"height": 4, "width": 6, "frames": [_frame_with(object_and_void, 0)]}
    assert score_sequence(result, tmp_path) == [1.0]
    missing_object = np.zeros((4, 6), dtype=bool)
    missing_object[:, 2:4] = True
    result = {"height": 4, "width": 6, "frames": [_frame_with(missing_object, 0)]}
    assert score_sequence(result, tmp_path) == [0.0]


def test_count_gt_objects_ignores_void_label(tmp_path):
    labels = np.zeros((4, 6), dtype=np.uint8)
    labels[:, :2] = 1
    labels[:, 2:4] = 255
    Image.fromarray(labels).save(tmp_path / "00000.png")
    assert count_gt_objects(tmp_path) == 1

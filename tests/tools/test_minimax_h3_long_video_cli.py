# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import argparse
import dataclasses
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import regex as re
import requests
from PIL import Image

from tools.minimax_h3 import long_video
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import (
    continuation_inherits_source_canvas,
    resolve_minimax_h3_shape,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe"
)

GUIDE = Path(__file__).resolve().parents[2] / "docs/features/minimax_h3_long_video.md"
CLI = "python tools/minimax_h3/long_video.py"
FILM = ["--base-url", "http://server", "--frames", "640", "--prompt", "p", "--size", "1344x768"]


def server_canvas(fields, extra, canvases):
    args = {**extra, **({"aspect_ratio": fields["aspect_ratio"]} if "aspect_ratio" in fields else {})}
    width, height = (int(fields[key]) if key in fields else None for key in ("width", "height"))
    frames = int(fields["num_frames"])
    sampling = OmniDiffusionSamplingParams(
        width=width, height=height, fps=int(fields["fps"]), num_frames=frames, extra_args=args
    )
    task = extra["task"]
    canvas = resolve_minimax_h3_shape(task, sampling, Image.new("RGB", (1920, 1080)) if task == "fl2va" else None)[:2]
    if continuation_inherits_source_canvas(task, sampling):
        return canvases[extra["continue_from"]]
    for key in ("continue_from", "continue_into"):
        assert key not in extra or canvases[extra[key]] == canvas, f"{key} needs the canvas of {extra[key]}"
    return canvas


def http_response(status, body, url="http://server"):
    response = requests.Response()
    response.status_code, response.url = status, url
    response._content = (body if isinstance(body, str) else json.dumps(body)).encode()
    return response


def job_reply(status, body):
    return http_response(status, body, "http://server/v1/videos/v1")


@dataclasses.dataclass
class FakeServer:
    posts: list = dataclasses.field(default_factory=list)
    frames: dict = dataclasses.field(default_factory=dict)
    canvases: dict = dataclasses.field(default_factory=dict)
    trims: bool = False


@pytest.fixture
def server(monkeypatch):
    state = FakeServer()

    def post(url, files, timeout):
        fields = {name: part[1] for name, part in files if part[0] is None}
        extra = json.loads(fields.pop("extra_params"))
        video_id = f"v{len(state.posts)}"
        state.canvases[video_id] = server_canvas(fields, extra, state.canvases)
        returned = extra.get("continue_return_overlap") and not state.trims
        state.frames[video_id] = int(fields["num_frames"]) + (extra["continue_overlap_frames"] if returned else 0)
        uploads = [(name, part[0], part[1].read(), part[2]) for name, part in files if part[0] is not None]
        state.posts.append({"url": url, "fields": fields, "extra_params": extra, "uploads": uploads})
        return http_response(200, {"id": video_id})

    monkeypatch.setattr(long_video.requests, "post", post)
    monkeypatch.setattr(long_video, "wait", lambda *args: None)
    monkeypatch.setattr(
        long_video, "download", lambda base, video_id, path: path.write_text(str(state.frames[video_id]))
    )
    monkeypatch.setattr(long_video, "video_frames", lambda path: int(path.read_text()))
    return state


@pytest.fixture
def film(server, monkeypatch, tmp_path):
    monkeypatch.setattr(long_video, "splice", lambda out_dir: out_dir / "film.mp4")
    out = tmp_path / "job"
    long_video.main(["run", "--out-dir", str(out), *FILM])
    return out


def job_manifest(plan, extra_params, images=()):
    return {
        "base_url": "http://server",
        "plan": plan,
        "request": {"fields": {"width": "1344", "height": "768"}, "extra_params": extra_params, "images": list(images)},
        "hops": [{} for _ in plan["hops"]],
    }


def video_ids(out):
    return [entry.get("video_id") for entry in long_video.load_manifest(out)["hops"]]


def regenerate_hint(start):
    gone = "the server holds no completed v1, the clip of hop 1, because its latents expired, were evicted or deleted"
    first = " \\(from hop 0, the shot's first hop, if hop 1's own source is gone too\\)" if start else ""
    return f"{gone}, or are not finished; regenerate from hop {start} with regen --hop {start} --onward{first}$"


def synthetic_clip(path, frames, color, start=0, sample_rate=32000):
    seconds = frames / 24
    video = (f"color=c={color}:" if color else "testsrc=") + f"s=64x64:r=24:d={seconds}"
    wave = f"0.5*sin(2*PI*440*(t+{start / 24}))"
    tone = f"aevalsrc={wave}|{wave}:s={sample_rate}:d={seconds}"
    encode = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k"]
    long_video.ffmpeg("-f", "lavfi", "-i", video, "-f", "lavfi", "-i", tone, *encode, str(path))


def rgb_frames(path):
    pixels = long_video.ffmpeg("-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
    return np.frombuffer(pixels, np.uint8).reshape(-1, 64, 64, 3)


def windows(plan):
    return [hop["window"] for hop in plan["hops"]]


def keeps(plan):
    return [hop["keep"] for hop in plan["hops"]]


def segments(*items):
    return [{"duration": duration, "prompt": prompt} for duration, prompt in items]


def test_film_audio_crossfades_inside_the_overlap(monkeypatch, tmp_path):
    plan = long_video.plan_film(500, prompt="p")
    assert keeps(plan) == [[0, 266], [11, 245]]
    pieces = long_video.splice_pieces(plan)
    ramp = np.tile(np.arange(20000, dtype=np.float32), (2, 1))
    monkeypatch.setattr(long_video, "decode_audio", lambda path, rate: ramp)
    track = long_video.film_audio(plan, pieces, [tmp_path / "a.mp4", tmp_path / "b.mp4"], 1200)
    assert track.shape == (2, 25000)
    assert np.array_equal(track[0, :13300], np.arange(13300))
    assert np.array_equal(track[0, 13318:], np.arange(13318, 25000) - 13300 + 550)
    fade = np.arange(18) / 18
    assert np.allclose(track[0, 13300:13318], (13300 + np.arange(18)) * (1 - fade) + (550 + np.arange(18)) * fade)


def test_film_audio_crossfades_hard_cuts(monkeypatch, tmp_path):
    plan = long_video.plan_film(segments=segments((5, "a"), (5, "b")))
    pieces = long_video.splice_pieces(plan)
    level = {"a.mp4": 1.0, "b.mp4": 0.5}
    monkeypatch.setattr(
        long_video, "decode_audio", lambda path, rate: np.full((2, 6 * rate), level[path.name], np.float32)
    )
    track = long_video.film_audio(plan, pieces, [tmp_path / "a.mp4", tmp_path / "b.mp4"], 1000)
    assert track.shape == (2, 10000)
    assert np.all(track[:, :5000] == 1.0) and np.all(track[:, 5030:] == 0.5)
    assert np.allclose(track[0, 5000:5030], 1.0 - 0.5 * np.arange(30) / 30)


def test_request_template():
    args = argparse.Namespace(
        extra_params='{"sampler": "euler"}', task="ref2va", field=["flow_shift=12"], size="1344x768", image=[]
    )
    assert long_video.request_template(args) == {
        "fields": {"flow_shift": "12", "width": "1344", "height": "768"},
        "extra_params": {"sampler": "euler", "task": "ref2va", "video_codec_options": long_video.LOSSLESS_CLIPS},
        "images": [],
    }
    args.extra_params = '{"video_codec_options": {"crf": "12"}}'
    assert long_video.request_template(args)["extra_params"]["video_codec_options"] == {"crf": "12"}
    args.extra_params = '{"continue_return_overlap": false, "duration": 5, "task": "t2va"}'
    with pytest.raises(ValueError, match="may not set continue_return_overlap, duration, task"):
        long_video.request_template(args)
    args.extra_params, args.field = None, ["num_frames=10", "seconds=4"]
    with pytest.raises(ValueError, match="--field may not set num_frames, seconds"):
        long_video.request_template(args)
    for field in ("flow_shift", "=12"):
        args.field = [field]
        with pytest.raises(ValueError, match=f"--field takes KEY=VALUE, got '{field}'"):
            long_video.request_template(args)


@pytest.mark.parametrize(
    ("task", "size", "field", "extra_params", "expected"),
    [
        ("t2va", "1344x768", [], None, "16:9"),
        ("fl2va", "960x544", [], None, "16:9"),
        ("t2va", "768x1344", [], None, "9:16"),
        ("t2va", "768x768", [], None, "1:1"),
        ("t2va", "1344x768", ["aspect_ratio=9:16"], None, "9:16"),
        ("t2va", "1344x768", [], '{"aspect_ratio": "1:1"}', None),
        ("t2va", None, [], None, None),
        ("ref2va", "1344x768", [], None, None),
    ],
)
def test_size_sends_an_aspect_ratio_for_t2va_and_fl2va(task, size, field, extra_params, expected):
    request = long_video.request_template(
        argparse.Namespace(extra_params=extra_params, task=task, field=field, size=size, image=[])
    )
    assert request["fields"].get("aspect_ratio") == expected
    if size:
        width, height = size.split("x")
        canvas = server_canvas({**request["fields"], "fps": "24", "num_frames": "124"}, request["extra_params"], {})
        assert canvas == (int(height), int(width))


def test_generate_sends_one_request_per_hop(server, tmp_path):
    plan = long_video.plan_film(500, prompt="p", task="ref2va")
    image = tmp_path / "character.png"
    image.write_bytes(b"png")
    manifest = job_manifest(plan, {"task": "ref2va"}, [str(image)])
    args = argparse.Namespace(poll_seconds=0, timeout=1)
    for index in range(2):
        manifest["hops"][index] = long_video.generate(
            tmp_path, manifest, index, args, reroll=0, prompt=None, regenerate=False
        )
    assert manifest["hops"][1] == {
        "video_id": "v1",
        "file": "hop_001_r0.mp4",
        "reroll": 0,
        "prompt": "p",
        "continue_from": "v0",
    }
    post = server.posts[1]
    assert post["url"] == "http://server/v1/videos"
    assert post["uploads"] == [("input_references", "character.png", b"png", "image/png")]
    assert post["fields"] == {
        "width": "1344",
        "height": "768",
        "prompt": "p",
        "num_frames": "255",
        "fps": "24",
        "seed": "10007",
    }
    assert post["extra_params"] == {
        "task": "ref2va",
        "continue_from": "v0",
        "continue_overlap_frames": 22,
        "continuation_pin": "video",
        "continue_return_overlap": True,
    }
    server.trims = True
    with pytest.raises(RuntimeError, match="^hop 1: v2 returned 255 frames, the plan expects 277; "):
        long_video.generate(tmp_path, manifest, 1, args, reroll=1, prompt=None, regenerate=True)
    assert len(server.posts) == 3


@pytest.mark.parametrize(
    "refusal",
    [
        "MiniMax H3 timeline guides require base H3 weights or FastH3 Omni",
        "MiniMax H3 timeline guides require cache-free execution; use quality=lossless",
        "MiniMax H3 timeline guides do not support cache acceleration",
        "MiniMax H3 timeline guides do not support active LoRA with startup-merge",
    ],
)
def test_a_refused_continue_into_suggests_onward(server, monkeypatch, tmp_path, refusal):
    manifest = job_manifest(long_video.plan_film(500, prompt="p", task="ref2va"), {"task": "ref2va"})
    args = argparse.Namespace(poll_seconds=0, timeout=1)
    for index in range(2):
        manifest["hops"][index] = long_video.generate(
            tmp_path, manifest, index, args, reroll=0, prompt=None, regenerate=False
        )

    def refuse(base_url, video_id, poll_seconds, timeout):
        raise long_video.RequestRefusedError(f"{video_id} failed (400): {refusal}")

    monkeypatch.setattr(long_video, "wait", refuse)
    onward = "the server refused continue_into: regenerate with --onward instead"
    with pytest.raises(RuntimeError, match=f"^v2 failed \\(400\\): {re.escape(refusal)}\n{onward}$"):
        long_video.generate(tmp_path, manifest, 0, args, reroll=1, prompt=None, regenerate=True)
    assert server.posts[-1]["extra_params"]["continue_into"] == "v1"


def test_other_failures_keep_the_servers_message(server, monkeypatch, tmp_path):
    manifest = job_manifest(long_video.plan_film(500, prompt="p", task="ref2va"), {"task": "ref2va"})
    args = argparse.Namespace(poll_seconds=0, timeout=1)
    for index in range(2):
        manifest["hops"][index] = long_video.generate(
            tmp_path, manifest, index, args, reroll=0, prompt=None, regenerate=False
        )
    refusal = "MiniMax H3 timeline guides do not support cache acceleration"
    codes = [500, 400]

    def fail(base_url, video_id, poll_seconds, timeout):
        code = codes.pop(0)
        message = f"{video_id} failed ({code}): {refusal if code == 400 else 'out of memory'}"
        raise long_video.RequestRefusedError(message) if code == 400 else RuntimeError(message)

    monkeypatch.setattr(long_video, "wait", fail)
    with pytest.raises(RuntimeError, match="^v2 failed \\(500\\): out of memory$"):
        long_video.generate(tmp_path, manifest, 0, args, reroll=1, prompt=None, regenerate=True)
    assert server.posts[-1]["extra_params"]["continue_into"] == "v1"
    with pytest.raises(RuntimeError, match=f"^v3 failed \\(400\\): {refusal}$"):
        long_video.generate(tmp_path, manifest, 0, args, reroll=2, prompt=None, regenerate=False)
    assert "continue_into" not in server.posts[-1]["extra_params"]


def test_fl2va_sends_the_first_frame_with_the_first_hop_only(server, tmp_path):
    image = tmp_path / "first.png"
    image.write_bytes(b"png")
    args = argparse.Namespace(
        extra_params=None, task=None, reference_video=None, field=[], size=None, image=[str(image)]
    )
    request = long_video.request_template(args)
    assert request["extra_params"] == {"task": "fl2va", "video_codec_options": long_video.LOSSLESS_CLIPS}
    plan = long_video.plan_film(480, prompt="p", task=long_video.job_task(args))
    assert windows(plan) == [175, 175, 175]
    manifest = job_manifest(plan, request["extra_params"], request["images"])
    run = argparse.Namespace(poll_seconds=0, timeout=1)
    for index in range(3):
        manifest["hops"][index] = long_video.generate(
            tmp_path, manifest, index, run, reroll=0, prompt=None, regenerate=False
        )
    long_video.generate(tmp_path, manifest, 0, run, reroll=1, prompt=None, regenerate=True)
    long_video.generate(tmp_path, manifest, 1, run, reroll=1, prompt=None, regenerate=True)
    sent = [(post["extra_params"]["task"], [upload[1] for upload in post["uploads"]]) for post in server.posts]
    assert sent == [("fl2va", ["first.png"]), ("t2va", []), ("t2va", []), ("fl2va", ["first.png"]), ("t2va", [])]
    assert server.posts[3]["extra_params"]["continue_into"] == "v1"
    long_video.check_first_frame(plan, request)
    for images, extra in (
        ([str(image)] * 2, {"task": "fl2va"}),
        ([str(image)], {"task": "fl2va", "frame_indices": [-1]}),
    ):
        with pytest.raises(ValueError, match="an FL2VA plan of several hops takes one first-frame image"):
            long_video.check_first_frame(plan, {"images": images, "extra_params": extra})
    one_shot = long_video.plan_film(300, prompt="p", task="fl2va")
    long_video.check_first_frame(one_shot, {"images": [str(image)] * 2, "extra_params": {"task": "fl2va"}})
    tasks = [
        long_video.job_task(argparse.Namespace(task=task, reference_video=video, image=images))
        for task, video, images in (
            (None, "ref.mp4", ["a.png"]),
            (None, None, ["a.png"]),
            (None, None, []),
            ("ref2va", None, ["a.png"]),
        )
    ]
    assert tasks == ["ref2va", "fl2va", "t2va", "ref2va"]


def test_run_records_every_hop_and_refuses_an_existing_manifest(capsys, film, server):
    assert capsys.readouterr().err == ""
    manifest = long_video.load_manifest(film)
    assert sorted(manifest) == ["base_url", "film", "hops", "plan", "request"]
    assert manifest["plan"] == long_video.plan_film(640, prompt="p", task="t2va")
    assert video_ids(film) == ["v0", "v1", "v2"]
    with pytest.raises(SystemExit, match="manifest.json exists"):
        long_video.main(["run", "--out-dir", str(film), "--frames", "640", "--prompt", "p"])
    assert len(server.posts) == 3


def test_resume_makes_the_missing_hop(film, server):
    manifest = long_video.load_manifest(film)
    manifest["hops"][2] = {}
    long_video.save_manifest(film, manifest)
    long_video.main(["run", "--out-dir", str(film), "--resume"])
    assert video_ids(film) == ["v0", "v1", "v3"]
    assert server.posts[-1]["extra_params"]["continue_from"] == "v1"


def test_resume_warns_about_ignored_options(film, server, capsys):
    manifest = long_video.load_manifest(film)
    manifest["hops"][2] = {}
    long_video.save_manifest(film, manifest)
    capsys.readouterr()
    long_video.main(["run", "--out-dir", str(film), "--resume", "--frames", "900", "--prompt", "q", "--size", "64x64"])
    warning = "warning: run --resume keeps the manifest's plan; ignoring --frames, --prompt, --size"
    assert capsys.readouterr().err == f"{warning}\n"
    assert (server.posts[-1]["fields"]["prompt"], server.posts[-1]["fields"]["width"]) == ("p", "1344")
    long_video.main(["run", "--out-dir", str(film), "--resume"])
    assert capsys.readouterr().err == ""


def test_regen_sends_continue_into_and_keeps_the_history(film, server):
    long_video.main(["regen", "--out-dir", str(film), "--hop", "1", "--prompt", "q"])
    assert server.posts[-1]["extra_params"] == {
        "task": "t2va",
        "video_codec_options": {"crf": "0", "preset": "ultrafast", "threads": "0"},
        "continue_from": "v0",
        "continue_into": "v2",
        "continue_overlap_frames": 22,
        "continuation_pin": "video",
        "continue_return_overlap": True,
    }
    manifest = long_video.load_manifest(film)
    assert manifest["hops"][1] == {
        "video_id": "v3",
        "file": "hop_001_r1.mp4",
        "reroll": 1,
        "prompt": "q",
        "continue_from": "v0",
        "continue_into": "v2",
        "history": [{"video_id": "v1", "file": "hop_001_r0.mp4", "reroll": 0, "prompt": "p"}],
    }
    assert video_ids(film) == ["v0", "v3", "v2"] and long_video.unmade_hops(manifest) == []


def test_regen_onward_regenerates_the_rest_of_the_shot(film, server):
    long_video.main(["regen", "--out-dir", str(film), "--hop", "1", "--prompt", "q"])
    long_video.main(["regen", "--out-dir", str(film), "--hop", "1", "--onward"])
    assert [post["extra_params"]["continue_from"] for post in server.posts[-2:]] == ["v0", "v4"]
    assert not any("continue_into" in post["extra_params"] for post in server.posts[-2:])
    hops = long_video.load_manifest(film)["hops"]
    assert [(hop["video_id"], hop["reroll"], hop["prompt"]) for hop in hops] == [
        ("v0", 0, "p"),
        ("v4", 2, "q"),
        ("v5", 1, "p"),
    ]
    assert [[old["video_id"] for old in hop.get("history", [])] for hop in hops] == [[], ["v1", "v3"], ["v2"]]


def test_regen_refuses_a_hop_outside_the_plan_or_without_a_clip(film, server):
    for hop in ("3", "-1"):
        with pytest.raises(SystemExit, match=f"^error: --hop {hop} is outside the plan's hops 0 to 2$"):
            long_video.main(["regen", "--out-dir", str(film), "--hop", hop])
    manifest = long_video.load_manifest(film)
    manifest["hops"][2] = {}
    long_video.save_manifest(film, manifest)
    with pytest.raises(SystemExit, match="^error: hop 2 has no clip yet: finish the film with run --resume first$"):
        long_video.main(["regen", "--out-dir", str(film), "--hop", "2"])
    assert len(server.posts) == 3
    long_video.main(["regen", "--out-dir", str(film), "--hop", "1", "--onward"])
    hops = long_video.load_manifest(film)["hops"]
    assert [(hop["video_id"], hop["reroll"], len(hop.get("history", []))) for hop in hops] == [
        ("v0", 0, 0),
        ("v3", 1, 1),
        ("v4", 0, 0),
    ]
    assert server.posts[-1]["extra_params"]["continue_from"] == "v3"


@pytest.mark.parametrize(
    ("argv", "refusal"),
    [(["--hop", "3"], "outside the plan's hops"), (["--hop", "1", "--reroll", "0"], "already has a clip of re-roll 0")],
)
def test_a_refused_regen_keeps_the_manifest_base_url(film, server, argv, refusal):
    with pytest.raises(SystemExit, match=refusal):
        long_video.main(["regen", "--out-dir", str(film), "--base-url", "http://other", *argv])
    assert long_video.load_manifest(film)["base_url"] == "http://server"
    assert len(server.posts) == 3


def test_an_expired_source_names_the_hop_to_regenerate_from(film, server, monkeypatch):
    accept = long_video.requests.post

    def post(url, files, timeout):
        extra = json.loads(dict((name, part[1]) for name, part in files if part[0] is None)["extra_params"])
        for key in ("continue_from", "continue_into"):
            if extra.get(key) == "v1":
                detail = f"{key} video 'v1' is unknown, expired or has not completed."
                return http_response(400, {"detail": detail})
        return accept(url, files, timeout)

    monkeypatch.setattr(long_video.requests, "post", post)
    manifest = long_video.load_manifest(film)
    manifest["hops"][2] = {}
    long_video.save_manifest(film, manifest)
    with pytest.raises(SystemExit, match=f"continue_from video 'v1' is unknown.*\n{regenerate_hint(1)}"):
        long_video.main(["run", "--out-dir", str(film), "--resume"])
    with pytest.raises(SystemExit, match=f"continue_into video 'v1' is unknown.*\n{regenerate_hint(0)}"):
        long_video.main(["regen", "--out-dir", str(film), "--hop", "0"])
    long_video.main(["regen", "--out-dir", str(film), "--hop", "1", "--onward"])
    assert video_ids(film) == ["v0", "v3", "v4"]
    assert [post["extra_params"]["continue_from"] for post in server.posts[-2:]] == ["v0", "v3"]


@pytest.mark.parametrize("key", ["continue_from", "continue_into"])
def test_a_worker_refusal_of_an_evicted_source_names_the_hop(film, monkeypatch, key):
    reason = "the video is unknown, was not generated by this server, or was evicted"

    def fail(base_url, video_id, poll_seconds, timeout):
        message = f"MiniMax H3 has no cached latents for {key}='v1'; {reason}"
        raise long_video.RequestRefusedError(f"{video_id} failed (400): {message}")

    monkeypatch.setattr(long_video, "wait", fail)
    hop, start = (2, 1) if key == "continue_from" else (0, 0)
    with pytest.raises(SystemExit, match=f"no cached latents for {key}='v1'.*\n{regenerate_hint(start)}"):
        long_video.main(["regen", "--out-dir", str(film), "--hop", str(hop)])
    assert video_ids(film) == ["v0", "v1", "v2"]


def test_regen_onward_in_an_unfinished_multi_shot_film_leaves_later_shots_to_resume(
    server, monkeypatch, tmp_path, capsys
):
    spliced = []
    real_splice = long_video.splice

    def fake_splice(out_dir):
        spliced.append(out_dir)
        return out_dir / "film.mp4"

    monkeypatch.setattr(long_video, "splice", fake_splice)
    board = tmp_path / "board.json"
    board.write_text(json.dumps({"type": "segments", "segments": segments((20, "a"), (10, "b"))}))
    out = tmp_path / "job"
    flags = f"--base-url http://server --storyboard {board} --task t2va --size 1344x768".split()
    long_video.main(["run", "--out-dir", str(out), *flags])
    manifest = long_video.load_manifest(out)
    starts = [index for index, hop in enumerate(manifest["plan"]["hops"]) if hop["parent"] is None]
    assert len(starts) == 2 and starts[1] >= 2
    last = starts[1] - 1
    for index in range(last, len(manifest["hops"])):
        manifest["hops"][index] = {}
    long_video.save_manifest(out, manifest)
    spliced.clear()
    long_video.main(["regen", "--out-dir", str(out), "--hop", str(last - 1), "--onward"])
    hops = long_video.load_manifest(out)["hops"]
    assert all(hops[index].get("file") for index in range(starts[1]))
    assert not any(hops[index].get("file") for index in range(starts[1], len(hops)))
    unmade = ", ".join(map(str, range(starts[1], len(hops))))
    assert (
        f"not spliced: no up-to-date clip for hop {unmade}; finish the film with run --resume"
        in capsys.readouterr().err
    )
    assert spliced == []
    monkeypatch.setattr(long_video, "splice", real_splice)
    with pytest.raises(
        SystemExit, match=f"^error: no up-to-date clip for hop {unmade}: finish the film with run --resume$"
    ):
        long_video.main(["splice", "--out-dir", str(out)])
    monkeypatch.setattr(long_video, "splice", fake_splice)
    long_video.main(["run", "--out-dir", str(out), "--resume"])
    assert all(entry.get("file") for entry in long_video.load_manifest(out)["hops"]) and spliced == [out]


def test_regen_never_reuses_a_reroll_of_the_hop(film, server):
    long_video.main(["regen", "--out-dir", str(film), "--hop", "1", "--reroll", "5"])
    long_video.main(["regen", "--out-dir", str(film), "--hop", "1", "--reroll", "1"])
    posts = len(server.posts)
    for used in ("0", "1", "5"):
        with pytest.raises(
            SystemExit, match=f"^error: hop 1 already has a clip of re-roll {used}: pick another --reroll$"
        ):
            long_video.main(["regen", "--out-dir", str(film), "--hop", "1", "--reroll", used])
    assert len(server.posts) == posts
    long_video.main(["regen", "--out-dir", str(film), "--hop", "1"])
    hop = long_video.load_manifest(film)["hops"][1]
    assert (hop["reroll"], hop["file"]) == (6, "hop_001_r6.mp4")
    assert [old["reroll"] for old in hop["history"]] == [0, 5, 1]
    assert {old["file"] for old in hop["history"]} == {"hop_001_r0.mp4", "hop_001_r5.mp4", "hop_001_r1.mp4"}


def test_guide_commands_run_as_written(server, monkeypatch, tmp_path):
    monkeypatch.setattr(long_video, "splice", lambda out_dir: out_dir / "film.mp4")
    monkeypatch.chdir(tmp_path)
    guide = GUIDE.read_text()
    (tmp_path / "storyboard.json").write_text(guide.split("<<'EOF'\n")[1].split("\nEOF")[0])
    lines = guide.replace("\\\n", "").splitlines()
    commands = [shlex.split(line)[2:] for line in lines if line.startswith(CLI)]
    runs = [argv for argv in commands if "--reference-video" not in argv]
    assert [argv[0] for argv in runs] == ["plan", "run", "regen", "run"]
    for argv in runs:
        long_video.main(argv)
    assert len(server.posts) == 9
    assert {
        (post["fields"]["width"], post["fields"]["height"], post["fields"]["aspect_ratio"]) for post in server.posts
    } == {("1344", "768", "16:9")}


def test_every_ref2va_hop_sends_the_size(server, monkeypatch, tmp_path):
    monkeypatch.setattr(long_video, "splice", lambda out_dir: out_dir / "film.mp4")
    image = tmp_path / "character.png"
    image.write_bytes(b"png")
    out = str(tmp_path / "job")
    long_video.main(f"run --out-dir {out} --frames 640 --prompt p --task ref2va --size 832x480 --image {image}".split())
    long_video.main(["regen", "--out-dir", out, "--hop", "1"])
    long_video.main(["regen", "--out-dir", out, "--hop", "0", "--onward"])
    assert [sorted(set(post["extra_params"]) & {"continue_from", "continue_into"}) for post in server.posts] == [
        [],
        ["continue_from"],
        ["continue_from"],
        ["continue_from", "continue_into"],
        [],
        ["continue_from"],
        ["continue_from"],
    ]
    assert {(post["fields"]["width"], post["fields"]["height"]) for post in server.posts} == {("832", "480")}
    assert not any("aspect_ratio" in post["fields"] for post in server.posts)


def test_plan_command(tmp_path, capsys):
    shots = segments((6, "a"), (20, "b"), (4, "c"))
    storyboard = tmp_path / "storyboard.json"
    storyboard.write_text(json.dumps({"type": "segments", "segments": shots}))
    long_video.main(["plan", "--storyboard", str(storyboard), "--opening", "Dawn."])
    assert json.loads(capsys.readouterr().out) == long_video.plan_film(segments=shots, task="t2va", opening="Dawn.")
    long_video.main(["plan", "--duration", "40", "--prompt", "p", "--task", "fl2va"])
    assert json.loads(capsys.readouterr().out) == long_video.plan_film(960, prompt="p", task="fl2va")
    long_video.main(["plan", "--duration", "20", "--prompt", "p", "--image", "first.png"])
    assert json.loads(capsys.readouterr().out) == long_video.plan_film(480, prompt="p", task="fl2va")
    long_video.main(["plan", "--frames", "500", "--prompt", "p", "--hops", "124,300,150", "--split", "always"])
    custom = json.loads(capsys.readouterr().out)
    assert windows(custom) == [124, 277, 175]
    assert custom["warnings"] == ["hop 1: window 300 snapped to 277", "hop 2: window 150 snapped to 175"]
    with pytest.raises(SystemExit, match="error: split=never: 960 frames exceed one request of 362"):
        long_video.main(["plan", "--duration", "40", "--prompt", "p", "--split", "never"])
    for board in (json.dumps({"segments": shots}), "[1, 2]"):
        storyboard.write_text(board)
        with pytest.raises(SystemExit, match="^error: the storyboard must be "):
            long_video.main(["plan", "--storyboard", str(storyboard)])
    storyboard.write_text(json.dumps({"type": "segments", "segments": [5]}))
    with pytest.raises(SystemExit, match="^error: segment 0: must be an object with a duration and a prompt$"):
        long_video.main(["plan", "--storyboard", str(storyboard)])


def test_an_unreachable_server_ends_run_with_the_error(server, monkeypatch, tmp_path):
    monkeypatch.setattr(long_video, "splice", lambda out_dir: out_dir / "film.mp4")
    accept = long_video.requests.post

    def refuse(url, files, timeout):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(long_video.requests, "post", refuse)
    out = tmp_path / "job"
    with pytest.raises(SystemExit, match="^error: connection refused$"):
        long_video.main(["run", "--out-dir", str(out), *FILM])
    assert long_video.load_manifest(out)["hops"][0] == {}
    monkeypatch.setattr(long_video.requests, "post", accept)
    long_video.main(["run", "--out-dir", str(out), "--resume"])
    assert video_ids(out) == ["v0", "v1", "v2"]


@pytest.mark.parametrize("body", [{"object": "video"}, []])
def test_a_reply_without_a_job_id_ends_the_run(monkeypatch, tmp_path, body):
    monkeypatch.setattr(long_video.requests, "post", lambda url, files, timeout: http_response(200, body))
    out = tmp_path / "job"
    message = f"^error: POST /v1/videos returned no job id: {re.escape(json.dumps(body))}$"
    with pytest.raises(SystemExit, match=message):
        long_video.main(["run", "--out-dir", str(out), *FILM])
    assert long_video.load_manifest(out)["hops"][0] == {}


@pytest.mark.parametrize("command", ["run", "regen"])
@pytest.mark.parametrize("option", ["--poll-seconds", "--timeout"])
@pytest.mark.parametrize("value", ["-1", "-0.5", "nan", "inf", "1e400", "soon"])
def test_poll_seconds_and_timeout_take_finite_seconds(server, tmp_path, capsys, command, option, value):
    out = tmp_path / "job"
    rest = FILM if command == "run" else ["--hop", "0"]
    with pytest.raises(SystemExit) as refused:
        long_video.main([command, "--out-dir", str(out), *rest, f"{option}={value}"])
    assert refused.value.code == 2
    expected = f"argument {option}: expected a finite number of seconds of at least 0, got {value!r}"
    assert expected in capsys.readouterr().err
    assert not out.exists() and server.posts == []


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "1e400", "soon"])
def test_duration_takes_finite_seconds(capsys, value):
    with pytest.raises(SystemExit) as refused:
        long_video.main(["plan", f"--duration={value}", "--prompt", "p"])
    assert refused.value.code == 2
    expected = f"argument --duration: expected a finite number of seconds of at least 0, got {value!r}"
    assert expected in capsys.readouterr().err


def test_a_duration_too_long_to_count_in_frames_is_refused():
    with pytest.raises(SystemExit, match=r"--duration 1e\+307 s is too long to plan"):
        long_video.main(["plan", "--duration=1e307", "--prompt", "p"])


def test_a_regen_refused_before_its_request_keeps_the_manifest_base_url(film, server):
    manifest = long_video.load_manifest(film)
    manifest["hops"][2] = {}
    long_video.save_manifest(film, manifest)
    with pytest.raises(SystemExit, match="hop 1 needs the video id of hop 2"):
        long_video.main(["regen", "--out-dir", str(film), "--base-url", "http://other", "--hop", "1"])
    assert long_video.load_manifest(film)["base_url"] == "http://server"
    assert len(server.posts) == 3


def test_a_zero_timeout_leaves_a_running_job_to_resume(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(long_video.requests, "post", lambda url, files, timeout: job_reply(200, '{"id": "v1"}'))
    monkeypatch.setattr(long_video.requests, "get", lambda url, timeout: job_reply(200, '{"status": "queued"}'))
    out = tmp_path / "job"
    argv = ["run", "--duration", "8", "--prompt", "p", "--out-dir", str(out), "--poll-seconds", "0", "--timeout", "0"]
    with pytest.raises(SystemExit, match="^error: v1 is still queued after 0 s$"):
        long_video.main(argv)
    assert "v1 keeps running: run --resume waits for it" in capsys.readouterr().err
    assert long_video.load_manifest(out)["hops"][0]["pending"]["video_id"] == "v1"


@pytest.mark.parametrize("size", ["1344", "0x0", "1344x0", "x768", "1344x768x2", "1344.5x768", "wide"])
def test_size_takes_two_positive_integers(server, tmp_path, capsys, size):
    out = tmp_path / "job"
    with pytest.raises(SystemExit) as refused:
        long_video.main(["run", "--out-dir", str(out), "--frames", "640", "--prompt", "p", "--size", size])
    assert refused.value.code == 2
    expected = f"argument --size: expected WIDTHxHEIGHT with two positive integers, got {size!r}"
    assert expected in capsys.readouterr().err
    assert not out.exists() and server.posts == []


def test_size_is_normalized(server, monkeypatch, tmp_path):
    monkeypatch.setattr(long_video, "splice", lambda out_dir: out_dir / "film.mp4")
    argv = ["run", "--out-dir", str(tmp_path / "job"), "--frames", "640", "--prompt", "p", "--size", "1344X0768"]
    long_video.main(argv)
    assert {(post["fields"]["width"], post["fields"]["height"]) for post in server.posts} == {("1344", "768")}


@pytest.mark.parametrize(
    ("argv", "removed"),
    [
        (["plan", "--frames", "500", "--hop-logic", "auto"], "--hop-logic auto"),
        (["plan", "--frames", "500", "--no-return-overlap"], "--no-return-overlap"),
        (["plan", "--frames", "500", "--base-url", "http://server"], "--base-url http://server"),
        (["run", "--frames", "500", "--hop-logic", "custom"], "--hop-logic custom"),
        (["run", "--frames", "500", "--no-return-overlap"], "--no-return-overlap"),
        (["regen", "--hop", "1", "--window", "277"], "--window 277"),
    ],
)
def test_removed_options_are_refused(server, tmp_path, capsys, argv, removed):
    if argv[0] != "plan":
        argv = [argv[0], "--out-dir", str(tmp_path / "job"), *argv[1:]]
    with pytest.raises(SystemExit) as refused:
        long_video.main(argv)
    assert refused.value.code == 2
    assert f"error: unrecognized arguments: {removed}" in capsys.readouterr().err
    assert server.posts == []


def test_no_command_reads_the_server_capabilities(server, monkeypatch, tmp_path):
    monkeypatch.setattr(long_video, "splice", lambda out_dir: out_dir / "film.mp4")
    gets = []
    monkeypatch.setattr(long_video.requests, "get", lambda url, **kwargs: gets.append(url))
    out = str(tmp_path / "job")
    long_video.main(["plan", "--frames", "640", "--prompt", "p"])
    long_video.main(["run", "--out-dir", out, *FILM])
    long_video.main(["run", "--out-dir", out, "--resume"])
    long_video.main(["regen", "--out-dir", out, "--hop", "1"])
    assert gets == [] and len(server.posts) == 4


def test_the_script_runs_without_vllm_omni(tmp_path):
    program = (
        "import runpy, sys; sys.modules['vllm_omni'] = None; sys.argv = sys.argv[1:]; "
        "runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", program, long_video.__file__, "plan", "--frames", "500", "--prompt", "p"],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
    )
    assert completed.returncode == 0, completed.stderr
    assert windows(json.loads(completed.stdout)) == [277, 277]


def test_wait_reports_the_server_error(monkeypatch):
    error = {"code": 400, "message": "t2va requires an explicit aspect_ratio"}
    replies = [job_reply(200, '{"status": "in_progress"}'), job_reply(400, {"status": "failed", "error": error})]
    monkeypatch.setattr(long_video.requests, "get", lambda url, timeout: replies.pop(0))
    refused = "^v1 failed \\(400\\): t2va requires an explicit aspect_ratio$"
    with pytest.raises(long_video.RequestRefusedError, match=refused):
        long_video.wait("http://server", "v1", 0, 60)
    replies.append(job_reply(500, {"status": "failed", "error": {"code": 500, "message": "out of memory"}}))
    with pytest.raises(RuntimeError, match="^v1 failed \\(500\\): out of memory$") as failed:
        long_video.wait("http://server", "v1", 0, 60)
    assert not isinstance(failed.value, long_video.RequestRefusedError)
    for status, body in ((404, '{"detail": "Video not found"}'), (502, "Bad Gateway")):
        replies.append(job_reply(status, body))
        with pytest.raises(requests.HTTPError, match=f"{status} "):
            long_video.wait("http://server", "v1", 0, 60)
    replies.append(job_reply(200, '{"id": "v1"}'))
    with pytest.raises(RuntimeError, match="^v1 has an unknown status: None$"):
        long_video.wait("http://server", "v1", 0, 60)
    replies.append(job_reply(500, {"status": "failed", "error": "out of memory"}))
    with pytest.raises(RuntimeError, match="^v1 failed \\(None\\): out of memory$"):
        long_video.wait("http://server", "v1", 0, 60)
    for failed_job in ({"status": "failed"}, {"status": "failed", "error": 42}):
        replies.append(job_reply(500, failed_job))
        with pytest.raises(RuntimeError, match="^v1 failed \\(None\\): None$"):
            long_video.wait("http://server", "v1", 0, 60)
    for body in ("[]", "null", '"in_progress"'):
        replies.append(job_reply(200, body))
        with pytest.raises(RuntimeError, match=f"^v1 returned no job: {re.escape(body)}$"):
            long_video.wait("http://server", "v1", 0, 60)
    replies.append(job_reply(502, "[]"))
    with pytest.raises(requests.HTTPError, match="^502 "):
        long_video.wait("http://server", "v1", 0, 60)
    replies.append(job_reply(200, '{"status": "completed"}'))
    long_video.wait("http://server", "v1", 0, 60)
    assert replies == []


@pytest.mark.parametrize(("status", "kept"), [(200, False), (502, True)])
def test_a_status_reply_that_is_not_a_job_object(monkeypatch, tmp_path, capsys, status, kept):
    """A successful status reply that is not a JSON object drops the recorded job; a failed one keeps it.

    A 2xx reply that is not an object names no job state to wait for, so ``wait`` raises RuntimeError as
    for an unknown status, and ``generate`` drops the record so that the next command submits the hop
    again. The HTTP status is checked first, so under a 502 it is a failed poll like any other and the
    record stays for ``run --resume``.
    """
    monkeypatch.setattr(long_video.requests, "post", lambda url, files, timeout: job_reply(200, '{"id": "v1"}'))
    monkeypatch.setattr(long_video.requests, "get", lambda url, timeout: job_reply(status, "[]"))
    out = tmp_path / "job"
    error = "v1 returned no job: \\[\\]" if status == 200 else "502 Server Error: None for url: http://server/"
    with pytest.raises(SystemExit, match=f"^error: {error}"):
        long_video.main(["run", "--duration", "8", "--task", "t2va", "--prompt", "p", "--out-dir", str(out)])
    assert ("v1 keeps running: run --resume waits for it" in capsys.readouterr().err) == kept
    pending = long_video.load_manifest(out)["hops"][0].get("pending")
    assert (pending or {}).get("video_id") == ("v1" if kept else None)


def test_run_ends_with_the_job_error(monkeypatch, tmp_path):
    error = {"code": 400, "message": "t2va requires an explicit aspect_ratio"}
    replies = [job_reply(400, {"status": "failed", "error": error}), job_reply(502, "Bad Gateway")]
    monkeypatch.setattr(long_video.requests, "get", lambda url, timeout: replies.pop(0))
    monkeypatch.setattr(long_video.requests, "post", lambda url, files, timeout: job_reply(200, '{"id": "v1"}'))
    argv = ["run", "--duration", "8", "--task", "t2va", "--prompt", "p", "--out-dir"]
    with pytest.raises(SystemExit, match="^error: v1 failed \\(400\\): t2va requires an explicit aspect_ratio$"):
        long_video.main([*argv, str(tmp_path / "refused")])
    with pytest.raises(SystemExit, match="^error: 502 Server Error: None for url: http://server/v1/videos/v1$"):
        long_video.main([*argv, str(tmp_path / "gateway")])


def test_ffmpeg_errors_keep_their_stderr(monkeypatch, tmp_path):
    def fail(command, check, capture_output, text=False):
        raise subprocess.CalledProcessError(1, command, stderr=b"source.mp4: No such file or directory\n")

    monkeypatch.setattr(long_video.subprocess, "run", fail)
    argv = ["plan", "--reference-video", str(tmp_path / "source.mp4"), "--prompt", "p"]
    with pytest.raises(SystemExit, match="returned non-zero exit status 1.\nsource.mp4: No such file or directory$"):
        long_video.main(argv)


def test_scene_cut_parsing():
    log = "[Parsed_showinfo_1] n:0 pts:61440 pts_time:5 duration\n[Parsed_showinfo_1] n:1 pts:153600 pts_time:12.5 x\n"
    assert long_video.parse_scene_times(log, 24) == [120, 300]


@needs_ffmpeg
def test_splice_cuts_inside_the_overlap(tmp_path):
    plan = long_video.plan_film(500, prompt="p")
    assert keeps(plan) == [[0, 266], [11, 245]]
    hops = []
    for hop, color in zip(plan["hops"], ("red", "blue")):
        hops.append({"file": f"hop_{hop['index']:03d}_r0.mp4"})
        synthetic_clip(tmp_path / hops[-1]["file"], hop["window"], color, hop["global_start"])
    long_video.save_manifest(tmp_path, {"plan": plan, "hops": hops, "film": "film.mp4"})
    spliced = long_video.splice(tmp_path)
    rgb = rgb_frames(spliced).astype(int)
    assert rgb.shape[0] == 500
    red = rgb[..., 0].mean(axis=(1, 2)) > rgb[..., 2].mean(axis=(1, 2))
    assert red[:266].all() and not red[266:].any()
    audio = long_video.decode_audio(spliced, 32000)[0]
    assert abs(audio.shape[0] - 500 / 24 * 32000) < 1024
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(audio.shape[0]) / 32000)
    assert np.sqrt(np.mean((audio - tone)[640:-640] ** 2)) < 0.02


@needs_ffmpeg
def test_cut_reference_pads_past_the_source_end(tmp_path):
    source = tmp_path / "source.mp4"
    synthetic_clip(source, 60, None, sample_rate=48000)
    out = tmp_path / "slice.mp4"
    long_video.cut_reference(source, out, 24, 60, 124, 24)
    assert long_video.video_frames(out) == 124
    assert float(long_video.probe(out)["audio"]["duration"]) == pytest.approx(124 / 24, abs=0.05)
    frames, held = rgb_frames(out).astype(int), rgb_frames(source)[59].astype(int)
    assert np.abs(frames[36:] - held).max() <= 12 and np.abs(frames[0] - held).max() > 12
    audio = long_video.decode_audio(out, 48000)
    assert np.abs(audio[:, : 48000 * 36 // 24 - 2048]).max() > 0.3
    assert np.abs(audio[:, 48000 * 36 // 24 + 2048 :]).max() < 0.01


def test_an_fl2va_plan_needs_a_size_for_a_later_shot_or_an_aspect_ratio(server, tmp_path):
    image = str(tmp_path / "first.png")
    one_shot = long_video.plan_film(480, prompt="p", task="fl2va")
    two_shots = long_video.plan_film(None, prompt="", segments=segments((10, "a"), (8, "b")), task="fl2va")
    assert any(hop["parent"] is None for hop in two_shots["hops"][1:])
    extra = {"task": "fl2va"}
    long_video.check_first_frame(one_shot, {"fields": {}, "extra_params": extra, "images": [image]})
    long_video.check_first_frame(
        two_shots, {"fields": {"width": "960", "height": "768"}, "extra_params": extra, "images": [image]}
    )
    for plan, fields in ((two_shots, {}), (two_shots, {"width": "960"}), (one_shot, {"aspect_ratio": "4:3"})):
        with pytest.raises(ValueError, match="needs --size when it has a later shot or an aspect_ratio"):
            long_video.check_first_frame(plan, {"fields": fields, "extra_params": extra, "images": [image]})
    board = tmp_path / "board.json"
    board.write_text(json.dumps({"type": "segments", "segments": segments((10, "a"), (8, "b"))}))
    argv = ["run", "--base-url", "http://server", "--out-dir", str(tmp_path / "job"), "--storyboard", str(board)]
    with pytest.raises(SystemExit, match="needs --size"):
        long_video.main([*argv, "--image", image])
    with pytest.raises(SystemExit, match="error: an FL2VA plan of several hops takes one first-frame image"):
        long_video.main(
            ["run", "--out-dir", str(tmp_path / "fl2va"), "--frames", "480", "--prompt", "p"] + ["--image", image] * 2
        )
    assert server.posts == []


def test_a_regen_onward_that_fails_part_way_leaves_the_rest_of_the_shot_to_resume(
    server, monkeypatch, tmp_path, capsys
):
    real_splice = long_video.splice
    monkeypatch.setattr(long_video, "splice", lambda out_dir: out_dir / "film.mp4")
    out = tmp_path / "job"
    long_video.main(["run", "--out-dir", str(out), *FILM])
    assert video_ids(out) == ["v0", "v1", "v2"]

    def stall(base_url, video_id, poll_seconds, timeout):
        if video_id == "v4":
            raise TimeoutError(f"{video_id} is still in_progress after {timeout:g} s")

    monkeypatch.setattr(long_video, "wait", stall)
    with pytest.raises(SystemExit, match="^error: v4 is still in_progress"):
        long_video.main(["regen", "--out-dir", str(out), "--hop", "0", "--onward"])
    assert "v4 keeps running: run --resume waits for it instead of submitting it again" in capsys.readouterr().err
    manifest = long_video.load_manifest(out)
    assert video_ids(out) == ["v3", "v1", "v2"]
    assert long_video.unmade_hops(manifest) == [1, 2]
    with pytest.raises(SystemExit, match="^error: hop 2 continues hop 1, which has no up-to-date clip"):
        long_video.main(["regen", "--out-dir", str(out), "--hop", "2"])
    assert len(server.posts) == 5
    with pytest.raises(ValueError, match="^no up-to-date clip for hop 1, 2: finish the film with run --resume$"):
        real_splice(out)
    monkeypatch.setattr(long_video, "wait", lambda *args: None)
    long_video.main(["run", "--out-dir", str(out), "--resume"])
    hops = long_video.load_manifest(out)["hops"]
    assert [entry["video_id"] for entry in hops] == ["v3", "v4", "v5"]
    assert [post["extra_params"].get("continue_from") for post in server.posts[3:]] == [None, "v3", "v4"]
    assert [old["video_id"] for old in hops[1]["history"]] == ["v1"] and hops[2]["reroll"] == 1


def test_the_same_regen_waits_for_its_job(film, server, monkeypatch, capsys):
    def stall(base_url, video_id, poll_seconds, timeout):
        if video_id == "v3":
            raise TimeoutError(f"{video_id} is still in_progress after {timeout:g} s")

    monkeypatch.setattr(long_video, "wait", stall)
    regen = ["regen", "--out-dir", str(film), "--hop", "2"]
    with pytest.raises(SystemExit, match="^error: v3 is still in_progress after 3600 s$"):
        long_video.main(regen)
    assert "v3 keeps running: the same regen waits for it instead of submitting it again" in capsys.readouterr().err
    monkeypatch.setattr(long_video, "wait", lambda *args: None)
    long_video.main(regen)
    assert video_ids(film) == ["v0", "v1", "v3"] and len(server.posts) == 4


@pytest.mark.parametrize(
    ("error", "kept"),
    [
        (TimeoutError("v1 is still queued after 1 s"), True),
        (KeyboardInterrupt(), True),
        (requests.HTTPError("502 Server Error", response=http_response(502, {})), True),
        (requests.HTTPError("404 Client Error: Not Found", response=http_response(404, {})), False),
        (RuntimeError("v1 failed (500): out of memory"), False),
        (long_video.RequestRefusedError("v1 failed (400): refused"), False),
    ],
    ids=["timeout", "interrupt", "502", "404", "500", "400"],
)
def test_a_failed_wait_keeps_or_drops_the_recorded_job(server, monkeypatch, tmp_path, capsys, error, kept):
    monkeypatch.setattr(long_video, "splice", lambda out_dir: out_dir / "film.mp4")

    def fail(base_url, video_id, poll_seconds, timeout):
        if video_id == "v1":
            raise error

    monkeypatch.setattr(long_video, "wait", fail)
    out = tmp_path / "job"
    expected = KeyboardInterrupt if isinstance(error, KeyboardInterrupt) else SystemExit
    with pytest.raises(expected) as failed:
        long_video.main(["run", "--out-dir", str(out), *FILM])
    assert expected is KeyboardInterrupt or failed.value.code == f"error: {error}"
    keeps_running = "v1 keeps running: run --resume waits for it instead of submitting it again"
    assert (keeps_running in capsys.readouterr().err) == kept
    pending = long_video.load_manifest(out)["hops"][1].get("pending")
    assert (pending or {}).get("video_id") == ("v1" if kept else None)
    monkeypatch.setattr(long_video, "wait", lambda *args: None)
    long_video.main(["run", "--out-dir", str(out), "--resume"])
    assert video_ids(out) == (["v0", "v1", "v2"] if kept else ["v0", "v2", "v3"])


def test_a_recorded_job_that_fails_later_is_dropped(server, monkeypatch, tmp_path):
    monkeypatch.setattr(long_video, "splice", lambda out_dir: out_dir / "film.mp4")
    outcomes = [TimeoutError("v1 is still queued after 1 s"), RuntimeError("v1 failed (500): out of memory")]

    def wait(base_url, video_id, poll_seconds, timeout):
        if video_id == "v1" and outcomes:
            raise outcomes.pop(0)

    monkeypatch.setattr(long_video, "wait", wait)
    out = tmp_path / "job"
    with pytest.raises(SystemExit, match="^error: v1 is still queued after 1 s$"):
        long_video.main(["run", "--out-dir", str(out), *FILM])
    with pytest.raises(SystemExit, match="^error: v1 failed \\(500\\): out of memory$"):
        long_video.main(["run", "--out-dir", str(out), "--resume"])
    assert "pending" not in long_video.load_manifest(out)["hops"][1] and len(server.posts) == 2
    long_video.main(["run", "--out-dir", str(out), "--resume"])
    assert video_ids(out) == ["v0", "v2", "v3"]


def test_resume_with_another_base_url(server, monkeypatch, tmp_path):
    monkeypatch.setattr(long_video, "splice", lambda out_dir: out_dir / "film.mp4")

    def stall(base_url, video_id, poll_seconds, timeout):
        if video_id == "v1":
            raise TimeoutError("v1 is still queued after 1 s")

    monkeypatch.setattr(long_video, "wait", stall)
    out = tmp_path / "job"
    with pytest.raises(SystemExit, match="^error: v1 is still queued after 1 s$"):
        long_video.main(["run", "--out-dir", str(out), *FILM])
    monkeypatch.setattr(long_video, "wait", lambda *args: None)
    long_video.main(["run", "--out-dir", str(out), "--resume", "--base-url", "http://other/"])
    assert video_ids(out) == ["v0", "v2", "v3"] and long_video.load_manifest(out)["base_url"] == "http://other"
    long_video.main(["regen", "--out-dir", str(out), "--hop", "1", "--base-url", "http://third"])
    urls = [post["url"] for post in server.posts]
    assert urls == ["http://server/v1/videos"] * 2 + ["http://other/v1/videos"] * 2 + ["http://third/v1/videos"]
    assert server.posts[-1]["extra_params"]["continue_into"] == "v3"
    assert long_video.unmade_hops(long_video.load_manifest(out)) == []


@pytest.mark.parametrize("failure", ["download", "frames"])
def test_a_failure_after_the_job_completed_keeps_it_for_the_next_command(film, server, monkeypatch, failure):
    download = long_video.download

    def fail(base_url, video_id, path):
        raise requests.HTTPError("502 Server Error", response=http_response(502, {}))

    if failure == "download":
        monkeypatch.setattr(long_video, "download", fail)
    else:
        server.trims = True
    wrong = "hop 2: v3 returned 153 frames, the plan expects 175; the same regen downloads it again"
    message = "502 Server Error" if failure == "download" else f"{wrong}, and regen --hop 2 --reroll 2 makes a new clip"
    regen = ["regen", "--out-dir", str(film), "--hop", "2"]
    with pytest.raises(SystemExit, match=f"^error: {message}$"):
        long_video.main(regen)
    assert long_video.load_manifest(film)["hops"][2]["pending"]["video_id"] == "v3"
    monkeypatch.setattr(long_video, "download", download)
    server.frames["v3"] = 175
    long_video.main(regen)
    hop = long_video.load_manifest(film)["hops"][2]
    assert (hop["video_id"], "pending" in hop, [old["video_id"] for old in hop["history"]]) == ("v3", False, ["v2"])
    assert len(server.posts) == 4


def test_a_clip_with_another_frame_count_names_the_way_out(film, server, monkeypatch, tmp_path):
    monkeypatch.setattr(long_video, "splice", lambda out_dir: out_dir / "film.mp4")
    server.trims = True
    regen = ["regen", "--out-dir", str(film), "--hop", "2"]
    for _ in range(2):
        with pytest.raises(SystemExit, match="downloads it again, and regen --hop 2 --reroll 2 makes a new clip$"):
            long_video.main(regen)
    assert len(server.posts) == 4
    server.trims = False
    long_video.main([*regen, "--reroll", "2"])
    hop = long_video.load_manifest(film)["hops"][2]
    assert (hop["video_id"], hop["reroll"], "pending" in hop) == ("v4", 2, False)
    server.trims = True
    with pytest.raises(SystemExit, match="downloads it again, and regen --hop 2 --reroll 3 makes a new clip$"):
        long_video.main([*regen, "--reroll", "1"])
    first = "^error: hop 1: v7 returned 255 frames, the plan expects 277; run --resume downloads it again"
    with pytest.raises(SystemExit, match=f"{first}, and a new --out-dir plans the film again$"):
        long_video.main(["run", "--out-dir", str(tmp_path / "trimmed"), *FILM])


def test_a_wrong_frame_count_suggests_the_first_unused_reroll_after_the_failed_one(film, server):
    server.trims = True
    regen = ["regen", "--out-dir", str(film), "--hop", "2"]
    for reroll, suggested in ((None, 2), ("2", 3), ("3", 4)):
        argv = regen if reroll is None else [*regen, "--reroll", reroll]
        with pytest.raises(SystemExit, match=f"and regen --hop 2 --reroll {suggested} makes a new clip$"):
            long_video.main(argv)
    server.trims = False
    long_video.main([*regen, "--reroll", "4"])
    long_video.main([*regen, "--reroll", "6"])
    server.trims = True
    for reroll, suggested in (("5", 7), ("1", 2), ("3", 5)):
        with pytest.raises(SystemExit, match=f"and regen --hop 2 --reroll {suggested} makes a new clip$"):
            long_video.main([*regen, "--reroll", reroll])
    hop = long_video.load_manifest(film)["hops"][2]
    assert (hop["reroll"], [old["reroll"] for old in hop["history"]]) == (6, [0, 4])


def test_a_later_hop_of_regen_onward_with_another_frame_count_is_downloaded_by_run_resume(film, server):
    server.trims = True
    wrong = "hop 1: v4 returned 255 frames, the plan expects 277; run --resume downloads it again"
    with pytest.raises(SystemExit, match=f"^error: {wrong}, and regen --hop 1 --reroll 2 makes a new clip$"):
        long_video.main(["regen", "--out-dir", str(film), "--hop", "0", "--onward"])
    assert video_ids(film) == ["v3", "v1", "v2"]
    assert long_video.load_manifest(film)["hops"][1]["pending"]["video_id"] == "v4"
    server.trims = False
    server.frames["v4"] = 277
    long_video.main(["run", "--out-dir", str(film), "--resume"])
    assert video_ids(film) == ["v3", "v4", "v5"] and len(server.posts) == 6
    assert server.posts[5]["extra_params"]["continue_from"] == "v4"


def test_reference_slices_are_cut_before_the_first_request(server, monkeypatch, tmp_path):
    monkeypatch.setattr(long_video, "splice", lambda out_dir: out_dir / "film.mp4")
    monkeypatch.setattr(long_video, "normalize_reference", lambda src, dst, fps: dst.write_bytes(b"reference") and 300)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    cut = []

    def interrupted(src, dst, start, end, frames, fps):
        cut.append(dst.name)
        dst.write_bytes(b"partial")
        if dst.name == "hop_001.partial.mp4":
            raise KeyboardInterrupt

    monkeypatch.setattr(long_video, "cut_reference", interrupted)
    out = tmp_path / "job"
    argv = ["run", "--base-url", "http://server", "--out-dir", str(out), "--reference-video", str(source)]
    with pytest.raises(KeyboardInterrupt):
        long_video.main([*argv, "--prompt", "p"])
    assert cut == ["hop_000.partial.mp4", "hop_001.partial.mp4"] and server.posts == []
    assert (out / "refs" / "hop_000.mp4").exists() and not (out / "refs" / "hop_001.mp4").exists()
    hops = len(long_video.load_manifest(out)["plan"]["hops"])
    assert hops >= 3

    def sized(src, dst, start, end, frames, fps):
        cut.append(dst.name)
        dst.write_bytes(b"x" * (9 if dst.name == "hop_002.partial.mp4" else 8))

    monkeypatch.setattr(long_video, "cut_reference", sized)
    monkeypatch.setattr(long_video, "MAX_REFERENCE_VIDEO_BYTES", 8)
    with pytest.raises(SystemExit, match="hop_002.mp4 is 0.0 MiB, over the server's 0 MiB reference video limit"):
        long_video.main(["run", "--out-dir", str(out), "--resume"])
    assert server.posts == []
    monkeypatch.setattr(long_video, "MAX_REFERENCE_VIDEO_BYTES", 9)
    long_video.main(["run", "--out-dir", str(out), "--resume"])
    assert len(server.posts) == hops
    assert cut[2:] == [f"hop_{index:03d}.partial.mp4" for index in range(1, hops)]


@needs_ffmpeg
def test_a_failed_splice_keeps_the_previous_film(monkeypatch, tmp_path):
    plan = long_video.plan_film(500, prompt="p")
    hops = []
    for hop, color in zip(plan["hops"], ("red", "blue")):
        hops.append({"file": f"hop_{hop['index']:03d}_r0.mp4"})
        synthetic_clip(tmp_path / hops[-1]["file"], hop["window"], color, hop["global_start"])
    long_video.save_manifest(tmp_path, {"plan": plan, "hops": hops, "film": "film.mp4"})
    spliced = long_video.splice(tmp_path)
    before = spliced.read_bytes()
    real_ffmpeg = long_video.ffmpeg

    def fail_the_film(*args):
        if args[-1].endswith("film.partial.mp4"):
            Path(args[-1]).write_bytes(b"truncated")
            raise subprocess.CalledProcessError(1, "ffmpeg")
        return real_ffmpeg(*args)

    monkeypatch.setattr(long_video, "ffmpeg", fail_the_film)
    with pytest.raises(subprocess.CalledProcessError):
        long_video.splice(tmp_path)
    assert spliced.read_bytes() == before
    assert sorted(path.name for path in tmp_path.glob("film*")) == ["film.mp4"]

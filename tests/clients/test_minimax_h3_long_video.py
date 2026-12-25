# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import argparse
import dataclasses
import json
import shlex
import shutil
from pathlib import Path

import numpy as np
import pytest
import requests
import torch
from PIL import Image

from tools.minimax_h3 import long_video as minimax_h3_long_video_client
from vllm_omni.clients import minimax_h3_long_video
from vllm_omni.diffusion.models.minimax_h3.continuation import (
    _audio_t,
    _video_t,
    resolve_continuation_pin,
    resolve_continue_return_overlap,
)
from vllm_omni.diffusion.models.minimax_h3.latent_cache import CachedClip, plan_latent_continuation, plan_latent_suffix
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.minimax_h3.continuation_request import CONTINUE_INTO, resolve_continuation_request
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import (
    _resolve_task,
    continuation_inherits_source_canvas,
    resolve_minimax_h3_shape,
)
from vllm_omni.model_executor.models.minimax_h3.preprocessing import MINIMAX_H3_SUPPORTED_ASPECT_RATIOS
from vllm_omni.model_executor.models.minimax_h3.reference_video import MINIMAX_H3_MAX_REFERENCE_DURATION

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe"
)

GUIDE = Path(__file__).resolve().parents[2] / "docs/features/minimax_h3_long_video.md"
CLI = "python tools/minimax_h3/long_video.py"
H3_CONTINUATION = {
    "support": "supported",
    "fps": 24.0,
    "frame_grid": {"step": 17, "offset": 5},
    "min_seconds": 4.0,
    "max_seconds": 15.0,
    "max_frames": 362,
    "max_timeline_seconds": 300.0,
    "continue_from_grid": {"step": 17, "offset": 0},
    "overlap_grid": {"step": 17, "offset": 5},
    "default_overlap_frames": 22,
    "audio_grid_frames": 3,
    "pin_modes": ["none", "video", "all"],
    "return_overlap": "supported",
    "continue_into": "supported",
    "latent_store": {"capacity": 16, "persistent": True},
}
UNPINNED = {**H3_CONTINUATION, "pin_modes": ["none"], "return_overlap": "unsupported", "continue_into": "unsupported"}


@pytest.fixture
def lv():
    return minimax_h3_long_video


@pytest.fixture
def client():
    return minimax_h3_long_video_client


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


NO_CAPABILITIES = http_response(404, {"detail": "Not Found"})


@dataclasses.dataclass
class FakeServer:
    posts: list = dataclasses.field(default_factory=list)
    frames: dict = dataclasses.field(default_factory=dict)
    canvases: dict = dataclasses.field(default_factory=dict)
    trims: bool = False


@pytest.fixture
def server(client, monkeypatch):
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

    monkeypatch.setattr(client.requests, "post", post)
    monkeypatch.setattr(client, "wait", lambda *args: None)
    monkeypatch.setattr(client, "download", lambda base, video_id, path: path.write_text(str(state.frames[video_id])))
    monkeypatch.setattr(client, "video_frames", lambda path: int(path.read_text()))
    return state


def job_manifest(lv, plan, extra_params, images=()):
    return {
        "base_url": "http://server",
        "geometry": dataclasses.asdict(lv.Geometry()),
        "plan": plan,
        "request": {"fields": {"width": "1344", "height": "768"}, "extra_params": extra_params, "images": list(images)},
        "hops": [{} for _ in plan["hops"]],
    }


def synthetic_clip(client, path, frames, color, start=0, sample_rate=32000):
    seconds = frames / 24
    video = (f"color=c={color}:" if color else "testsrc=") + f"s=64x64:r=24:d={seconds}"
    wave = f"0.5*sin(2*PI*440*(t+{start / 24}))"
    tone = f"aevalsrc={wave}|{wave}:s={sample_rate}:d={seconds}"
    encode = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k"]
    client.ffmpeg("-f", "lavfi", "-i", video, "-f", "lavfi", "-i", tone, *encode, str(path))


def rgb_frames(client, path):
    return np.frombuffer(client.ffmpeg("-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"), np.uint8).reshape(
        -1, 64, 64, 3
    )


def windows(plan):
    return [hop["window"] for hop in plan["hops"]]


def keeps(plan):
    return [hop["keep"] for hop in plan["hops"]]


def segments(*items):
    return [{"duration": duration, "prompt": prompt} for duration, prompt in items]


def film_frames_of(plan):
    overlap = plan["geometry"]["overlap_frames"]
    concat = plan["job"]["connect_point"] is None
    covered: list[int] = []
    for hop in plan["hops"]:
        origin = hop["global_start"] + (overlap if concat and hop["parent"] is not None else 0)
        covered += range(origin + hop["keep"][0], origin + hop["keep"][1])
    return covered


def test_plan_document_matches_the_documented_example(lv):
    plan = lv.plan(600, prompt="…", reference_frames=600)
    assert {key: plan[key] for key in ("version", "geometry", "job", "film_frames", "shots", "warnings")} == {
        "version": 1,
        "geometry": {"fps": 24, "overlap_frames": 22, "legal_windows": [124, 175, 226, 277, 328]},
        "job": {
            "split": "auto",
            "hop_logic": "auto",
            "cut_mode": "hard",
            "pin_head": "video",
            "connect_point": 11,
            "seed": 0,
            "seed_stride": 10007,
        },
        "film_frames": 600,
        "shots": [{"index": 0, "start": 0, "frames": 600, "policy": "tracking"}],
        "warnings": [],
    }
    assert plan["hops"][:2] == [
        {
            "index": 0,
            "shot": 0,
            "k": 0,
            "window": 124,
            "num_frames": 124,
            "global_start": 0,
            "parent": None,
            "seed": 0,
            "prompt": "…",
            "reference": {"start": 0, "frames": 124},
            "keep": [0, 113],
        },
        {
            "index": 1,
            "shot": 0,
            "k": 1,
            "window": 124,
            "num_frames": 102,
            "global_start": 102,
            "parent": 0,
            "seed": 10007,
            "prompt": "…",
            "reference": {"start": 102, "frames": 124},
            "keep": [11, 113],
        },
    ]


@pytest.mark.parametrize(("overlap", "legal"), [(22, [124, 175, 226, 277, 328]), (39, [141, 192, 243, 294, 345])])
def test_legal_windows_follow_the_request_rules(lv, overlap, legal):
    geometry = lv.Geometry(overlap_frames=overlap)
    assert geometry.legal_windows() == legal
    assert geometry.request_windows()[0] == 107 and geometry.request_windows()[-1] == 362
    assert all((w - overlap) % 3 == 0 and (w - overlap) % 17 == 0 and w - overlap >= 102 for w in legal)
    assert lv.snap(150, geometry) == legal[1 if overlap == 22 else 0]


def test_overlap_must_be_on_the_grid(lv):
    with pytest.raises(ValueError, match="17n\\+5"):
        lv.Geometry(overlap_frames=20)


def test_geometry_from_capabilities(lv):
    assert lv.Geometry.from_capabilities(H3_CONTINUATION) == lv.Geometry()
    longer = lv.Geometry.from_capabilities({**H3_CONTINUATION, "default_overlap_frames": 39})
    assert longer == lv.Geometry(overlap_frames=39)
    trimmed = lv.Geometry.from_capabilities({**H3_CONTINUATION, "return_overlap": "unsupported"})
    assert not trimmed.return_overlap
    plan = lv.plan(500, prompt="p", geometry=trimmed)
    assert plan["job"]["connect_point"] is None
    assert plan["warnings"] == [lv.CONCAT_WARNING]
    for offset, legal in ((0, [124, 226, 328]), (17, [175, 277])):
        grid = {"step": 34, "offset": offset}
        assert lv.Geometry.from_capabilities({**H3_CONTINUATION, "continue_from_grid": grid}).legal_windows() == legal
    declared = lv.Geometry.from_capabilities({**H3_CONTINUATION, "min_seconds": 4})
    assert (type(declared.fps), type(declared.max_frames), type(declared.min_seconds)) == (int, int, float)


def test_geometry_from_a_partial_block(lv):
    unknown = lv.Geometry(continue_into="unknown")
    assert lv.Geometry.from_capabilities({}) == unknown
    undeclared = {"support": "unknown", "pin_modes": None, "return_overlap": "unknown", "continue_into": "unknown"}
    assert lv.Geometry.from_capabilities(undeclared) == unknown
    assert lv.plan(500, prompt="p", geometry=unknown) == lv.plan(500, prompt="p")
    partial = {
        "support": "supported",
        "fps": 24.0,
        "frame_grid": {"step": 17},
        "overlap_grid": None,
        "max_frames": None,
    }
    geometry = lv.Geometry.from_capabilities(partial)
    assert geometry == unknown
    assert windows(lv.plan(500, prompt="p", pin_head="none", geometry=geometry)) == [277, 277]
    assert lv.Geometry.from_capabilities({"default_overlap_frames": 39}).legal_windows() == [141, 192, 243, 294, 345]
    with pytest.raises(ValueError, match="overlap_frames must be on the 17n\\+5 grid, got 30"):
        lv.Geometry.from_capabilities({"default_overlap_frames": 30})


def test_declared_features_limit_the_plan(lv):
    unpinned = lv.Geometry.from_capabilities(UNPINNED)
    assert (unpinned.pin_modes, unpinned.return_overlap, unpinned.continue_into) == (("none",), False, "unsupported")
    with pytest.raises(ValueError, match="pin_head 'video' is not among the server's pin modes: none"):
        lv.plan(500, prompt="p", geometry=unpinned)
    plan = lv.plan(500, prompt="p", pin_head="none", geometry=unpinned)
    assert plan["job"]["connect_point"] is None
    assert lv.plan(300, prompt="p", geometry=unpinned)["shots"][0]["policy"] == "native"
    unsupported = lv.Geometry.from_capabilities({**H3_CONTINUATION, "support": "unsupported"})
    with pytest.raises(ValueError, match="shot 0 needs 2 hops, but the server does not support continue_from"):
        lv.plan(500, prompt="p", geometry=unsupported)
    assert len(lv.plan(500, prompt="p", cuts=[250], geometry=unsupported)["hops"]) == 2


@pytest.mark.parametrize(
    ("task", "reference", "expected"),
    [
        ("t2va", None, [277, 226]),
        ("fl2va", None, [175, 175, 175]),
        ("ref2va", None, [277, 226]),
        (None, 480, [124] * 5),
    ],
)
def test_hop_frames_default_by_task(lv, task, reference, expected):
    assert windows(lv.plan(480, prompt="p", task=task, reference_frames=reference)) == expected


@pytest.mark.parametrize("frames", [363, 400, 500, 640, 1000, 1441])
@pytest.mark.parametrize("return_overlap", [True, False])
def test_every_hop_uses_a_legal_window_and_the_film_is_trimmed(lv, frames, return_overlap):
    plan = lv.plan(frames, prompt="p", return_overlap=return_overlap)
    assert all(window in plan["geometry"]["legal_windows"] for window in windows(plan))
    assert film_frames_of(plan) == list(range(frames))


def test_continuous_chain(lv):
    plan = lv.plan(640, prompt="p")
    assert plan["shots"] == [{"index": 0, "start": 0, "frames": 640, "policy": "continuous"}]
    assert windows(plan) == [277, 277, 175]
    assert [hop["num_frames"] for hop in plan["hops"]] == [277, 255, 153]
    assert [hop["global_start"] for hop in plan["hops"]] == [0, 255, 510]
    assert [hop["parent"] for hop in plan["hops"]] == [None, 0, 1]
    assert keeps(plan) == [[0, 266], [11, 266], [11, 130]]
    concat = lv.plan(640, prompt="p", return_overlap=False)
    assert windows(concat) == windows(plan)
    assert concat["job"]["connect_point"] is None
    assert keeps(concat) == [[0, 277], [0, 255], [0, 108]]
    assert concat["warnings"] == [lv.CONCAT_WARNING]


def test_connect_point(lv):
    assert keeps(lv.plan(640, prompt="p", connect_point=5)) == [[0, 260], [5, 260], [5, 130]]
    assert keeps(lv.plan(640, prompt="p", connect_point=16)) == [[0, 271], [16, 271], [16, 130]]
    for bad in (4, 17):
        with pytest.raises(ValueError, match="connect_point must be in \\[5, 16\\]"):
            lv.plan(640, prompt="p", connect_point=bad)
    assert lv.plan(640, prompt="p", overlap_frames=39)["job"]["connect_point"] == 19
    with pytest.raises(ValueError, match="a 5-frame overlap is too short to splice inside"):
        lv.plan(640, prompt="p", overlap_frames=5)
    assert lv.plan(640, prompt="p", overlap_frames=5, return_overlap=False)["job"]["connect_point"] is None


def test_tracking_chain_slices_the_reference(lv):
    plan = lv.plan(624, prompt="p", reference_frames=624)
    assert windows(plan) == [124] * 6
    starts = [hop["global_start"] for hop in plan["hops"]]
    assert starts == [0, 102, 204, 306, 408, 510]
    assert [hop["reference"] for hop in plan["hops"]] == [{"start": start, "frames": 124} for start in starts]
    assert lv.reference_span(plan, 5, 624) == (510, 624)
    assert lv.reference_span(plan, 5, 600) == (510, 600)
    ended = lv.plan(624, prompt="p", reference_frames=500)
    assert ended["hops"][-1]["reference"] == {"start": 499, "frames": 124}
    assert lv.reference_span(ended, 5, 500) == (499, 500)
    assert any("ends before frame 510" in warning for warning in ended["warnings"])


def test_tracking_fits_one_request(lv):
    plan = lv.plan(100, prompt="p", reference_frames=100)
    assert plan["shots"][0]["policy"] == "native"
    assert windows(plan) == [107] and keeps(plan) == [[0, 100]]
    assert plan["hops"][0]["reference"] == {"start": 0, "frames": 107}
    assert windows(lv.plan(130, prompt="p", reference_frames=130)) == [124, 124]


def test_split(lv):
    with pytest.raises(ValueError, match="exceed one request of 362"):
        lv.plan(400, prompt="p", split="never")
    never = lv.plan(362, prompt="p", split="never", cuts=[100])
    assert windows(never) == [362]
    assert never["warnings"] == ["split=never: the cuts are ignored"]
    capped = lv.plan(362, prompt="p", reference_frames=600, split="never")
    assert capped["hops"][0]["reference"] == {"start": 0, "frames": 360}
    always = lv.plan(100, prompt="p", split="always")
    assert always["shots"][0]["policy"] == "continuous"
    assert windows(always) == [124] and keeps(always) == [[0, 100]]
    native = lv.plan(240, prompt="p")
    assert native["shots"][0]["policy"] == "native"
    assert windows(native) == [243] and keeps(native) == [[0, 240]]


def test_fixed_hop_frames_snap(lv):
    plan = lv.plan(700, prompt="p", hop_logic="fixed", hop_frames=150)
    assert "hop_frames 150 snapped to 175" in plan["warnings"]
    assert windows(plan) == [175, 175, 175, 277]


@pytest.mark.parametrize(
    ("task", "reference", "expected"),
    [
        ("t2va", None, [277, 328]),
        ("fl2va", None, [175, 175, 175, 124]),
        ("ref2va", 533, [124] * 6),
    ],
)
def test_last_hop_saves_a_hop_unless_tracking_or_fl2va(lv, task, reference, expected):
    plan = lv.plan(533, prompt="p", task=task, reference_frames=reference)
    assert windows(plan) == expected
    assert film_frames_of(plan) == list(range(533))


def test_custom_hops(lv):
    plan = lv.plan(500, prompt="p", hop_logic="custom", hops=[124, 300, 150])
    assert windows(plan) == [124, 277, 175]
    assert plan["warnings"] == ["hop 1: window 300 snapped to 277", "hop 2: window 150 snapped to 175"]
    with pytest.raises(ValueError, match="cover 226 frames"):
        lv.plan(500, prompt="p", hop_logic="custom", hops=[124, 124])
    with pytest.raises(ValueError, match="hop 2 starts after the film ends"):
        lv.plan(400, prompt="p", hop_logic="custom", hops=[277, 277, 124])
    with pytest.raises(ValueError, match="hop_logic=custom"):
        lv.plan(500, prompt="p", hops=[124])
    native = lv.plan(200, prompt="p", hop_logic="custom", hops=[124, 124])
    assert windows(native) == [209]
    assert "hops are ignored" in native["warnings"][0]
    assert windows(lv.plan(200, prompt="p", hop_logic="custom", hops=[124, 124], split="always")) == [124, 124]


def test_hard_cuts_apply_to_every_hop_logic(lv):
    fixed = lv.plan(720, prompt="p", cuts=[300], hop_logic="fixed")
    assert [(s["start"], s["frames"], s["policy"]) for s in fixed["shots"]] == [
        (0, 300, "native"),
        (300, 420, "continuous"),
    ]
    assert [hop["parent"] for hop in fixed["hops"]] == [None, None, 1]
    assert fixed["hops"] == lv.plan(720, prompt="p", cuts=[300])["hops"]
    with pytest.raises(ValueError, match="lists the windows of one chain; with cuts, set cut_mode=chained"):
        lv.plan(500, prompt="p", hop_logic="custom", hops=[277, 277], cuts=[300])
    chained = lv.plan(500, prompt="p", hop_logic="custom", hops=[277, 277], cuts=[300], cut_mode="chained")
    assert windows(chained) == [277, 277] and len(chained["shots"]) == 1
    assert lv.plan(300, prompt="p", hop_logic="custom", hops=[124, 226], split="never")["warnings"] == [
        "split=never: the hops are ignored"
    ]


def test_cuts_too_close_are_dropped(lv):
    plan = lv.plan(600, prompt="p", cuts=[10, 100, 110, 590, 300])
    assert [s["start"] for s in plan["shots"]] == [0, 100, 300]
    assert len([w for w in plan["warnings"] if "dropped" in w]) == 3


def test_shot_aligned_hard_cuts(lv):
    plan = lv.plan(segments=segments((5, "s0"), (20, "s1"), (1.5, "s2")), opening="Open")
    assert [(s["start"], s["frames"], s["policy"]) for s in plan["shots"]] == [
        (0, 120, "native"),
        (120, 480, "continuous"),
        (600, 36, "native"),
    ]
    assert windows(plan) == [124, 277, 226, 107]
    assert [hop["shot"] for hop in plan["hops"]] == [0, 1, 1, 2]
    assert [hop["parent"] for hop in plan["hops"]] == [None, None, 1, None]
    assert [hop["prompt"] for hop in plan["hops"]] == ["Open\n\ns0", "s1", "s1", "s2"]
    assert keeps(plan) == [[0, 120], [0, 266], [11, 225], [0, 36]]
    assert film_frames_of(plan) == list(range(636))


def test_shot_aligned_tracking(lv):
    plan = lv.plan(segments=segments((4, "a"), (10, "b")), reference_frames=400)
    assert [s["policy"] for s in plan["shots"]] == ["native", "tracking"]
    assert plan["hops"][0]["reference"] == {"start": 0, "frames": 107}
    assert [hop["reference"]["start"] for hop in plan["hops"][1:]] == [96, 198, 300]
    assert lv.reference_span(plan, 0, 400) == (0, 96)
    assert lv.reference_span(plan, 3, 400) == (300, 336)
    always = lv.plan(segments=segments((4, "a"), (10, "b")), reference_frames=400, split="always")
    assert windows(always) == [124] * 4


def test_chained_cut_mode_warns_in_held_heads(lv):
    plan = lv.plan(720, prompt="p", cuts=[100, 260], cut_mode="chained")
    assert len(plan["shots"]) == 1
    assert windows(plan) == [277, 277, 226]
    assert plan["warnings"] == ["cut at frame 260 falls in hop 1's held head [255, 277)"]
    assert lv.plan(720, prompt="p", cuts=[277], cut_mode="chained")["warnings"] == []


@pytest.mark.parametrize("reference", [None, 7200])
def test_chain_limit(lv, reference):
    plan = lv.plan(7162, prompt="p", reference_frames=reference)
    assert plan["hops"][-1]["global_start"] + plan["hops"][-1]["window"] == 7162
    end = 7213 if reference is None else 7264
    message = f"shot 0: 7163 frames need a chain that ends at frame {end}, past the 7200-frame \\(300 s\\) limit"
    with pytest.raises(ValueError, match=message):
        lv.plan(7163, prompt="p", reference_frames=reference)
    assert len(lv.plan(7300, prompt="p", cuts=[3600], reference_frames=reference)["shots"]) == 2


def test_prompts_follow_the_segment_with_most_new_frames(lv):
    unused = "segment 1 is not used: no hop has most of its new frames in it"
    plan = lv.plan(segments=segments((8, "a"), (4, "b"), (18, "c")), cut_mode="chained")
    assert [hop["prompt"] for hop in plan["hops"]] == ["a", "c", "c"]
    assert plan["warnings"] == [unused]
    native = lv.plan(segments=segments((5, "a"), (5, "b")), cut_mode="chained")
    assert [hop["prompt"] for hop in native["hops"]] == ["a"] and native["warnings"] == [unused]
    assert lv.plan(segments=segments((5, "a"), (5, "b")))["warnings"] == []
    with pytest.raises(ValueError, match="the segments last 720 frames"):
        lv.plan(700, segments=segments((8, "a"), (22, "b")))
    with pytest.raises(ValueError, match="segment 1: duration"):
        lv.plan(segments=segments((8, "a"), (0, "b")))


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("A walk.", "Open.\n\nA walk."),
        ("detailed_description:\nA walk.", "detailed_description:\nOpen.\nA walk."),
        ("detailed_description: A walk.", "detailed_description: Open. A walk."),
        (
            "integrated_multimodal_description: [Shot 1] A walk.\n\noverall_soundscape: Wind.",
            "integrated_multimodal_description: Open. [Shot 1] A walk.\n\noverall_soundscape: Wind.",
        ),
    ],
)
def test_opening_goes_to_the_first_hop_only(lv, prompt, expected):
    plan = lv.plan(640, prompt=prompt, opening=" Open. ")
    assert [hop["prompt"] for hop in plan["hops"]] == [expected, prompt, prompt]
    assert lv.with_opening(prompt, "  ") == prompt


def test_seeds_and_rerolls(lv):
    plan = lv.plan(640, prompt="p", seed=5, seed_stride=3)
    assert [hop["seed"] for hop in plan["hops"]] == [5, 8, 11]
    assert lv.hop_request(plan, 1, ["a", "b", "c"], reroll=2)["seed"] == 8 + 2 * 1000003


def test_chain_requests(lv):
    plan = lv.plan(640, prompt="p", pin_head="all")
    assert lv.hop_request(plan, 0) == {"prompt": "p", "num_frames": 277, "seed": 0, "extra_params": {}}
    assert lv.hop_request(plan, 2, ["a", "b"], prompt="q") == {
        "prompt": "q",
        "num_frames": 153,
        "seed": 20014,
        "extra_params": {
            "continue_from": "b",
            "continue_overlap_frames": 22,
            "continuation_pin": "all",
            "continue_return_overlap": True,
        },
    }
    concat = lv.plan(640, prompt="p", return_overlap=False)
    assert "continue_return_overlap" not in lv.hop_request(concat, 2, ["a", "b"])["extra_params"]
    with pytest.raises(ValueError, match="needs the video id of hop 0"):
        lv.hop_request(plan, 1, [None])


def test_regenerate_requests(lv):
    plan = lv.plan(624, prompt="p", reference_frames=624)
    ids = [f"v{i}" for i in range(6)]
    link = {"continue_overlap_frames": 22, "continuation_pin": "video"}
    first = lv.hop_request(plan, 0, ids, regenerate=True)
    assert (first["num_frames"], first["extra_params"]) == (124, {"continue_into": "v1", **link})
    middle = lv.hop_request(plan, 3, ids, regenerate=True)
    assert (middle["num_frames"], middle["extra_params"]) == (
        102,
        {"continue_from": "v2", "continue_into": "v4", **link, "continue_return_overlap": True},
    )
    last = lv.hop_request(plan, 5, ids, regenerate=True)
    assert last["extra_params"] == {"continue_from": "v4", **link, "continue_return_overlap": True}
    assert lv.hop_request(plan, 3, ids, regenerate=True, window=124) == middle
    with pytest.raises(ValueError, match="moves every later hop of its shot, so plan the film again"):
        lv.hop_request(plan, 3, ids, regenerate=True, window=175)
    assert lv.hop_request(plan, 0, ids, regenerate=True, continue_into="unknown") == first
    with pytest.raises(ValueError, match="declares continue_into unsupported, so regenerate hops 0 onward"):
        lv.hop_request(plan, 0, ids, regenerate=True, continue_into="unsupported")
    assert lv.hop_request(plan, 5, ids, regenerate=True, continue_into="unsupported") == last


def test_regenerate_stops_at_hard_cuts(lv):
    plan = lv.plan(segments=segments((5, "a"), (20, "b")))
    ids = ["v0", "v1", "v2"]
    assert lv.hop_request(plan, 0, ids, regenerate=True)["extra_params"] == {}
    assert lv.hop_request(plan, 1, ids, regenerate=True)["extra_params"] == {
        "continue_into": "v2",
        "continue_overlap_frames": 22,
        "continuation_pin": "video",
    }


def test_clip_frames(lv):
    plan = lv.plan(640, prompt="p")
    assert [lv.clip_frames(plan, i) for i in range(3)] == [277, 277, 175]
    concat = lv.plan(640, prompt="p", return_overlap=False)
    assert [lv.clip_frames(concat, i) for i in range(3)] == [277, 255, 153]


def test_splice_pieces_cut_inside_the_overlap(lv):
    plan = lv.plan(segments=segments((5, "s0"), (20, "s1"), (1.5, "s2")))
    pieces = lv.splice_pieces(plan, lv.Geometry())
    assert [(p["hop"], p["frames"], p["crossfade"]) for p in pieces] == [
        (0, [0, 120], False),
        (1, [0, 266], True),
        (2, [11, 225], True),
        (3, [0, 36], True),
    ]
    assert [p["audio"] for p in pieces] == [[0.0, 5.0], [5.0, 386 / 24], [386 / 24, 25.0], [25.0, 26.5]]
    assert [p["audio_offset"] for p in pieces] == [0.0, 0.0, 11 / 24, 0.0]


def test_splice_pieces_concatenate_on_the_audio_latent_grid(lv):
    pieces = lv.splice_pieces(lv.plan(624, prompt="p", reference_frames=624, return_overlap=False), lv.Geometry())
    assert [p["frames"] for p in pieces] == [[0, 124]] + [[0, 102]] * 4 + [[0, 92]]
    assert [p["audio"][0] for p in pieces[1:]] == [round(5 * f / 3) / 40 for f in (124, 226, 328, 430, 532)]
    assert all(a["audio"][1] == b["audio"][0] for a, b in zip(pieces, pieces[1:]))
    assert pieces[-1]["audio"][1] == 26.0
    assert not any(p["crossfade"] for p in pieces)


def test_film_audio_crossfades_inside_the_overlap(lv, client, monkeypatch, tmp_path):
    plan = lv.plan(500, prompt="p")
    assert keeps(plan) == [[0, 266], [11, 245]]
    pieces = lv.splice_pieces(plan, lv.Geometry())
    ramp = np.tile(np.arange(20000, dtype=np.float32), (2, 1))
    monkeypatch.setattr(client, "decode_audio", lambda path, rate: ramp)
    film = client.film_audio(plan, pieces, [tmp_path / "a.mp4", tmp_path / "b.mp4"], 1200)
    assert film.shape == (2, 25000)
    assert np.array_equal(film[0, :13300], np.arange(13300))
    assert np.array_equal(film[0, 13318:], np.arange(13318, 25000) - 13300 + 550)
    fade = np.arange(18) / 18
    assert np.allclose(film[0, 13300:13318], (13300 + np.arange(18)) * (1 - fade) + (550 + np.arange(18)) * fade)


def test_film_audio_tiles_concatenated_clips_and_crossfades_cuts(lv, client, monkeypatch, tmp_path):
    plan = lv.plan(segments=segments((5, "a"), (5, "b")))
    pieces = lv.splice_pieces(plan, lv.Geometry())
    level = {"a.mp4": 1.0, "b.mp4": 0.5}
    monkeypatch.setattr(client, "decode_audio", lambda path, rate: np.full((2, 6 * rate), level[path.name], np.float32))
    film = client.film_audio(plan, pieces, [tmp_path / "a.mp4", tmp_path / "b.mp4"], 1000)
    assert film.shape == (2, 10000)
    assert np.all(film[:, :5000] == 1.0) and np.all(film[:, 5030:] == 0.5)
    assert np.allclose(film[0, 5000:5030], 1.0 - 0.5 * np.arange(30) / 30)
    chain = lv.plan(720, prompt="p", return_overlap=False)
    pieces = lv.splice_pieces(chain, lv.Geometry())
    clips = [tmp_path / f"{i}.mp4" for i in range(3)]
    monkeypatch.setattr(
        client, "decode_audio", lambda path, rate: np.full((2, 12 * rate), int(path.stem) + 1, np.float32)
    )
    film = client.film_audio(chain, pieces, clips, 1000)
    edges = [0, 11550, 22175, 30000]
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        assert np.all(film[:, a:b] == i + 1)


def test_request_template(client):
    args = argparse.Namespace(
        extra_params='{"sampler": "euler"}', task="ref2va", field=["flow_shift=12"], size="1344x768", image=[]
    )
    assert client.request_template(args) == {
        "fields": {"flow_shift": "12", "width": "1344", "height": "768"},
        "extra_params": {"sampler": "euler", "task": "ref2va", "video_codec_options": client.LOSSLESS_CLIPS},
        "images": [],
    }
    args.extra_params = '{"video_codec_options": {"crf": "12"}}'
    assert client.request_template(args)["extra_params"]["video_codec_options"] == {"crf": "12"}
    args.extra_params = '{"continue_return_overlap": false, "duration": 5, "task": "t2va"}'
    with pytest.raises(ValueError, match="may not set continue_return_overlap, duration, task"):
        client.request_template(args)
    args.extra_params, args.field = None, ["num_frames=10", "seconds=4"]
    with pytest.raises(ValueError, match="--field may not set num_frames, seconds"):
        client.request_template(args)
    for field in ("flow_shift", "=12"):
        args.field = [field]
        with pytest.raises(ValueError, match=f"--field takes KEY=VALUE, got '{field}'"):
            client.request_template(args)


def test_client_tables_match_the_server(lv, client):
    assert client.ASPECT_RATIOS == MINIMAX_H3_SUPPORTED_ASPECT_RATIOS
    assert lv.Geometry().max_reference_seconds == MINIMAX_H3_MAX_REFERENCE_DURATION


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
def test_size_sends_an_aspect_ratio_for_t2va_and_fl2va(client, task, size, field, extra_params, expected):
    request = client.request_template(
        argparse.Namespace(extra_params=extra_params, task=task, field=field, size=size, image=[])
    )
    assert request["fields"].get("aspect_ratio") == expected
    if size:
        width, height = size.split("x")
        canvas = server_canvas({**request["fields"], "fps": "24", "num_frames": "124"}, request["extra_params"], {})
        assert canvas == (int(height), int(width))


def test_generate_sends_one_request_per_hop(lv, client, server, tmp_path):
    plan = lv.plan(500, prompt="p", task="ref2va")
    image = tmp_path / "character.png"
    image.write_bytes(b"png")
    manifest = job_manifest(lv, plan, {"task": "ref2va"}, [str(image)])
    args = argparse.Namespace(poll_seconds=0, timeout=1)
    for index in range(2):
        manifest["hops"][index] = client.generate(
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
    with pytest.raises(RuntimeError, match="returned 255 frames, the plan expects 277; the server trimmed"):
        client.generate(tmp_path, manifest, 1, args, reroll=1, prompt=None, regenerate=True)
    manifest["geometry"]["continue_into"] = "unsupported"
    with pytest.raises(ValueError, match="declares continue_into unsupported"):
        client.generate(tmp_path, manifest, 0, args, reroll=1, prompt=None, regenerate=True)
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
def test_unknown_continue_into_is_tried_and_a_refusal_suggests_onward(
    lv, client, server, monkeypatch, tmp_path, refusal
):
    plan = lv.plan(500, prompt="p", task="ref2va")
    manifest = job_manifest(lv, plan, {"task": "ref2va"})
    manifest["geometry"]["continue_into"] = "unknown"
    args = argparse.Namespace(poll_seconds=0, timeout=1)
    for index in range(2):
        manifest["hops"][index] = client.generate(
            tmp_path, manifest, index, args, reroll=0, prompt=None, regenerate=False
        )
    codes: list[int] = []

    def fail(base_url, video_id, poll_seconds, timeout):
        code = codes.pop(0)
        message = f"{video_id} failed ({code}): {refusal if code == 400 else 'out of memory'}"
        raise client.RequestRefusedError(message) if code == 400 else RuntimeError(message)

    monkeypatch.setattr(client, "wait", fail)
    codes.append(400)
    with pytest.raises(RuntimeError, match=f"{refusal}\nthe server refused continue_into: regenerate with --onward"):
        client.generate(tmp_path, manifest, 0, args, reroll=1, prompt=None, regenerate=True)
    assert server.posts[-1]["extra_params"]["continue_into"] == "v1"
    codes.append(500)
    with pytest.raises(RuntimeError, match="^v3 failed \\(500\\): out of memory$"):
        client.generate(tmp_path, manifest, 0, args, reroll=2, prompt=None, regenerate=True)
    assert server.posts[-1]["extra_params"]["continue_into"] == "v1"
    codes.append(400)
    with pytest.raises(RuntimeError, match=f"^v4 failed \\(400\\): {refusal}$"):
        client.generate(tmp_path, manifest, 0, args, reroll=3, prompt=None, regenerate=False)
    assert "continue_into" not in server.posts[-1]["extra_params"]
    unknown = {"detail": "continue_into video 'v1' is unknown, expired or has not completed."}
    monkeypatch.setattr(client.requests, "post", lambda url, files, timeout: http_response(400, unknown))
    gone = "the server holds no completed v1, the clip of hop 1, because its latents expired, were evicted or deleted, or are not finished"
    with pytest.raises(
        RuntimeError, match=f"returned 400: .*\\n{gone}; regenerate from hop 0 with regen --hop 0 --onward$"
    ):
        client.generate(tmp_path, manifest, 0, args, reroll=4, prompt=None, regenerate=True)


def test_fl2va_sends_the_first_frame_with_the_first_hop_only(lv, client, server, tmp_path):
    image = tmp_path / "first.png"
    image.write_bytes(b"png")
    args = argparse.Namespace(
        extra_params=None, task=None, reference_video=None, field=[], size=None, image=[str(image)]
    )
    request = client.request_template(args)
    assert request["extra_params"] == {"task": "fl2va", "video_codec_options": client.LOSSLESS_CLIPS}
    plan = lv.plan(480, prompt="p", task=client.job_task(args))
    assert windows(plan) == [175, 175, 175]
    manifest = job_manifest(lv, plan, request["extra_params"], request["images"])
    run = argparse.Namespace(poll_seconds=0, timeout=1)
    for index in range(3):
        manifest["hops"][index] = client.generate(
            tmp_path, manifest, index, run, reroll=0, prompt=None, regenerate=False
        )
    client.generate(tmp_path, manifest, 0, run, reroll=1, prompt=None, regenerate=True)
    client.generate(tmp_path, manifest, 1, run, reroll=1, prompt=None, regenerate=True)
    sent = [(post["extra_params"]["task"], [upload[1] for upload in post["uploads"]]) for post in server.posts]
    assert sent == [("fl2va", ["first.png"]), ("t2va", []), ("t2va", []), ("fl2va", ["first.png"]), ("t2va", [])]
    for post in server.posts:
        uploads = [upload[1] for upload in post["uploads"]]
        assert _resolve_task(post["extra_params"], {"image": uploads or None}) == post["extra_params"]["task"]
    assert server.posts[3]["extra_params"]["continue_into"] == "v1"
    client.check_first_frame(plan, request)
    for images, extra in (
        ([str(image)] * 2, {"task": "fl2va"}),
        ([str(image)], {"task": "fl2va", "frame_indices": [-1]}),
    ):
        with pytest.raises(ValueError, match="an FL2VA plan of several hops takes one first-frame image"):
            client.check_first_frame(plan, {"images": images, "extra_params": extra})
    client.check_first_frame(
        lv.plan(300, prompt="p", task="fl2va"), {"images": [str(image)] * 2, "extra_params": {"task": "fl2va"}}
    )
    tasks = [
        client.job_task(argparse.Namespace(task=task, reference_video=video, image=images))
        for task, video, images in (
            (None, "ref.mp4", ["a.png"]),
            (None, None, ["a.png"]),
            (None, None, []),
            ("ref2va", None, ["a.png"]),
        )
    ]
    assert tasks == ["ref2va", "fl2va", "t2va", "ref2va"]


def test_run_resume_and_regenerate(lv, client, server, monkeypatch, tmp_path):
    monkeypatch.setattr(client.requests, "get", lambda url, timeout: NO_CAPABILITIES)
    monkeypatch.setattr(client, "splice", lambda out_dir: out_dir / "film.mp4")
    out = tmp_path / "job"
    flags = "--base-url http://server --frames 640 --prompt p --size 1344x768".split()
    client.main(["run", "--out-dir", str(out), *flags])
    manifest = client.load_manifest(out)
    assert manifest["plan"] == lv.plan(640, prompt="p", task="t2va")
    assert [entry["video_id"] for entry in manifest["hops"]] == ["v0", "v1", "v2"]
    with pytest.raises(SystemExit, match="manifest.json exists"):
        client.main(["run", "--out-dir", str(out), "--frames", "640", "--prompt", "p"])
    manifest["hops"][2] = {}
    client.save_manifest(out, manifest)
    client.main(["run", "--out-dir", str(out), "--resume"])
    assert [entry["video_id"] for entry in client.load_manifest(out)["hops"]] == ["v0", "v1", "v3"]
    client.main(["regen", "--out-dir", str(out), "--hop", "1", "--prompt", "q"])
    assert server.posts[-1]["extra_params"] == {
        "task": "t2va",
        "video_codec_options": {"crf": "0", "preset": "ultrafast", "threads": "0"},
        "continue_from": "v0",
        "continue_into": "v3",
        "continue_overlap_frames": 22,
        "continuation_pin": "video",
        "continue_return_overlap": True,
    }
    client.main(["regen", "--out-dir", str(out), "--hop", "1", "--onward", "--window", "277"])
    assert [post["extra_params"]["continue_from"] for post in server.posts[-2:]] == ["v0", "v5"]
    assert not any("continue_into" in post["extra_params"] for post in server.posts[-2:])
    hops = client.load_manifest(out)["hops"]
    assert [(hop["video_id"], hop["reroll"], hop["prompt"]) for hop in hops] == [
        ("v0", 0, "p"),
        ("v5", 2, "q"),
        ("v6", 1, "p"),
    ]
    assert [[old["video_id"] for old in hop.get("history", [])] for hop in hops] == [[], ["v1", "v4"], ["v3"]]
    with pytest.raises(SystemExit, match="error: hop 1 has a 277-frame window"):
        client.main(["regen", "--out-dir", str(out), "--hop", "1", "--window", "328"])
    posts = len(server.posts)
    for hop in ("3", "-1"):
        with pytest.raises(SystemExit, match=f"^error: --hop {hop} is outside the plan's hops 0 to 2$"):
            client.main(["regen", "--out-dir", str(out), "--hop", hop])
    manifest = client.load_manifest(out)
    manifest["hops"][2] = {}
    client.save_manifest(out, manifest)
    with pytest.raises(SystemExit, match="^error: hop 2 has no clip yet: finish the film with run --resume first$"):
        client.main(["regen", "--out-dir", str(out), "--hop", "2"])
    assert len(server.posts) == posts
    client.main(["regen", "--out-dir", str(out), "--hop", "1", "--onward"])
    hops = client.load_manifest(out)["hops"]
    assert [(hop["video_id"], hop["reroll"], hop["prompt"]) for hop in hops] == [
        ("v0", 0, "p"),
        (f"v{posts}", 3, "q"),
        (f"v{posts + 1}", 0, "p"),
    ]
    assert [len(hop.get("history", [])) for hop in hops] == [0, 3, 0]
    assert server.posts[-1]["extra_params"]["continue_from"] == f"v{posts}"
    image = tmp_path / "first.png"
    image.write_bytes(b"png")
    with pytest.raises(SystemExit, match="error: an FL2VA plan of several hops takes one first-frame image"):
        client.main(
            ["run", "--out-dir", str(tmp_path / "fl2va"), "--frames", "480", "--prompt", "p"]
            + ["--image", str(image)] * 2
        )


def test_an_expired_source_names_the_hop_to_regenerate_from(lv, client, server, monkeypatch, tmp_path):
    monkeypatch.setattr(client.requests, "get", lambda url, timeout: NO_CAPABILITIES)
    monkeypatch.setattr(client, "splice", lambda out_dir: out_dir / "film.mp4")
    out = tmp_path / "job"
    flags = "--base-url http://server --frames 640 --prompt p --size 1344x768".split()
    client.main(["run", "--out-dir", str(out), *flags])
    accept = client.requests.post

    def post(url, files, timeout):
        extra = json.loads(dict((name, part[1]) for name, part in files if part[0] is None)["extra_params"])
        for key in ("continue_from", "continue_into"):
            if extra.get(key) == "v1":
                detail = f"{key} video 'v1' is unknown, expired or has not completed."
                return http_response(400, {"detail": detail})
        return accept(url, files, timeout)

    monkeypatch.setattr(client.requests, "post", post)
    manifest = client.load_manifest(out)
    manifest["hops"][2] = {}
    client.save_manifest(out, manifest)
    refusal = "the server holds no completed v1, the clip of hop 1, because its latents expired, were evicted or deleted, or are not finished"
    with pytest.raises(
        SystemExit,
        match=f"continue_from video 'v1' is unknown.*\n{refusal}; regenerate from hop 1 with regen --hop 1 --onward \\(from hop 0, the shot's first hop, "
        "if hop 1's own source is gone too\\)$",
    ):
        client.main(["run", "--out-dir", str(out), "--resume"])
    with pytest.raises(
        SystemExit,
        match=f"continue_into video 'v1' is unknown.*\n{refusal}; regenerate from hop 0 with regen --hop 0 --onward$",
    ):
        client.main(["regen", "--out-dir", str(out), "--hop", "0"])
    client.main(["regen", "--out-dir", str(out), "--hop", "1", "--onward"])
    hops = client.load_manifest(out)["hops"]
    assert [hop["video_id"] for hop in hops] == ["v0", "v3", "v4"]
    assert [post["extra_params"]["continue_from"] for post in server.posts[-2:]] == ["v0", "v3"]


@pytest.mark.parametrize("key", ["continue_from", "continue_into"])
def test_a_worker_refusal_of_an_evicted_source_names_the_hop(client, server, monkeypatch, tmp_path, key):
    monkeypatch.setattr(client.requests, "get", lambda url, timeout: NO_CAPABILITIES)
    monkeypatch.setattr(client, "splice", lambda out_dir: out_dir / "film.mp4")
    out = tmp_path / "job"
    flags = "--base-url http://server --frames 640 --prompt p --size 1344x768".split()
    client.main(["run", "--out-dir", str(out), *flags])
    reason = "the video is unknown, was not generated by this server, or was evicted"

    def fail(base_url, video_id, poll_seconds, timeout):
        message = f"MiniMax H3 has no cached latents for {key}='v1'; {reason}"
        raise client.RequestRefusedError(f"{video_id} failed (400): {message}")

    monkeypatch.setattr(client, "wait", fail)
    hop = 2 if key == "continue_from" else 0
    start = 1 if key == "continue_from" else 0
    gone = "the server holds no completed v1, the clip of hop 1, because its latents expired, were evicted or deleted, or are not finished"
    tail = " \\(from hop 0, the shot's first hop, if hop 1's own source is gone too\\)" if start else ""
    how = f"regenerate from hop {start} with regen --hop {start} --onward{tail}$"
    with pytest.raises(SystemExit, match=f"no cached latents for {key}='v1'.*\n{gone}; {how}"):
        client.main(["regen", "--out-dir", str(out), "--hop", str(hop)])
    assert [entry["video_id"] for entry in client.load_manifest(out)["hops"]] == ["v0", "v1", "v2"]


@pytest.mark.parametrize("key", ["continue_from", "continue_into"])
def test_the_hint_matches_the_servers_own_refusals(client, monkeypatch, key):
    import asyncio
    from types import SimpleNamespace

    from fastapi import HTTPException

    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3
    from vllm_omni.entrypoints.openai.video.generation import helpers
    from vllm_omni.errors import OmniClientError
    from vllm_omni.model_executor.models.minimax_h3.continuation_request import ContinuationRequest

    async def not_completed(handler, source):
        return False

    monkeypatch.setattr(helpers, "_latent_source_completed", not_completed)
    handler = SimpleNamespace(supports_latent_continuation=True)
    with pytest.raises(HTTPException) as refused:
        asyncio.run(helpers._require_latent_source(handler, key, "video_gen_a"))
    pipe = object.__new__(pipeline_minimax_h3.MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipe)
    pipe._shared_cached_clip = lambda source: None
    with pytest.raises(OmniClientError) as evicted:
        if key == "continue_from":
            pipe._resolve_latent_continuation({key: "video_gen_a"}, None, inherit_canvas=False)
        else:
            pipe._resolve_latent_suffix(ContinuationRequest("video_gen_a", 22), None, None)
    for message in (str(refused.value.detail), str(evicted.value)):
        assert client.missing_source(message, {key: "video_gen_a"}) == (key, "video_gen_a")
        assert client.missing_source(message, {key: "video_gen_b"}) is None


def test_regen_onward_in_an_unfinished_multi_shot_film_leaves_later_shots_to_resume(
    client, server, monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(client.requests, "get", lambda url, timeout: NO_CAPABILITIES)
    spliced = []
    real_splice = client.splice

    def fake_splice(out_dir):
        spliced.append(out_dir)
        return out_dir / "film.mp4"

    monkeypatch.setattr(client, "splice", fake_splice)
    board = tmp_path / "board.json"
    board.write_text(json.dumps({"type": "segments", "segments": segments((20, "a"), (10, "b"))}))
    out = tmp_path / "job"
    flags = f"--base-url http://server --storyboard {board} --task t2va --size 1344x768".split()
    client.main(["run", "--out-dir", str(out), *flags])
    manifest = client.load_manifest(out)
    starts = [index for index, hop in enumerate(manifest["plan"]["hops"]) if hop["parent"] is None]
    assert len(starts) == 2 and starts[1] >= 2
    last = starts[1] - 1
    for index in range(last, len(manifest["hops"])):
        manifest["hops"][index] = {}
    client.save_manifest(out, manifest)
    spliced.clear()
    client.main(["regen", "--out-dir", str(out), "--hop", str(last - 1), "--onward"])
    hops = client.load_manifest(out)["hops"]
    assert all(hops[index].get("file") for index in range(starts[1]))
    assert not any(hops[index].get("file") for index in range(starts[1], len(hops)))
    unmade = ", ".join(map(str, range(starts[1], len(hops))))
    assert (
        f"not spliced: no up-to-date clip for hop {unmade}; finish the film with run --resume"
        in capsys.readouterr().err
    )
    assert spliced == []
    monkeypatch.setattr(client, "splice", real_splice)
    with pytest.raises(
        SystemExit, match=f"^error: no up-to-date clip for hop {unmade}: finish the film with run --resume$"
    ):
        client.main(["splice", "--out-dir", str(out)])
    monkeypatch.setattr(client, "splice", fake_splice)
    client.main(["run", "--out-dir", str(out), "--resume"])
    assert all(entry.get("file") for entry in client.load_manifest(out)["hops"]) and spliced == [out]


def test_regen_never_reuses_a_reroll_of_the_hop(client, server, monkeypatch, tmp_path):
    monkeypatch.setattr(client.requests, "get", lambda url, timeout: NO_CAPABILITIES)
    monkeypatch.setattr(client, "splice", lambda out_dir: out_dir / "film.mp4")
    out = tmp_path / "job"
    flags = "--base-url http://server --frames 640 --prompt p --size 1344x768".split()
    client.main(["run", "--out-dir", str(out), *flags])
    client.main(["regen", "--out-dir", str(out), "--hop", "1", "--reroll", "5"])
    client.main(["regen", "--out-dir", str(out), "--hop", "1", "--reroll", "1"])
    posts = len(server.posts)
    for used in ("0", "1", "5"):
        with pytest.raises(
            SystemExit, match=f"^error: hop 1 already has a clip of re-roll {used}: pick another --reroll$"
        ):
            client.main(["regen", "--out-dir", str(out), "--hop", "1", "--reroll", used])
    assert len(server.posts) == posts
    client.main(["regen", "--out-dir", str(out), "--hop", "1"])
    hop = client.load_manifest(out)["hops"][1]
    assert (hop["reroll"], hop["file"]) == (6, "hop_001_r6.mp4")
    assert [old["reroll"] for old in hop["history"]] == [0, 5, 1]
    assert {old["file"] for old in hop["history"]} == {"hop_001_r0.mp4", "hop_001_r5.mp4", "hop_001_r1.mp4"}


def test_guide_commands_run_as_written(client, server, monkeypatch, tmp_path):
    monkeypatch.setattr(client.requests, "get", lambda url, timeout: NO_CAPABILITIES)
    monkeypatch.setattr(client, "splice", lambda out_dir: out_dir / "film.mp4")
    monkeypatch.chdir(tmp_path)
    guide = GUIDE.read_text()
    (tmp_path / "storyboard.json").write_text(guide.split("<<'EOF'\n")[1].split("\nEOF")[0])
    lines = guide.replace("\\\n", "").splitlines()
    commands = [shlex.split(line)[2:] for line in lines if line.startswith(CLI)]
    runs = [argv for argv in commands if "--reference-video" not in argv]
    assert [argv[0] for argv in runs] == ["plan", "run", "regen", "run"]
    for argv in runs:
        client.main(argv)
    assert len(server.posts) == 9
    assert {
        (post["fields"]["width"], post["fields"]["height"], post["fields"]["aspect_ratio"]) for post in server.posts
    } == {("1344", "768", "16:9")}


def test_every_ref2va_hop_sends_the_size(client, server, monkeypatch, tmp_path):
    monkeypatch.setattr(client.requests, "get", lambda url, timeout: NO_CAPABILITIES)
    monkeypatch.setattr(client, "splice", lambda out_dir: out_dir / "film.mp4")
    image = tmp_path / "character.png"
    image.write_bytes(b"png")
    out = str(tmp_path / "job")
    client.main(f"run --out-dir {out} --frames 640 --prompt p --task ref2va --size 832x480 --image {image}".split())
    client.main(["regen", "--out-dir", out, "--hop", "1"])
    client.main(["regen", "--out-dir", out, "--hop", "0", "--onward"])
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


def test_plan_command(lv, client, tmp_path, capsys):
    shots = segments((6, "a"), (20, "b"), (4, "c"))
    storyboard = tmp_path / "storyboard.json"
    storyboard.write_text(json.dumps({"type": "segments", "segments": shots}))
    client.main(["plan", "--storyboard", str(storyboard), "--opening", "Dawn."])
    assert json.loads(capsys.readouterr().out) == lv.plan(segments=shots, task="t2va", opening="Dawn.")
    client.main(["plan", "--duration", "40", "--prompt", "p", "--task", "fl2va"])
    assert json.loads(capsys.readouterr().out) == lv.plan(960, prompt="p", task="fl2va")
    with pytest.raises(SystemExit, match="error: split=never: 960 frames exceed one request of 362"):
        client.main(["plan", "--duration", "40", "--prompt", "p", "--split", "never"])
    storyboard.write_text(json.dumps({"segments": shots}))
    with pytest.raises(SystemExit, match="error: the storyboard must be"):
        client.main(["plan", "--storyboard", str(storyboard)])


SERVER_JOBS = {
    "t2va": {"frames": 640, "task": "t2va"},
    "t2va_longer_last_hop": {"frames": 533, "task": "t2va"},
    "fl2va": {"frames": 480, "task": "fl2va"},
    "tracking": {"frames": 624, "task": "ref2va", "reference_frames": 624},
    "tracking_longest_chain": {"frames": 7162, "task": "ref2va", "reference_frames": 7162},
    "concat": {"frames": 640, "task": "t2va", "return_overlap": False},
    "overlap_39": {"frames": 900, "task": "t2va", "overlap_frames": 39, "pin_head": "all"},
    "hard_cut": {"frames": 720, "task": "t2va", "cuts": [300], "split": "always"},
}


def server_window(task, body):
    extra = {"aspect_ratio": "1:1", **body["extra_params"]}
    sampling = OmniDiffusionSamplingParams(width=64, height=64, fps=24, num_frames=body["num_frames"], extra_args=extra)
    return resolve_minimax_h3_shape(task, sampling, Image.new("RGB", (64, 64)) if task == "fl2va" else None)[2]


@pytest.mark.parametrize("job", SERVER_JOBS.values(), ids=SERVER_JOBS.keys())
def test_requests_match_the_server(lv, job):
    plan = lv.plan(prompt="p", **job)
    ids = [f"v{i}" for i in range(len(plan["hops"]))]
    clips: dict[int, CachedClip] = {}
    regenerated_into = 0
    for regenerate in (False, True):
        for hop in plan["hops"]:
            index, window = hop["index"], hop["window"]
            task = "t2va" if job["task"] == "fl2va" and index else job["task"]
            body = lv.hop_request(plan, index, ids, regenerate=regenerate)
            extra = body["extra_params"]
            assert server_window(task, body) == window
            resolve_continuation_pin(extra, continuation=None)
            source = resolve_continuation_request(extra)
            trimmed = source is not None and not resolve_continue_return_overlap(extra)
            assert window - (source.overlap_frames if trimmed else 0) == lv.clip_frames(plan, index)
            start = 0
            if source is not None:
                placed = plan_latent_continuation(
                    clips[hop["parent"]], source, num_frames=window, latent_h=4, latent_w=4
                )
                start = placed.prefix.start_frame
            assert start == hop["global_start"] - plan["shots"][hop["shot"]]["start"] and start % 3 == 0
            head = source.overlap_frames if source is not None else 0
            following = resolve_continuation_request(extra, CONTINUE_INTO)
            if following is not None:
                plan_latent_suffix(
                    clips[index + 1],
                    following,
                    start_frame=start,
                    num_frames=window,
                    head_frames=head,
                    latent_h=4,
                    latent_w=4,
                )
                regenerated_into += 1
            audio = torch.zeros(2, 32, _audio_t(start + window) - _audio_t(start))
            clips.setdefault(
                index, CachedClip(torch.zeros(1, 24, _video_t(window), 4, 4), audio, start, window, overlap_frames=head)
            )
    assert regenerated_into == sum(hop["parent"] is not None for hop in plan["hops"])


def test_server_geometry(lv, client, monkeypatch):
    routes = [
        {"path": "/v1/realtime/video", "request": {}},
        {"path": "/v1/videos/sync", "request": {"continuation": H3_CONTINUATION}},
        {"path": "/v1/videos", "request": {"continuation": UNPINNED}},
    ]
    profile = {"request": {"continuation": H3_CONTINUATION}, "routes": routes}
    declared = {"models": [{"operations": {"video_generation": {"profiles": [profile]}}}]}
    undeclared = {"models": [{"operations": {"video_generation": {"profiles": [{"routes": routes[:1]}]}}}]}
    features = {key: H3_CONTINUATION[key] for key in ("support", "pin_modes", "return_overlap", "continue_into")}
    route = {"path": "/v1/videos", "request": {"continuation": features}}
    partial = {"models": [{"operations": {"video_generation": {"profiles": [{"routes": [route]}]}}}]}
    responses = {
        "declared": http_response(200, declared),
        "undeclared": http_response(200, undeclared),
        "partial": http_response(200, partial),
        "missing": NO_CAPABILITIES,
        "failing": http_response(500, "Internal Server Error"),
    }
    monkeypatch.setattr(client.requests, "get", lambda url, timeout: responses[url.split("/")[2]])
    unpinned = lv.Geometry(pin_modes=("none",), return_overlap=False, continue_into="unsupported")
    assert client.server_geometry("http://declared") == unpinned
    assert client.server_geometry("http://undeclared") == lv.Geometry()
    assert client.server_geometry("http://partial") == lv.Geometry()
    assert client.server_geometry("http://missing") == lv.Geometry()
    with pytest.raises(RuntimeError, match="^GET /v1/omni/capabilities returned 500: Internal Server Error$"):
        client.server_geometry("http://failing")

    def refuse(url, timeout):
        raise client.requests.ConnectionError("connection refused")

    monkeypatch.setattr(client.requests, "get", refuse)
    with pytest.raises(RuntimeError, match="^cannot read http://down/v1/omni/capabilities: connection refused$"):
        client.server_geometry("http://down")
    with pytest.raises(SystemExit, match="^error: cannot read http://down/v1/omni/capabilities: connection refused$"):
        client.main(["plan", "--base-url", "http://down", "--duration", "8", "--prompt", "p"])


def test_wait_reports_the_server_error(client, monkeypatch, tmp_path):
    def reply(status, body):
        return http_response(status, body, "http://server/v1/videos/v1")

    def get(url, timeout):
        return replies.pop(0) if "/v1/videos/" in url else NO_CAPABILITIES

    error = {"code": 400, "message": "t2va requires an explicit aspect_ratio"}
    replies = [reply(200, '{"status": "in_progress"}'), reply(400, json.dumps({"status": "failed", "error": error}))]
    monkeypatch.setattr(client.requests, "get", get)
    with pytest.raises(client.RequestRefusedError, match="v1 failed \\(400\\): t2va requires an explicit aspect_ratio"):
        client.wait("http://server", "v1", 0, 60)
    replies.append(reply(500, json.dumps({"status": "failed", "error": {"code": 500, "message": "out of memory"}})))
    with pytest.raises(RuntimeError, match="^v1 failed \\(500\\): out of memory$") as failed:
        client.wait("http://server", "v1", 0, 60)
    assert not isinstance(failed.value, client.RequestRefusedError)
    for status, body in ((404, '{"detail": "Video not found"}'), (502, "Bad Gateway")):
        replies.append(reply(status, body))
        with pytest.raises(client.requests.HTTPError, match=f"{status} "):
            client.wait("http://server", "v1", 0, 60)
    replies.append(reply(200, '{"id": "v1"}'))
    with pytest.raises(RuntimeError, match="^v1 has an unknown status: None$"):
        client.wait("http://server", "v1", 0, 60)
    replies.append(reply(200, '{"status": "completed"}'))
    client.wait("http://server", "v1", 0, 60)
    replies.append(reply(400, json.dumps({"status": "failed", "error": error})))
    monkeypatch.setattr(client.requests, "post", lambda url, files, timeout: reply(200, '{"id": "v1"}'))
    with pytest.raises(SystemExit, match="^error: v1 failed \\(400\\): t2va requires an explicit aspect_ratio$"):
        client.main(["run", "--out-dir", str(tmp_path), "--duration", "8", "--task", "t2va", "--prompt", "p"])
    replies.append(reply(502, "Bad Gateway"))
    with pytest.raises(SystemExit, match="^error: 502 Server Error: None for url: http://server/v1/videos/v1$"):
        client.main(
            ["run", "--out-dir", str(tmp_path / "gateway"), "--duration", "8", "--task", "t2va", "--prompt", "p"]
        )


def test_ffmpeg_errors_keep_their_stderr(client, monkeypatch, tmp_path):
    def fail(command, check, capture_output, text=False):
        raise client.subprocess.CalledProcessError(1, command, stderr=b"source.mp4: No such file or directory\n")

    monkeypatch.setattr(client.subprocess, "run", fail)
    argv = ["plan", "--reference-video", str(tmp_path / "source.mp4"), "--prompt", "p"]
    with pytest.raises(SystemExit, match="returned non-zero exit status 1.\nsource.mp4: No such file or directory$"):
        client.main(argv)


def test_scene_cut_parsing(client):
    log = "[Parsed_showinfo_1] n:0 pts:61440 pts_time:5 duration\n[Parsed_showinfo_1] n:1 pts:153600 pts_time:12.5 x\n"
    assert client.parse_scene_times(log, 24) == [120, 300]


@needs_ffmpeg
def test_splice_cuts_inside_the_overlap(lv, client, tmp_path):
    plan = lv.plan(500, prompt="p")
    assert keeps(plan) == [[0, 266], [11, 245]]
    hops = []
    for hop, color in zip(plan["hops"], ("red", "blue")):
        hops.append({"file": f"hop_{hop['index']:03d}_r0.mp4"})
        synthetic_clip(client, tmp_path / hops[-1]["file"], hop["window"], color, hop["global_start"])
    manifest = {"geometry": dataclasses.asdict(lv.Geometry()), "plan": plan, "hops": hops, "film": "film.mp4"}
    client.save_manifest(tmp_path, manifest)
    film = client.splice(tmp_path)
    rgb = rgb_frames(client, film).astype(int)
    assert rgb.shape[0] == 500
    red = rgb[..., 0].mean(axis=(1, 2)) > rgb[..., 2].mean(axis=(1, 2))
    assert red[:266].all() and not red[266:].any()
    audio = client.decode_audio(film, 32000)[0]
    assert abs(audio.shape[0] - 500 / 24 * 32000) < 1024
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(audio.shape[0]) / 32000)
    assert np.sqrt(np.mean((audio - tone)[640:-640] ** 2)) < 0.02


@needs_ffmpeg
def test_cut_reference_pads_past_the_source_end(client, tmp_path):
    source = tmp_path / "source.mp4"
    synthetic_clip(client, source, 60, None, sample_rate=48000)
    out = tmp_path / "slice.mp4"
    client.cut_reference(source, out, 24, 60, 124, 24)
    assert client.video_frames(out) == 124
    assert float(client.probe(out)["audio"]["duration"]) == pytest.approx(124 / 24, abs=0.05)
    frames, held = rgb_frames(client, out).astype(int), rgb_frames(client, source)[59].astype(int)
    assert np.abs(frames[36:] - held).max() <= 12 and np.abs(frames[0] - held).max() > 12
    audio = client.decode_audio(out, 48000)
    assert np.abs(audio[:, : 48000 * 36 // 24 - 2048]).max() > 0.3
    assert np.abs(audio[:, 48000 * 36 // 24 + 2048 :]).max() < 0.01


def test_an_fl2va_plan_needs_a_size_for_a_later_shot_or_an_aspect_ratio(lv, client, server, monkeypatch, tmp_path):
    image = str(tmp_path / "first.png")
    one_shot = lv.plan(480, prompt="p", task="fl2va")
    two_shots = lv.plan(None, prompt="", segments=segments((10, "a"), (8, "b")), task="fl2va")
    assert any(hop["parent"] is None for hop in two_shots["hops"][1:])
    extra = {"task": "fl2va"}
    client.check_first_frame(one_shot, {"fields": {}, "extra_params": extra, "images": [image]})
    client.check_first_frame(
        two_shots, {"fields": {"width": "960", "height": "768"}, "extra_params": extra, "images": [image]}
    )
    for plan, fields in ((two_shots, {}), (two_shots, {"width": "960"}), (one_shot, {"aspect_ratio": "4:3"})):
        with pytest.raises(ValueError, match="needs --size when it has a later shot or an aspect_ratio"):
            client.check_first_frame(plan, {"fields": fields, "extra_params": extra, "images": [image]})
    monkeypatch.setattr(client.requests, "get", lambda url, timeout: NO_CAPABILITIES)
    board = tmp_path / "board.json"
    board.write_text(json.dumps({"type": "segments", "segments": segments((10, "a"), (8, "b"))}))
    argv = ["run", "--base-url", "http://server", "--out-dir", str(tmp_path / "job"), "--storyboard", str(board)]
    with pytest.raises(SystemExit, match="needs --size"):
        client.main([*argv, "--image", image])
    assert server.posts == []


def test_a_regen_onward_that_fails_part_way_leaves_the_rest_of_the_shot_to_resume(
    client, server, monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(client.requests, "get", lambda url, timeout: NO_CAPABILITIES)
    real_splice = client.splice
    monkeypatch.setattr(client, "splice", lambda out_dir: out_dir / "film.mp4")
    out = tmp_path / "job"
    flags = "--base-url http://server --frames 640 --prompt p --size 1344x768".split()
    client.main(["run", "--out-dir", str(out), *flags])
    assert [entry["video_id"] for entry in client.load_manifest(out)["hops"]] == ["v0", "v1", "v2"]

    def stall(base_url, video_id, poll_seconds, timeout):
        if video_id == "v4":
            raise TimeoutError(f"{video_id} is still in_progress after {timeout:g} s")

    monkeypatch.setattr(client, "wait", stall)
    with pytest.raises(SystemExit, match="^error: v4 is still in_progress"):
        client.main(["regen", "--out-dir", str(out), "--hop", "0", "--onward"])
    assert "v4 keeps running: run --resume waits for it instead of submitting it again" in capsys.readouterr().err
    manifest = client.load_manifest(out)
    assert [entry["video_id"] for entry in manifest["hops"]] == ["v3", "v1", "v2"]
    assert client.unmade_hops(manifest) == [1, 2]
    with pytest.raises(SystemExit, match="^error: hop 2 continues hop 1, which has no up-to-date clip"):
        client.main(["regen", "--out-dir", str(out), "--hop", "2"])
    assert len(server.posts) == 5
    with pytest.raises(ValueError, match="^no up-to-date clip for hop 1, 2: finish the film with run --resume$"):
        real_splice(out)
    monkeypatch.setattr(client, "wait", lambda *args: None)
    client.main(["run", "--out-dir", str(out), "--resume"])
    hops = client.load_manifest(out)["hops"]
    assert [entry["video_id"] for entry in hops] == ["v3", "v4", "v5"]
    assert [post["extra_params"].get("continue_from") for post in server.posts[3:]] == [None, "v3", "v4"]
    assert [old["video_id"] for old in hops[1]["history"]] == ["v1"] and hops[2]["reroll"] == 1

    def stall_v6(base_url, video_id, poll_seconds, timeout):
        if video_id == "v6":
            raise TimeoutError(f"{video_id} is still in_progress after {timeout:g} s")

    monkeypatch.setattr(client, "wait", stall_v6)
    with pytest.raises(SystemExit, match="v6 is still in_progress"):
        client.main(["regen", "--out-dir", str(out), "--hop", "2"])
    assert "v6 keeps running: the same regen waits for it instead of submitting it again" in capsys.readouterr().err


def test_resume_waits_for_a_job_left_running_and_submits_a_failed_job_again(
    client, server, monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(client.requests, "get", lambda url, timeout: NO_CAPABILITIES)
    monkeypatch.setattr(client, "splice", lambda out_dir: out_dir / "film.mp4")
    flags = "--base-url http://server --frames 640 --prompt p --size 1344x768".split()

    def fail(video_id, error):
        def wait(base_url, job, poll_seconds, timeout):
            if job == video_id:
                raise error

        return wait

    def ids(out):
        return [entry.get("video_id") for entry in client.load_manifest(out)["hops"]]

    left = tmp_path / "left"
    monkeypatch.setattr(client, "wait", fail("v1", TimeoutError("v1 is still queued after 1 s")))
    with pytest.raises(SystemExit, match="^error: v1 is still queued after 1 s$"):
        client.main(["run", "--out-dir", str(left), *flags])
    assert client.load_manifest(left)["hops"][1]["pending"]["video_id"] == "v1"
    assert "v1 keeps running: run --resume waits for it instead of submitting it again" in capsys.readouterr().err
    monkeypatch.setattr(client, "wait", lambda *args: None)
    client.main(["run", "--out-dir", str(left), "--resume"])
    assert ids(left) == ["v0", "v1", "v2"] and len(server.posts) == 3

    gone = tmp_path / "gone"
    monkeypatch.setattr(client, "wait", fail("v4", TimeoutError("v4 is still queued after 1 s")))
    with pytest.raises(SystemExit, match="v4 is still queued"):
        client.main(["run", "--out-dir", str(gone), *flags])
    monkeypatch.setattr(
        client, "wait", fail("v4", requests.HTTPError("502 Server Error", response=http_response(502, {})))
    )
    with pytest.raises(SystemExit, match="502 Server Error"):
        client.main(["run", "--out-dir", str(gone), "--resume"])
    assert client.load_manifest(gone)["hops"][1]["pending"]["video_id"] == "v4" and len(server.posts) == 5
    monkeypatch.setattr(
        client, "wait", fail("v4", requests.HTTPError("404 Client Error: Not Found", response=http_response(404, {})))
    )
    with pytest.raises(SystemExit, match="404 Client Error"):
        client.main(["run", "--out-dir", str(gone), "--resume"])
    assert "pending" not in client.load_manifest(gone)["hops"][1] and len(server.posts) == 5
    monkeypatch.setattr(client, "wait", lambda *args: None)
    client.main(["run", "--out-dir", str(gone), "--resume"])
    assert ids(gone) == ["v3", "v5", "v6"]

    moved = tmp_path / "moved"
    monkeypatch.setattr(client, "wait", fail("v8", TimeoutError("v8 is still queued after 1 s")))
    with pytest.raises(SystemExit, match="v8 is still queued"):
        client.main(["run", "--out-dir", str(moved), *flags])
    monkeypatch.setattr(client, "wait", lambda *args: None)
    client.main(["run", "--out-dir", str(moved), "--resume", "--base-url", "http://other/"])
    manifest = client.load_manifest(moved)
    assert ids(moved) == ["v7", "v9", "v10"] and manifest["base_url"] == "http://other"
    assert [post["url"] for post in server.posts[7:]] == ["http://server/v1/videos"] * 2 + [
        "http://other/v1/videos"
    ] * 2

    failed = tmp_path / "failed"
    monkeypatch.setattr(client, "wait", fail("v12", client.RequestRefusedError("v12 failed (400): refused")))
    with pytest.raises(SystemExit, match="refused"):
        client.main(["run", "--out-dir", str(failed), *flags])
    assert "pending" not in client.load_manifest(failed)["hops"][1]
    monkeypatch.setattr(client, "wait", lambda *args: None)
    client.main(["run", "--out-dir", str(failed), "--resume"])
    assert ids(failed) == ["v11", "v13", "v14"]
    client.main(["regen", "--out-dir", str(failed), "--hop", "1", "--base-url", "http://third"])
    assert server.posts[-1]["url"] == "http://third/v1/videos"
    assert server.posts[-1]["extra_params"]["continue_into"] == "v14"
    assert client.unmade_hops(client.load_manifest(failed)) == []


def test_reference_slices_are_cut_before_the_first_request(client, server, monkeypatch, tmp_path):
    monkeypatch.setattr(client.requests, "get", lambda url, timeout: NO_CAPABILITIES)
    monkeypatch.setattr(client, "splice", lambda out_dir: out_dir / "film.mp4")
    monkeypatch.setattr(client, "normalize_reference", lambda src, dst, fps: dst.write_bytes(b"reference") and 300)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    cut = []

    def interrupted(src, dst, start, end, frames, fps):
        cut.append(dst.name)
        dst.write_bytes(b"partial")
        if dst.name == "hop_001.partial.mp4":
            raise KeyboardInterrupt

    monkeypatch.setattr(client, "cut_reference", interrupted)
    out = tmp_path / "job"
    argv = ["run", "--base-url", "http://server", "--out-dir", str(out), "--reference-video", str(source)]
    with pytest.raises(KeyboardInterrupt):
        client.main([*argv, "--prompt", "p"])
    assert cut == ["hop_000.partial.mp4", "hop_001.partial.mp4"] and server.posts == []
    assert (out / "refs" / "hop_000.mp4").exists() and not (out / "refs" / "hop_001.mp4").exists()
    hops = len(client.load_manifest(out)["plan"]["hops"])
    assert hops >= 3

    def sized(src, dst, start, end, frames, fps):
        cut.append(dst.name)
        dst.write_bytes(b"x" * (9 if dst.name == "hop_002.partial.mp4" else 8))

    monkeypatch.setattr(client, "cut_reference", sized)
    monkeypatch.setattr(client, "MAX_REFERENCE_VIDEO_BYTES", 8)
    with pytest.raises(SystemExit, match="hop_002.mp4 is 0.0 MiB, over the server's 0 MiB reference video limit"):
        client.main(["run", "--out-dir", str(out), "--resume"])
    assert server.posts == []
    monkeypatch.setattr(client, "MAX_REFERENCE_VIDEO_BYTES", 9)
    client.main(["run", "--out-dir", str(out), "--resume"])
    assert len(server.posts) == hops
    assert cut[2:] == [f"hop_{index:03d}.partial.mp4" for index in range(1, hops)]


def test_the_reference_video_limit_is_the_servers(client):
    from vllm_omni.entrypoints.openai.video.generation.helpers import MINIMAX_H3_MAX_REFERENCE_VIDEO_BYTES

    assert client.MAX_REFERENCE_VIDEO_BYTES == MINIMAX_H3_MAX_REFERENCE_VIDEO_BYTES


@needs_ffmpeg
def test_a_failed_splice_keeps_the_previous_film(lv, client, monkeypatch, tmp_path):
    plan = lv.plan(500, prompt="p")
    hops = []
    for hop, color in zip(plan["hops"], ("red", "blue")):
        hops.append({"file": f"hop_{hop['index']:03d}_r0.mp4"})
        synthetic_clip(client, tmp_path / hops[-1]["file"], hop["window"], color, hop["global_start"])
    client.save_manifest(
        tmp_path, {"plan": plan, "hops": hops, "film": "film.mp4", "geometry": dataclasses.asdict(lv.Geometry())}
    )
    film = client.splice(tmp_path)
    before = film.read_bytes()
    real_ffmpeg = client.ffmpeg

    def fail_the_film(*args):
        if args[-1].endswith("film.partial.mp4"):
            Path(args[-1]).write_bytes(b"truncated")
            raise client.subprocess.CalledProcessError(1, "ffmpeg")
        return real_ffmpeg(*args)

    monkeypatch.setattr(client, "ffmpeg", fail_the_film)
    with pytest.raises(client.subprocess.CalledProcessError):
        client.splice(tmp_path)
    assert film.read_bytes() == before
    assert sorted(path.name for path in tmp_path.glob("film*")) == ["film.mp4"]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import json
import math
import re
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from fastapi import HTTPException
from PIL import Image

from tools.minimax_h3 import long_video
from vllm_omni.diffusion.models.minimax_h3.continuation import resolve_continuation_pin, resolve_continue_return_overlap
from vllm_omni.diffusion.models.minimax_h3.latent_cache import CachedClip, plan_latent_continuation, plan_latent_suffix
from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest
from vllm_omni.entrypoints.openai.serving_video import OmniOpenAIServingVideo
from vllm_omni.entrypoints.openai.video.generation.helpers import (
    MINIMAX_H3_MAX_REFERENCE_VIDEO_BYTES,
    validate_latent_continuation_source,
)
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.minimax_h3.continuation_request import CONTINUE_INTO, resolve_continuation_request
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import resolve_minimax_h3_shape
from vllm_omni.model_executor.models.minimax_h3.long_video import MINIMAX_H3_MAX_CONTINUATION_SECONDS
from vllm_omni.model_executor.models.minimax_h3.preprocessing import MINIMAX_H3_SUPPORTED_ASPECT_RATIOS
from vllm_omni.model_executor.models.minimax_h3.reference_video import MINIMAX_H3_MAX_REFERENCE_DURATION

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

GUIDE = Path(__file__).resolve().parents[2] / "docs/features/minimax_h3_long_video.md"


def windows(plan):
    return [hop["window"] for hop in plan["hops"]]


def keeps(plan):
    return [hop["keep"] for hop in plan["hops"]]


def segments(*items):
    return [{"duration": duration, "prompt": prompt} for duration, prompt in items]


def film_frames_of(plan):
    covered: list[int] = []
    for hop in plan["hops"]:
        covered += range(hop["global_start"] + hop["keep"][0], hop["global_start"] + hop["keep"][1])
    return covered


def video_latents(frames):
    return (frames - 5) // 17 * 5 + 2


def audio_latents(frame):
    return round(frame * 5 / 3)


def test_the_guide_shows_the_plan_document():
    documented = json.loads(GUIDE.read_text().split("```json\n")[1].split("\n```")[0])
    plan = long_video.plan_film(600, prompt="…", reference_frames=600)
    assert {**plan, "hops": plan["hops"][:2]} == documented


@pytest.mark.parametrize(("overlap", "legal"), [(22, [124, 175, 226, 277, 328]), (39, [141, 192, 243, 294, 345])])
def test_legal_windows_follow_the_request_rules(overlap, legal):
    geometry = long_video.Geometry(overlap_frames=overlap)
    assert geometry.legal_windows() == legal
    assert geometry.request_windows()[0] == 107 and geometry.request_windows()[-1] == 362
    assert all((w - overlap) % 3 == 0 and (w - overlap) % 17 == 0 and w - overlap >= 102 for w in legal)
    assert long_video.snap(150, geometry) == legal[1 if overlap == 22 else 0]


def test_overlap_must_be_on_the_grid():
    with pytest.raises(ValueError, match="17n\\+5"):
        long_video.Geometry(overlap_frames=20)


@pytest.mark.parametrize(
    ("task", "reference", "expected"),
    [
        ("t2va", None, [277, 226]),
        ("fl2va", None, [175, 175, 175]),
        ("ref2va", None, [277, 226]),
        (None, 480, [124] * 5),
    ],
)
def test_hop_frames_default_by_task(task, reference, expected):
    assert windows(long_video.plan_film(480, prompt="p", task=task, reference_frames=reference)) == expected


@pytest.mark.parametrize("frames", [363, 400, 500, 640, 1000, 1441])
def test_every_hop_uses_a_legal_window_and_the_film_is_trimmed(frames):
    plan = long_video.plan_film(frames, prompt="p")
    assert all(window in plan["geometry"]["legal_windows"] for window in windows(plan))
    assert film_frames_of(plan) == list(range(frames))


def test_continuous_chain():
    plan = long_video.plan_film(640, prompt="p")
    assert plan["shots"] == [{"index": 0, "start": 0, "frames": 640, "policy": "continuous"}]
    assert windows(plan) == [277, 277, 175]
    assert [hop["num_frames"] for hop in plan["hops"]] == [277, 255, 153]
    assert [hop["global_start"] for hop in plan["hops"]] == [0, 255, 510]
    assert [hop["parent"] for hop in plan["hops"]] == [None, 0, 1]
    assert keeps(plan) == [[0, 266], [11, 266], [11, 130]]


def test_connect_point():
    assert keeps(long_video.plan_film(640, prompt="p", connect_point=5)) == [[0, 260], [5, 260], [5, 130]]
    assert keeps(long_video.plan_film(640, prompt="p", connect_point=16)) == [[0, 271], [16, 271], [16, 130]]
    for bad in (4, 17):
        with pytest.raises(ValueError, match="connect_point must be in \\[5, 16\\]"):
            long_video.plan_film(640, prompt="p", connect_point=bad)
    assert long_video.plan_film(640, prompt="p", overlap_frames=39)["job"]["connect_point"] == 19
    with pytest.raises(ValueError, match="^a 5-frame overlap is too short to splice inside$"):
        long_video.plan_film(640, prompt="p", overlap_frames=5)


def test_tracking_chain_slices_the_reference():
    plan = long_video.plan_film(624, prompt="p", reference_frames=624)
    assert windows(plan) == [124] * 6
    starts = [hop["global_start"] for hop in plan["hops"]]
    assert starts == [0, 102, 204, 306, 408, 510]
    assert [hop["reference"] for hop in plan["hops"]] == [{"start": start, "frames": 124} for start in starts]
    assert long_video.reference_span(plan, 5, 624) == (510, 624)
    assert long_video.reference_span(plan, 5, 600) == (510, 600)
    ended = long_video.plan_film(624, prompt="p", reference_frames=500)
    assert ended["hops"][-1]["reference"] == {"start": 499, "frames": 124}
    assert long_video.reference_span(ended, 5, 500) == (499, 500)
    assert any("ends before frame 510" in warning for warning in ended["warnings"])


def test_tracking_fits_one_request():
    plan = long_video.plan_film(100, prompt="p", reference_frames=100)
    assert plan["shots"][0]["policy"] == "native"
    assert windows(plan) == [107] and keeps(plan) == [[0, 100]]
    assert plan["hops"][0]["reference"] == {"start": 0, "frames": 107}
    assert windows(long_video.plan_film(130, prompt="p", reference_frames=130)) == [124, 124]


def test_split():
    with pytest.raises(ValueError, match="exceed one request of 362"):
        long_video.plan_film(400, prompt="p", split="never")
    never = long_video.plan_film(362, prompt="p", split="never", cuts=[100])
    assert windows(never) == [362]
    assert never["warnings"] == ["split=never: the cuts are ignored"]
    capped = long_video.plan_film(362, prompt="p", reference_frames=600, split="never")
    assert capped["hops"][0]["reference"] == {"start": 0, "frames": 360}
    always = long_video.plan_film(100, prompt="p", split="always")
    assert always["shots"][0]["policy"] == "continuous"
    assert windows(always) == [124] and keeps(always) == [[0, 100]]
    native = long_video.plan_film(240, prompt="p")
    assert native["shots"][0]["policy"] == "native"
    assert windows(native) == [243] and keeps(native) == [[0, 240]]


def test_hop_frames_snap():
    plan = long_video.plan_film(700, prompt="p", hop_frames=150)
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
def test_last_hop_saves_a_hop_unless_tracking_or_fl2va(task, reference, expected):
    plan = long_video.plan_film(533, prompt="p", task=task, reference_frames=reference)
    assert windows(plan) == expected
    assert film_frames_of(plan) == list(range(533))


def test_custom_hops():
    plan = long_video.plan_film(500, prompt="p", hops=[124, 300, 150])
    assert windows(plan) == [124, 277, 175]
    assert plan["warnings"] == ["hop 1: window 300 snapped to 277", "hop 2: window 150 snapped to 175"]
    with pytest.raises(ValueError, match="cover 226 frames"):
        long_video.plan_film(500, prompt="p", hops=[124, 124])
    with pytest.raises(ValueError, match="hop 2 starts after the film ends"):
        long_video.plan_film(400, prompt="p", hops=[277, 277, 124])
    native = long_video.plan_film(200, prompt="p", hops=[124, 124])
    assert windows(native) == [209]
    assert "hops are ignored" in native["warnings"][0]
    assert windows(long_video.plan_film(200, prompt="p", hops=[124, 124], split="always")) == [124, 124]


def test_hard_cuts_make_one_chain_per_shot():
    plan = long_video.plan_film(720, prompt="p", cuts=[300])
    assert [(s["start"], s["frames"], s["policy"]) for s in plan["shots"]] == [
        (0, 300, "native"),
        (300, 420, "continuous"),
    ]
    assert [hop["parent"] for hop in plan["hops"]] == [None, None, 1]
    with pytest.raises(ValueError, match="^hops list the windows of one chain; with cuts, set cut_mode=chained$"):
        long_video.plan_film(500, prompt="p", hops=[277, 277], cuts=[300])
    chained = long_video.plan_film(500, prompt="p", hops=[277, 277], cuts=[300], cut_mode="chained")
    assert windows(chained) == [277, 277] and len(chained["shots"]) == 1
    assert long_video.plan_film(300, prompt="p", hops=[124, 226], split="never")["warnings"] == [
        "split=never: the hops are ignored"
    ]


def test_cuts_too_close_are_dropped():
    plan = long_video.plan_film(600, prompt="p", cuts=[10, 100, 110, 590, 300])
    assert [s["start"] for s in plan["shots"]] == [0, 100, 300]
    assert len([w for w in plan["warnings"] if "dropped" in w]) == 3


def test_shot_aligned_hard_cuts():
    plan = long_video.plan_film(segments=segments((5, "s0"), (20, "s1"), (1.5, "s2")), opening="Open")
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


def test_shot_aligned_tracking():
    plan = long_video.plan_film(segments=segments((4, "a"), (10, "b")), reference_frames=400)
    assert [s["policy"] for s in plan["shots"]] == ["native", "tracking"]
    assert plan["hops"][0]["reference"] == {"start": 0, "frames": 107}
    assert [hop["reference"]["start"] for hop in plan["hops"][1:]] == [96, 198, 300]
    assert long_video.reference_span(plan, 0, 400) == (0, 96)
    assert long_video.reference_span(plan, 3, 400) == (300, 336)
    always = long_video.plan_film(segments=segments((4, "a"), (10, "b")), reference_frames=400, split="always")
    assert windows(always) == [124] * 4


def test_chained_cut_mode_warns_in_held_heads():
    plan = long_video.plan_film(720, prompt="p", cuts=[100, 260], cut_mode="chained")
    assert len(plan["shots"]) == 1
    assert windows(plan) == [277, 277, 226]
    assert plan["warnings"] == ["cut at frame 260 falls in hop 1's held head [255, 277)"]
    assert long_video.plan_film(720, prompt="p", cuts=[277], cut_mode="chained")["warnings"] == []


@pytest.mark.parametrize("reference", [None, 7200])
def test_chain_limit(reference):
    plan = long_video.plan_film(7162, prompt="p", reference_frames=reference)
    assert plan["hops"][-1]["global_start"] + plan["hops"][-1]["window"] == 7162
    end = 7213 if reference is None else 7264
    message = f"shot 0: 7163 frames need a chain that ends at frame {end}, past the 7200-frame \\(300 s\\) limit"
    with pytest.raises(ValueError, match=message):
        long_video.plan_film(7163, prompt="p", reference_frames=reference)
    assert len(long_video.plan_film(7300, prompt="p", cuts=[3600], reference_frames=reference)["shots"]) == 2


def test_a_shot_past_the_chain_limit_is_refused_by_its_length():
    message = r"^shot 1: 10000000 frames exceed the 7200-frame \(300 s\) limit of one chain; add a cut$"
    with pytest.raises(ValueError, match=message):
        long_video.plan_film(100 + 10**7, prompt="p", cuts=[100])


@pytest.mark.parametrize(
    ("durations", "message"),
    [
        ([math.inf], "segment 0: duration must be a positive number of seconds"),
        ([math.nan], "segment 0: duration must be a positive number of seconds"),
        ([1e307], "segment 0: the storyboard is 1e+307 s long, too long to plan"),
        ([5e306, 5e306], "segment 1: the storyboard is 1e+307 s long, too long to plan"),
    ],
)
def test_storyboard_durations_must_be_finite(durations, message):
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        long_video.plan_film(segments=segments(*((d, "p") for d in durations)))


def test_prompts_follow_the_segment_with_most_new_frames():
    unused = "segment 1 is not used: no hop has most of its new frames in it"
    plan = long_video.plan_film(segments=segments((8, "a"), (4, "b"), (18, "c")), cut_mode="chained")
    assert [hop["prompt"] for hop in plan["hops"]] == ["a", "c", "c"]
    assert plan["warnings"] == [unused]
    native = long_video.plan_film(segments=segments((5, "a"), (5, "b")), cut_mode="chained")
    assert [hop["prompt"] for hop in native["hops"]] == ["a"] and native["warnings"] == [unused]
    assert long_video.plan_film(segments=segments((5, "a"), (5, "b")))["warnings"] == []
    with pytest.raises(ValueError, match="the segments last 720 frames"):
        long_video.plan_film(700, segments=segments((8, "a"), (22, "b")))
    with pytest.raises(ValueError, match="segment 1: duration"):
        long_video.plan_film(segments=segments((8, "a"), (0, "b")))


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
def test_opening_goes_to_the_first_hop_only(prompt, expected):
    plan = long_video.plan_film(640, prompt=prompt, opening=" Open. ")
    assert [hop["prompt"] for hop in plan["hops"]] == [expected, prompt, prompt]
    assert long_video.with_opening(prompt, "  ") == prompt


def test_seeds_and_rerolls():
    plan = long_video.plan_film(640, prompt="p", seed=5, seed_stride=3)
    assert [hop["seed"] for hop in plan["hops"]] == [5, 8, 11]
    assert long_video.hop_request(plan, 1, ["a", "b", "c"], reroll=2)["seed"] == 8 + 2 * 1000003


def test_chain_requests():
    plan = long_video.plan_film(640, prompt="p", pin_head="all")
    assert long_video.hop_request(plan, 0) == {"prompt": "p", "num_frames": 277, "seed": 0, "extra_params": {}}
    assert long_video.hop_request(plan, 2, ["a", "b"], prompt="q") == {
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
    with pytest.raises(ValueError, match="needs the video id of hop 0"):
        long_video.hop_request(plan, 1, [None])


def test_regenerate_requests():
    plan = long_video.plan_film(624, prompt="p", reference_frames=624)
    ids = [f"v{i}" for i in range(6)]
    link = {"continue_overlap_frames": 22, "continuation_pin": "video"}
    first = long_video.hop_request(plan, 0, ids, regenerate=True)
    assert (first["num_frames"], first["extra_params"]) == (124, {"continue_into": "v1", **link})
    middle = long_video.hop_request(plan, 3, ids, regenerate=True)
    assert (middle["num_frames"], middle["extra_params"]) == (
        102,
        {"continue_from": "v2", "continue_into": "v4", **link, "continue_return_overlap": True},
    )
    last = long_video.hop_request(plan, 5, ids, regenerate=True)
    assert last["extra_params"] == {"continue_from": "v4", **link, "continue_return_overlap": True}


def test_regenerate_stops_at_hard_cuts():
    plan = long_video.plan_film(segments=segments((5, "a"), (20, "b")))
    ids = ["v0", "v1", "v2"]
    assert long_video.hop_request(plan, 0, ids, regenerate=True)["extra_params"] == {}
    assert long_video.hop_request(plan, 1, ids, regenerate=True)["extra_params"] == {
        "continue_into": "v2",
        "continue_overlap_frames": 22,
        "continuation_pin": "video",
    }


def test_splice_pieces_cut_inside_the_overlap():
    plan = long_video.plan_film(segments=segments((5, "s0"), (20, "s1"), (1.5, "s2")))
    pieces = long_video.splice_pieces(plan)
    assert [(p["hop"], p["frames"], p["crossfade"]) for p in pieces] == [
        (0, [0, 120], False),
        (1, [0, 266], True),
        (2, [11, 225], True),
        (3, [0, 36], True),
    ]
    assert [p["audio"] for p in pieces] == [[0.0, 5.0], [5.0, 386 / 24], [386 / 24, 25.0], [25.0, 26.5]]
    assert [p["audio_offset"] for p in pieces] == [0.0, 0.0, 11 / 24, 0.0]


SERVER_JOBS = {
    "t2va": {"frames": 640, "task": "t2va"},
    "t2va_longer_last_hop": {"frames": 533, "task": "t2va"},
    "fl2va": {"frames": 480, "task": "fl2va"},
    "tracking": {"frames": 624, "task": "ref2va", "reference_frames": 624},
    "tracking_longest_chain": {"frames": 7162, "task": "ref2va", "reference_frames": 7162},
    "overlap_39": {"frames": 900, "task": "t2va", "overlap_frames": 39, "pin_head": "all"},
    "hard_cut": {"frames": 720, "task": "t2va", "cuts": [300], "split": "always"},
}


def server_window(task, body):
    extra = {"aspect_ratio": "1:1", **body["extra_params"]}
    sampling = OmniDiffusionSamplingParams(width=64, height=64, fps=24, num_frames=body["num_frames"], extra_args=extra)
    return resolve_minimax_h3_shape(task, sampling, Image.new("RGB", (64, 64)) if task == "fl2va" else None)[2]


@pytest.mark.parametrize("job", SERVER_JOBS.values(), ids=SERVER_JOBS.keys())
def test_requests_match_the_server(job):
    plan = long_video.plan_film(prompt="p", **job)
    ids = [f"v{i}" for i in range(len(plan["hops"]))]
    clips: dict[int, CachedClip] = {}
    regenerated_into = 0
    for regenerate in (False, True):
        for hop in plan["hops"]:
            index, window = hop["index"], hop["window"]
            task = "t2va" if job["task"] == "fl2va" and index else job["task"]
            body = long_video.hop_request(plan, index, ids, regenerate=regenerate)
            extra = body["extra_params"]
            assert server_window(task, body) == window
            resolve_continuation_pin(extra, continuation=None)
            source = resolve_continuation_request(extra)
            assert source is None or resolve_continue_return_overlap(extra)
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
            video = torch.zeros(1, 24, video_latents(window), 4, 4)
            audio = torch.zeros(2, 32, audio_latents(start + window) - audio_latents(start))
            clips.setdefault(index, CachedClip(video, audio, start, window, overlap_frames=head))
    assert regenerated_into == sum(hop["parent"] is not None for hop in plan["hops"])


def test_client_tables_match_the_server():
    assert long_video.ASPECT_RATIOS == MINIMAX_H3_SUPPORTED_ASPECT_RATIOS
    assert long_video.Geometry().max_reference_seconds == MINIMAX_H3_MAX_REFERENCE_DURATION
    assert long_video.MAX_REFERENCE_VIDEO_BYTES == MINIMAX_H3_MAX_REFERENCE_VIDEO_BYTES
    assert long_video.Geometry().max_chain_seconds == MINIMAX_H3_MAX_CONTINUATION_SECONDS


@pytest.mark.parametrize("key", ["continue_from", "continue_into"])
def test_the_hint_matches_the_api_servers_refusal(key):
    handler = Mock(spec=OmniOpenAIServingVideo, supports_latent_continuation=True, latent_cache_dir=None)
    request = VideoGenerationRequest(prompt="p", extra_params={key: "video_gen_unknown"})
    with pytest.raises(HTTPException) as refused:
        asyncio.run(validate_latent_continuation_source(handler, request))
    message = str(refused.value.detail)
    assert long_video.missing_source(message, {key: "video_gen_unknown"}) == (key, "video_gen_unknown")
    assert long_video.missing_source(message, {key: "video_gen_other"}) is None

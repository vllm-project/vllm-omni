# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import pytest
import torch

from tests.diffusion.models.minimax_h3.test_minimax_h3_latent_cache import (
    LATENT_H,
    LATENT_W,
    WINDOWED,
    _conditioning,
    _pipeline,
    _run,
)
from vllm_omni.diffusion.models.minimax_h3.continuation import (
    LatentPrefix,
    _audio_t,
    _video_t,
    diffuse_continuation,
)
from vllm_omni.diffusion.models.minimax_h3.packed_sequence import (
    MINIMAX_H3_PAD_ID,
    minimax_h3_packed_sequence_ref2va_blocks,
)
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import prepare_encoder_inputs
from vllm_omni.model_executor.models.minimax_h3.long_video import resolve_continuation_clock

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _same(a, b):
    return torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b


def _window(**options):
    generator = torch.Generator().manual_seed(124)
    prefix = LatentPrefix(
        video=torch.randn(1, 24, 7, LATENT_H, LATENT_W, generator=generator),
        audio=torch.randn(2, 32, _audio_t(124) - _audio_t(102), generator=generator),
        start_frame=102,
        overlap_frames=22,
    )
    kwargs = dict(
        num_frames=124,
        latent_t=_video_t(124),
        latent_h=LATENT_H,
        latent_w=LATENT_W,
        audio_t=_audio_t(226) - _audio_t(102),
    )
    calls = []

    def diffuse(**kw):
        calls.append(kw)
        video = torch.randn(1, 24, kw["latent_t"], LATENT_H, LATENT_W, generator=generator)
        return video, torch.randn(2, 32, kw["audio_t"], generator=generator)

    video, audio = diffuse_continuation(
        diffuse, kwargs, window_frames=277, overlap_frames=22, prefix=prefix, timeline_guides=True, **options
    )
    return calls, video, audio


@pytest.mark.parametrize(
    "extra,expected",
    [
        ({}, "global"),
        ({"continue_from": "a"}, "global"),
        ({"continue_from": "a", "continuation_clock": "global"}, "global"),
        ({"continue_from": "a", "continuation_clock": "window"}, "window"),
        ({"continue_into": "b", "continuation_clock": "window"}, "window"),
        ({"continuation_clock": "window"}, "window"),
    ],
)
def test_continuation_clock_options(extra, expected):
    assert resolve_continuation_clock(extra, "t2va") == expected


@pytest.mark.parametrize(
    "extra,match",
    [
        (
            {"continuation_clock": "window", "continue_from": "a", "long_video_mode": "continuation"},
            "cannot be combined with long_video_mode=continuation",
        ),
        ({"continuation_clock": "chain", "continue_from": "a"}, "must be one of global, window"),
        ({"continuation_clock": None, "continue_from": "a"}, "must be one of global, window"),
        ({"continuation_clock": ["window"], "continue_from": "a"}, "must be one of global, window"),
    ],
)
def test_invalid_continuation_clocks(extra, match):
    with pytest.raises(OmniClientError, match=match):
        resolve_continuation_clock(extra, "t2va")


def test_window_refusal_names_the_ref2va_long_video_default():
    with pytest.raises(OmniClientError, match="the Ref2VA default for long_video=true"):
        resolve_continuation_clock({"continuation_clock": "window", "continue_from": "a", "long_video": True}, "ref2va")


@pytest.mark.parametrize(
    "task,media,options,match",
    [
        ("ref2va", {"image": [b"not an image"]}, {"continuation_clock": "chain"}, "must be one of global, window"),
        (
            "ref2va",
            {"image": [b"not an image"]},
            {"continuation_clock": "window", "long_video_mode": "continuation"},
            "cannot be combined with long_video_mode=continuation",
        ),
    ],
)
def test_encoder_intake_checks_the_clock_before_loading_references(task, media, options, match):
    extra = {"task": task, "continue_from": "a", **options}
    with pytest.raises(OmniClientError, match=match):
        prepare_encoder_inputs(
            {"prompt": "p", "multi_modal_data": media}, OmniDiffusionSamplingParams(extra_args=extra), task=task
        )


def test_window_clock_only_moves_the_window_to_time_zero():
    base_calls, base_video, base_audio = _window()
    calls, video, audio = _window(clock="window")
    assert base_calls[0]["temporal_offset"] == 102 * 40 / 24
    assert calls[0]["temporal_offset"] == 0.0
    assert calls[0].keys() == base_calls[0].keys()
    assert all(_same(calls[0][key], value) for key, value in base_calls[0].items() if key != "temporal_offset")
    assert torch.equal(video, base_video) and torch.equal(audio, base_audio)


def test_the_clocks_move_temporal_media_rows_and_keep_text_static_images_and_padding():
    layouts = {}
    for clock in ("global", "window"):
        calls, _, _ = _window(clock=clock)
        call = calls[0]
        layouts[clock] = minimax_h3_packed_sequence_ref2va_blocks(
            text_len=3,
            latent_t=call["latent_t"],
            latent_h=call["latent_h"],
            latent_w=call["latent_w"],
            audio_t=call["audio_t"],
            ref_blocks=[
                {"kind": "image", "latent_h": LATENT_H, "latent_w": LATENT_W},
                {"kind": "audio", "ref_audio_t": 3},
                {"kind": "video_audio", "ref_audio_t": 2, "latent_t": 2, "latent_h": LATENT_H, "latent_w": LATENT_W},
                {"kind": "latent_guide", "ref_audio_t": 36, "latent_t": 7, "latent_h": LATENT_H, "latent_w": LATENT_W},
            ],
            guide_blocks=[
                *call["guide_blocks"],
                {"kind": "image", "frame_index": 82, "latent_h": LATENT_H, "latent_w": LATENT_W},
            ],
            seq_len=1024,
            temporal_offset=call["temporal_offset"],
        )
    base, shifted = layouts["window"], layouts["global"]
    delta = shifted["img_position_ids"] - base["img_position_ids"]
    assert torch.count_nonzero(delta[:, 1:]) == 0
    rows = (LATENT_H // 2) * (LATENT_W // 2)
    guide_image, static_image = (span["start"] for span in base["image_spans"])
    moving = base["audio_mask"].clone()
    for span in base["video_spans"]:
        frames = span["latent_grid"][0]
        moving[span["start"] : span["start"] + frames * rows] = True
    moving[guide_image : guide_image + rows] = True
    still = torch.zeros_like(moving)
    still[:3] = True
    still[static_image : static_image + rows] = True
    still |= base["input_ids"] == MINIMAX_H3_PAD_ID
    assert not torch.any(moving & still) and torch.all(moving | still)
    torch.testing.assert_close(delta[:, 0], moving.double() * (102 * 40 / 24))
    for key, value in base.items():
        if isinstance(value, torch.Tensor) and key != "img_position_ids":
            torch.testing.assert_close(shifted[key], value)


def _hop(pipeline, key, **extra):
    return _run(pipeline, _conditioning("t2va", 124), {"latent_cache_key": key, **extra})


def test_window_clock_reaches_continue_from_and_continue_into():
    pipeline, calls, _ = _pipeline()
    _hop(pipeline, "h0")
    _hop(pipeline, "h1", continue_from="h0")
    _hop(pipeline, "h2", continue_from="h1")
    _hop(pipeline, "h1w", continue_from="h0", continuation_clock="window")
    _hop(pipeline, "h1r", continue_from="h0", continue_into="h2", continuation_clock="window")
    _hop(pipeline, "h1g", continue_from="h0", continue_into="h2")
    _hop(pipeline, "h0r", continue_into="h1", continuation_clock="window")
    _hop(pipeline, "h0g", continue_into="h1")
    assert [call.get("temporal_offset") for call in calls] == [None, 170.0, 340.0, 0.0, 0.0, 170.0, 0.0, 0.0]
    assert all(_same(calls[3][key], value) for key, value in calls[1].items() if key != "temporal_offset")
    assert all(_same(calls[4][key], value) for key, value in calls[5].items() if key != "temporal_offset")
    assert calls[6].keys() == calls[7].keys() and all(_same(calls[6][key], value) for key, value in calls[7].items())
    assert [block["frame_index"] for block in calls[4]["guide_blocks"]] == [0, 102]
    cache = pipeline._latent_clip_cache
    assert cache.get("h1w").start_frame == cache.get("h1").start_frame == 102


def test_window_clock_changes_nothing_without_continue_from():
    pipeline, calls, _ = _pipeline()
    _hop(pipeline, "h0")
    _hop(pipeline, "h0w", continuation_clock="window")
    assert "temporal_offset" not in calls[0]
    assert calls[1]["request_context"]["continuation_clock"] == "window"
    assert calls[1].keys() == calls[0].keys()
    assert all(_same(calls[1][key], value) for key, value in calls[0].items() if key != "request_context")


class _BuiltError(Exception):
    pass


def test_window_clock_reaches_step_execution():
    pipeline, _, _ = _pipeline()
    _hop(pipeline, "h0")
    pipeline.od_config.step_execution = True
    built = []

    def build(**kwargs):
        built.append(kwargs)
        raise _BuiltError

    pipeline._build_denoise_inputs = build
    for clock in ("global", "window"):
        sampling = OmniDiffusionSamplingParams(
            extra_args={"latent_cache_key": clock, "continue_from": "h0", "continuation_clock": clock},
            seed=7,
        )
        pipeline._prepare_request_inputs = lambda _prompt, _sampling: pipeline._prepare_encoder_conditioning_inputs(
            _conditioning("t2va", 124), _sampling
        )
        with pytest.raises(_BuiltError):
            pipeline.prepare_encode(StepRequestState(request_id=clock, prompt="prompt", sampling=sampling))
    assert [kwargs["temporal_offset"] for kwargs in built] == [170.0, 0.0]
    assert all(_same(built[1][key], value) for key, value in built[0].items() if key != "temporal_offset")


def test_window_clock_is_refused_for_in_request_windows():
    pipeline, calls, _ = _pipeline()
    _hop(pipeline, "h0")
    with pytest.raises(OmniClientError, match="cannot be combined with long_video_mode=continuation"):
        _run(
            pipeline,
            _conditioning("t2va", 124),
            {"continue_from": "h0", "continuation_clock": "window", **WINDOWED},
        )
    assert len(calls) == 1

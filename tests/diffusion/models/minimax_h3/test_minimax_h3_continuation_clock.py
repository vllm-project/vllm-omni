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
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.minimax_h3.continuation_request import resolve_continuation_clock
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import prepare_encoder_inputs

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
    ],
)
def test_continuation_clock_options(extra, expected):
    assert resolve_continuation_clock(extra, "t2va") == expected


@pytest.mark.parametrize(
    "extra,match",
    [
        ({"continuation_clock": "window"}, "requires continue_from"),
        (
            {"continuation_clock": "window", "continue_from": "a", "long_video_mode": "continuation"},
            "not to long_video_mode=continuation",
        ),
        ({"continuation_clock": "chain", "continue_from": "a"}, "must be one of global, window"),
        ({"continuation_clock": None, "continue_from": "a"}, "must be one of global, window"),
        ({"continuation_clock": ["window"], "continue_from": "a"}, "must be one of global, window"),
    ],
)
def test_invalid_continuation_clocks(extra, match):
    with pytest.raises(OmniClientError, match=match):
        resolve_continuation_clock(extra, "t2va")


@pytest.mark.parametrize(
    "task,media,clock,match",
    [
        ("ref2va", {"image": [b"not an image"]}, "chain", "must be one of global, window"),
        ("t2va", {}, "window", "requires continue_from"),
    ],
)
def test_encoder_intake_checks_the_clock_before_loading_references(task, media, clock, match):
    extra = {"task": task, "continuation_clock": clock}
    if clock != "window":
        extra["continue_from"] = "a"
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


def _hop(pipeline, key, **extra):
    return _run(pipeline, _conditioning("t2va", 124), {"latent_cache_key": key, **extra})


def test_window_clock_reaches_continue_from():
    pipeline, calls, _ = _pipeline()
    _hop(pipeline, "h0")
    _hop(pipeline, "h1", continue_from="h0")
    _hop(pipeline, "h2", continue_from="h1")
    _hop(pipeline, "h1w", continue_from="h0", continuation_clock="window")
    assert [call.get("temporal_offset") for call in calls] == [None, 170.0, 340.0, 0.0]
    assert all(_same(calls[3][key], value) for key, value in calls[1].items() if key != "temporal_offset")
    cache = pipeline._latent_clip_cache
    assert cache.get("h1w").start_frame == cache.get("h1").start_frame == 102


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
    with pytest.raises(OmniClientError, match="not to long_video_mode=continuation"):
        _run(
            pipeline,
            _conditioning("t2va", 124),
            {"continue_from": "h0", "continuation_clock": "window", **WINDOWED},
        )
    assert len(calls) == 1

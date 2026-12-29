# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check request isolation and seed handling during MAGI-2 input prefetch."""

from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.magi2 import pipeline as base

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_prefetch_keeps_slots_and_does_not_share_request_data(monkeypatch):
    pipe = base.Magi2VideoPipeline.__new__(base.Magi2VideoPipeline)
    nn.Module.__init__(pipe)
    pipe.device_str = "cpu"
    pipe._component_on_device = nullcontext
    pipe.image_vae = SimpleNamespace(encode_video=lambda x, use_sample: x)
    pipe.audio_vae = SimpleNamespace(encode=lambda x: x)
    started = Event()

    def text(_prompt, _groups):
        if pipe._overlap_inputs:
            assert started.wait(5)
        return torch.ones(1)

    pipe.text_encoder = SimpleNamespace(encode=text)
    media = base._RequestMedia(images=["first", "second", "third"], first_frame=0, videos=["clip"], audios=["voice"])
    groups = [
        {"image": "third"},
        {"audio": "voice"},
        {"video": "clip", "audio": "clip", "own_track": True},
        {"image": "second"},
    ]
    monkeypatch.setattr(base, "build_reference_groups", lambda *a, **kw: groups)
    values = {"first": 110, "second": 98, "third": 12, "clip": 90}

    def first(name, w, h):
        started.set()
        return np.full((h, w, 3), values[name], dtype=np.uint8)

    def pixels(name):
        return np.full((1, 3, 2, 3), values[name], dtype=np.uint8)

    def track(path, *, own_track):
        assert (path == "clip") == own_track
        return np.full((2, 7), 3 if own_track else 8, dtype=np.float32)

    monkeypatch.setattr(base, "prepare_first_frame", first)
    monkeypatch.setattr(base, "prepare_reference_image", pixels)
    monkeypatch.setattr(base, "prepare_reference_video", pixels)
    monkeypatch.setattr(base, "load_reference_audio", track)
    for value in [9, 27]:
        values["first"] = value
        pipe._overlap_inputs = False
        expected = pipe._encode_conditions("prompt", media, 2, 3)
        pipe._overlap_inputs = True
        started.clear()
        got = pipe._encode_conditions("prompt", media, 2, 3)
        assert got["audio_parents"] == [-1, 0]
        for key in ("text", "first_frame", "ref_images", "ref_videos", "ref_audios"):
            torch.testing.assert_close(got[key], expected[key], rtol=0, atol=0)

    def unavailable(*args, **kwargs):
        raise RuntimeError("thread limit")

    with monkeypatch.context() as patch:
        patch.setattr(base.ThreadPoolExecutor, "submit", unavailable)
        patch.setattr(pipe.text_encoder, "encode", lambda *a: torch.ones(1))
        serial = pipe._encode_conditions("prompt", media, 2, 3)
        for key in ("text", "first_frame", "ref_images", "ref_videos", "ref_audios"):
            torch.testing.assert_close(serial[key], expected[key], rtol=0, atol=0)

    def fail(_):
        raise ValueError("bad video")

    monkeypatch.setattr(base, "prepare_reference_video", fail)
    with pytest.raises(ValueError, match="bad video"):
        pipe._encode_conditions("prompt", media, 2, 3)


@pytest.mark.parametrize("unavailable", [False, True])
def test_sampler_uses_request_seed_during_prefetch(monkeypatch, unavailable):
    pipe = base.Magi2VideoPipeline.__new__(base.Magi2VideoPipeline)
    nn.Module.__init__(pipe)
    pipe._is_output_rank = False
    pipe._overlap_inputs = True
    pipe._shared_conditions = lambda *args: {}
    pipe._decode_outputs = lambda video, audio, restore, *, tail: (video, audio)
    monkeypatch.setattr(base, "check_request_cancellation", lambda **kw: None)

    if unavailable:

        def fail_submit(*a, **kw):
            raise OSError("thread limit")

        monkeypatch.setattr(base.ThreadPoolExecutor, "submit", fail_submit)

    def denoise(conditions, *, grid, initial_noise, seed, **kw):
        if unavailable:
            assert initial_noise is None
            shape = (1, base.MAGI2_GENERATION_CONFIG.video_latent_channels, *grid)
            return base.sample_noise(shape, seed=seed, stream="base_video"), grid
        assert initial_noise is not None
        return initial_noise.result(), grid

    pipe._denoise = denoise
    for seed in (12, 99, 12):
        video, grid = pipe._generate(
            prompt="sample", media=base._RequestMedia(), width=64, height=48, seconds=1, seed=seed, steps=1
        )
        expected = base.sample_noise(
            (1, base.MAGI2_GENERATION_CONFIG.video_latent_channels, *grid), seed=seed, stream="base_video"
        )
        assert torch.equal(video.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize(
    ("is_cuda", "is_npu", "expected"),
    [
        (True, False, True),
        (False, True, True),
        (False, False, False),
    ],
)
def test_resolve_overlap_inputs_supports_cuda_and_npu_with_guards(monkeypatch, is_cuda, is_npu, expected):
    from vllm_omni.diffusion.models.magi2 import attention_parallel
    from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

    monkeypatch.setattr(
        base,
        "current_omni_platform",
        SimpleNamespace(is_cuda=lambda: is_cuda, is_npu=lambda: is_npu),
    )
    agreed: list[bool] = []

    def spy_agree(_group, enabled: bool) -> bool:
        agreed.append(enabled)
        return enabled

    monkeypatch.setattr(attention_parallel, "agree_enabled", spy_agree)
    group = Magi2ParallelGroup(None, 1, 0)

    def resolve(
        *,
        deterministic: bool = False,
        hsdp_dp: bool = False,
        step_execution: bool = False,
        streaming_output: bool = False,
        reference_degree: int = 1,
        encoder_degree: int = 1,
        text_encoder_tp: int = 1,
    ) -> bool:
        return base._resolve_overlap_inputs(
            group,
            deterministic=deterministic,
            hsdp_dp=hsdp_dp,
            step_execution=step_execution,
            streaming_output=streaming_output,
            reference_degree=reference_degree,
            encoder_degree=encoder_degree,
            text_encoder_tp=text_encoder_tp,
        )

    assert resolve() is expected
    assert agreed == ([True] if expected else [])
    if expected:
        assert not resolve(deterministic=True)
        assert not resolve(hsdp_dp=True)
        assert not resolve(step_execution=True)
        assert not resolve(streaming_output=True)
        assert not resolve(reference_degree=2)
        assert not resolve(encoder_degree=2)
        assert not resolve(text_encoder_tp=2)

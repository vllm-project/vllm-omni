# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check request isolation and seed handling during MAGI-2 input prefetch."""

from contextlib import nullcontext
from datetime import timedelta
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from vllm_omni.diffusion.models.magi2 import pipeline as base
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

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


def test_video_to_host_cpu_ignores_pin_memory_flag(monkeypatch):
    video = torch.linspace(-1.0, 1.0, 3 * 4 * 8 * 8).reshape(3, 4, 8, 8).bfloat16()
    seen_pin: list[bool] = []
    real_empty = torch.empty

    def spy_empty(*args, **kwargs):
        if kwargs.get("device") == "cpu":
            seen_pin.append(bool(kwargs.get("pin_memory", False)))
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", spy_empty)
    expected = base._video_to_host(video, pin_memory=False, tail=0)
    actual = base._video_to_host(video, pin_memory=True, tail=0)
    assert seen_pin == [False, False]
    np.testing.assert_array_equal(actual, expected)


def _two_rank_shared_conditions_worker(rank: int, uri: str) -> None:
    from vllm_omni.diffusion.distributed import parallel_state

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        group = Magi2ParallelGroup(dist.group.WORLD, 2, rank)

        def world_broadcast(value):
            items = [value]
            dist.broadcast_object_list(items, src=0, group=group.group)
            return items[0]

        world = SimpleNamespace(
            world_size=2, rank_in_group=rank, cpu_group=group.group, broadcast_object=world_broadcast
        )
        expected_text = torch.arange(3 * 8, dtype=torch.bfloat16).reshape(3, 8)
        pipe = base.Magi2VideoPipeline.__new__(base.Magi2VideoPipeline)
        nn.Module.__init__(pipe)
        pipe.device_str = "cpu"
        pipe._is_output_rank = rank == 0
        pipe._parallel_group = group
        pipe._reference_degree = 1
        pipe._encoder_degree = 1
        pipe._encoder_group = None
        pipe._text_encoder_tp = 1
        pipe.text_encoder = SimpleNamespace(encode=lambda _prompt, _groups: expected_text.clone())
        pipe.image_vae = SimpleNamespace(encode_video=lambda x, use_sample: x)
        pipe.audio_vae = SimpleNamespace(encode=lambda x: x)

        distributed_calls = 0
        object_calls = 0
        orig_distributed = pipe._distributed_conditions
        orig_broadcast = pipe._broadcast_object

        def spy_distributed(*args, **kwargs):
            nonlocal distributed_calls
            distributed_calls += 1
            return orig_distributed(*args, **kwargs)

        def spy_broadcast(*args, **kwargs):
            nonlocal object_calls
            object_calls += 1
            return orig_broadcast(*args, **kwargs)

        with pytest.MonkeyPatch.context() as patcher:
            patcher.setattr(parallel_state, "get_world_group", lambda: world)
            patcher.setattr(
                base,
                "current_omni_platform",
                SimpleNamespace(device_type="cpu", is_cuda=lambda: False, is_npu=lambda: True),
            )
            patcher.setattr(pipe, "_component_on_device", nullcontext)
            patcher.setattr(pipe, "_distributed_conditions", spy_distributed)
            patcher.setattr(pipe, "_broadcast_object", spy_broadcast)
            patcher.setattr(
                pipe,
                "_encode_conditions",
                lambda _p, _m, _w, _h: {
                    "text": expected_text.clone(),
                    "audio_parents": [],
                    "first_frame": None,
                    "ref_audios": [],
                    "ref_images": [],
                    "ref_videos": [],
                },
            )

            pipe._overlap_inputs = base._resolve_overlap_inputs(
                group,
                deterministic=False,
                hsdp_dp=False,
                step_execution=False,
                streaming_output=False,
                reference_degree=1,
                encoder_degree=1,
                text_encoder_tp=1,
            )
            assert pipe._overlap_inputs is True
            out_overlap = pipe._shared_conditions("snow", base._RequestMedia(), 32, 32)
            assert distributed_calls == 1
            assert object_calls == 0
            assert torch.equal(out_overlap["text"].view(torch.int16), expected_text.view(torch.int16))

            out_media = pipe._shared_conditions("snow", base._RequestMedia(images=["img.png"]), 32, 32)
            assert distributed_calls == 1
            assert object_calls == 1
            assert torch.equal(out_media["text"].view(torch.int16), expected_text.view(torch.int16))

            pipe._overlap_inputs = base._resolve_overlap_inputs(
                group,
                deterministic=False,
                hsdp_dp=False,
                step_execution=False,
                streaming_output=False,
                reference_degree=1,
                encoder_degree=1,
                text_encoder_tp=8,
            )
            assert pipe._overlap_inputs is False
            out_tp8_off = pipe._shared_conditions("snow", base._RequestMedia(), 32, 32)
            assert distributed_calls == 1
            assert object_calls == 2
            assert torch.equal(out_tp8_off["text"].view(torch.int16), expected_text.view(torch.int16))
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_two_rank_text_only_shared_conditions_dispatch(tmp_path):
    mp.spawn(_two_rank_shared_conditions_worker, args=((tmp_path / "shared_cond").as_uri(),), nprocs=2, join=True)

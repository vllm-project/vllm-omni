# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import pytest
import torch

from tests.diffusion.models.minimax_h3.test_minimax_h3_latent_cache import (
    LATENT_H,
    LATENT_W,
    WINDOWED,
    _clip,
    _conditioning,
    _pipeline,
    _run,
)
from vllm_omni.diffusion.models.minimax_h3 import sampling
from vllm_omni.diffusion.models.minimax_h3.continuation import (
    LatentPrefix,
    _audio_t,
    _video_t,
    diffuse_continuation,
    pin_args,
    plan_continuation_windows,
    resolve_continuation_pin,
    resolve_continue_return_overlap,
)
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import MiniMaxH3DenoiseBranch, minimax_h3_denoise_loop
from vllm_omni.diffusion.models.minimax_h3.latent_mask import MiniMaxH3LatentEdit
from vllm_omni.diffusion.models.minimax_h3.packed_sequence import minimax_h3_packed_sequence_ref2va_blocks
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import (
    minimax_h3_pack_audio_latent,
    minimax_h3_patchify_video_latent,
)
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import _STEP_SHAPE
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

TOKENS = LATENT_H * LATENT_W // 4
EDIT_KEYS = {
    f"{stream}_edit_{part}_rows" for stream in ("video", "audio") for part in ("clean", "mask", "restore_mask")
}


@pytest.mark.parametrize(
    "extra,continuation,expected",
    [
        ({}, None, "none"),
        ({"continuation_pin": "none"}, None, "none"),
        ({"continuation_pin": "all"}, (277, 22), "all"),
        ({"continuation_pin": "video", "continue_from": "a"}, None, "video"),
        ({"continuation_pin": "video", "continue_from": "a", "audio_mode": "lock_source"}, None, "video"),
    ],
)
def test_continuation_pin_options(extra, continuation, expected):
    assert resolve_continuation_pin(extra, continuation=continuation) == expected


@pytest.mark.parametrize(
    "extra,match",
    [
        ({"continuation_pin": "chunk", "continue_from": "a"}, "must be one of"),
        ({"continuation_pin": None, "continue_from": "a"}, "must be one of"),
        ({"continuation_pin": True, "continue_from": "a"}, "must be one of"),
        ({"continuation_pin": "video"}, "requires long_video_mode=continuation or continue_from"),
        ({"continuation_pin": "all", "continue_from": "a", "audio_mode": "lock_source"}, "lock_source"),
    ],
)
def test_invalid_continuation_pins(extra, match):
    with pytest.raises(OmniClientError, match=match):
        resolve_continuation_pin(extra, continuation=None)


def _windows(end, total, **options):
    start = end - 22
    generator = torch.Generator().manual_seed(end)
    prefix = LatentPrefix(
        video=torch.randn(1, 24, 7, LATENT_H, LATENT_W, generator=generator),
        audio=torch.randn(2, 32, _audio_t(end) - _audio_t(start), generator=generator),
        start_frame=start,
        overlap_frames=22,
    )
    kwargs = dict(
        num_frames=total,
        latent_t=_video_t(total),
        latent_h=LATENT_H,
        latent_w=LATENT_W,
        audio_t=_audio_t(start + total) - _audio_t(start),
    )
    calls, outputs = [], []

    def diffuse(**kw):
        calls.append(kw)
        video = torch.randn(1, 24, kw["latent_t"], LATENT_H, LATENT_W, generator=generator)
        outputs.append((video, torch.randn(2, 32, kw["audio_t"], generator=generator)))
        return outputs[-1]

    video, audio = diffuse_continuation(
        diffuse, kwargs, window_frames=277, overlap_frames=22, prefix=prefix, timeline_guides=True, **options
    )
    windows = plan_continuation_windows(total, 277, 22, first_overlap=22, origin=start)
    assert len(calls) == len(windows)
    return prefix, windows, calls, outputs, video, audio


def _same(a, b):
    return torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b


@pytest.mark.parametrize("total", [124, 702])
def test_unpinned_and_video_pinned_windows_keep_the_guides_and_audio(total):
    _, _, base_calls, _, base_video, base_audio = _windows(124, total)
    for pin in ("none", "video"):
        _, _, calls, _, video, audio = _windows(124, total, pin=pin)
        assert torch.equal(video, base_video) and torch.equal(audio, base_audio)
        for call, base in zip(calls, base_calls, strict=True):
            added = set(call) - set(base)
            assert added == (set() if pin == "none" else {key for key in EDIT_KEYS if key.startswith("video")})
            assert all(_same(call[key], value) for key, value in base.items())


@pytest.mark.parametrize("pin", ["none", "video", "all"])
@pytest.mark.parametrize("total", [124, 702])
@pytest.mark.parametrize("end,overlap_audio_t,pinned_audio_t", [(124, 37, 36), (141, 37, 37), (158, 36, 36)])
def test_pins_hold_every_tail_and_regenerate_the_partial_audio_latent(pin, total, end, overlap_audio_t, pinned_audio_t):
    prefix, windows, calls, outputs, video, audio = _windows(end, total, pin=pin)
    kept = [window.pinned_audio_t for window in windows]
    guided = [window.pinned_audio_t if pin == "all" else window.overlap_audio_t for window in windows]
    producers = [prefix.audio, *(sampled for _, sampled in outputs[:-1])]
    origin = _audio_t(prefix.start_frame)
    starts = [_audio_t(window.start) - origin + count for window, count in zip(windows, kept, strict=True)]
    starts.append(audio.shape[-1])
    assert (windows[0].overlap_audio_t, windows[0].pinned_audio_t) == (overlap_audio_t, pinned_audio_t)
    torch.testing.assert_close(
        calls[0]["visual_condition"], minimax_h3_patchify_video_latent(prefix.video, patch_size=(1, 2, 2))
    )
    for index, call in enumerate(calls):
        start, stop = starts[index : index + 2]
        producer = producers[index]
        tail = producer[..., producer.shape[-1] - windows[index].overlap_audio_t :][..., : guided[index]]
        assert call["guide_blocks"][0]["ref_audio_t"] == guided[index]
        assert torch.equal(call["audio_condition"], minimax_h3_pack_audio_latent(tail))
        assert torch.equal(audio[..., start - kept[index] : start], tail[..., : kept[index]])
        assert torch.equal(audio[..., start:stop], outputs[index][1][..., kept[index] : kept[index] + stop - start])
        if pin == "none":
            assert not EDIT_KEYS & set(call)
            continue

        rows = 7 * TOKENS
        clean = call["video_edit_clean_rows"]
        assert torch.equal(clean[:rows], call["visual_condition"]) and not clean[rows:].any()
        assert torch.equal(call["video_edit_restore_mask_rows"], (torch.arange(clean.shape[0]) >= rows).float())
        assert torch.all(call["video_edit_mask_rows"] == 1)
        if pin == "video":
            assert "audio_edit_clean_rows" not in call
            continue
        audio_t = call["audio_t"]
        clean = call["audio_edit_clean_rows"].reshape(2, audio_t, 32)
        assert torch.equal(clean[:, : kept[index]], tail.permute(0, 2, 1)) and not clean[:, kept[index] :].any()
        restore = call["audio_edit_restore_mask_rows"].reshape(2, audio_t)
        assert torch.equal(restore, (torch.arange(audio_t) >= kept[index]).float().expand(2, -1))
        assert torch.all(call["audio_edit_mask_rows"] == 1)
    assert torch.equal(video[:, :, :7], prefix.video)


SIGMAS = ([1.0, 0.8, 0.55, 0.3, 0.1, 0.0], [1.0, 0.7, 0.45, 0.2, 0.05, 0.0])


@pytest.mark.parametrize("sampler", ["euler", "heun", "res_multistep", "dpmpp_2m"])
@pytest.mark.parametrize("pin", ["video", "all"])
def test_pinned_rows_follow_the_tail_at_every_step(monkeypatch, sampler, pin):
    latent_t, audio_t = 4, 9
    packed = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=2,
        latent_t=latent_t,
        latent_h=LATENT_H,
        latent_w=LATENT_W,
        audio_t=audio_t,
        ref_blocks=[{"kind": "image", "latent_h": LATENT_H, "latent_w": LATENT_W}],
    )
    branch = MiniMaxH3DenoiseBranch(
        packed=packed, text_embeddings=torch.zeros(2, 4), token_tags=packed["token_tags"], device=torch.device("cpu")
    )
    generator = torch.Generator().manual_seed(0)
    video_tail = torch.randn(1, 24, 2, LATENT_H, LATENT_W, generator=generator)
    audio_tail = torch.randn(2, 32, 4, generator=generator)
    pins = pin_args({"latent_t": latent_t, "audio_t": audio_t}, video_tail, audio_tail if pin == "all" else None)

    def edit(stream):
        if f"{stream}_edit_clean_rows" not in pins:
            return None
        clean = pins[f"{stream}_edit_clean_rows"]
        return MiniMaxH3LatentEdit.from_rows(
            clean, clean, pins[f"{stream}_edit_mask_rows"], pins[f"{stream}_edit_restore_mask_rows"]
        )

    initial_video = torch.randn(branch.img_pos.shape[0], 96, generator=generator)
    initial_audio = torch.randn(branch.audio_pos.shape[0], 32, generator=generator)
    denoised, states = [], []
    to_denoised = sampling.MiniMaxH3Model.to_denoised

    def record(self, prepared, velocities):
        denoised.append(to_denoised(self, prepared, velocities))
        return denoised[-1]

    monkeypatch.setattr(sampling.MiniMaxH3Model, "to_denoised", record)
    minimax_h3_denoise_loop(
        model=lambda **kw: (
            kw["x"][0, kw["img_pos_info"]["position_ids"]] * 0.5 + 0.25,
            kw["audio_x"][0, kw["audio_pos_info"]["position_ids"]] * 0.25 + 0.125,
        ),
        positive=branch,
        initial_video_rows=initial_video,
        initial_audio_rows=initial_audio,
        keyframe_cond_rows=torch.randn(int((~branch.update_mask).sum()), 96, generator=generator),
        video_edit=edit("video"),
        audio_edit=edit("audio"),
        sigmas_video=SIGMAS[0],
        sigmas_audio=SIGMAS[1],
        device=torch.device("cpu"),
        sampler=sampler,
        update_progress=lambda step, video, audio: states.append(
            (video[branch.update_mask].clone(), audio[branch.audio_update_mask].clone())
        ),
    )

    rows = 2 * TOKENS
    tail_v = minimax_h3_patchify_video_latent(video_tail, patch_size=(1, 2, 2))
    audio_rows = torch.cat((torch.arange(4), audio_t + torch.arange(4)))
    tail_a = minimax_h3_pack_audio_latent(audio_tail)
    steps = len(SIGMAS[0]) - 1
    assert len(denoised) == (2 * steps - 1 if sampler == "heun" else steps) and len(states) == steps
    for video_x0, audio_x0 in denoised:
        assert torch.equal(video_x0[:rows], tail_v) and video_x0[rows:].any()
        assert torch.equal(audio_x0[audio_rows], tail_a) == (pin == "all")
    noise_v = initial_video[branch.update_mask][:rows]
    noise_a = initial_audio[branch.audio_update_mask][audio_rows]
    for (video, audio), sigma_v, sigma_a in zip(states, SIGMAS[0][1:], SIGMAS[1][1:], strict=True):
        torch.testing.assert_close(video[:rows], (1 - sigma_v) * tail_v + sigma_v * noise_v)
        if pin == "all":
            torch.testing.assert_close(audio[audio_rows], (1 - sigma_a) * tail_a + sigma_a * noise_a)


def test_continue_from_requests_carry_the_pin_and_refuse_conflicts():
    pipeline, calls, _ = _pipeline()
    pipeline._latent_clip_cache.put("a", _clip(124, fill=7.0))
    _run(pipeline, _conditioning("t2va", 141), {"continue_from": "a", "continuation_pin": "all"})
    (call,) = calls
    assert call["guide_blocks"][0]["ref_audio_t"] == 36
    assert torch.equal(call["video_edit_clean_rows"][: 7 * TOKENS], call["visual_condition"])
    assert call["audio_edit_clean_rows"].shape == (2 * call["audio_t"], 32)

    edited = _conditioning(
        "t2va",
        141,
        video_edit_clean_rows=torch.zeros(_video_t(141) * TOKENS, 96),
        video_edit_mask=torch.zeros(_video_t(141), LATENT_H, LATENT_W),
    )
    with pytest.raises(OmniClientError, match="latent-mask editing"):
        _run(pipeline, edited, {"continue_from": "a", "continuation_pin": "video"})
    pipeline.od_config.kv_isolate = True
    with pytest.raises(OmniClientError, match="kv-isolate"):
        _run(pipeline, _conditioning("t2va", 141), {"continue_from": "a", "continuation_pin": "video"})
    assert len(calls) == 1


@pytest.mark.parametrize("pin", ["none", "video", "all"])
@pytest.mark.parametrize("task", ["t2va", "ref2va"])
def test_continue_from_samples_the_audio_latent_its_source_ends_inside(task, pin):
    pipeline, calls, _ = _pipeline()
    source = _clip(124, fill=7.0)
    pipeline._latent_clip_cache.put("a", source)
    extra = {"continue_from": "a", "latent_cache_key": "b", "continue_return_overlap": True, "continuation_pin": pin}
    _run(pipeline, _conditioning(task, 124), extra)
    (call,) = calls
    audio = pipeline._latent_clip_cache.get("b").audio
    assert audio.shape[-1] == call["audio_t"] == 207
    assert torch.equal(audio[..., :36], source.audio[..., -37:-1])
    assert torch.equal(audio[..., 36:], 100.0 + torch.arange(36, 207.0).expand(2, 32, -1))


def _sampling(**extra):
    return OmniDiffusionSamplingParams(extra_args=extra, seed=1)


def test_step_execution_pins_the_continue_from_window():
    pipeline, _, _ = _pipeline()
    pipeline._latent_clip_cache.put("a", _clip(124, fill=7.0))
    pipeline._prepare_request_inputs = lambda _prompt, sampling: pipeline._prepare_encoder_conditioning_inputs(
        _conditioning("t2va", 141), sampling
    )
    captured = {}

    def build(**kwargs):
        captured.update(kwargs)
        raise RuntimeError("built")

    pipeline._build_denoise_inputs = build
    state = StepRequestState(
        request_id="step", prompt="prompt", sampling=_sampling(continue_from="a", continuation_pin="video")
    )
    with pytest.raises(RuntimeError, match="built"):
        pipeline.prepare_encode(state)
    assert torch.equal(captured["video_edit_clean_rows"][: 7 * TOKENS], captured["visual_condition"])
    assert captured["audio_edit_clean_rows"] is None


@pytest.mark.parametrize("pin", ["none", "video", "all"])
def test_step_post_decode_regenerates_the_partial_audio_latent(pin):
    kept = 36
    pipeline, _, _ = _pipeline()
    pipeline._latent_clip_cache.put("a", _clip(124, fill=7.0))
    sampling = _sampling(continue_from="a", continuation_pin=pin)
    context = pipeline._prepare_encoder_conditioning_inputs(_conditioning("t2va", 141), sampling)
    prefix = context["latent_continuation"].prefix
    video = torch.zeros(*prefix.video.shape[:2], context["latent_t"], *prefix.video.shape[3:])
    audio = torch.zeros(*prefix.audio.shape[:-1], context["audio_t"])
    pipeline._unpack_denoised_rows = lambda *args, **kwargs: (video, audio)
    cached: dict[str, torch.Tensor] = {}

    def cache(_shape, video_latent, audio_latent):
        cached.update(video=video_latent, audio=audio_latent)
        raise RuntimeError("cached")

    pipeline._cache_clip_latents = cache
    shape = {key: context[key] for key in ("latent_t", "latent_h", "latent_w", "audio_t", "num_frames")}
    shape.update(latent_continuation=context["latent_continuation"], latent_cache_key="b")
    with pytest.raises(RuntimeError, match="cached"):
        pipeline.post_decode(
            StepRequestState(
                request_id="step",
                sampling=sampling,
                extra={"minimax_h3_branch": None, "minimax_h3_audio_rows": None, "minimax_h3_shape": shape},
            )
        )
    assert prefix.audio.shape[-1] == 37
    assert torch.equal(cached["audio"][..., :kept], prefix.audio[..., :kept])
    assert not cached["audio"][..., kept:].any()
    assert torch.equal(cached["video"][:, :, :7], prefix.video)


@pytest.mark.parametrize(
    "extra,expected",
    [
        ({}, False),
        ({"continue_return_overlap": False}, False),
        ({"continue_return_overlap": True, "continue_from": "a"}, True),
        ({"continue_return_overlap": True, "continue_from": "a", **WINDOWED}, True),
    ],
)
def test_continue_return_overlap_options(extra, expected):
    assert resolve_continue_return_overlap(extra) is expected


@pytest.mark.parametrize(
    "extra,match",
    [
        ({"continue_return_overlap": "true", "continue_from": "a"}, "must be a boolean"),
        ({"continue_return_overlap": 1, "continue_from": "a"}, "must be a boolean"),
        ({"continue_return_overlap": None, "continue_from": "a"}, "must be a boolean"),
        ({"continue_return_overlap": True}, "requires continue_from"),
        ({"continue_return_overlap": True, **WINDOWED}, "requires continue_from"),
    ],
)
def test_invalid_continue_return_overlaps(extra, match):
    with pytest.raises(OmniClientError, match=match):
        resolve_continue_return_overlap(extra)


def _returned(task, frames, **extra):
    runs = []
    for returned in (False, True):
        pipeline, calls, _ = _pipeline()
        pipeline._latent_clip_cache.put("a", _clip(124, fill=7.0))
        extra.update(continue_from="a", latent_cache_key="b", continue_return_overlap=returned)
        video, audio = _run(pipeline, _conditioning(task, frames), dict(extra))
        runs.append((video, audio, calls, pipeline._latent_clip_cache.get("b")))
    (trimmed, trimmed_audio, base_calls, base_clip), (video, audio, calls, clip) = runs
    assert len(calls) == len(base_calls)
    for call, base in zip(calls, base_calls, strict=True):
        assert call.keys() == base.keys() and all(_same(call[key], value) for key, value in base.items())
    assert torch.equal(clip.video, base_clip.video) and torch.equal(clip.audio, base_clip.audio)
    assert video.shape[1] == frames and trimmed.shape[1] == frames - 22 and torch.equal(video[:, 22:], trimmed)
    assert audio.shape[-1] == clip.audio.shape[-1] * 800
    assert torch.equal(audio[..., audio.shape[-1] - trimmed_audio.shape[-1] :], trimmed_audio)


@pytest.mark.parametrize("pin", ["none", "video", "all"])
@pytest.mark.parametrize("task", ["t2va", "ref2va"])
def test_returned_overlap_keeps_every_frame_and_the_full_audio(task, pin):
    _returned(task, 141, continuation_pin=pin)


def test_windows_behind_continue_from_return_their_leading_overlap():
    _returned("t2va", 260, continuation_pin="video", **WINDOWED)


def test_returned_overlap_reaches_preencoded_and_decoder_stage_outputs():
    pipeline, calls, mp4 = _pipeline()
    pipeline._latent_clip_cache.put("a", _clip(124))
    extra = {"continue_from": "a", "continue_return_overlap": True}
    _run(pipeline, _conditioning("ref2va", 141), {**extra, "preencode_mp4": True}, num_outputs=2)
    assert mp4 == [None, None] and len(calls) == 2
    staged, _, _ = _pipeline(load_vae_decoder=False)
    staged._latent_clip_cache = pipeline._latent_clip_cache
    assert _run(staged, _conditioning("ref2va", 141), extra)["metadata"]["minimax_h3_decode"]["trim"] is None


def test_returned_overlap_needs_continue_from():
    pipeline, calls, _ = _pipeline()
    for extra in ({"continue_return_overlap": True}, {**WINDOWED, "continue_return_overlap": True}):
        with pytest.raises(OmniClientError, match="continue_return_overlap requires continue_from"):
            _run(pipeline, _conditioning("t2va", 260), extra)
    assert not calls


def _step(pipeline, returned, **extra):
    pipeline.od_config.step_execution = True
    pipeline._latent_clip_cache.put("a", _clip(124, fill=7.0))
    pipeline._transformer_for_task = lambda _task: None
    pipeline._prepare_request_inputs = lambda _prompt, sampling: pipeline._prepare_encoder_conditioning_inputs(
        _conditioning("t2va", 141), sampling
    )
    extra.update(continue_from="a", latent_cache_key="b", continue_return_overlap=returned)
    state = StepRequestState(request_id="step", prompt="prompt", sampling=_sampling(**extra))
    pipeline.prepare_encode(state)
    shape = state.extra[_STEP_SHAPE]
    assert shape["continue_return_overlap"] is returned
    window = (
        torch.full((1, 24, shape["latent_t"], LATENT_H, LATENT_W), 50.0),
        torch.full((2, 32, shape["audio_t"]), 50.0),
    )
    pipeline._unpack_denoised_rows = lambda *_args, **_kwargs: window
    return pipeline.post_decode(state).output


@pytest.mark.parametrize("pin", ["none", "all"])
def test_step_execution_returns_the_overlap_on_request(pin):
    runs = []
    for returned in (False, True):
        pipeline, _, _ = _pipeline()
        runs.append((*_step(pipeline, returned, continuation_pin=pin), pipeline._latent_clip_cache.get("b")))
    (trimmed, trimmed_audio, base_clip), (video, audio, clip) = runs
    assert torch.equal(clip.video, base_clip.video) and torch.equal(clip.audio, base_clip.audio)
    assert video.shape[1] == 141 and trimmed.shape[1] == 119 and torch.equal(video[:, 22:], trimmed)
    assert audio.shape[-1] == clip.audio.shape[-1] * 800
    assert torch.equal(audio[..., audio.shape[-1] - trimmed_audio.shape[-1] :], trimmed_audio)


@pytest.mark.parametrize("returned", [False, True])
def test_step_execution_returns_the_overlap_to_preencoded_and_decoder_stage_outputs(returned):
    pipeline, _, mp4 = _pipeline()
    _step(pipeline, returned, preencode_mp4=True)
    staged, _, _ = _pipeline(load_vae_decoder=False)
    trim = _step(staged, returned)["metadata"]["minimax_h3_decode"]["trim"]
    assert len(mp4) == 1
    if returned:
        assert mp4[0] is None and trim is None
    else:
        assert mp4[0] == trim and trim["frames"] == 22

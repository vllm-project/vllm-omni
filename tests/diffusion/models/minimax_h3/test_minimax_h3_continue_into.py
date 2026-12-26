# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""``continue_into``: regenerating one clip of a ``continue_from`` chain in place."""

import re
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from PIL import Image

from tests.diffusion.models.minimax_h3.test_minimax_h3_continuation_pin import SIGMAS
from tests.diffusion.models.minimax_h3.test_minimax_h3_controlnet import _control_request
from tests.diffusion.models.minimax_h3.test_minimax_h3_latent_cache import (
    LATENT_H,
    LATENT_W,
    WINDOWED,
    _conditioning,
    _pipeline,
    _run,
    _sampler,
)
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module
from vllm_omni.diffusion.models.minimax_h3 import sampling
from vllm_omni.diffusion.models.minimax_h3.continuation import (
    LatentPrefix,
    _audio_t,
    _video_t,
    diffuse_continuation,
    pin_args,
    resolve_continuation_pin,
)
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import MiniMaxH3DenoiseBranch, minimax_h3_denoise_loop
from vllm_omni.diffusion.models.minimax_h3.fasth3 import FastH3WeightFusion
from vllm_omni.diffusion.models.minimax_h3.fasth3_checkpoint import FastH3CheckpointSpec
from vllm_omni.diffusion.models.minimax_h3.latent_cache import CachedClip, LatentClipCache, plan_latent_suffix
from vllm_omni.diffusion.models.minimax_h3.latent_mask import MiniMaxH3LatentEdit
from vllm_omni.diffusion.models.minimax_h3.packed_sequence import minimax_h3_packed_sequence_ref2va_blocks
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import (
    minimax_h3_pack_audio_latent,
    minimax_h3_patchify_video_latent,
)
from vllm_omni.diffusion.models.minimax_h3.quality_policy import MiniMaxH3QualityPolicy
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.lora.request import LoRARequest
from vllm_omni.model_executor.models.minimax_h3.continuation_request import (
    CONTINUE_INTO,
    ContinuationRequest,
    resolve_continuation_request,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

TOKENS = LATENT_H * LATENT_W // 4
SHAPE = {"latent_t": 7, "latent_h": LATENT_H, "latent_w": LATENT_W}


def _patchify(video):
    return minimax_h3_patchify_video_latent(video, patch_size=(1, 2, 2))


def _same(a, b):
    return torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b


def _random_clip(num_frames, start, seed, overlap=22):
    generator = torch.Generator().manual_seed(seed)
    return CachedClip(
        video=torch.randn(1, 24, _video_t(num_frames), LATENT_H, LATENT_W, generator=generator),
        audio=torch.randn(2, 32, _audio_t(start + num_frames) - _audio_t(start), generator=generator),
        start_frame=start,
        num_frames=num_frames,
        overlap_frames=overlap,
    )


def _suffix(clip, *, start=102, num_frames=124, head=22, latent_h=LATENT_H, overlap=22):
    return plan_latent_suffix(
        clip,
        ContinuationRequest("next", overlap),
        start_frame=start,
        num_frames=num_frames,
        head_frames=head,
        latent_h=latent_h,
        latent_w=LATENT_W,
    )


def test_continue_into_request_and_pin():
    assert resolve_continuation_request({"continue_from": "a"}, CONTINUE_INTO) is None
    extra = {"continue_into": "b", "continue_overlap_frames": 39}
    assert resolve_continuation_request(extra, CONTINUE_INTO) == ContinuationRequest("b", 39)
    assert resolve_continuation_pin({"continue_into": "b", "continuation_pin": "all"}, continuation=None) == "all"
    for value in ("", 7):
        with pytest.raises(OmniClientError, match="continue_into must be a non-empty video id"):
            resolve_continuation_request({"continue_into": value}, CONTINUE_INTO)


@pytest.mark.parametrize("start,head", [(102, 22), (0, 0)])
def test_suffix_is_the_next_clips_hidden_overlap(start, head):
    clip = _random_clip(124, start + 102, 1)
    suffix = _suffix(clip, start=start, head=head)
    assert suffix.overlap_frames == 22
    assert torch.equal(suffix.video, clip.video[:, :, :7]) and torch.equal(suffix.audio, clip.audio[..., :37])


@pytest.mark.parametrize(
    "clip_start,clip_frames,num_frames,latent_h,match",
    [
        (119, 124, 39, LATENT_H, "needs new frames between the overlaps: a 39-frame window"),
        (221, 124, 141, LATENT_H, "divisible by 3 to stay on the 40 Hz audio grid, got 141 - 22"),
        (204, 124, 124, LATENT_H + 2, "next latent (4, 6), request latent (6, 6)"),
        (221, 124, 124, LATENT_H, "starts at global frame 221, but the last 22 frames of this window start at 204"),
    ],
)
def test_invalid_suffixes(clip_start, clip_frames, num_frames, latent_h, match):
    with pytest.raises(OmniClientError, match=re.escape(match)):
        _suffix(_random_clip(clip_frames, clip_start, 2), num_frames=num_frames, latent_h=latent_h)


@pytest.mark.parametrize("built,overlap,num_frames", [(22, 39, 141), (39, 22, 124)])
def test_suffix_needs_the_overlap_the_next_clip_was_generated_with(built, overlap, num_frames):
    clip = _random_clip(124, num_frames - overlap, 6, overlap=built)
    with pytest.raises(
        OmniClientError, match=re.escape(f"generated with continue_overlap_frames {built}, not {overlap}")
    ):
        _suffix(clip, start=0, num_frames=num_frames, head=0, overlap=overlap)


def _windows(pin, head, num_frames=124):
    generator = torch.Generator().manual_seed(3)
    start = 102 if head else 0
    prefix = None
    if head:
        prefix = LatentPrefix(
            video=torch.randn(1, 24, 7, LATENT_H, LATENT_W, generator=generator),
            audio=torch.randn(2, 32, 37, generator=generator),
            start_frame=start,
            overlap_frames=22,
        )
    suffix = _suffix(
        _random_clip(124, start + num_frames - 22, 4), start=start, num_frames=num_frames, head=22 if head else 0
    )
    kwargs = dict(
        num_frames=num_frames,
        latent_t=_video_t(num_frames),
        latent_h=LATENT_H,
        latent_w=LATENT_W,
        audio_t=_audio_t(start + num_frames) - _audio_t(start),
    )
    calls: list[dict] = []
    video, audio = diffuse_continuation(
        _sampler(calls),
        kwargs,
        window_frames=124,
        overlap_frames=22,
        prefix=prefix,
        timeline_guides=True,
        pin=pin,
        suffix=suffix,
    )
    return prefix, suffix, calls, video, audio


@pytest.mark.parametrize("pin", ["none", "video", "all"])
@pytest.mark.parametrize("head", [True, False])
def test_window_guides_pins_and_ends_with_the_next_head(pin, head):
    prefix, suffix, (call,), video, audio = _windows(pin, head)
    latent_t, audio_t = call["latent_t"], call["audio_t"]
    blocks = [{"kind": "video_audio", "frame_index": 102, "ref_audio_t": 37, **SHAPE}]
    videos, audios = [_patchify(suffix.video)], [minimax_h3_pack_audio_latent(suffix.audio)]
    head_audio_t = 0
    if head:
        head_audio_t = 36
        blocks.insert(0, {"kind": "video_audio", "frame_index": 0, "ref_audio_t": head_audio_t, **SHAPE})
        videos.insert(0, _patchify(prefix.video))
        audios.insert(0, minimax_h3_pack_audio_latent(prefix.audio[..., :head_audio_t]))
    assert call["guide_blocks"] == blocks
    assert call["visual_condition_shapes"] == [(7, LATENT_H, LATENT_W)] * len(blocks)
    assert torch.equal(call["visual_condition"], torch.cat(videos))
    assert torch.equal(call["audio_condition"], torch.cat(audios))

    rows = torch.arange(latent_t * TOKENS)
    pinned = rows >= (latent_t - 7) * TOKENS
    if head and pin != "none":
        pinned |= rows < 7 * TOKENS
    clean = call["video_edit_clean_rows"]
    assert torch.equal(call["video_edit_restore_mask_rows"], (~pinned).float())
    assert torch.all(call["video_edit_mask_rows"] == 1) and not clean[~pinned].any()
    assert torch.equal(clean[-7 * TOKENS :], _patchify(suffix.video))
    if pin == "all":
        steps = torch.arange(audio_t)
        restore = call["audio_edit_restore_mask_rows"].reshape(2, audio_t)
        assert torch.equal(restore, ((steps >= head_audio_t) & (steps < audio_t - 37)).float().expand(2, -1))
        clean = call["audio_edit_clean_rows"].reshape(2, audio_t, 32)
        assert torch.equal(clean[:, -37:], suffix.audio.permute(0, 2, 1))
    else:
        assert "audio_edit_clean_rows" not in call

    new, kept = (7, 36) if head else (0, 0)
    assert torch.equal(video[:, :, -7:], suffix.video) and torch.all(video[:, :, new:-7] == 101)
    assert torch.equal(audio[..., -37:], suffix.audio) and torch.all(audio[..., kept:-37] == 101)
    if head:
        assert torch.equal(video[:, :, :7], prefix.video)
        assert torch.equal(audio[..., :kept], prefix.audio[..., :kept])


def test_only_the_last_window_reproduces_the_next_head():
    _, suffix, calls, video, audio = _windows("video", True, num_frames=226)
    assert [[block["frame_index"] for block in call["guide_blocks"]] for call in calls] == [[0], [0, 102]]
    assert calls[0]["video_edit_restore_mask_rows"][-7 * TOKENS :].all()
    assert torch.equal(video[:, :, -7:], suffix.video) and torch.equal(audio[..., -37:], suffix.audio)


@pytest.mark.parametrize("sampler", ["euler", "heun", "res_multistep", "dpmpp_2m"])
@pytest.mark.parametrize("pin", ["none", "video", "all"])
def test_both_seams_follow_their_latents_at_every_step(monkeypatch, sampler, pin):
    latent_t, audio_t = 6, 12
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
    head_v, next_v = (torch.randn(1, 24, 2, LATENT_H, LATENT_W, generator=generator) for _ in range(2))
    head_a, next_a = (torch.randn(2, 32, 4, generator=generator) for _ in range(2))
    pins = pin_args(
        {"latent_t": latent_t, "audio_t": audio_t},
        head_v if pin != "none" else None,
        head_a if pin == "all" else None,
        next_v,
        next_a if pin == "all" else None,
    )
    edits = {
        stream: MiniMaxH3LatentEdit.from_rows(
            pins[f"{stream}_edit_clean_rows"],
            pins[f"{stream}_edit_clean_rows"],
            pins[f"{stream}_edit_mask_rows"],
            pins[f"{stream}_edit_restore_mask_rows"],
        )
        for stream in ("video", "audio")
        if f"{stream}_edit_clean_rows" in pins
    }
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
        video_edit=edits.get("video"),
        audio_edit=edits.get("audio"),
        sigmas_video=SIGMAS[0],
        sigmas_audio=SIGMAS[1],
        device=torch.device("cpu"),
        sampler=sampler,
        update_progress=lambda step, video, audio: states.append(
            (video[branch.update_mask].clone(), audio[branch.audio_update_mask].clone())
        ),
    )

    first, last = slice(0, 2 * TOKENS), slice((latent_t - 2) * TOKENS, latent_t * TOKENS)
    first_a = torch.cat((torch.arange(4), audio_t + torch.arange(4)))
    last_a = first_a + audio_t - 4
    head_v, next_v = _patchify(head_v), _patchify(next_v)
    head_a, next_a = minimax_h3_pack_audio_latent(head_a), minimax_h3_pack_audio_latent(next_a)
    steps = len(SIGMAS[0]) - 1
    assert len(denoised) == (2 * steps - 1 if sampler == "heun" else steps) and len(states) == steps
    for video_x0, audio_x0 in denoised:
        assert torch.equal(video_x0[last], next_v) and video_x0[first.stop : last.start].any()
        assert torch.equal(video_x0[first], head_v) == (pin != "none")
        assert torch.equal(audio_x0[last_a], next_a) == torch.equal(audio_x0[first_a], head_a) == (pin == "all")
    noise_v = initial_video[branch.update_mask][last]
    noise_a = initial_audio[branch.audio_update_mask][last_a]
    for (video, audio), sigma_v, sigma_a in zip(states, SIGMAS[0][1:], SIGMAS[1][1:], strict=True):
        torch.testing.assert_close(video[last], (1 - sigma_v) * next_v + sigma_v * noise_v)
        if pin == "all":
            torch.testing.assert_close(audio[last_a], (1 - sigma_a) * next_a + sigma_a * noise_a)


def _chain(task="t2va", pin="none", cache=None, **media):
    pipeline, calls, _ = _pipeline()
    if cache is not None:
        pipeline._latent_clip_cache = cache

    def hop(key, **extra):
        if cache is not None and cache.directory is not None:
            (cache.directory / f"{key}.pending").touch()
        if "continue_from" in extra or "continue_into" in extra:
            extra["continuation_pin"] = pin
        return _run(pipeline, _conditioning(task, 124, **media), {"latent_cache_key": key, **extra})

    hop("h0")
    hop("h1", continue_from="h0")
    hop("h2", continue_from="h1")
    return pipeline, calls, hop


@pytest.mark.parametrize("pin", ["none", "video", "all"])
def test_regenerated_hop_ends_with_the_next_head_and_rechains_it(pin):
    pipeline, calls, hop = _chain(pin=pin)
    video, _ = hop("h1b", continue_from="h0", continue_into="h2")
    assert video.shape[1] == 102
    assert [block["frame_index"] for block in calls[3]["guide_blocks"]] == [0, 102]
    cache = pipeline._latent_clip_cache
    h0, h2, h1b = (cache.get(key) for key in ("h0", "h2", "h1b"))
    assert (h1b.start_frame, h1b.num_frames) == (102, 124)
    assert torch.equal(h1b.video[:, :, :7], h0.video[:, :, -7:])
    assert torch.equal(h1b.video[:, :, -7:], h2.video[:, :, :7])
    assert torch.equal(h1b.audio[..., -37:], h2.audio[..., :37])

    hop("h2b", continue_from="h1b")
    assert calls[4].keys() == calls[2].keys()
    assert all(_same(calls[4][key], value) for key, value in calls[2].items() if key != "audio_condition")
    h1 = cache.get("h1")
    assert torch.equal(calls[2]["audio_condition"], minimax_h3_pack_audio_latent(h1.audio[..., -37:-1]))
    assert torch.equal(calls[4]["audio_condition"], minimax_h3_pack_audio_latent(h2.audio[..., :36]))


def test_first_hop_regeneration_ends_with_the_next_head_and_rechains_it():
    pipeline, calls, hop = _chain()
    video, _ = hop("h0b", continue_into="h1")
    assert video.shape[1] == 124
    call = calls[3]
    assert call["guide_blocks"] == [{"kind": "video_audio", "frame_index": 102, "ref_audio_t": 37, **SHAPE}]
    assert call["temporal_offset"] == 0.0 and "request_context" not in call
    cache = pipeline._latent_clip_cache
    h1, h0b = cache.get("h1"), cache.get("h0b")
    assert (h0b.start_frame, h0b.num_frames) == (0, 124)
    assert torch.equal(h0b.video[:, :, -7:], h1.video[:, :, :7])
    assert torch.equal(h0b.audio[..., -37:], h1.audio[..., :37])
    assert torch.all(h0b.video[:, :, :-7] == 400 + torch.arange(30).view(1, 1, -1, 1, 1))

    hop("h1r", continue_from="h0b")
    assert all(_same(calls[4][key], value) for key, value in calls[1].items() if key != "audio_condition")
    h0 = cache.get("h0")
    assert torch.equal(calls[1]["audio_condition"], minimax_h3_pack_audio_latent(h0.audio[..., -37:-1]))
    assert torch.equal(calls[4]["audio_condition"], minimax_h3_pack_audio_latent(h1.audio[..., :36]))


def test_fl2va_first_hop_keeps_its_keyframe_as_a_frame_0_guide():
    keyframe = torch.zeros(TOKENS, 96)
    media = dict(
        visual_condition=keyframe, visual_condition_shapes=((1, LATENT_H, LATENT_W),), keyframe_frame_indices=(0,)
    )
    _, calls, hop = _chain("fl2va", **media)
    hop("h0b", continue_into="h1")
    blocks = [(block["kind"], block["frame_index"]) for block in calls[3]["guide_blocks"]]
    assert blocks == [("video_audio", 102), ("image", 0)] and not calls[3]["ref_blocks"]


IMAGE_GUIDE = {"kind": "image", "latent_t": 1, "latent_h": LATENT_H, "latent_w": LATENT_W, "ref_audio_t": 0}
CLIP_GUIDE = {"kind": "video", "latent_t": 7, "latent_h": LATENT_H, "latent_w": LATENT_W, "ref_audio_t": 0}


def _guided(task, keyframes=(), guides=()):
    visual = sum(block["latent_t"] for block in guides if block["kind"] != "audio")
    audio = sum(block["ref_audio_t"] for block in guides)
    media = dict(
        guide_blocks=tuple(guides),
        guide_visual_condition=torch.zeros(visual * TOKENS, 96) if visual else None,
        guide_audio_condition=torch.zeros(2 * audio, 32) if audio else None,
    )
    if keyframes:
        media.update(
            visual_condition=torch.zeros(len(keyframes) * TOKENS, 96),
            visual_condition_shapes=((1, LATENT_H, LATENT_W),) * len(keyframes),
            keyframe_frame_indices=keyframes,
        )
    return _conditioning(task, 124, **media)


@pytest.mark.parametrize(
    "task,keyframes,guides,source,frame",
    [
        ("fl2va", (0, -1), (), None, 123),
        ("fl2va", (-1,), (), "h0", 101),
        ("t2va", (), ({**IMAGE_GUIDE, "frame_index": 102},), None, 102),
        ("t2va", (), ({**CLIP_GUIDE, "frame_index": 81},), None, 81),
        ("t2va", (), ({"kind": "audio", "frame_index": 60, "ref_audio_t": 71},), None, 60),
    ],
)
def test_keyframes_and_guides_inside_the_held_tail_are_client_errors(task, keyframes, guides, source, frame):
    pipeline, calls, _ = _chain()
    extra = {"latent_cache_key": "bad", "continue_into": "h1"}
    if source is not None:
        extra.update(continue_from=source, continue_into="h2")
    found = f"a timeline guide of kind {guides[0]['kind']!r}" if guides else "an FL2VA keyframe"
    held = 102 if source is None else 80
    match = f"must end before frame {held} (frame 0 is the first new frame); got {found} at frame {frame}"
    with pytest.raises(OmniClientError, match=re.escape(match)):
        _run(pipeline, _guided(task, keyframes, guides), extra)
    assert len(calls) == 3 and pipeline._latent_clip_cache.get("bad") is None


def test_guides_that_end_where_the_held_tail_starts_are_kept():
    guides = (
        {**IMAGE_GUIDE, "frame_index": 101},
        {**CLIP_GUIDE, "frame_index": 80},
        {"kind": "audio", "frame_index": 60, "ref_audio_t": 70},
    )
    pipeline, calls, _ = _chain()
    _run(pipeline, _guided("t2va", guides=guides), {"latent_cache_key": "ok", "continue_into": "h1"})
    blocks = [(block["kind"], block["frame_index"]) for block in calls[3]["guide_blocks"]]
    assert blocks == [("video_audio", 102), ("image", 101), ("video", 80), ("audio", 60)]


@pytest.mark.parametrize("audio_ref", [True, False])
def test_ref2va_regeneration_packs_both_guides_ahead_of_the_references(audio_ref):
    generator = torch.Generator().manual_seed(5)
    refs = [{"kind": "image", "latent_h": LATENT_H, "latent_w": LATENT_W}]
    image = (1, LATENT_H, LATENT_W)
    media = dict(visual_condition=torch.randn(TOKENS, 96, generator=generator), visual_condition_shapes=(image,))
    if audio_ref:
        refs.append({"kind": "audio", "ref_audio_t": 40})
        media.update(audio_condition=torch.randn(80, 32, generator=generator), audio_condition_lengths=(40,))
    pipeline, calls, hop = _chain("ref2va", ref_blocks=tuple(refs), **media)
    hop("h1b", continue_from="h0", continue_into="h2")
    hop("h0b", continue_into="h1")
    h0, h1, h2 = (pipeline._latent_clip_cache.get(key) for key in ("h0", "h1", "h2"))
    for call, last, nxt in ((calls[3], h0, h2), (calls[4], None, h1)):
        heads = [] if last is None else [(0, last.video[:, :, -7:], last.audio[..., -37:-1])]
        guides = [*heads, (102, nxt.video[:, :, :7], nxt.audio[..., :37])]
        lengths = [audio.shape[-1] for _, _, audio in guides]
        assert call["guide_blocks"] == [
            {"kind": "video_audio", "frame_index": index, "ref_audio_t": length, **SHAPE}
            for (index, _, _), length in zip(guides, lengths, strict=True)
        ]
        assert call["ref_blocks"] == refs
        assert call["visual_condition_shapes"] == [(7, LATENT_H, LATENT_W)] * len(guides) + [image]
        visual = [_patchify(video) for _, video, _ in guides]
        assert torch.equal(call["visual_condition"], torch.cat((*visual, media["visual_condition"])))
        audio = [minimax_h3_pack_audio_latent(audio) for _, _, audio in guides]
        if audio_ref:
            audio.append(media["audio_condition"])
        assert torch.equal(call["audio_condition"], torch.cat(audio))
        assert call["audio_condition_lengths"] == lengths + ([40] if audio_ref else [])


@pytest.mark.parametrize(
    "extra,match",
    [
        ({"continue_into": "missing"}, "no cached latents for continue_into='missing'"),
        ({"continue_into": "h2", "continue_from": "h1"}, "starts at global frame 204, but the last 22 frames"),
        ({"continue_into": "h2", "continue_from": "h0", **WINDOWED}, "regenerates a single window"),
        ({"continue_into": "h2", "continue_from": "h0", "latent_refine": 0.4}, "regenerates a single window"),
        ({"continue_into": "h1", "keep_steps": 1}, "regenerates a single window"),
        ({"continue_into": "h1", "audio_mode": "lock_source"}, "regenerates a single window"),
        ({"continue_into": "h1", "regenerate": True}, "regenerates a single window"),
    ],
)
def test_invalid_regenerations_are_client_errors(extra, match):
    pipeline, calls, hop = _chain()
    with pytest.raises(OmniClientError, match=re.escape(match)):
        hop("bad", **extra)
    assert len(calls) == 3 and pipeline._latent_clip_cache.get("bad") is None


def test_regenerate_servers_and_control_refuse_continue_into(monkeypatch):
    pipeline, calls, hop = _chain()
    pipeline._regenerate = object()
    with pytest.raises(OmniClientError, match="regenerates a single window"):
        hop("bad", continue_into="h1")
    assert len(calls) == 3 and pipeline._latent_clip_cache.get("bad") is None
    _, pipeline, conditioning, sampling_params, media, _ = _control_request(monkeypatch)
    sampling_params.extra_args = {**sampling_params.extra_args, "continue_into": "video_gen_next"}
    with pytest.raises(OmniClientError, match="regenerates a single window"):
        pipeline._prepare_encoder_conditioning_inputs(conditioning, sampling_params, control_media=media)


@pytest.mark.parametrize("persisted", [False, True])
def test_regeneration_refuses_an_overlap_the_next_clip_was_not_generated_with(persisted, tmp_path):
    pipeline, calls, _ = _chain(cache=LatentClipCache(capacity=1, directory=tmp_path) if persisted else None)
    extra = {"latent_cache_key": "bad", "continue_into": "h1", "continue_overlap_frames": 39}
    with pytest.raises(
        OmniClientError, match=re.escape("video 'h1' was generated with continue_overlap_frames 22, not 39")
    ):
        _run(pipeline, _conditioning("t2va", 141), extra)
    assert len(calls) == 3 and pipeline._latent_clip_cache.get("bad") is None


def test_regeneration_refuses_edits_kv_isolate_and_step_execution():
    pipeline, calls, _ = _chain()
    edited = _conditioning(
        "t2va",
        124,
        video_edit_clean_rows=torch.zeros(_video_t(124) * TOKENS, 96),
        video_edit_mask=torch.zeros(_video_t(124), LATENT_H, LATENT_W),
    )
    with pytest.raises(OmniClientError, match="continue_into cannot be combined with latent-mask editing"):
        _run(pipeline, edited, {"continue_into": "h1"})
    for flag, match in (("kv_isolate", "do not support --kv-isolate"), ("step_execution", "step execution")):
        setattr(pipeline.od_config, flag, True)
        with pytest.raises(OmniClientError, match=match):
            _run(pipeline, _conditioning("t2va", 124), {"continue_into": "h1"})
        setattr(pipeline.od_config, flag, False)
    assert len(calls) == 3


def test_requests_without_continue_into_are_unchanged():
    assert pin_args({"latent_t": 7, "audio_t": 37}) == {}
    _, calls, hop = _chain()
    hop("h1n", continue_from="h0", continue_into=None)
    assert "request_context" in calls[0] and calls[0]["guide_blocks"] is None
    for call in calls[1:]:
        assert [block["frame_index"] for block in call["guide_blocks"]] == [0]
        assert call["video_edit_clean_rows"] is None and call["audio_edit_clean_rows"] is None
    assert all(_same(calls[3][key], value) for key, value in calls[1].items())


def _same_calls(call, base):
    return call.keys() == base.keys() and all(_same(call[key], value) for key, value in base.items())


def test_continue_into_reloads_evicted_and_restarted_clips_from_the_latent_directory(tmp_path):
    _, base_calls, base_hop = _chain()
    base_hop("h1b", continue_from="h0", continue_into="h2")
    base_hop("h0b", continue_into="h1")

    _, calls, hop = _chain(cache=LatentClipCache(capacity=1, directory=tmp_path))
    hop("h0b", continue_into="h1")
    assert _same_calls(calls[3], base_calls[4])
    restarted, restarted_calls, _ = _pipeline()
    restarted._latent_clip_cache = LatentClipCache(capacity=1, directory=tmp_path)
    (tmp_path / "h1b.pending").touch()
    extra = {"latent_cache_key": "h1b", "continue_from": "h0", "continue_into": "h2", "continuation_pin": "none"}
    _run(restarted, _conditioning("t2va", 124), extra)
    assert _same_calls(restarted_calls[0], base_calls[3])
    h1b, h2 = (LatentClipCache(capacity=1, directory=tmp_path).get(key) for key in ("h1b", "h2"))
    assert torch.equal(h1b.video[:, :, -7:], h2.video[:, :, :7]) and torch.equal(
        h1b.audio[..., -37:], h2.audio[..., :37]
    )


def test_a_next_clip_any_dit_rank_misses_is_missing_on_every_rank(tmp_path, monkeypatch):
    pipeline, calls, hop = _chain(cache=LatentClipCache(capacity=8, directory=tmp_path))
    held = []

    def all_reduce(tensor, op, group):
        assert (op, group) == (pipeline_module.dist.ReduceOp.MIN, "cpu")
        held.append(int(tensor.item()))
        tensor.zero_()

    monkeypatch.setattr(pipeline_module, "_dit_cpu_rank_world", lambda: ("cpu", 0, 2))
    monkeypatch.setattr(pipeline_module.dist, "all_reduce", all_reduce)
    with pytest.raises(OmniClientError, match="no cached latents for continue_into='h1'"):
        hop("h0b", continue_into="h1")
    assert held == [1] and len(calls) == 3 and pipeline._latent_clip_cache.get("h0b") is None


@pytest.mark.parametrize(
    "checkpoint,fused,name",
    [(FastH3CheckpointSpec(), None, "FastH3 V2"), (None, object.__new__(FastH3WeightFusion), "FastH3 Preview")],
)
def test_weights_that_refuse_timeline_guides_refuse_continue_into(monkeypatch, checkpoint, fused, name):
    pipeline, calls, hop = _chain()
    for weights in (FastH3CheckpointSpec, FastH3WeightFusion):
        monkeypatch.setattr(weights, "check_request", lambda *_args, **_kwargs: None)
    pipeline._fasth3_checkpoint, pipeline._fasth3 = checkpoint, fused
    for extra in ({"continue_from": "h0", "continue_into": "h2"}, {"continue_into": "h1"}):
        with pytest.raises(OmniClientError, match="timeline guides require base H3 weights or FastH3 Omni"):
            hop("bad", **extra)
    assert len(calls) == 3 and pipeline._latent_clip_cache.get("bad") is None


@pytest.mark.parametrize(
    "setup,match",
    [
        ("cache_dit", "timeline guides require cache-free execution"),
        ("tea_cache", "timeline guides do not support cache acceleration"),
        ("startup_lora", "timeline guides do not support active LoRA with startup-merge"),
    ],
)
def test_continue_into_has_the_sampling_limits_of_timeline_guides(setup, match):
    pipeline, calls, hop = _chain()
    if setup == "startup_lora":
        pipeline._fixed_startup_lora = (LoRARequest("startup", 1, "/startup"), 1.0)
    else:
        pipeline.od_config.cache_backend, pipeline.od_config.cache_config = setup, {}
        pipeline._quality_policy = MiniMaxH3QualityPolicy(pipeline.od_config)
    for extra in ({"continue_from": "h0", "continue_into": "h2"}, {"continue_into": "h1"}):
        with pytest.raises(OmniClientError, match=match):
            hop("bad", **extra)
    hop("h1n", continue_from="h0")
    assert len(calls) == 4 and pipeline._latent_clip_cache.get("bad") is None


@pytest.mark.parametrize("key,drawn", [(None, 1), ("continue_from", 0), ("continue_into", 0)])
def test_ref2va_requests_that_continue_a_clip_draw_no_precomputed_noise(monkeypatch, key, drawn):
    pipeline = object.__new__(pipeline_module.MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline._fasth3 = None
    pipeline.supported_tasks = ("ref2va",)
    pipeline.od_config = OmniDiffusionConfig()
    executors = []

    def executor(**kwargs):
        executors.append(ThreadPoolExecutor(**kwargs))
        return executors[-1]

    def stop(*args):
        raise RuntimeError("encoder stopped")

    monkeypatch.setattr(pipeline_module, "ThreadPoolExecutor", executor)
    monkeypatch.setattr(pipeline, "encode_prompt", stop)
    monkeypatch.setattr(pipeline, "_encode_local_media", stop)
    extra = {"task": "ref2va", "duration": 4.4, **({} if key is None else {key: "video_gen_a"})}
    sampling_params = OmniDiffusionSamplingParams(height=64, width=64, seed=42, extra_args=extra)
    prompt = {"prompt": "reference", "multi_modal_data": {"image": Image.new("RGB", (256, 256))}}
    with pytest.raises(RuntimeError, match="encoder stopped"):
        pipeline._prepare_local_conditioning(prompt, sampling_params, request_context={})
    assert len(executors) == drawn


@pytest.mark.parametrize("pin", ["none", "video", "all"])
def test_returned_overlap_keeps_both_overlaps_of_a_regenerated_hop(pin):
    pipeline, calls, hop = _chain(pin=pin)
    trimmed, trimmed_audio = hop("h1b", continue_from="h0", continue_into="h2")
    video, audio = hop("h1c", continue_from="h0", continue_into="h2", continue_return_overlap=True)
    assert _same_calls(calls[4], calls[3])
    assert trimmed.shape[1] == 102 and video.shape[1] == 124 and torch.equal(video[:, 22:], trimmed)
    assert audio.shape[-1] == calls[4]["audio_t"] * 800
    assert torch.equal(audio[..., audio.shape[-1] - trimmed_audio.shape[-1] :], trimmed_audio)
    h0, h2, h1c = (pipeline._latent_clip_cache.get(key) for key in ("h0", "h2", "h1c"))
    assert torch.equal(h1c.video[:, :, :7], h0.video[:, :, -7:]) and torch.equal(
        h1c.video[:, :, -7:], h2.video[:, :, :7]
    )
    with pytest.raises(OmniClientError, match="continue_return_overlap requires continue_from"):
        hop("h0b", continue_into="h1", continue_return_overlap=True)
    assert len(calls) == 5

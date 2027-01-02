# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""PImageOSSPipeline packs, draws and samples like the Diffusers reference.

P-Image-OSS's reference copies these steps from Diffusers' MiniMax-H3 modular
pipeline, which the pinned Diffusers ships, so those serve as the oracles.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    patchify_video_latents,
)
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
from diffusers.utils.torch_utils import randn_tensor
from torch import nn

from vllm_omni.diffusion.models.p_image_oss.pipeline_p_image_oss import (
    PImageOSSPipeline,
    p_image_oss_initial_rows,
    p_image_oss_packed_layout,
    p_image_oss_resolve_size,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_SIGMAS = [1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0]
_TEXT_LEN = 7
_LATENT_H, _LATENT_W = 6, 10


def test_packed_layout_matches_reference() -> None:
    packed = p_image_oss_packed_layout(_TEXT_LEN, _LATENT_H, _LATENT_W)
    position_ids, token_tags, video_idx, audio_idx, text_idx, n_cond_video, n_cond_audio = (
        MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            torch.ones(_TEXT_LEN, dtype=torch.long),
            num_latent_frames=1,
            latent_height=_LATENT_H,
            latent_width=_LATENT_W,
            num_audio_latents=2,
            patch_size=(1, 2, 2),
            audio_channels=2,
            audio_tag=2,
            video_tag=0,
        )
    )
    used = position_ids.shape[0]

    assert (n_cond_video, n_cond_audio) == (0, 0)
    assert int(packed["cu_seqlens"][1]) == used
    torch.testing.assert_close(packed["img_position_ids"][:used], position_ids, rtol=0, atol=0)
    assert torch.equal(packed["token_tags"][:used], token_tags)
    assert torch.equal(packed["img_pos"], video_idx)
    assert torch.equal(packed["audio_pos"], audio_idx)
    assert torch.equal(packed["text_pos"], text_idx)
    assert bool(packed["update_mask"].all())


def test_initial_rows_match_reference_draw() -> None:
    video_rows, audio_rows = p_image_oss_initial_rows(torch.Generator().manual_seed(3), _LATENT_H, _LATENT_W)

    generator = torch.Generator().manual_seed(3)
    latents = randn_tensor((1, 24, 1, _LATENT_H, _LATENT_W), generator=generator, dtype=torch.float32)
    expected_video = patchify_video_latents(latents, (1, 2, 2))
    expected_audio = randn_tensor((4, 32), generator=generator, dtype=torch.float32)

    assert torch.equal(video_rows, expected_video)
    assert torch.equal(audio_rows, expected_audio)


def _velocities(video: torch.Tensor, audio: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A stand-in DiT whose image output also reads the audio rows, as attention does."""
    return torch.sin(video) * t + audio.mean(), torch.cos(audio) * t


class _FakeDiT(nn.Module):
    def forward(self, *, x, audio_x, unique_timesteps, inverse_indices, img_pos_info, audio_pos_info, **_):
        row_t = unique_timesteps[inverse_indices]
        img, audio = img_pos_info["position_ids"], audio_pos_info["position_ids"]
        assert torch.equal(row_t, row_t[:1].expand_as(row_t))
        return _velocities(x[0, img], audio_x[0, audio], row_t[0])


def _reference_loop(video: torch.Tensor, audio: torch.Tensor, num_steps: int) -> torch.Tensor:
    video_scheduler, audio_scheduler = MiniMaxH3Scheduler(), MiniMaxH3Scheduler()
    video_scheduler.set_timesteps(sigmas=_SIGMAS)
    audio_scheduler.set_timesteps(sigmas=_SIGMAS)
    for t in video_scheduler.timesteps[:num_steps]:
        video_velocity, audio_velocity = _velocities(video, audio, t)
        video = video_scheduler.step(video_velocity, t, video, return_dict=False)[0]
        audio = audio_scheduler.step(audio_velocity, t, audio, return_dict=False)[0]
    return video


@pytest.mark.parametrize("num_steps", [8, 3])
def test_denoise_matches_reference_loop(num_steps: int) -> None:
    pipeline = PImageOSSPipeline.__new__(PImageOSSPipeline)
    nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.sigmas = _SIGMAS
    pipeline.transformer = _FakeDiT()
    video, audio = p_image_oss_initial_rows(torch.Generator().manual_seed(4), _LATENT_H, _LATENT_W)

    actual = pipeline._denoise(
        text_embeds=torch.randn(_TEXT_LEN, 5120),
        video_rows=video,
        audio_rows=audio,
        latent_h=_LATENT_H,
        latent_w=_LATENT_W,
        num_steps=num_steps,
    )

    torch.testing.assert_close(actual, _reference_loop(video, audio, num_steps), rtol=0, atol=0)


def _request(prompt, **sampling) -> DiffusionRequestBatch:
    params = OmniDiffusionSamplingParams(**sampling)
    return DiffusionRequestBatch(
        requests=[OmniDiffusionRequest(prompt=prompt, sampling_params=params, request_id="req")]
    )


@pytest.mark.parametrize(
    ("prompt", "sampling", "message"),
    [
        ("", {}, "non-empty"),
        ("   ", {}, "non-empty"),
        ({"prompt": "a cat", "multi_modal_data": {"image": object()}}, {}, "editing"),
        ({"prompt": "a cat", "negative_prompt": "dog"}, {}, "negative_prompt"),
        ("a cat", {"num_inference_steps": 20}, "num_inference_steps must be 8"),
        ("a cat", {"guidance_scale": 4.0, "guidance_scale_provided": True}, "guidance_scale"),
        ("a cat", {"num_outputs_per_prompt": 2}, "one image"),
        ("a cat", {"sigmas": [1.0, 0.5, 0.0]}, "sigmas must be omitted"),
    ],
)
def test_parse_request_rejects_unsupported_inputs(prompt, sampling: dict, message: str) -> None:
    pipeline = SimpleNamespace(num_steps=8)
    with pytest.raises(OmniClientError, match=message):
        PImageOSSPipeline._parse_request(pipeline, _request(prompt, **sampling))


class _FakeTextEncoder:
    """Records the length of every prompt it encodes."""

    def __init__(self) -> None:
        self.encoded_lengths: list[int] = []

    def encode_ids(self, ids: torch.Tensor) -> torch.Tensor:
        self.encoded_lengths.append(len(ids))
        return torch.zeros(5, len(ids), 4)


def _prompt_pipeline(text_encoder: _FakeTextEncoder) -> PImageOSSPipeline:
    """A pipeline that can only encode prompts, with one token per word."""
    pipeline = PImageOSSPipeline.__new__(PImageOSSPipeline)
    nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.tokenizer = lambda prompt, add_special_tokens: {"input_ids": [0] * len(prompt.split())}
    pipeline.text_encoder = text_encoder
    pipeline.text_connector = lambda hidden_states: hidden_states[0]
    return pipeline


def test_encode_prompt_keeps_every_token_at_the_limit() -> None:
    text_encoder = _FakeTextEncoder()
    embeds = _prompt_pipeline(text_encoder)._encode_prompt("cat " * 4096)
    assert text_encoder.encoded_lengths == [4096]
    assert embeds.shape[0] == 4096


def test_encode_prompt_rejects_long_prompts_before_encoding() -> None:
    text_encoder = _FakeTextEncoder()
    with pytest.raises(OmniClientError, match="at most 4096 tokens, got 4097"):
        _prompt_pipeline(text_encoder)._encode_prompt("cat " * 4097)
    assert text_encoder.encoded_lengths == []


@pytest.mark.parametrize(
    ("sampling", "expected"),
    [
        ({"height": None, "width": None}, (2912, 2912)),
        ({"height": 1024, "width": 768}, (1024, 768)),
        ({"height": 64, "width": 512, "height_not_provided": True}, (2912, 512)),
    ],
)
def test_resolve_size(sampling: dict, expected: tuple[int, int]) -> None:
    assert p_image_oss_resolve_size(OmniDiffusionSamplingParams(**sampling)) == expected


@pytest.mark.parametrize(("height", "width"), [(1000, 1024), (1024, 0), (16, 1024), (-32, 1024)])
def test_resolve_size_rejects_off_grid_sizes(height: int, width: int) -> None:
    with pytest.raises(OmniClientError, match="multiple of 32"):
        p_image_oss_resolve_size(OmniDiffusionSamplingParams(height=height, width=width))

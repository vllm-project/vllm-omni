# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

from vllm_omni.diffusion.models.flashhead.conditioning import (
    CONTEXT_SAMPLES,
    SAMPLE_RATE,
    encode_audio,
    match_colors,
    output_frames,
    portrait_color_stats,
    prepare_portraits,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_portrait_crop_applies_orientation_and_keeps_batch_order():
    pixels = np.zeros((512, 515), dtype=np.uint8)
    pixels[:, 2] = 255
    image = Image.fromarray(pixels)
    image.getexif()[274] = 6
    other = Image.new("RGBA", (2, 1), color=(0, 0, 255, 255))
    portraits = prepare_portraits([image, other], device=torch.device("cpu"), dtype=torch.bfloat16)

    assert portraits.shape == (2, 3, 1, 512, 512)
    assert portraits.dtype == torch.bfloat16
    assert torch.all(portraits[0, :, 0, 0] == 1)
    assert torch.all(portraits[0, :, 0, 1:] == -1)
    assert portraits[1, :, 0, 0, 0].tolist() == [-1, -1, 1]


def test_portrait_pixel_limit_checked_before_resize(monkeypatch: pytest.MonkeyPatch):
    image = Image.new("RGB", (4, 4))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 15)
    with pytest.raises(ValueError, match="pixel limit"):
        prepare_portraits([image], device=torch.device("cpu"), dtype=torch.float32)


@torch.inference_mode()
def test_audio_context_matches_wav2vec_hidden_states(monkeypatch: pytest.MonkeyPatch):
    config = Wav2Vec2Config(
        conv_dim=(4,),
        conv_stride=(320,),
        conv_kernel=(400,),
        hidden_size=8,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=16,
        num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=1,
        mask_time_prob=0.0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        model = Wav2Vec2Model(config).eval()
    extractor = Wav2Vec2FeatureExtractor(sampling_rate=SAMPLE_RATE)
    audio = np.random.default_rng(42).standard_normal((2, CONTEXT_SAMPLES), dtype=np.float32)
    actual = encode_audio(audio, extractor, model, dtype=torch.float32)

    conv = model.feature_extractor.forward
    monkeypatch.setattr(model.feature_extractor, "forward", lambda x: conv(x)[:, :, ::2])
    values = extractor(list(audio), sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values
    hidden = model(values, output_hidden_states=True).hidden_states
    layers = torch.stack(hidden[1:], dim=2)
    assert actual.shape == (2, 33, 5, 2, 8)
    torch.testing.assert_close(actual[:, :, 2], layers[:, 167:])
    torch.testing.assert_close(actual[:, 0], layers[:, 165:170])
    torch.testing.assert_close(actual[:, -1], layers[:, [197, 198, 199, 199, 199]])


def test_invalid_audio_rejected_before_encoding(mocker):
    extractor = mocker.Mock()
    model = mocker.Mock()
    with pytest.raises(ValueError, match="128000"):
        encode_audio(np.zeros((1, 16000), np.float32), extractor, model, dtype=torch.float32)
    with pytest.raises(ValueError, match="finite"):
        encode_audio(np.full((1, CONTEXT_SAMPLES), np.nan, np.float32), extractor, model, dtype=torch.float32)
    extractor.assert_not_called()


def test_color_matching_preserves_rgb_channel_order():
    portraits = (torch.eye(3) * 2 - 1).view(3, 3, 1, 1, 1)
    mean, std = portrait_color_stats(portraits)
    primaries = torch.tensor([[53.2408, 80.0925, 67.2032], [87.7347, -86.1827, 83.1793], [32.2970, 79.1875, -107.8602]])
    torch.testing.assert_close(mean.reshape(3, 3), primaries, atol=1e-3, rtol=0)
    restored = match_colors(torch.zeros_like(portraits), mean, std)
    torch.testing.assert_close(restored, portraits, atol=1e-4, rtol=0)


def test_color_matching_is_per_frame_and_per_portrait():
    portraits = torch.tensor([[-1.0, 1.0], [0.0, 0.0]])[:, None, None, None].expand(-1, 3, 1, 2, 2)
    mean, std = portrait_color_stats(portraits)
    torch.testing.assert_close(mean[0, 0, 0, 0, 0], torch.tensor(50.0))
    torch.testing.assert_close(std[0, 0, 0, 0, 0], torch.tensor(50.0))
    video = torch.tensor([[-0.8, -0.5], [0.9, 0.6]])[None, None, :, None].expand(2, 3, 2, 2, 2)
    frames = match_colors(video, mean, std)
    expected = torch.cat((portraits, portraits.flip(-1)), dim=2)
    torch.testing.assert_close(frames, expected, atol=1e-4, rtol=0)

    assert torch.isfinite(match_colors(torch.zeros_like(video), mean, std)).all()
    with pytest.raises(ValueError, match="per video"):
        match_colors(video, mean[:1], std[:1])


def test_output_skips_motion_and_truncates_uint8():
    video = torch.full((2, 3, 33, 2, 4), -2.0, dtype=torch.bfloat16)
    video[0, :, 9] = torch.tensor([-1.0, 0.0, 1.0])[:, None, None]
    video[1, :, -1] = 2
    pixels = output_frames(video)
    assert pixels.shape == (2, 24, 2, 4, 3)
    assert pixels.dtype == torch.uint8 and pixels.is_contiguous()
    assert pixels[0, 0, 0, 0].tolist() == [0, 127, 255]
    assert torch.all(pixels[1, :-1] == 0)
    assert torch.all(pixels[1, -1] == 255)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2DecoderConfig,
)
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Decoder,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_decoder(upsample_rates=(8, 5, 4, 3)) -> Qwen3TTSTokenizerV2Decoder:
    config = Qwen3TTSTokenizerV2DecoderConfig(
        codebook_size=32,
        hidden_size=16,
        latent_dim=16,
        codebook_dim=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=32,
        num_hidden_layers=1,
        num_quantizers=2,
        decoder_dim=32,
        upsample_rates=upsample_rates,
        upsampling_ratios=(2, 2),
        sliding_window=72,
    )
    torch.manual_seed(0)
    decoder = Qwen3TTSTokenizerV2Decoder(config).eval()
    with torch.no_grad():
        for name, param in decoder.named_parameters():
            # Non-trivial SnakeBeta and ConvNeXt scales so every term matters.
            if name.endswith(("alpha", "beta")):
                param.uniform_(-0.5, 0.5)
            elif name.endswith("embedding_sum"):
                param.normal_()
            elif name.endswith("gamma"):
                param.uniform_(0.5, 1.0)
    decoder.precompute_snake_caches()
    return decoder


@torch.inference_mode()
def test_time_major_conv_decode_matches_nct_stack() -> None:
    decoder = _make_decoder()
    hidden = torch.randn(2, 5, decoder.config.latent_dim)
    expected = decoder._conv_decode(hidden)

    decoder.enable_time_major_conv()
    actual = decoder._conv_decode(hidden)

    assert actual.shape == expected.shape == (2, 1, 5 * int(decoder.total_upsample))
    scale = expected.abs().max()
    torch.testing.assert_close(actual / scale, expected / scale, rtol=0, atol=1e-5)
    # The stack holds weight copies outside the module tree.
    assert not any("time_major" in key for key in decoder.state_dict())


@torch.inference_mode()
def test_time_major_conv_decode_takes_sliced_hidden() -> None:
    decoder = _make_decoder()
    hidden = torch.randn(1, 9, decoder.config.latent_dim)
    expected = decoder._conv_decode(hidden[:, -4:, :])
    decoder.enable_time_major_conv()
    actual = decoder._conv_decode(hidden[:, -4:, :])  # non-contiguous, like the suffix decode's slice
    scale = expected.abs().max()
    torch.testing.assert_close(actual / scale, expected / scale, rtol=0, atol=1e-5)


@torch.inference_mode()
def test_first_frame_single_key_attention_matches_codec_without_graphs():
    from vllm_omni.model_executor.models.qwen3_tts.first_frame_decoder import Qwen3TTSFirstFrameDecoder

    decoder = _make_decoder()
    codes = torch.randint(0, 32, (3, 2, 1))
    expected = decoder._decode_xvec_first_chunk(codes, {})[:, 0, :]
    first = Qwen3TTSFirstFrameDecoder.__new__(Qwen3TTSFirstFrameDecoder)
    torch.nn.Module.__init__(first)
    first.decoder = decoder
    first._graphs = {}
    actual = first.decode(codes[:, :, 0])
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


@torch.inference_mode()
def test_first_conv_trim_preserves_requested_waveform() -> None:
    decoder = _make_decoder()
    for m in decoder.modules():
        if isinstance(m, (torch.nn.Conv1d, torch.nn.ConvTranspose1d)):
            torch.nn.init.kaiming_uniform_(m.weight, a=1.5)
    hidden = torch.randn(2, 78, decoder.config.latent_dim)[:, -73:, :]
    keep = decoder.compute_first_frame_conv_lengths()
    assert keep == (32, 64, 192, 672, 1936)
    samples = int(decoder.total_upsample)
    expected = decoder._conv_decode(hidden)[..., -samples:]
    trimmed = decoder._conv_decode(hidden, keep=keep)
    assert samples <= trimmed.shape[-1] < 73 * int(decoder.total_upsample)
    torch.testing.assert_close(trimmed[..., -samples:], expected, rtol=1e-5, atol=1e-5)


def _record_mm_rows(monkeypatch):
    rows = []
    mm = torch.mm

    def record(x, weight):
        rows.append(x.shape[0])
        return mm(x, weight)

    monkeypatch.setattr(torch, "mm", record)
    return rows


@pytest.mark.parametrize(
    ("prefix", "frames", "rates", "history"),
    [
        (7, 1, (8, 5, 4, 3), 7),
        (72, 1, (8, 5, 4, 3), 12),
        (72, 4, (8, 5, 4, 3), 12),
        (72, 1, (4, 4, 4, 4), 72),
    ],
)
@torch.inference_mode()
def test_icl_time_major_suffix_history(prefix, frames, rates, history, monkeypatch):
    decoder = _make_decoder(upsample_rates=rates)
    decoder.enable_time_major_conv()
    total_frames = prefix + frames
    codes = torch.randint(0, 32, (2, 2, total_frames))
    full_cache: dict = {}
    tail_cache: dict = {}
    mm_rows = _record_mm_rows(monkeypatch)
    projection_rows = []
    for _, block in decoder.upsample:
        for proj in (block.pwconv1, block.pwconv2):
            proj.register_forward_pre_hook(lambda _, args: projection_rows.append(args[0].shape[1]))
    stack = decoder._time_major_stack
    conv_rows = []
    conv_in = stack.conv_in

    def record_conv(x):
        conv_rows.append(x.shape[1])
        return conv_in(x)

    monkeypatch.setattr(stack, "conv_in", record_conv)
    full = decoder._decode_icl_first_chunk(codes, full_cache, prefix)
    baseline = mm_rows.copy()
    mm_rows.clear()
    tail = decoder._decode_icl_first_chunk(codes, tail_cache, prefix, suffix_only=True)
    assert len(baseline) == len(decoder.upsample) + len(rates)
    assert mm_rows == baseline
    assert projection_rows == [scale * total_frames for scale in (2, 2, 4, 4)] * 2
    assert conv_rows == [4 * total_frames, 4 * (history + frames)]
    assert full.shape[-1] == total_frames * decoder.total_upsample
    samples = frames * decoder.total_upsample
    expected = full[..., -samples:]
    scale = expected.abs().max()
    torch.testing.assert_close(tail / scale, expected / scale, rtol=1e-4, atol=1e-5)
    for key in ("ref_hidden", "ref_conv", "suffix_quantized", "suffix_conv", "prefix_hidden"):
        assert torch.equal(tail_cache[key], full_cache[key])


@pytest.mark.parametrize(("history", "frames"), [(0, 1), (12, 1), (12, 2), (12, 25)])
@torch.inference_mode()
def test_time_major_decodes_only_required_waveform_tail(history, frames, monkeypatch):
    decoder = _make_decoder()
    decoder.enable_time_major_conv()
    hidden = torch.randn(2, history + frames, decoder.config.latent_dim)
    stack = decoder._time_major_stack
    samples = frames * decoder.total_upsample
    mm_rows = _record_mm_rows(monkeypatch)
    expected = stack(hidden)[..., -samples:]
    baseline = mm_rows.copy()
    mm_rows.clear()
    rows = []
    first_convs = {residuals[0][1] for _, _, residuals in stack.blocks}
    conv_type = type(stack.conv_in)
    original = conv_type.__call__

    def record(self, x, *args, **kwargs):
        if self in first_convs:
            rows.append(x.shape[1])
        return original(self, x, *args, **kwargs)

    monkeypatch.setattr(conv_type, "__call__", record)
    actual = stack(hidden, output_samples=samples)
    assert mm_rows == baseline
    assert rows[-1] == min((history + frames) * decoder.total_upsample, samples + 6 * (1 + 3 + 9) + 6)
    if (history, frames) == (12, 1):
        assert rows == [133, 266, 747, 2004]
    scale = expected.abs().max()
    torch.testing.assert_close(actual / scale, expected / scale, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("prefix", [0, 7], ids=["xvector", "icl"])
@torch.inference_mode()
def test_time_major_decode_suffix_across_rolling_window(prefix):
    decoder = _make_decoder()
    decoder.enable_time_major_conv()
    window = decoder.config.sliding_window
    chunks = (25, 25, 25, 3)
    codes = torch.randint(0, 32, (1, 2, prefix + 1 + sum(chunks)))
    cache: dict = {"prefix_frames": prefix}
    start = prefix + 1
    decoder(codes[..., :start], caches=cache)
    for frames in chunks:
        end = start + frames
        actual = decoder.decode_suffix(codes[..., start:end], cache, prefix)
        retained = codes[..., max(prefix, start - window) : end]
        full_cache: dict = {"prefix_frames": prefix}
        full = decoder(torch.cat([codes[..., :prefix], retained], dim=-1), caches=full_cache)
        expected = full[..., -frames * decoder.total_upsample :]
        scale = expected.abs().max()
        torch.testing.assert_close(actual / scale, expected / scale, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(cache["suffix_quantized"], full_cache["suffix_quantized"][..., -window:])
        torch.testing.assert_close(cache["suffix_conv"], full_cache["suffix_conv"][:, -(window - 2) :])
        start = end

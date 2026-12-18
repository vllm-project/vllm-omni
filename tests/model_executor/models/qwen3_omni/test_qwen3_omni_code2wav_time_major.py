# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig

from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_code2wav import Qwen3OmniMoeCode2Wav

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def make_code2wav(monkeypatch, extra: dict, device: str = "cuda", platform: str = "cuda") -> Qwen3OmniMoeCode2Wav:
    """A small Code2Wav with the real upsample/decoder rates (1920 samples per frame)."""
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: platform == "cuda")
    monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: platform == "rocm")
    config = Qwen3OmniMoeCode2WavConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        decoder_dim=32,
        upsample_rates=[8, 5, 4, 3],
        upsampling_ratios=[2, 2],
    )
    torch.manual_seed(0)
    model = Qwen3OmniMoeCode2Wav(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(hf_config=config, stage_connector_config={"extra": extra}),
            device_config=SimpleNamespace(device=device),
        )
    ).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("alpha", "beta")):
                param.uniform_(-0.5, 0.5)
            elif name.endswith("gamma"):
                param.uniform_(0.5, 1.0)
    return model


def reference_waveform(model: Qwen3OmniMoeCode2Wav, hidden: torch.Tensor) -> torch.Tensor:
    stack, model._time_major_stack = model._time_major_stack, None
    try:
        return model._decode_waveform(hidden)
    finally:
        model._time_major_stack = stack


@pytest.mark.parametrize("frames", [1, 5])
@torch.inference_mode()
def test_time_major_stack_matches_reference_decoder(monkeypatch, frames):
    model = make_code2wav(monkeypatch, {"codec_fused_snake": True, "codec_time_major_conv": True})
    model.precompute_snake_caches()
    model.enable_time_major_conv()
    assert model._time_major_stack is not None
    hidden = torch.randn(2, frames, model.config.hidden_size)

    expected = reference_waveform(model, hidden)
    actual = model._decode_waveform(hidden)

    assert actual.shape == expected.shape == (2, 1, 1920 * frames - 555)
    torch.testing.assert_close(actual, expected, rtol=0, atol=2e-5)
    assert not any("time_major" in key for key in model.state_dict())


@torch.inference_mode()
def test_time_major_stack_is_opt_in(monkeypatch):
    model = make_code2wav(monkeypatch, {"codec_fused_snake": True})
    model.precompute_snake_caches()
    model.enable_time_major_conv()
    assert model._time_major_stack is None


def test_time_major_stack_stays_off_without_cuda_device(monkeypatch):
    model = make_code2wav(monkeypatch, {"codec_fused_snake": True, "codec_time_major_conv": True}, device="cpu")
    model.precompute_snake_caches()
    model.enable_time_major_conv()
    assert model._time_major_stack is None


@torch.inference_mode()
def test_time_major_stack_enabled_on_rocm(monkeypatch):
    model = make_code2wav(
        monkeypatch,
        {"codec_fused_snake": True, "codec_time_major_conv": True},
        platform="rocm",
    )
    model.precompute_snake_caches()
    model.enable_time_major_conv()
    assert model._time_major_stack is not None
    hidden = torch.randn(1, 2, model.config.hidden_size)
    torch.testing.assert_close(model._decode_waveform(hidden), reference_waveform(model, hidden), rtol=0, atol=2e-5)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"codec_fused_snake": True, "codec_time_major_conv": "yes"}, "must be a boolean"),
        ({"codec_time_major_conv": True}, "requires codec_fused_snake"),
    ],
)
def test_time_major_stack_validates_config(monkeypatch, extra, message):
    with pytest.raises(ValueError, match=message):
        make_code2wav(monkeypatch, extra)


def test_weight_reload_rebuilds_the_stack_after_the_snake_caches():
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration

    model = object.__new__(Qwen3OmniMoeForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.code2wav = MagicMock()
    model._code2wav_warmup_done = False

    model.process_weights_after_loading()

    calls = [name for name, _, _ in model.code2wav.method_calls]
    assert calls == [
        "release_cudagraph",
        "disable_time_major_conv",
        "precompute_snake_caches",
        "enable_time_major_conv",
    ]


@torch.inference_mode()
def test_weight_reload_clears_stale_stack_when_snake_precompute_fails(monkeypatch):
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration

    code2wav = make_code2wav(monkeypatch, {"codec_fused_snake": True, "codec_time_major_conv": True})
    model = object.__new__(Qwen3OmniMoeForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.code2wav = code2wav
    model._code2wav_warmup_done = False

    model.process_weights_after_loading()
    assert code2wav._time_major_stack is not None

    hidden = torch.randn(1, 2, code2wav.config.hidden_size)
    before = code2wav._decode_waveform(hidden)
    with torch.no_grad():
        code2wav.decoder[-1].conv.bias.add_(0.25)

    monkeypatch.setattr(code2wav, "precompute_snake_caches", MagicMock(side_effect=RuntimeError("boom")))
    model.process_weights_after_loading()

    assert code2wav._time_major_stack is None
    after = code2wav._decode_waveform(hidden)
    assert not torch.allclose(before, after)
    torch.testing.assert_close(after, reference_waveform(code2wav, hidden), rtol=0, atol=0)


def test_first_frame_decoder_builds_the_stack_after_loading():
    from vllm_omni.model_executor.models.qwen3_omni.first_frame_decoder import Qwen3OmniFirstFrameDecoder

    code2wav = MagicMock()
    code2wav.config.num_quantizers = 16
    code2wav.load_weights.return_value = set()
    decoder = Qwen3OmniFirstFrameDecoder(code2wav, sample_rate=24000)

    decoder.load_weights(iter(()))

    calls = [name for name, _, _ in code2wav.method_calls]
    assert calls == ["disable_time_major_conv", "load_weights", "precompute_snake_caches", "enable_time_major_conv"]


def test_first_frame_reload_clears_stale_stack_on_failure(monkeypatch):
    from vllm_omni.model_executor.models.qwen3_omni.first_frame_decoder import Qwen3OmniFirstFrameDecoder

    code2wav = make_code2wav(monkeypatch, {"codec_fused_snake": True, "codec_time_major_conv": True})
    code2wav.precompute_snake_caches()
    code2wav.enable_time_major_conv()
    assert code2wav._time_major_stack is not None

    decoder = Qwen3OmniFirstFrameDecoder(code2wav, sample_rate=24000)
    monkeypatch.setattr(code2wav, "load_weights", lambda _w: set())
    monkeypatch.setattr(code2wav, "precompute_snake_caches", MagicMock(side_effect=RuntimeError("boom")))

    with pytest.raises(RuntimeError, match="boom"):
        decoder.load_weights(iter(()))
    assert code2wav._time_major_stack is None

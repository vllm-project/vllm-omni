# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig

from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_code2wav import Qwen3OmniMoeCode2Wav

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def make_code2wav(monkeypatch, extra: dict, device: str = "cuda") -> Qwen3OmniMoeCode2Wav:
    """A small Code2Wav with the real upsample/decoder rates (1920 samples per frame)."""
    from vllm_omni.platforms import current_omni_platform

    # The fused blocks are CUDA opt-ins; construct them, then run wherever the test runs.
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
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
            # Non-trivial SnakeBeta and ConvNeXt scales so every term matters.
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

    # Each kernel-2s transposed conv trims kernel - stride on both sides: 555
    # samples short of 1920 per frame at the real rates.
    assert actual.shape == expected.shape == (2, 1, 1920 * frames - 555)
    torch.testing.assert_close(actual, expected, rtol=0, atol=2e-5)
    # The stack keeps weight copies outside the module tree.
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

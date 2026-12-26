# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for IndexTTS-2/2.5 20 ms raised-cosine tail fade."""

import math

import pytest
import torch
import torch.nn as nn

import vllm_omni.model_executor.models.indextts2.indextts2_s2mel_decoder as s2mel_decoder_mod
from vllm_omni.model_executor.models.indextts2.indextts2_s2mel_decoder import (
    IndexTTS2S2MelDecoder,
)
from vllm_omni.model_executor.models.indextts2.s2mel.modules.length_regulator import (
    InterpolateRegulator,
)
from vllm_omni.model_executor.models.indextts2.utils.maskgct.quantize import ResidualVQ
from vllm_omni.model_executor.stage_input_processors.indextts2 import (
    _build_s2mel_additional_information,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

HIDDEN = 16
GPT_DIM = 12
CODEBOOK = 32
DEFAULT_SR = 22050
EXPECTED_FADE_SAMPLES_22K = int(DEFAULT_SR * 20.0 / 1000.0)


class _StubConfig:
    def __init__(self, output_sample_rate: int = DEFAULT_SR) -> None:
        self.gpt = {"stop_mel_token": 8193}
        self.semantic_codec = {"codebook_size": CODEBOOK}
        self.vocoder = {"name": "stub-bigvgan"}
        self.s2mel_allow_tf32 = False
        self.s2mel_validate_code_range = False
        self.output_sample_rate = output_sample_rate


class _StubTransformer:
    def __init__(self) -> None:
        self.freqs_cis = torch.empty(1)
        self.max_batch_size = 8
        self.use_kv_cache = False
        self.layers: list[object] = []


class _StubEstimator:
    def __init__(self) -> None:
        self.transformer = _StubTransformer()
        self.style_as_token = False
        self.time_as_token = False


class _StubCfm:
    def __init__(self) -> None:
        self.in_channels = 80
        self.estimator = _StubEstimator()
        self.estimator_autocast_dtype: torch.dtype | None = None

    def inference(
        self,
        mu: torch.Tensor,
        x_lens: torch.Tensor,
        prompt: torch.Tensor,
        style: torch.Tensor,
        f0: torch.Tensor | None,
        n_timesteps: int,
        **_kwargs: object,
    ) -> torch.Tensor:
        return torch.zeros((mu.shape[0], self.in_channels, mu.shape[1]), device=mu.device, dtype=mu.dtype)


class _StubS2Mel:
    def __init__(self) -> None:
        self.gpt_layer = nn.Linear(GPT_DIM, HIDDEN)
        self.models: dict[str, object] = {
            "gpt_layer": nn.Sequential(self.gpt_layer),
            "length_regulator": InterpolateRegulator(
                channels=24,
                sampling_ratios=(1, 1),
                in_channels=HIDDEN,
                groups=1,
            ).eval(),
            "cfm": _StubCfm(),
        }

    def forward_gpt(self, latent: torch.Tensor) -> torch.Tensor:
        return self.gpt_layer(latent)


class _StubCodec:
    def __init__(self) -> None:
        self.quantizer = ResidualVQ(
            input_dim=HIDDEN,
            num_quantizers=1,
            codebook_size=CODEBOOK,
            codebook_dim=8,
            quantizer_dropout=0.0,
        ).eval()


def _truncated_peak_sine(num_samples: int, sample_rate: int = DEFAULT_SR, freq_hz: float = 220.0) -> torch.Tensor:
    """Synthesize a smooth sinusoid truncated right at its +0.5 peak."""
    idx = torch.arange(num_samples, dtype=torch.float32)
    return 0.5 * torch.cos(2.0 * math.pi * freq_hz * (idx - (num_samples - 1)) / sample_rate)


class _StubBigVGAN(nn.Module):
    def __init__(self, sample_rate: int = DEFAULT_SR) -> None:
        super().__init__()
        self.sample_rate = sample_rate

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        num_samples = max(1000, int(mel.shape[-1]) * 256)
        wav = _truncated_peak_sine(num_samples, sample_rate=self.sample_rate)
        return wav.to(device=mel.device, dtype=mel.dtype).unsqueeze(0).unsqueeze(0)


def _make_stub_decoder(*, use_gpt_latent: bool, output_sample_rate: int = DEFAULT_SR) -> IndexTTS2S2MelDecoder:
    decoder = object.__new__(IndexTTS2S2MelDecoder)
    nn.Module.__init__(decoder)
    decoder.model_path = "stub-model"
    decoder.use_gpt_latent = use_gpt_latent
    decoder.semantic_codec_type = "repcodec"
    decoder.config = _StubConfig(output_sample_rate=output_sample_rate)
    decoder.s2mel = _StubS2Mel()
    decoder.diffusion_steps = 1
    decoder.inference_cfg_rate = 0.0
    decoder.mel_code_to_frame_ratio = 2.0
    decoder.s2mel_cfm_batch_size = 2
    decoder.s2mel_dit_bf16 = False
    decoder.s2mel_vocoder_bf16 = False
    decoder.s2mel_vocoder_cuda_graph = False
    decoder.s2mel_vocoder_torch_compile = False
    decoder.s2mel_dit_cuda_graph = False
    decoder.s2mel_dit_torch_compile = False
    decoder._dit_runtime_configured = True
    decoder._resolved_vocoder_source = "stub-bigvgan"
    decoder._vocoder_graph = None
    decoder._compiled_vocoder = None
    return decoder


def _make_stage1_payload(length: int, seed: int, *, use_gpt_latent: bool, ref_len: int = 5) -> dict[str, object]:
    gen = torch.Generator().manual_seed(seed)
    mel_codes = torch.randint(0, CODEBOOK, (length,), generator=gen)
    latent = torch.randn(length, GPT_DIM, generator=gen) if use_gpt_latent else None
    meta = {
        "S_ref": torch.randn(1, ref_len, HIDDEN, generator=gen),
        "ref_mel": torch.randn(1, 80, ref_len, generator=gen),
        "style": torch.randn(1, 192, generator=gen),
    }
    return _build_s2mel_additional_information(
        mel_codes,
        latent,
        meta,
        use_gpt_latent=use_gpt_latent,
        context="test-tail-fade",
    )


def test_tail_fade_ms_constant() -> None:
    assert s2mel_decoder_mod.TAIL_FADE_MS == 20.0


def test_fade_out_tail_ramps_last_20ms_and_preserves_prefix() -> None:
    wav = _truncated_peak_sine(2230, sample_rate=DEFAULT_SR)
    original = wav.clone()

    faded = s2mel_decoder_mod.fade_out_tail(wav, DEFAULT_SR)

    assert faded is not wav
    assert torch.equal(wav, original)
    assert faded.shape == wav.shape
    assert torch.equal(faded[:-EXPECTED_FADE_SAMPLES_22K], wav[:-EXPECTED_FADE_SAMPLES_22K])
    assert abs(float(faded[-1])) < 1e-6

    ones = torch.ones(2230, dtype=torch.float32)
    envelope = s2mel_decoder_mod.fade_out_tail(ones, DEFAULT_SR)
    tail = envelope[-EXPECTED_FADE_SAMPLES_22K:]
    quarter = EXPECTED_FADE_SAMPLES_22K // 4
    assert torch.isclose(tail[0], torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(tail[quarter], torch.tensor(0.8535534), atol=1e-5)
    assert torch.isclose(tail[EXPECTED_FADE_SAMPLES_22K // 2], torch.tensor(0.5), atol=1e-5)
    assert torch.isclose(tail[3 * quarter], torch.tensor(0.1464466), atol=1e-5)
    assert torch.isclose(tail[-1], torch.tensor(0.0), atol=1e-6)
    assert torch.all(tail.diff() <= 1e-6)


def test_fade_out_tail_preserves_trailing_digital_silence() -> None:
    wav = torch.cat([_truncated_peak_sine(3500), torch.zeros(500, dtype=torch.float32)])
    faded = s2mel_decoder_mod.fade_out_tail(wav, DEFAULT_SR)
    assert torch.equal(faded, wav)


def test_fade_out_tail_handles_short_and_degenerate_inputs() -> None:
    short = torch.ones(100, dtype=torch.float32)
    faded_short = s2mel_decoder_mod.fade_out_tail(short, DEFAULT_SR)
    assert torch.isclose(faded_short[0], torch.tensor(1.0), atol=1e-6)
    assert abs(float(faded_short[-1])) < 1e-6

    for degenerate in (
        torch.empty(0, dtype=torch.float32),
        torch.tensor([0.5], dtype=torch.float32),
        torch.tensor(0.5, dtype=torch.float32),
    ):
        assert torch.equal(s2mel_decoder_mod.fade_out_tail(degenerate, DEFAULT_SR), degenerate)

    wav = _truncated_peak_sine(1000)
    assert torch.equal(s2mel_decoder_mod.fade_out_tail(wav, DEFAULT_SR, fade_ms=0.0), wav)
    assert torch.equal(s2mel_decoder_mod.fade_out_tail(wav, 0), wav)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int16],
)
def test_fade_out_tail_preserves_dtype(dtype: torch.dtype) -> None:
    wav = torch.full((1000,), 10000 if dtype == torch.int16 else 0.5, dtype=dtype)
    faded = s2mel_decoder_mod.fade_out_tail(wav, DEFAULT_SR)

    assert faded.dtype == dtype
    assert torch.equal(faded[:-EXPECTED_FADE_SAMPLES_22K], wav[:-EXPECTED_FADE_SAMPLES_22K])
    assert faded[-1].item() == 0


def test_fade_out_tail_supports_batched_2d_tensor() -> None:
    wav = torch.ones((2, 2000), dtype=torch.float32)
    faded = s2mel_decoder_mod.fade_out_tail(wav, DEFAULT_SR)

    assert faded.shape == wav.shape
    assert torch.equal(faded[:, :-EXPECTED_FADE_SAMPLES_22K], wav[:, :-EXPECTED_FADE_SAMPLES_22K])
    assert torch.all(faded[:, -1].abs() < 1e-6)


@pytest.mark.parametrize("use_gpt_latent", [True, False])
def test_s2mel_forward_applies_20ms_tail_fade_single_request(
    monkeypatch: pytest.MonkeyPatch,
    use_gpt_latent: bool,
) -> None:
    torch.manual_seed(0)
    codec = _StubCodec()
    vocoder = _StubBigVGAN()
    monkeypatch.setattr(s2mel_decoder_mod, "load_semantic_codec", lambda *_args, **_kwargs: codec)
    monkeypatch.setattr(s2mel_decoder_mod, "_load_bigvgan", lambda *_args, **_kwargs: vocoder)

    decoder = _make_stub_decoder(use_gpt_latent=use_gpt_latent)
    payload = _make_stage1_payload(6, seed=1, use_gpt_latent=use_gpt_latent)

    out = decoder.forward(torch.tensor([0]), model_intermediate_buffer=[payload])

    wav = out.multimodal_outputs["audio"]
    assert isinstance(wav, torch.Tensor)
    assert wav.ndim == 1
    assert wav.numel() > EXPECTED_FADE_SAMPLES_22K
    assert int(out.multimodal_outputs["sr"].item()) == DEFAULT_SR

    expected_raw = _truncated_peak_sine(wav.numel())
    assert abs(float(expected_raw[-1])) > 0.45
    assert abs(float(wav[-1])) < 1e-5
    assert torch.equal(wav[:-EXPECTED_FADE_SAMPLES_22K], expected_raw[:-EXPECTED_FADE_SAMPLES_22K])


def test_s2mel_forward_applies_20ms_tail_fade_batched_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    codec = _StubCodec()
    vocoder = _StubBigVGAN()
    monkeypatch.setattr(s2mel_decoder_mod, "load_semantic_codec", lambda *_args, **_kwargs: codec)
    monkeypatch.setattr(s2mel_decoder_mod, "_load_bigvgan", lambda *_args, **_kwargs: vocoder)

    decoder = _make_stub_decoder(use_gpt_latent=True)
    payload_short = _make_stage1_payload(5, seed=2, use_gpt_latent=True)
    payload_long = _make_stage1_payload(8, seed=3, use_gpt_latent=True)

    out = decoder.forward(torch.tensor([0, 0]), model_intermediate_buffer=[payload_short, payload_long])

    wavs = out.multimodal_outputs["audio"]
    assert isinstance(wavs, list)
    assert len(wavs) == 2
    assert int(out.multimodal_outputs["sr"].item()) == DEFAULT_SR
    assert wavs[0].numel() < wavs[1].numel()

    for wav in wavs:
        expected_raw = _truncated_peak_sine(wav.numel())
        assert abs(float(wav[-1])) < 1e-5
        assert torch.equal(wav[:-EXPECTED_FADE_SAMPLES_22K], expected_raw[:-EXPECTED_FADE_SAMPLES_22K])


def test_s2mel_forward_uses_configured_output_sample_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    custom_sr = 16000
    expected_fade_samples = int(custom_sr * 20.0 / 1000.0)
    codec = _StubCodec()
    vocoder = _StubBigVGAN(sample_rate=custom_sr)
    monkeypatch.setattr(s2mel_decoder_mod, "load_semantic_codec", lambda *_args, **_kwargs: codec)
    monkeypatch.setattr(s2mel_decoder_mod, "_load_bigvgan", lambda *_args, **_kwargs: vocoder)

    decoder = _make_stub_decoder(use_gpt_latent=False, output_sample_rate=custom_sr)
    payload = _make_stage1_payload(6, seed=4, use_gpt_latent=False)

    out = decoder.forward(torch.tensor([0]), model_intermediate_buffer=[payload])

    wav = out.multimodal_outputs["audio"]
    assert isinstance(wav, torch.Tensor)
    assert int(out.multimodal_outputs["sr"].item()) == custom_sr
    expected_raw = _truncated_peak_sine(wav.numel(), sample_rate=custom_sr)
    assert abs(float(wav[-1])) < 1e-5
    assert torch.equal(wav[:-expected_fade_samples], expected_raw[:-expected_fade_samples])
    assert abs(float(wav[-expected_fade_samples // 2])) < abs(float(expected_raw[-expected_fade_samples // 2]))
    assert torch.equal(wav, s2mel_decoder_mod.fade_out_tail(expected_raw, custom_sr))

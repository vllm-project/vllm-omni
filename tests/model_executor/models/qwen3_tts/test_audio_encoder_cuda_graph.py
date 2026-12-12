# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for shared bucketed voice-clone audio encoder helpers and CUDA Graph runners."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from transformers import MimiConfig

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.common.audio_encoder_cuda_graph import (
    MEL_HOP,
    MEL_N_FFT,
    MEL_REFLECT_PAD,
    ECAPASpeakerEncoderCudaGraphRunner,
    JointMimiECAPACudaGraphRunner,
    build_dft_conv_weight,
    ecapa_conv_pads,
    encode_ecapa_bucketed,
    exact_length_mimi,
    gpu_log_mel_from_static_wav,
)
from vllm_omni.model_executor.models.common.ecapa_tdnn import ECAPATimeDelayNet
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    NORMALIZED_REF_AUDIO_KEY,
    PRECOMPUTED_REF_CODE_KEY,
    PRECOMPUTED_SPEAKER_EMBED_KEY,
    Qwen3TTSPromptEmbedsBuilder,
    mel_spectrogram,
)
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Encoder,
)
from vllm_omni.utils.audio import mel_filter_bank

pytestmark = [pytest.mark.core_model]
_require_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA",
)


@dataclass
class _TinyECAPAConfig:
    mel_dim: int = 32
    enc_dim: int = 16
    enc_channels: tuple[int, ...] = (16, 16, 16, 32)
    enc_kernel_sizes: tuple[int, ...] = (5, 3, 3, 1)
    enc_dilations: tuple[int, ...] = (1, 2, 3, 1)
    enc_attention_channels: int = 8
    enc_res2net_scale: int = 4
    enc_se_channels: int = 8


def _make_tiny_mimi_encoder(
    *,
    use_causal_conv: bool = True,
    pad_mode: str = "constant",
) -> tuple[Qwen3TTSTokenizerV2Encoder, int]:
    config = MimiConfig(
        hidden_size=16,
        num_filters=4,
        num_residual_layers=1,
        upsampling_ratios=[2, 2],
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=32,
        codebook_size=16,
        codebook_dim=16,
        vector_quantization_hidden_dimension=16,
        num_quantizers=4,
        num_semantic_quantizers=1,
        upsample_groups=1,
        use_streaming=False,
        use_causal_conv=use_causal_conv,
        pad_mode=pad_mode,
    )
    encoder = Qwen3TTSTokenizerV2Encoder(config).eval()
    hop = 4 * 2  # upsampling_ratios [2, 2] * downsample stride 2
    return encoder, hop


@pytest.mark.cpu
@pytest.mark.usefixtures("single_threaded_cpu")
@pytest.mark.parametrize("clip_samples", [10240, 13579, 19200])
@torch.inference_mode()
def test_gpu_conv1d_stft_mel_matches_reference_inside_larger_bucket(clip_samples: int):
    torch.manual_seed(0)
    bucket_samples = 24576  # 96 mel frames
    wav = torch.randn(clip_samples, dtype=torch.float32)
    static_wav = torch.randn(bucket_samples, dtype=torch.float32) * 5.0  # noisy tail must be ignored
    static_wav[:clip_samples].copy_(wav)

    dft_w = build_dft_conv_weight(MEL_N_FFT, torch.device("cpu"))
    mel_basis = mel_filter_bank(sr=24000, n_fft=MEL_N_FFT, n_mels=32, fmin=0, fmax=12000).float()

    mel_frames = clip_samples // MEL_HOP
    actual = gpu_log_mel_from_static_wav(
        static_wav,
        torch.tensor(clip_samples, dtype=torch.long),
        dft_w,
        mel_basis,
    )[:, :, :mel_frames]
    expected = mel_spectrogram(
        wav.unsqueeze(0),
        n_fft=MEL_N_FFT,
        num_mels=32,
        sampling_rate=24000,
        hop_size=MEL_HOP,
        win_size=MEL_N_FFT,
        fmin=0,
        fmax=12000,
        mel_basis=mel_basis,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-4)


@pytest.mark.cpu
@pytest.mark.usefixtures("single_threaded_cpu")
@pytest.mark.parametrize("clip_samples", [10240, 15111, 23040])
@torch.inference_mode()
def test_encode_ecapa_bucketed_matches_eager_ecapa(clip_samples: int):
    torch.manual_seed(42)
    cfg = _TinyECAPAConfig()
    encoder = ECAPATimeDelayNet(cfg).eval()
    dft_w = build_dft_conv_weight(MEL_N_FFT, torch.device("cpu"))
    mel_basis = mel_filter_bank(sr=24000, n_fft=MEL_N_FFT, n_mels=cfg.mel_dim, fmin=0, fmax=12000).float()
    pads = ecapa_conv_pads(encoder)

    bucket_samples = 24576
    wav = torch.randn(clip_samples, dtype=torch.float32)
    static_wav = torch.randn(bucket_samples, dtype=torch.float32) * 3.0
    static_wav[:clip_samples].copy_(wav)

    mel_frames = clip_samples // MEL_HOP
    actual = encode_ecapa_bucketed(
        encoder,
        static_wav,
        torch.tensor(clip_samples, dtype=torch.long),
        torch.tensor([mel_frames], dtype=torch.long),
        dft_weight=dft_w,
        mel_basis=mel_basis,
        ecapa_pads=pads,
        spk_dtype=torch.float32,
    )
    mels = mel_spectrogram(
        wav.unsqueeze(0),
        n_fft=MEL_N_FFT,
        num_mels=cfg.mel_dim,
        sampling_rate=24000,
        hop_size=MEL_HOP,
        win_size=MEL_N_FFT,
        fmin=0,
        fmax=12000,
        mel_basis=mel_basis,
    ).transpose(1, 2)
    expected = encoder(mels)[0]
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=5e-4)


@pytest.mark.cpu
@pytest.mark.usefixtures("single_threaded_cpu")
@pytest.mark.parametrize("pad_mode", ["constant", "replicate"])
@torch.inference_mode()
def test_exact_length_mimi_matches_unpadded_encode(pad_mode: str):
    torch.manual_seed(7)
    encoder, hop = _make_tiny_mimi_encoder(use_causal_conv=True, pad_mode=pad_mode)
    clip_samples = 5 * hop + 3
    bucket_samples = 16 * hop
    wav = torch.randn(1, 1, clip_samples)
    padded = torch.randn(1, 1, bucket_samples) * 4.0
    padded[:, :, :clip_samples].copy_(wav)

    expected = encoder.encode(input_values=wav, num_quantizers=4, return_dict=True).audio_codes
    valid_frames = expected.shape[-1]

    clip_buf = torch.tensor(clip_samples, dtype=torch.long)
    with exact_length_mimi(encoder, clip_buf):
        actual = encoder.encode(input_values=padded, num_quantizers=4, return_dict=True).audio_codes[
            :, :, :valid_frames
        ]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.cpu
@pytest.mark.usefixtures("single_threaded_cpu")
def test_exact_length_mimi_rejects_non_causal_conv():
    encoder, _hop = _make_tiny_mimi_encoder(use_causal_conv=False)
    with pytest.raises(ValueError, match="causal"), exact_length_mimi(encoder, torch.tensor(16, dtype=torch.long)):
        pass


@pytest.mark.cpu
@pytest.mark.usefixtures("single_threaded_cpu")
def test_exact_length_mimi_rejects_unsupported_pad_mode():
    encoder, _hop = _make_tiny_mimi_encoder(use_causal_conv=True, pad_mode="reflect")
    with pytest.raises(ValueError, match="pad_mode"), exact_length_mimi(encoder, torch.tensor(16, dtype=torch.long)):
        pass


@pytest.mark.cpu
@pytest.mark.usefixtures("single_threaded_cpu")
def test_bucket_selection_handles_boundaries_short_wav_and_overflow():
    cfg = _TinyECAPAConfig(enc_kernel_sizes=(1, 1, 1, 1), enc_dilations=(1, 1, 1, 1))
    encoder = ECAPATimeDelayNet(cfg).eval()
    runner = ECAPASpeakerEncoderCudaGraphRunner(encoder, sample_rate=24000, codec_hop=1920, bucket_frames=(32, 64))
    # Simulate populated graphs without needing CUDA hardware.
    runner._speaker_graphs = {32: None, 64: None}  # type: ignore[dict-item]

    assert runner._select_bucket(0) is None
    assert runner._select_bucket(MEL_REFLECT_PAD) is None  # too short for STFT reflect padding
    assert not runner.can_encode(MEL_REFLECT_PAD)
    assert runner.can_encode(MEL_REFLECT_PAD + 1)
    assert runner._select_bucket(32 * 1920) == (32, 32, (32 * 1920) // MEL_HOP)
    assert runner._select_bucket(32 * 1920 + 1) == (64, 33, (32 * 1920 + 1) // MEL_HOP)
    assert runner._select_bucket(64 * 1920 + 1) is None  # exceeds max bucket -> eager fallback


@pytest.mark.cpu
@pytest.mark.usefixtures("single_threaded_cpu")
def test_rocm_skips_cuda_graph_capture(monkeypatch):
    from vllm_omni.platforms import current_omni_platform

    cfg = _TinyECAPAConfig()
    spk = ECAPATimeDelayNet(cfg).eval()
    mimi, hop = _make_tiny_mimi_encoder(use_causal_conv=True)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: pytest.fail("must not capture on non-CUDA"))

    spk_runner = ECAPASpeakerEncoderCudaGraphRunner(spk, bucket_frames=(4,))
    spk_runner.device = torch.device("cuda")
    spk_runner.capture()
    assert not spk_runner.enabled

    joint_runner = JointMimiECAPACudaGraphRunner(mimi, spk, codec_hop=hop, num_quantizers=4, bucket_frames=(4,))
    joint_runner.device = torch.device("cuda")
    joint_runner.capture()
    assert not joint_runner.enabled


@pytest.mark.cpu
@pytest.mark.usefixtures("single_threaded_cpu")
def test_prompt_builder_batch_dedup_and_single_long_audio_fallback():
    builder = Qwen3TTSPromptEmbedsBuilder.__new__(Qwen3TTSPromptEmbedsBuilder)
    builder._embedding_dtype = torch.float32
    builder._ref_audio_artifact_cache = OrderedDict()
    builder._ref_audio_artifact_cache_max_entries = 16
    builder._resampler_cache = OrderedDict()
    builder._resampler_cache_max = 8
    builder._projected_text_table = None
    builder._batched_text_embeds = {}

    resample_calls = 0

    class _FakeResampler:
        def resample(self, wav: np.ndarray, orig_sr: int) -> np.ndarray:
            nonlocal resample_calls
            resample_calls += 1
            return np.zeros(wav.size * 2, dtype=np.float32)

    builder._get_resampler = lambda orig_sr, target_sr: _FakeResampler()  # type: ignore[method-assign]
    builder.normalize_ref_audio = lambda raw: raw  # type: ignore[method-assign]
    builder.get_text_tokenizer = lambda: None  # type: ignore[method-assign]
    builder._project_texts_batch = lambda req_infos: {}  # type: ignore[method-assign]

    encode_calls = 0

    class _FakeRunner:
        enabled = True
        sample_rate = 24000

        def can_encode(self, samples: int) -> bool:
            return samples <= 1000

        def encode_joint(self, wav_24k: np.ndarray):
            nonlocal encode_calls
            encode_calls += 1
            return torch.ones((4, 16), dtype=torch.long), torch.ones((8,), dtype=torch.float32)

    builder._ref_encoder_runner = _FakeRunner()

    # Two requests sharing the same cold ref_audio must only invoke encode_joint once.
    shared_wav = np.linspace(-0.5, 0.5, 400, dtype=np.float32)
    req_a: dict[str, Any] = {"task_type": ["Base"], "ref_audio": [(shared_wav, 24000)], "x_vector_only_mode": [False]}
    req_b: dict[str, Any] = {
        "task_type": ["Base"],
        "ref_audio": [(shared_wav.copy(), 24000)],
        "x_vector_only_mode": [False],
    }
    # Single >bucket clip at 12 kHz must resample once and store NORMALIZED_REF_AUDIO_KEY at 24 kHz.
    long_wav = np.linspace(-0.2, 0.2, 600, dtype=np.float32)  # resamples to 1200 > 1000
    req_long: dict[str, Any] = {"task_type": ["Base"], "ref_audio": [(long_wav, 12000)], "x_vector_only_mode": [False]}

    builder.preprocess_infos_batch(req_infos=[req_a, req_b, req_long], device=torch.device("cpu"))

    assert encode_calls == 1
    assert req_a["codes"][PRECOMPUTED_REF_CODE_KEY].shape == (4, 16)
    assert req_b["codes"][PRECOMPUTED_REF_CODE_KEY].shape == (4, 16)
    assert PRECOMPUTED_SPEAKER_EMBED_KEY in req_a and PRECOMPUTED_SPEAKER_EMBED_KEY in req_b
    assert resample_calls == 1
    assert req_long[NORMALIZED_REF_AUDIO_KEY][1] == 24000
    assert req_long[NORMALIZED_REF_AUDIO_KEY][0].size == 1200
    assert not builder._ref_encoder_runner.can_encode(req_long[NORMALIZED_REF_AUDIO_KEY][0].size)


@pytest.mark.cpu
@pytest.mark.usefixtures("single_threaded_cpu")
def test_prompt_builder_pops_precomputed_speaker_even_with_explicit_prompt():
    # Verify that PRECOMPUTED_SPEAKER_EMBED_KEY is unconditionally popped from info_dict
    # even when voice_clone_prompt supplies an explicit ref_spk_embedding.
    talker_config = SimpleNamespace(
        hidden_size=4,
        num_code_groups=2,
        codec_nothink_id=0,
        codec_think_bos_id=1,
        codec_think_eos_id=2,
        codec_pad_id=3,
        codec_bos_id=4,
        codec_eos_token_id=5,
        codec_think_id=6,
        codec_language_id={},
        spk_id={},
        spk_is_dialect={},
    )
    config = SimpleNamespace(
        tts_pad_token_id=0,
        tts_bos_token_id=1,
        tts_eos_token_id=2,
        speaker_encoder_config=SimpleNamespace(sample_rate=24000),
    )
    builder = Qwen3TTSPromptEmbedsBuilder(
        config=config,  # type: ignore[arg-type]
        talker_config=talker_config,  # type: ignore[arg-type]
        model_path="unused",
        text_embedding=torch.nn.Embedding(32, 4),
        text_projection=lambda x: x,
        codec_embed=lambda ids: torch.zeros((*ids.shape, 4), dtype=torch.float32),
        residual_code_embeddings=lambda: [lambda ids: torch.zeros((*ids.shape, 4), dtype=torch.float32)],
        speaker_encoder=torch.nn.Identity(),
        tts_pad_embed=torch.zeros((1, 4), dtype=torch.float32),
        encode_ref_audio_batch=lambda wavs, sr, *, device: [],
        ref_audio_artifact_cache_max_entries=0,
    )

    class _FakeTokenizer:
        def __call__(self, *_args, **_kwargs):
            return {"input_ids": torch.arange(10, dtype=torch.long).reshape(1, -1)}

    builder._text_tokenizer = _FakeTokenizer()

    explicit_spk = torch.full((4,), 7.0, dtype=torch.float32)
    leaked_spk = torch.full((4,), 99.0, dtype=torch.float32)
    info_dict: dict[str, Any] = {
        "task_type": ["Base"],
        "x_vector_only_mode": [True],
        "voice_clone_prompt": [{"ref_spk_embedding": explicit_spk, "icl_mode": False}],
        PRECOMPUTED_SPEAKER_EMBED_KEY: leaked_spk,
        "text": ["hi"],
        "language": ["Auto"],
        "non_streaming_mode": [False],
        "_qwen3_tts_text_ids": torch.arange(10, dtype=torch.long),
    }

    builder.build_prompt_embeds(task_type="Base", info_dict=info_dict)
    assert PRECOMPUTED_SPEAKER_EMBED_KEY not in info_dict


@_require_cuda
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_joint_mimi_ecapa_cuda_graph_capture_and_replay():
    torch.manual_seed(11)
    device = torch.device("cuda")
    cfg = _TinyECAPAConfig()
    spk = ECAPATimeDelayNet(cfg).to(device=device, dtype=torch.float32).eval()
    mimi, hop = _make_tiny_mimi_encoder(use_causal_conv=True)
    mimi = mimi.to(device=device, dtype=torch.float32).eval()

    # Use codec_hop = 256 (multiple of MEL_HOP=256 and mimi hop=8) so both encoders align cleanly.
    # Tiny Mimi hop is 8, so 6400 samples = 800 mimi frames and 25 mel frames.
    bucket_frames = (1024, 1536)
    runner = JointMimiECAPACudaGraphRunner(
        mimi,
        spk,
        sample_rate=24000,
        codec_hop=hop,
        num_quantizers=4,
        bucket_frames=bucket_frames,
    )
    runner.capture()
    assert runner.enabled

    wav_a = np.random.default_rng(1).standard_normal(700 * hop + 3).astype(np.float32)
    wav_b = np.random.default_rng(2).standard_normal(1200 * hop + 5).astype(np.float32)

    out_a = runner.encode_joint(wav_a)
    assert out_a is not None
    codes_a, spk_a = out_a
    codes_a_snapshot = codes_a.clone()
    spk_a_snapshot = spk_a.clone()

    # Replay a second waveform to prove earlier outputs do not alias static graph buffers.
    out_b = runner.encode_joint(wav_b)
    assert out_b is not None
    codes_b, spk_b = out_b
    assert torch.equal(codes_a, codes_a_snapshot)
    assert torch.equal(spk_a, spk_a_snapshot)

    # Compare joint outputs against eager Mimi + ECAPA.
    wav_a_t = torch.from_numpy(wav_a).to(device=device, dtype=torch.float32)
    expected_codes_a = (
        mimi.encode(input_values=wav_a_t.view(1, 1, -1), num_quantizers=4, return_dict=True)
        .audio_codes[0, :4]
        .transpose(0, 1)
        .to(torch.long)
    )
    torch.testing.assert_close(codes_a, expected_codes_a, rtol=0, atol=0)

    mel_basis = mel_filter_bank(sr=24000, n_fft=MEL_N_FFT, n_mels=cfg.mel_dim, fmin=0, fmax=12000).to(
        device=device, dtype=torch.float32
    )
    mels_a = mel_spectrogram(
        wav_a_t.unsqueeze(0),
        n_fft=MEL_N_FFT,
        num_mels=cfg.mel_dim,
        sampling_rate=24000,
        hop_size=MEL_HOP,
        win_size=MEL_N_FFT,
        fmin=0,
        fmax=12000,
        mel_basis=mel_basis,
    ).transpose(1, 2)
    expected_spk_a = spk(mels_a)[0]
    torch.testing.assert_close(spk_a, expected_spk_a, rtol=1e-3, atol=1e-3)

    # Standalone x-vector replay shares the same pool and matches eager.
    spk_only_b = runner.encode_speaker(wav_b)
    assert spk_only_b is not None
    torch.testing.assert_close(spk_only_b, spk_b, rtol=1e-4, atol=1e-4)

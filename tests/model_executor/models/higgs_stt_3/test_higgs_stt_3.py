# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for Higgs STT 3 (``bosonai/higgs-audio-v3-stt``) integration."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.model_executor.models.higgs_stt_3.higgs_stt_3 import (
    HiggsAudioEncoder,
    HiggsAudioFeatureProjector,
    build_asr_prompt,
    get_audio_output_length,
    remap_higgs_stt_3_weight_name,
)
from vllm_omni.model_executor.models.higgs_stt_3.pipeline import HIGGS_STT_3_ASR_PIPELINE
from vllm_omni.transformers_utils.configs.higgs_stt_3 import (
    HiggsAudio3Config,
    HiggsAudioEncoderConfig,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_higgs_audio_3_config_defaults_and_subconfigs():
    cfg = HiggsAudio3Config(
        text_config={"model_type": "qwen3", "hidden_size": 2048, "num_hidden_layers": 28},
        audio_encoder_config={"num_mel_bins": 128, "d_model": 1280, "encoder_layers": 32},
    )
    assert cfg.model_type == "higgs_audio_3"
    assert cfg.audio_encoder_config.model_type == "higgs_audio_encoder"
    assert cfg.audio_in_token_idx == 151672
    assert cfg.projector_type == "mlp"
    assert cfg.projector_temporal_downsample == 2
    assert cfg.hidden_size == 2048


@pytest.mark.parametrize(
    ("mel_len", "stride", "expected"),
    [
        (400, 2, 50),  # 4s audio -> 200 post-conv -> 100 post-pool -> 50 tokens (12.5 Hz)
        (3000, 2, 375),  # 30s audio -> 1500 post-conv -> 750 post-pool -> 375 tokens
        (400, 1, 100),  # stride=1 -> 25 Hz
        (400, 4, 25),  # stride=4 -> 6.25 Hz
    ],
)
def test_get_audio_output_length_matches_encoder_and_projector(mel_len: int, stride: int, expected: int):
    assert get_audio_output_length(mel_len, projector_type="mlp", projector_temporal_downsample=stride) == expected


def test_encoder_and_projector_output_shapes_match_formula():
    enc_cfg = HiggsAudioEncoderConfig(
        num_mel_bins=16,
        d_model=32,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=64,
        max_source_positions=256,
    )
    cfg = HiggsAudio3Config(
        text_config={"model_type": "qwen3", "hidden_size": 48, "num_hidden_layers": 2},
        audio_encoder_config=enc_cfg,
        projector_type="mlp",
        projector_temporal_downsample=2,
    )
    encoder = HiggsAudioEncoder(enc_cfg)
    projector = HiggsAudioFeatureProjector(cfg)

    mel_len = 80
    x = torch.randn(2, 16, mel_len)
    enc_out = encoder(x)
    proj_out = projector(enc_out)

    expected_len = get_audio_output_length(mel_len, projector_type="mlp", projector_temporal_downsample=2)
    assert proj_out.shape == (2, expected_len, 48)


def test_weight_name_remapping_covers_all_checkpoint_prefixes():
    assert remap_higgs_stt_3_weight_name("audio_codebook_embeddings.weight") is None
    assert remap_higgs_stt_3_weight_name("audio_decoder_proj.audio_lm_head.weight") is None
    assert remap_higgs_stt_3_weight_name("audio_decoder_proj.text_lm_head.weight") == "language_model.lm_head.weight"
    assert remap_higgs_stt_3_weight_name("embed_tokens.weight") == "language_model.model.embed_tokens.weight"
    assert (
        remap_higgs_stt_3_weight_name("layers.0.self_attn.q_proj.weight")
        == "language_model.model.layers.0.self_attn.q_proj.weight"
    )
    assert remap_higgs_stt_3_weight_name("norm.weight") == "language_model.model.norm.weight"
    assert remap_higgs_stt_3_weight_name("audio_tower.conv1.weight") == "audio_tower.conv1.weight"
    assert remap_higgs_stt_3_weight_name("audio_encoder_proj.temporal.weight") == "audio_encoder_proj.temporal.weight"


def test_build_asr_prompt_and_pipeline_registration():
    p_default = build_asr_prompt()
    assert "<|audio_bos|><|AUDIO|><|audio_eos|>" in p_default
    assert p_default.endswith("<think>\n\n</think>\n\n")

    p_lang = build_asr_prompt(language="Spanish", enable_thinking=True)
    assert "Spanish" in p_lang
    assert not p_lang.endswith("<think>\n\n</think>\n\n")

    assert HIGGS_STT_3_ASR_PIPELINE.model_type == "higgs_audio_3"
    assert HIGGS_STT_3_ASR_PIPELINE.model_arch == "HiggsAudio3Model"
    assert len(HIGGS_STT_3_ASR_PIPELINE.stages) == 1
    assert HIGGS_STT_3_ASR_PIPELINE.stages[0].requires_multimodal_data is True


def test_split_audio_chunks_respects_4s_boundary():
    import numpy as np

    from vllm_omni.model_executor.models.higgs_stt_3.higgs_stt_3 import split_audio_chunks

    short = np.zeros(32000, dtype=np.float32)  # 2.0s
    assert len(split_audio_chunks(short, sampling_rate=16000, chunk_size_seconds=4.0)) == 1

    long_audio = np.zeros(16000 * 10, dtype=np.float32)  # 10.0s -> 4s + 4s + 2s
    chunks = split_audio_chunks(long_audio, sampling_rate=16000, chunk_size_seconds=4.0)
    assert [len(c) for c in chunks] == [64000, 64000, 32000]


def test_processor_framing_independent_of_other_cache_misses():
    """15,681-sample clip must yield identical mel frames/tokens whether batched with 16,000 or alone."""
    import numpy as np
    from transformers import WhisperFeatureExtractor

    from vllm_omni.model_executor.models.higgs_stt_3.higgs_stt_3 import (
        HiggsAudio3Model,
        HiggsSTT3MultiModalProcessor,
    )

    cfg = HiggsAudio3Config(
        text_config={"model_type": "qwen3", "hidden_size": 2048, "num_hidden_layers": 2},
        audio_encoder_config={"num_mel_bins": 128, "d_model": 1280, "encoder_layers": 2},
    )
    fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, chunk_length=30, n_fft=400)

    class _FakeTokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}

    class _FakeInfo:
        def get_hf_config(self):
            return cfg

        def get_feature_extractor(self):
            return fe

        def get_tokenizer(self):
            return _FakeTokenizer()

    proc = object.__new__(HiggsSTT3MultiModalProcessor)
    proc.info = _FakeInfo()

    rng = np.random.default_rng(0)
    clip_a = rng.standard_normal(15681).astype(np.float32)
    clip_b = rng.standard_normal(16000).astype(np.float32)

    # Cache state 1: both clip_a and clip_b miss the MM cache together.
    both_miss = proc._call_hf_processor("<|AUDIO|><|AUDIO|>", {"audios": [clip_a, clip_b]}, {}, {})
    # Cache state 2: clip_b hits cache; only clip_a misses.
    only_a_miss = proc._call_hf_processor("<|AUDIO|>", {"audios": [clip_a]}, {}, {})

    assert int(both_miss["feature_attention_mask"][0].sum().item()) == 98
    assert int(only_a_miss["feature_attention_mask"][0].sum().item()) == 98
    assert int(both_miss["audio_num_tokens"][0].item()) == 12
    assert int(only_a_miss["audio_num_tokens"][0].item()) == 12
    assert int(both_miss["feature_attention_mask"][1].sum().item()) == 100
    assert int(both_miss["audio_num_tokens"][1].item()) == 13
    assert torch.allclose(both_miss["input_features"][0, :, :98], only_a_miss["input_features"][0, :, :98])

    # Mixed-length cached + uncached batch in _parse_audio_kwargs must pad cleanly.
    dummy_model = object.__new__(HiggsAudio3Model)
    feats, mask, n_chunks = dummy_model._parse_audio_kwargs(
        input_features=[only_a_miss["input_features"], both_miss["input_features"][1:2]],
        feature_attention_mask=[only_a_miss["feature_attention_mask"], both_miss["feature_attention_mask"][1:2]],
        audio_num_chunks=[torch.tensor([1]), torch.tensor([1])],
    )
    assert feats.shape == (2, 128, 100)
    assert mask.sum(dim=-1).tolist() == [98, 100]
    assert n_chunks.tolist() == [1, 1]


def test_mm_max_tokens_and_dummy_inputs_reflect_supported_duration():
    """Declared max audio tokens and dummy audio length must cover long clips (e.g., 360 s = 4,500 tokens)."""
    from transformers import WhisperFeatureExtractor

    from vllm_omni.model_executor.models.higgs_stt_3.higgs_stt_3 import (
        HiggsSTT3DummyInputsBuilder,
        HiggsSTT3ProcessingInfo,
        max_audio_samples_for_tokens,
        split_audio_chunks,
    )

    cfg = HiggsAudio3Config(
        text_config={"model_type": "qwen3", "hidden_size": 2048, "num_hidden_layers": 2},
        audio_encoder_config={"num_mel_bins": 128, "d_model": 1280, "encoder_layers": 2},
    )
    fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, chunk_length=30, n_fft=400)

    class _FakeTokenizer:
        def encode(self, text):
            return list(range(max(1, len(text) // 4)))

    info = object.__new__(HiggsSTT3ProcessingInfo)
    info.get_hf_config = lambda: cfg
    info.get_feature_extractor = lambda: fe
    info.get_tokenizer = lambda: _FakeTokenizer()

    # For 32,768-token context, declared max must exceed a 360 s (4,500-token) clip.
    max_single = info.get_mm_max_tokens_per_item(32768, {"audio": 1})["audio"]
    assert max_single > 4500

    # Multi-audio splits the context budget across items.
    max_multi = info.get_mm_max_tokens_per_item(8192, {"audio": 4})["audio"]
    assert 1 < max_multi < info.get_mm_max_tokens_per_item(8192, {"audio": 1})["audio"]

    # Dummy audio length matches the token budget without overflowing it.
    samples_4500 = max_audio_samples_for_tokens(4500)
    assert samples_4500 == 360 * 16000
    chunks = split_audio_chunks(torch.zeros(samples_4500).numpy(), sampling_rate=16000, chunk_size_seconds=4.0)
    total_toks = sum(get_audio_output_length(len(c) // 160) for c in chunks)
    assert total_toks == 4500

    builder = object.__new__(HiggsSTT3DummyInputsBuilder)
    builder.info = info
    builder._get_dummy_audios = lambda *, length, num_audios, overrides=None: [
        (torch.zeros(length).numpy(), 16000) for _ in range(num_audios)
    ]
    dummy = builder.get_dummy_mm_data(seq_len=8192, mm_counts={"audio": 1})
    assert len(dummy["audio"]) == 1
    dummy_samples = len(dummy["audio"][0][0])
    dummy_chunks = split_audio_chunks(torch.zeros(dummy_samples).numpy(), sampling_rate=16000, chunk_size_seconds=4.0)
    dummy_toks = sum(get_audio_output_length(len(c) // 160) for c in dummy_chunks)
    budget_8192 = info.get_mm_max_tokens_per_item(8192, {"audio": 1})["audio"]
    assert dummy_toks <= budget_8192
    assert dummy_toks >= budget_8192 - 1


def test_short_tail_and_standalone_subtoken_clips():
    """Tails < 480 samples are dropped before extraction; standalone sub-token clips zero-pad to 480."""
    import numpy as np
    from transformers import WhisperFeatureExtractor

    from vllm_omni.model_executor.models.higgs_stt_3.higgs_stt_3 import (
        HiggsAudio3Model,
        HiggsSTT3MultiModalProcessor,
        split_audio_chunks,
    )

    cfg = HiggsAudio3Config(
        text_config={"model_type": "qwen3", "hidden_size": 48, "num_hidden_layers": 2},
        audio_encoder_config={
            "num_mel_bins": 128,
            "d_model": 32,
            "encoder_layers": 2,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": 64,
            "max_source_positions": 256,
        },
        projector_type="mlp",
        projector_temporal_downsample=2,
    )
    fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, chunk_length=30, n_fft=400)

    class _FakeTokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}

    class _FakeInfo:
        def get_hf_config(self):
            return cfg

        def get_feature_extractor(self):
            return fe

        def get_tokenizer(self):
            return _FakeTokenizer()

    proc = object.__new__(HiggsSTT3MultiModalProcessor)
    proc.info = _FakeInfo()

    model = object.__new__(HiggsAudio3Model)
    torch.nn.Module.__init__(model)
    model.config = cfg
    model.audio_tower = HiggsAudioEncoder(cfg.audio_encoder_config).eval()
    model.audio_encoder_proj = HiggsAudioFeatureProjector(cfg).eval()

    rng = np.random.default_rng(7)
    # 64,000 + 1 / 160 / 200: tail < 480 samples cannot yield a token -> dropped cleanly.
    for tail in (1, 160, 200):
        wav = rng.standard_normal(64000 + tail).astype(np.float32)
        out = proc._call_hf_processor("<|AUDIO|>", {"audios": [wav]}, {}, {})
        assert out["audio_num_chunks"].tolist() == [1]
        assert out["feature_attention_mask"].sum(dim=-1).tolist() == [400]
        assert out["audio_num_tokens"].tolist() == [50]
        with torch.no_grad():
            embeds = model._encode_audio(out["input_features"], out["feature_attention_mask"], out["audio_num_chunks"])
        assert len(embeds) == 1 and embeds[0].shape == (50, 48)

    # 64,000 + 480: tail == 480 samples yields 3 mel frames -> 1 projected token -> kept.
    wav_480 = rng.standard_normal(64000 + 480).astype(np.float32)
    out_480 = proc._call_hf_processor("<|AUDIO|>", {"audios": [wav_480]}, {}, {})
    assert out_480["audio_num_chunks"].tolist() == [2]
    assert out_480["feature_attention_mask"].sum(dim=-1).tolist() == [400, 3]
    assert out_480["audio_num_tokens"].tolist() == [51]
    with torch.no_grad():
        embeds_480 = model._encode_audio(
            out_480["input_features"], out_480["feature_attention_mask"], out_480["audio_num_chunks"]
        )
    assert len(embeds_480) == 1 and embeds_480[0].shape == (51, 48)

    # Standalone clips shorter than 1 token (< 480 samples): right-zero-padded to 480 -> 1 token.
    for short_len in (1, 160, 200, 479):
        wav_short = rng.standard_normal(short_len).astype(np.float32)
        out_short = proc._call_hf_processor("<|AUDIO|>", {"audios": [wav_short]}, {}, {})
        assert out_short["audio_num_chunks"].tolist() == [1]
        assert out_short["feature_attention_mask"].sum(dim=-1).tolist() == [3]
        assert out_short["audio_num_tokens"].tolist() == [1]
        with torch.no_grad():
            embeds_short = model._encode_audio(
                out_short["input_features"], out_short["feature_attention_mask"], out_short["audio_num_chunks"]
            )
        assert len(embeds_short) == 1 and embeds_short[0].shape == (1, 48)

    # Empty 0-sample clip raises ValueError.
    with pytest.raises(ValueError, match="at least 1 sample"):
        split_audio_chunks(np.zeros(0, dtype=np.float32))


@pytest.mark.parametrize("stride", [2, 4])
@pytest.mark.parametrize("clip_samples", [15840, 16000])  # 99 (odd) and 100 (even) valid mel frames
def test_embeddings_invariant_to_padding_solo_mixed_and_cached(stride: int, clip_samples: int):
    """Valid embeddings must match across solo, mixed-length batch, and cached padded row inputs."""
    import numpy as np
    from transformers import WhisperFeatureExtractor

    from vllm_omni.model_executor.models.higgs_stt_3.higgs_stt_3 import (
        HiggsAudio3Model,
        HiggsSTT3MultiModalProcessor,
    )

    torch.manual_seed(42)
    cfg = HiggsAudio3Config(
        text_config={"model_type": "qwen3", "hidden_size": 48, "num_hidden_layers": 2},
        audio_encoder_config={
            "num_mel_bins": 128,
            "d_model": 32,
            "encoder_layers": 2,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": 64,
            "max_source_positions": 256,
        },
        projector_type="mlp",
        projector_temporal_downsample=stride,
    )
    fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, chunk_length=30, n_fft=400)

    class _FakeTokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}

    class _FakeInfo:
        def get_hf_config(self):
            return cfg

        def get_feature_extractor(self):
            return fe

        def get_tokenizer(self):
            return _FakeTokenizer()

    proc = object.__new__(HiggsSTT3MultiModalProcessor)
    proc.info = _FakeInfo()

    model = object.__new__(HiggsAudio3Model)
    torch.nn.Module.__init__(model)
    model.config = cfg
    model.audio_tower = HiggsAudioEncoder(cfg.audio_encoder_config).float().eval()
    model.audio_encoder_proj = HiggsAudioFeatureProjector(cfg).float().eval()

    rng = np.random.default_rng(1234)
    clip_a = rng.standard_normal(clip_samples).astype(np.float32)
    clip_b = rng.standard_normal(19200).astype(np.float32)  # 120 valid mel frames

    solo = proc._call_hf_processor("<|AUDIO|>", {"audios": [clip_a]}, {}, {})
    mixed = proc._call_hf_processor("<|AUDIO|><|AUDIO|>", {"audios": [clip_a, clip_b]}, {}, {})

    with torch.no_grad():
        emb_solo = model._encode_audio(
            solo["input_features"], solo["feature_attention_mask"], solo["audio_num_chunks"]
        )[0]
        emb_mixed = model._encode_audio(
            mixed["input_features"], mixed["feature_attention_mask"], mixed["audio_num_chunks"]
        )[0]
        # Cached padded row: encode only the first (padded-to-120) row from mixed batch.
        emb_cached_padded = model._encode_audio(
            mixed["input_features"][0:1], mixed["feature_attention_mask"][0:1], torch.tensor([1])
        )[0]

    assert emb_solo.shape == emb_mixed.shape == emb_cached_padded.shape
    max_diff_mixed = (emb_solo - emb_mixed).abs().max().item()
    max_diff_cached = (emb_solo - emb_cached_padded).abs().max().item()
    assert max_diff_mixed < 1e-6, f"Solo vs mixed-length max abs diff too large: {max_diff_mixed}"
    assert max_diff_cached < 1e-6, f"Solo vs cached-padded max abs diff too large: {max_diff_cached}"


def test_stereo_channel_normalization_and_1d_splitter_validation():
    """Parser downmixes stereo (channels-first & channels-last) to mono; splitter rejects non-1D input."""
    import numpy as np
    from transformers import WhisperFeatureExtractor

    from vllm_omni.model_executor.models.higgs_stt_3.higgs_stt_3 import (
        HiggsSTT3MultiModalProcessor,
        HiggsSTT3ProcessingInfo,
        split_audio_chunks,
    )

    rng = np.random.default_rng(99)
    ch0 = rng.standard_normal(64000).astype(np.float32)
    ch1 = rng.standard_normal(64000).astype(np.float32) * 0.5 + 0.25
    expected_mono = 0.5 * (ch0 + ch1)
    stereo_cf = np.stack([ch0, ch1], axis=0)  # (2, 64000) channels-first
    stereo_cl = np.stack([ch0, ch1], axis=-1)  # (64000, 2) channels-last

    # Direct splitter must reject non-1D waveforms rather than flattening channels into time.
    with pytest.raises(ValueError, match="1-D mono waveform"):
        split_audio_chunks(stereo_cf)
    with pytest.raises(ValueError, match="1-D mono waveform"):
        split_audio_chunks(stereo_cl)

    cfg = HiggsAudio3Config(
        text_config={"model_type": "qwen3", "hidden_size": 48, "num_hidden_layers": 2},
        audio_encoder_config={"num_mel_bins": 128, "d_model": 32, "encoder_layers": 2},
    )
    fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, chunk_length=30, n_fft=400)

    class _FakeTokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}

    info = object.__new__(HiggsSTT3ProcessingInfo)
    info.get_hf_config = lambda: cfg
    info.get_feature_extractor = lambda: fe
    info.get_tokenizer = lambda: _FakeTokenizer()

    parser = info.get_data_parser()
    assert getattr(parser, "target_channels", 1) == 1

    proc = object.__new__(HiggsSTT3MultiModalProcessor)
    proc.info = info

    mono_out = proc._call_hf_processor("<|AUDIO|>", {"audios": [expected_mono]}, {}, {})
    ch0_out = proc._call_hf_processor("<|AUDIO|>", {"audios": [ch0]}, {}, {})
    assert mono_out["audio_num_chunks"].tolist() == [1]
    assert mono_out["audio_num_tokens"].tolist() == [50]
    assert not torch.allclose(mono_out["input_features"], ch0_out["input_features"], atol=1e-3)

    for stereo in (stereo_cf, stereo_cl):
        parsed_items = parser.parse_mm_data({"audio": (stereo, 16000)})
        parsed_audio = parsed_items["audio"].get(0)
        parsed_arr = np.asarray(parsed_audio[0] if isinstance(parsed_audio, tuple) else parsed_audio, dtype=np.float32)
        assert parsed_arr.ndim == 1 and len(parsed_arr) == 64000
        assert np.allclose(parsed_arr, expected_mono, atol=1e-6)
        stereo_out = proc._call_hf_processor("<|AUDIO|>", {"audios": [parsed_arr]}, {}, {})
        assert stereo_out["audio_num_chunks"].tolist() == [1]
        assert stereo_out["audio_num_tokens"].tolist() == [50]
        assert torch.allclose(stereo_out["input_features"], mono_out["input_features"], atol=1e-6)

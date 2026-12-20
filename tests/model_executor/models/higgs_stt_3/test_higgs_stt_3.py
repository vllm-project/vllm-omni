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

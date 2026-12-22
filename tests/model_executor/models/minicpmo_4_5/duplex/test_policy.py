# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import pytest

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import (
    MiniCPMO45DuplexPolicy,
    record_turn_sample,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import _MiniCPMO45Stage0SessionState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    "text,complete",
    [("", False), ("   ", False), ("未完", False), ("完成。", True), ('"Done!"  ', True), ("“未完”", False)],
)
def test_turn_text_ends_sentence(text, complete):
    assert MiniCPMO45DuplexPolicy.turn_text_ends_sentence(text) is complete


@pytest.mark.parametrize(
    ("samples", "tokens"),
    [(0, 0), (1280, 0), (97281, 61)],
)
def test_reference_audio_token_budget_preserves_partial_frames(samples, tokens):
    assert MiniCPMO45DuplexPolicy.audio_token_count(samples) == tokens


@pytest.mark.parametrize("samples,tokens", [(1281, 1), (1599, 1), (1600, 1), (2880, 1), (2881, 2), (96256, 60)])
def test_reference_audio_budget_matches_feature_extractor_and_pooling(samples, tokens):
    import numpy as np
    import torch
    from transformers import WhisperFeatureExtractor

    processor = WhisperFeatureExtractor(feature_size=80)
    features = processor(np.zeros(samples, dtype=np.float32), sampling_rate=16000, return_attention_mask=True)
    mel_frames = int(np.asarray(features["attention_mask"]).sum())
    # Exercise the encoder's actual shape-changing operations, including the
    # CNN padding that makes clips just below 100 ms produce one audio token.
    conv = torch.nn.Conv1d(1, 1, kernel_size=3, stride=2, padding=1)
    with torch.no_grad():
        pooled = torch.nn.functional.avg_pool1d(conv(torch.zeros(1, 1, mel_frames)), kernel_size=5, stride=5)
    assert MiniCPMO45DuplexPolicy.audio_token_count(samples) == pooled.shape[-1] == tokens


def test_seed_tts_initial_text_is_part_of_native_duplex_context():
    prefix, suffix = MiniCPMO45DuplexPolicy.session_context_texts(
        "Speak exactly.",
        True,
        "The quick brown fox.",
    )

    assert prefix == "<|im_start|>system\nSpeak exactly.\n<|audio_start|>"
    assert suffix == (
        "<|audio_end|><|im_end|>\n<|im_start|>user\nThe quick brown fox.<|im_end|>\n<|im_start|>assistant\n"
    )


@pytest.mark.parametrize(
    ("flags", "latched"),
    [({}, False), ({"keep_listen_on_speech": True}, True), ({"allow_speech_interruption": True}, True)],
)
def test_kept_listen_latches_the_turn_end_only_when_the_session_allows_yielding(flags, latched):
    state = _MiniCPMO45Stage0SessionState(
        session_id="s0", current_turn_ended=False, pending_speech_response_open=True, **flags
    )
    record_turn_sample(state, 6, {"listen_token_id": 6}, {}, terminator=True)
    assert state.current_turn_ended is latched
    assert state.pending_speech_response_open is not latched

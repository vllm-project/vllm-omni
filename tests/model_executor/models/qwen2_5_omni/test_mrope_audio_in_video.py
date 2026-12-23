# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2_5OmniThinkerConfig
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniPreTrainedModelForConditionalGeneration as HFOmniBase,
)
from vllm.multimodal.inputs import PlaceholderRange

from vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni_thinker import (
    Qwen2_5OmniThinkerForConditionalGeneration,
    Qwen2_5OmniThinkerMultiModalProcessor,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

VISION_BOS_TOKEN_ID = 151652
VISION_EOS_TOKEN_ID = 151653
TEXT_TOKEN_ID = 1000


class _Field:
    def __init__(self, data: torch.Tensor) -> None:
        self.data = data


def _thinker_config() -> Qwen2_5OmniThinkerConfig:
    config = Qwen2_5OmniThinkerConfig()
    config.vision_start_token_id = VISION_BOS_TOKEN_ID
    config.vision_end_token_id = VISION_EOS_TOKEN_ID
    return config


def _thinker(config) -> Qwen2_5OmniThinkerForConditionalGeneration:
    thinker = Qwen2_5OmniThinkerForConditionalGeneration.__new__(Qwen2_5OmniThinkerForConditionalGeneration)
    torch.nn.Module.__init__(thinker)
    thinker.config = config
    return thinker


def _audio_token_count(audio_feature_length: int) -> int:
    return ((audio_feature_length - 1) // 2 + 1 - 2) // 2 + 1


def _build_request(config, videos, vision_boundaries=True):
    """Prompt ids and mm_features for audio-in-video items, as vLLM builds them."""
    tokens = [TEXT_TOKEN_ID] * 5
    mm_features = []
    for grid_thw, audio_feature_length, second_per_grid in videos:
        placeholder = Qwen2_5OmniThinkerMultiModalProcessor.omni_get_updates_use_audio_in_video(
            thinker_config=config,
            audio_len=_audio_token_count(audio_feature_length),
            video_grid_thw=torch.tensor(grid_thw),
            video_second_per_grid_t=second_per_grid,
        )
        tokens += [VISION_BOS_TOKEN_ID if vision_boundaries else TEXT_TOKEN_ID]
        position = PlaceholderRange(offset=len(tokens), length=len(placeholder))
        tokens += placeholder + [VISION_EOS_TOKEN_ID if vision_boundaries else TEXT_TOKEN_ID]
        tokens += [TEXT_TOKEN_ID] * 3
        video_data = {
            "video_grid_thw": _Field(torch.tensor(grid_thw)),
            "second_per_grid_ts": _Field(torch.tensor(second_per_grid)),
            "use_audio_in_video": _Field(torch.tensor(True)),
        }
        audio_data = {"audio_feature_lengths": _Field(torch.tensor(audio_feature_length))}
        mm_features.append(SimpleNamespace(modality="video", mm_position=position, data=video_data))
        mm_features.append(SimpleNamespace(modality="audio", mm_position=position, data=audio_data))
    return tokens, mm_features


def _hf_positions(config, tokens, videos):
    hf_model = SimpleNamespace(config=config, spatial_merge_size=config.vision_config.spatial_merge_size)
    hf_model.get_llm_pos_ids_for_vision = HFOmniBase.get_llm_pos_ids_for_vision.__get__(hf_model)
    hf_model.get_chunked_index = HFOmniBase.get_chunked_index.__get__(hf_model)
    input_ids = torch.tensor([tokens])
    positions, delta = HFOmniBase.get_rope_index(
        hf_model,
        input_ids=input_ids,
        video_grid_thw=torch.tensor([grid_thw for grid_thw, _, _ in videos]),
        attention_mask=torch.ones_like(input_ids),
        use_audio_in_video=True,
        audio_seqlens=torch.tensor([length for _, length, _ in videos]),
        second_per_grids=torch.tensor([spg for _, _, spg in videos]),
    )
    return positions[:, 0], int(delta)


@pytest.mark.parametrize(
    "videos",
    [
        pytest.param([((4, 4, 4), 300, 1.0)], id="audio_outlasts_video"),
        pytest.param([((6, 4, 6), 60, 1.0)], id="video_outlasts_audio"),
        pytest.param([((3, 2, 2), 400, 2.0)], id="one_grid_per_chunk"),
        pytest.param([((4, 4, 4), 300, 1.0), ((2, 2, 4), 120, 1.0)], id="two_videos"),
    ],
)
def test_audio_in_video_positions_match_hf(videos):
    config = _thinker_config()
    tokens, mm_features = _build_request(config, videos)

    positions, delta = _thinker(config).get_mrope_input_positions(tokens, mm_features)
    expected, expected_delta = _hf_positions(config, tokens, videos)

    torch.testing.assert_close(positions, expected.to(positions.dtype), rtol=0, atol=0)
    assert delta == expected_delta


def test_audio_in_video_without_vision_boundaries_keeps_own_positions():
    config = _thinker_config()
    tokens, mm_features = _build_request(config, [((4, 4, 4), 300, 1.0)], vision_boundaries=False)

    positions, _ = _thinker(config).get_mrope_input_positions(tokens, mm_features)

    audio_bos = tokens.index(config.audio_start_token_id)
    audio_eos = tokens.index(config.audio_end_token_id)
    assert positions.shape == (3, len(tokens))
    assert torch.all(positions[:, audio_bos] == positions[:, audio_bos - 1] + 1)
    assert torch.all(positions[:, audio_eos + 1] == positions[:, audio_eos] + 1)

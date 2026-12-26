# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerConfig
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

CASES = [
    pytest.param((4, 4, 4), 300, 1.0, id="fps_2"),
    pytest.param((4, 4, 4), 400, 2.0, id="fps_1"),
    pytest.param((4, 4, 4), 500, 2.5, id="fps_0.8"),
    pytest.param((4, 4, 4), 400, 4.0, id="fps_0.5"),
    pytest.param((4, 4, 4), 800, 8.0, id="fps_0.25"),
    pytest.param((16, 4, 4), 1500, 3.75, id="60s_32_frames"),
    pytest.param((16, 4, 4), 3000, 7.5, id="120s_32_frames"),
    pytest.param((21, 4, 4), 400, 0.7, id="float32_grid_time"),
]


class _Field:
    def __init__(self, data: torch.Tensor) -> None:
        self.data = data


def _thinker_config() -> Qwen2_5OmniThinkerConfig:
    config = Qwen2_5OmniThinkerConfig()
    config.vision_start_token_id = VISION_BOS_TOKEN_ID
    config.vision_end_token_id = VISION_EOS_TOKEN_ID
    return config


def _placeholder(config, grid_thw, audio_len, second_per_grid) -> list[int]:
    return Qwen2_5OmniThinkerMultiModalProcessor.omni_get_updates_use_audio_in_video(
        thinker_config=config,
        audio_len=audio_len,
        video_grid_thw=torch.tensor(grid_thw),
        video_second_per_grid_t=second_per_grid,
    )


def _hf_placeholder(config, grid_thw, audio_len, second_per_grid) -> list[int]:
    """Audio-in-video placeholder built by the HF processor."""
    token_ids = {
        "<|AUDIO|>": config.audio_token_index,
        "<|VIDEO|>": config.video_token_index,
        "<|audio_bos|>": config.audio_start_token_id,
        "<|audio_eos|>": config.audio_end_token_id,
        "<|vision_bos|>": VISION_BOS_TOKEN_ID,
        "<|vision_eos|>": VISION_EOS_TOKEN_ID,
    }
    merge_size = SimpleNamespace(merge_size=config.vision_config.spatial_merge_size)
    hf_processor = SimpleNamespace(
        audio_token="<|AUDIO|>",
        image_token="<|IMAGE|>",
        video_token="<|VIDEO|>",
        audio_bos_token="<|audio_bos|>",
        audio_eos_token="<|audio_eos|>",
        vision_bos_token="<|vision_bos|>",
        vision_eos_token="<|vision_eos|>",
        image_processor=merge_size,
        video_processor=merge_size,
    )
    hf_processor.get_chunked_index = Qwen2_5OmniProcessor.get_chunked_index.__get__(hf_processor)
    if hasattr(Qwen2_5OmniProcessor, "replace_video_with_audio_token"):
        text = Qwen2_5OmniProcessor.replace_video_with_audio_token(
            hf_processor,
            video_inputs={"video_grid_thw": [torch.tensor(grid_thw)], "video_second_per_grid": [second_per_grid]},
            video_idx=0,
            audio_inputs={"num_audio_tokens": [audio_len]},
            audio_idx=0,
            position_id_per_seconds=config.position_id_per_seconds,
            seconds_per_chunk=config.seconds_per_chunk,
        )
    else:
        [prompt] = Qwen2_5OmniProcessor.replace_multimodal_special_tokens(
            hf_processor,
            ["<|vision_bos|><|VIDEO|><|vision_eos|>"],
            audio_lengths=iter([audio_len]),
            image_grid_thw=iter([]),
            video_grid_thw=iter([torch.tensor(grid_thw)]),
            video_second_per_grid=iter([second_per_grid]),
            use_audio_in_video=True,
            position_id_per_seconds=config.position_id_per_seconds,
            seconds_per_chunk=config.seconds_per_chunk,
        )
        text = prompt.removeprefix(hf_processor.vision_bos_token).removesuffix(hf_processor.vision_eos_token)
    return [token_ids[token] for token in text.replace("|>", "|>\n").split()]


def _video_data(config, grid_thw, audio_len, second_per_grid):
    """A thinker and the video entry its `iter_mm_features` yields for one audio-in-video item."""
    thinker = Qwen2_5OmniThinkerForConditionalGeneration.__new__(Qwen2_5OmniThinkerForConditionalGeneration)
    torch.nn.Module.__init__(thinker)
    thinker.config = config
    position = PlaceholderRange(offset=1, length=1)
    mm_features = [
        SimpleNamespace(
            modality="video",
            mm_position=position,
            data={
                "video_grid_thw": _Field(torch.tensor(grid_thw)),
                "second_per_grid_ts": _Field(torch.tensor(second_per_grid)),
                "use_audio_in_video": _Field(torch.tensor(True)),
            },
        ),
        SimpleNamespace(
            modality="audio",
            mm_position=position,
            data={"audio_feature_lengths": _Field(torch.tensor(4 * audio_len - 1))},
        ),
    ]
    [data] = [data for _, modality, data in thinker.iter_mm_features(mm_features) if modality == "video"]
    assert thinker._compute_audio_token_count(data["audio_feature_length"]) == audio_len
    return thinker, data


@pytest.mark.parametrize(("grid_thw", "audio_len", "second_per_grid"), CASES)
def test_audio_in_video_placeholder_matches_hf(grid_thw, audio_len, second_per_grid):
    config = _thinker_config()

    placeholder = _placeholder(config, grid_thw, audio_len, second_per_grid)

    assert placeholder == _hf_placeholder(config, grid_thw, audio_len, second_per_grid)


@pytest.mark.parametrize(("grid_thw", "audio_len", "second_per_grid"), CASES)
def test_audio_in_video_interleaved_positions_match_hf(grid_thw, audio_len, second_per_grid):
    config = _thinker_config()
    placeholder = _placeholder(config, grid_thw, audio_len, second_per_grid)
    tokens = [TEXT_TOKEN_ID, VISION_BOS_TOKEN_ID, *placeholder, VISION_EOS_TOKEN_ID, TEXT_TOKEN_ID]
    hf_model = SimpleNamespace(config=config, spatial_merge_size=config.vision_config.spatial_merge_size)
    hf_model.get_llm_pos_ids_for_vision = HFOmniBase.get_llm_pos_ids_for_vision.__get__(hf_model)
    hf_model.get_chunked_index = HFOmniBase.get_chunked_index.__get__(hf_model)
    input_ids = torch.tensor([tokens])
    hf_positions, _ = HFOmniBase.get_rope_index(
        hf_model,
        input_ids=input_ids,
        video_grid_thw=torch.tensor([grid_thw]),
        attention_mask=torch.ones_like(input_ids),
        use_audio_in_video=True,
        audio_seqlens=torch.tensor([4 * audio_len - 1]),
        second_per_grids=torch.tensor([second_per_grid]),
    )
    expected = hf_positions[:, 0, 3 : len(tokens) - 3]

    thinker, data = _video_data(config, grid_thw, audio_len, second_per_grid)
    positions, num_tokens = thinker._compute_interleaved_positions(int(hf_positions[0, 0, 2]) + 1, data)

    assert num_tokens == len(placeholder) - 2
    torch.testing.assert_close(torch.from_numpy(positions), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("grid_thw", "audio_len", "second_per_grid"),
    [
        *CASES,
        pytest.param((30, 4, 4), 1500, 60 / 29, id="float_rounding"),
    ],
)
def test_audio_in_video_positions_follow_placeholder(grid_thw, audio_len, second_per_grid):
    config = _thinker_config()
    placeholder = torch.tensor(_placeholder(config, grid_thw, audio_len, second_per_grid)[1:-1])

    thinker, data = _video_data(config, grid_thw, audio_len, second_per_grid)
    positions, num_tokens = thinker._compute_interleaved_positions(0, data)
    positions = torch.from_numpy(positions)

    assert num_tokens == len(placeholder)
    audio = positions[:, placeholder == config.audio_token_index]
    torch.testing.assert_close(audio, torch.arange(audio_len).expand(3, -1))
    video = positions[:, placeholder == config.video_token_index]
    assert torch.all(video[0].diff() >= 0)
    grid_h, grid_w = grid_thw[1] // 2, grid_thw[2] // 2
    hw = torch.stack(torch.meshgrid(torch.arange(grid_h), torch.arange(grid_w), indexing="ij")).reshape(2, -1)
    torch.testing.assert_close(video[1:], hw.repeat(1, grid_thw[0]))

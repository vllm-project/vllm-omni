# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The Qwen3-TTS text lead: its parsing, the prompt layout, the estimate, and the Talker's codec EOS check."""

from typing import Any

import pytest
import torch

from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import (
    Qwen3TTSConfig,
    Qwen3TTSTalkerConfig,
)
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    PRECOMPUTED_TEXT_IDS_KEY,
    Qwen3TTSPromptEmbedsBuilder,
)
from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import Qwen3TTSTalkerForConditionalGeneration
from vllm_omni.model_executor.models.qwen3_tts.text_lead import lead_layout, text_lead, text_lead_error

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

HIDDEN = 48
CODEC_PAD = 14
CODEC_BOS = 15
CODEC_EOS = 9
TEXT = [20, 21, 22, 23, 24, 25]
# Assistant template: 3 role ids, the text, 5 closing ids.
ASSISTANT_IDS = [1, 2, 3, *TEXT, 4, 5, 6, 7, 8]


# -------------------- the request field --------------------


@pytest.mark.parametrize("value", [-1, 1.5, True, "2", [3], float("inf"), float("nan")])
def test_a_text_lead_must_be_a_non_negative_integer(value):
    with pytest.raises(ValueError, match="text_lead"):
        text_lead({"text_lead": [value]})


def test_a_missing_text_lead_is_the_stock_layout():
    assert text_lead({}) == 0 and text_lead(None) == 0 and text_lead({"text_lead": [2.0]}) == 2


@pytest.mark.parametrize(
    ("info", "message"),
    [
        ({"non_streaming_mode": [False]}, None),
        ({}, "non_streaming_mode=false"),  # CustomVoice defaults to the non-streaming prompt
        ({"non_streaming_mode": [True]}, "non_streaming_mode=false"),
        ({"task_type": ["Base"], "non_streaming_mode": [False]}, "only valid for CustomVoice"),
        ({"task_type": ["VoiceDesign"], "non_streaming_mode": [False]}, "only valid for CustomVoice"),
        # An input stream always takes the streaming layout, as the prompt builder reads it.
        ({"input_stream": {"token_ids": [5], "final": False}}, None),
    ],
)
def test_a_text_lead_applies_to_the_streaming_custom_voice_prompt_only(info, message):
    error = text_lead_error({"text_lead": [2], **info})
    if message is None:
        assert error is None
    else:
        assert message in error


# -------------------- the prompt layout --------------------


def _builder() -> Qwen3TTSPromptEmbedsBuilder:
    torch.manual_seed(0)
    config = Qwen3TTSConfig(tts_bos_token_id=50, tts_eos_token_id=51, tts_pad_token_id=52)
    talker_config = Qwen3TTSTalkerConfig(
        codec_nothink_id=10,
        codec_think_id=11,
        codec_think_bos_id=12,
        codec_think_eos_id=13,
        codec_pad_id=CODEC_PAD,
        codec_bos_id=CODEC_BOS,
        codec_language_id={"english": 16},
        spk_id={"vivian": 17},
        num_code_groups=4,
    )
    projection = torch.nn.Sequential(torch.nn.Linear(32, 40), torch.nn.SiLU(), torch.nn.Linear(40, HIDDEN))
    builder = Qwen3TTSPromptEmbedsBuilder(
        config=config,
        talker_config=talker_config,
        model_path="",
        text_embedding=torch.nn.Embedding(200, 32),
        text_projection=projection,
        codec_embed=torch.nn.Embedding(64, HIDDEN),
        residual_code_embeddings=lambda: [],
        speaker_encoder=torch.nn.Identity(),
        tts_pad_embed=torch.randn(1, HIDDEN),
        encode_ref_audio_batch=lambda *args, **kwargs: [],
    )
    builder._text_tokenizer = lambda *args, **kwargs: {"input_ids": torch.tensor([ASSISTANT_IDS])}
    return builder


def _custom_voice(**overrides: Any) -> dict[str, Any]:
    info = {
        "text": ["hello"],
        "task_type": ["CustomVoice"],
        "language": ["English"],
        "speaker": ["vivian"],
        "instruct": [""],
        "non_streaming_mode": [False],
        PRECOMPUTED_TEXT_IDS_KEY: [ASSISTANT_IDS],
    }
    info.update(overrides)
    return info


def _stream(ids: list[int], final: bool) -> dict[str, Any]:
    return {"input_stream": {"token_ids": list(ids), "final": final}}


def _build(builder: Qwen3TTSPromptEmbedsBuilder, info: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.inference_mode():
        prompt, trailing, _, _ = builder.build_prompt_embeds(task_type="CustomVoice", info_dict=dict(info))
    return prompt, trailing


def _project(builder: Qwen3TTSPromptEmbedsBuilder, ids: list[int]) -> torch.Tensor:
    with torch.inference_mode():
        return builder._text_projection(builder._text_embedding(torch.tensor([ids], dtype=torch.long)))[0]


def _codec_rows(builder: Qwen3TTSPromptEmbedsBuilder) -> torch.Tensor:
    """The codec PAD and BOS rows, ``[2, hidden]``."""
    with torch.inference_mode():
        return builder._codec_embed(torch.tensor([CODEC_PAD, CODEC_BOS]))


def _end_row(builder: Qwen3TTSPromptEmbedsBuilder) -> torch.Tensor:
    with torch.inference_mode():
        return builder.build_streaming_text_update([], input_complete=True)


@pytest.mark.parametrize("streamed", [False, True])
def test_a_lead_of_zero_is_the_stock_streaming_layout_row_for_row(streamed):
    builder = _builder()
    info = _custom_voice(**(_stream(TEXT, final=True) if streamed else {}))
    stock_prompt, stock_trailing = _build(builder, info)
    for lead in ([0], [None]):
        prompt, trailing = _build(builder, {**info, "text_lead": lead})
        assert torch.equal(prompt, stock_prompt) and torch.equal(trailing, stock_trailing)
    # The stock rows: the first text id on codec BOS, then the rest of the text and its END trail.
    codec = _codec_rows(builder)
    torch.testing.assert_close(stock_prompt[-1], _project(builder, TEXT[:1])[0] + codec[1])
    torch.testing.assert_close(stock_trailing, torch.cat([_project(builder, TEXT[1:]), _end_row(builder)]))
    # lead_layout at lead 0 lays out the same rows.
    with torch.inference_mode():
        layout_prompt, layout_trailing = lead_layout(
            stock_prompt[None, :-1],
            torch.tensor([TEXT]),
            project=lambda ids: builder._text_projection(builder._text_embedding(ids)),
            ended=True,
            lead=0,
            pad_row=codec[None, :1],
            bos_row=codec[None, 1:],
            tts_eos_embed=_end_row(builder)[None],
            tts_pad_embed=builder._tts_pad_embed_buffer[None],
        )
    torch.testing.assert_close(layout_prompt[0], stock_prompt)
    torch.testing.assert_close(layout_trailing[0], stock_trailing)


@pytest.mark.parametrize("lead", [1, 2, 5])
@pytest.mark.parametrize("streamed", [False, True])
def test_a_text_lead_places_the_first_ids_before_codec_bos(lead, streamed):
    builder = _builder()
    stream = _stream(TEXT, final=True) if streamed else {}
    stock_prompt, _ = _build(builder, _custom_voice(**stream))
    prompt, trailing = _build(builder, _custom_voice(text_lead=[lead], **stream))
    prefix = stock_prompt.shape[0] - 1
    assert prompt.shape[0] == stock_prompt.shape[0] + lead
    assert torch.equal(prompt[:prefix], stock_prompt[:prefix])
    codec = _codec_rows(builder)
    torch.testing.assert_close(prompt[prefix : prefix + lead], _project(builder, TEXT[:lead]) + codec[0])
    torch.testing.assert_close(prompt[prefix + lead], _project(builder, TEXT[lead : lead + 1])[0] + codec[1])
    torch.testing.assert_close(trailing, torch.cat([_project(builder, TEXT[lead + 1 :]), _end_row(builder)]))


@pytest.mark.parametrize("lead", [0, 3])
@pytest.mark.parametrize("streamed", [False, True])
def test_the_prompt_length_estimate_counts_the_lead(lead, streamed):
    info = _custom_voice(text_lead=[lead], **(_stream(TEXT[:4], final=False) if streamed else {}))
    estimate = Qwen3TTSPromptEmbedsBuilder.estimate_prompt_len_from_additional_information(
        additional_information=info,
        task_type="CustomVoice",
        tokenize_prompt=lambda _text: ASSISTANT_IDS,
        codec_language_id={"english": 16},
        spk_is_dialect=None,
    )
    assert estimate == _build(_builder(), info)[0].shape[0]


def test_a_whole_text_lead_past_its_end_takes_the_largest_lead_with_a_warning(mocker):
    """A request that skipped the estimate must not stop the engine: raising in preprocess would."""
    logger = mocker.patch("vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder.logger")
    builder = _builder()
    largest = _build(builder, _custom_voice(text_lead=[len(TEXT) + 1]))
    logger.warning_once.assert_not_called()
    clamped = _build(builder, _custom_voice(text_lead=[len(TEXT) + 5], req_id="r"))
    assert torch.equal(clamped[0], largest[0]) and torch.equal(clamped[1], largest[1])
    logger.warning_once.assert_called_once()
    assert logger.warning_once.call_args.args[1:] == ("r", len(TEXT) + 5, len(TEXT), len(TEXT) + 1)


def test_an_open_stream_trails_no_end_and_a_short_ended_text_fills_the_lead():
    builder = _builder()
    # Lead 1 with two ids so far: id 0 leads, id 1 sits on BOS, nothing trails yet.
    _, trailing = _build(builder, _custom_voice(text_lead=[1], **_stream([20, 21], final=False)))
    assert trailing.shape[0] == 0
    # Lead 3 on a text that ended after two ids: the lead rows hold both ids and the END, BOS sits on PAD.
    prompt, _ = _build(builder, _custom_voice(text_lead=[3], **_stream([20, 21], final=True)))
    prefix = prompt.shape[0] - 4
    codec = _codec_rows(builder)
    torch.testing.assert_close(prompt[prefix + 2], _end_row(builder)[0] + codec[0])
    torch.testing.assert_close(prompt[prefix + 3], builder._tts_pad_embed_buffer[0] + codec[1])
    with pytest.raises(ValueError, match="needs"):
        _build(builder, _custom_voice(text_lead=[4], **_stream([20, 21], final=True)))


# -------------------- the Talker --------------------


def _talker(builder: Qwen3TTSPromptEmbedsBuilder | None = None) -> Qwen3TTSTalkerForConditionalGeneration:
    model = Qwen3TTSTalkerForConditionalGeneration.__new__(Qwen3TTSTalkerForConditionalGeneration)
    model.talker_config = Qwen3TTSTalkerConfig(codec_pad_id=CODEC_PAD, num_code_groups=4)
    model._codebook_vocab_size = 2048
    model._embedding_dtype = torch.float32
    model._tts_pad_embed = torch.full((1, HIDDEN), -1.0)
    model._prompt_builder = builder if builder is not None else _builder()
    model._codec_eos_token_id = CODEC_EOS
    model._silence_ban_frames = 0
    model._req_x_vector_only = {}
    model._batch_req_ids = []
    model.eager_frames_active = True
    model.embed_input_ids = lambda ids: torch.zeros((*ids.shape, HIDDEN))
    model.logits_processor = lambda _head, hidden: hidden
    model.lm_head = None
    model._codec_disallowed_mask = torch.zeros(16, dtype=torch.bool)
    return model


def _merge(runtime: dict[str, Any], update: dict[str, Any]) -> None:
    for key, value in update.items():
        runtime[key] = {**runtime.get(key, {}), **value} if isinstance(value, dict) else value


def _decode(model: Qwen3TTSTalkerForConditionalGeneration, runtime: dict[str, Any]) -> torch.Tensor:
    with torch.inference_mode():
        _, _, _, text_step, [update] = model.preprocess_decode_batch(input_ids=torch.tensor([1]), req_infos=[runtime])
    _merge(runtime, update)
    return text_step[0]


def _eos_allowed(model: Qwen3TTSTalkerForConditionalGeneration, frame: int) -> bool:
    with model.mrv2_sampling_context(req_ids=["r"], num_output_tokens=torch.tensor([frame])):
        logits = model.compute_logits(torch.zeros(1, 16))
    return not bool(torch.isinf(logits[0, CODEC_EOS]))


def test_the_talker_reads_a_led_stream_in_order_and_samples_eos_only_after_its_end():
    builder = _builder()
    model = _talker(builder)
    runtime: dict[str, Any] = {"req_id": "r", **_custom_voice(text_lead=[1])}
    model.apply_text_input_update(
        runtime, {"input_stream_update": {"token_ids": [20, 21], "final": False}}, replace=True
    )
    prompt, _ = _build(builder, runtime)
    with torch.inference_mode():
        _, _, update = model.preprocess(
            torch.zeros(prompt.shape[0], dtype=torch.long), None, **runtime, _omni_is_prefill=True
        )
    _merge(runtime, update)
    torch.testing.assert_close(runtime["embed"]["prefill"], prompt)
    # The prompt holds both ids (id 0 leads, id 1 sits on BOS): the queue starts empty and EOS is banned.
    assert runtime["meta"]["qwen3_tts_text_projected"] == 2 and runtime["hidden_states"]["trailing_text"].numel() == 0
    assert model.logitsprocs_need_output_token_ids and not _eos_allowed(model, 0)

    model.apply_text_input_update(runtime, {"input_stream_update": {"token_ids": [22], "final": False}})
    torch.testing.assert_close(_decode(model, runtime), _project(builder, [22])[0])
    model.apply_text_input_update(runtime, {"input_stream_update": {"token_ids": [], "final": True}})
    torch.testing.assert_close(_decode(model, runtime), _end_row(builder)[0])
    torch.testing.assert_close(_decode(model, runtime), model._tts_pad_embed[0])
    # Frame f reads text row 1 + f; the END is row 3, read when frame 2 is sampled.
    assert [_eos_allowed(model, frame) for frame in range(4)] == [False, False, True, True]

    model.on_requests_finished({"r"})
    assert "r" not in model._text_end_gate and not model.logitsprocs_need_output_token_ids
    assert _eos_allowed(model, 0)


def test_the_eos_check_applies_to_mrv2_sampling_only():
    model = _talker()
    model._text_end_gate.record({"req_id": "r"}, {"token_ids": [20, 21], "final": True})
    hidden = torch.zeros(2, 16)
    # Prompt logprobs and the v1 runner compute logits outside the MRV2 sampling context.
    assert not torch.isinf(model.compute_logits(hidden)).any()
    assert not torch.isinf(model.compute_logits(hidden, sampling_metadata=object())).any()
    with model.mrv2_sampling_context(req_ids=["plain", "r"], num_output_tokens=torch.tensor([1, 1])):
        early = model.compute_logits(hidden)
    with model.mrv2_sampling_context(req_ids=["plain", "r"], num_output_tokens=torch.tensor([1, 2])):
        late = model.compute_logits(hidden)
    assert torch.isinf(early[1, CODEC_EOS]) and torch.isinf(early).sum() == 1
    assert not torch.isinf(late).any()
    assert model._mrv2_num_output_tokens is None

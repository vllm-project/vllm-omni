# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fish Speech Slow AR on Model Runner V2: current-step MTP hooks."""

import functools
from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_HIDDEN = 4
_Q = 3
_CODEBOOK = 8
_SEMANTIC_BEGIN = 100
_SEMANTIC_END = 107
_IM_END = 151645
_PAD = 7


@functools.lru_cache(maxsize=1)
def _slow_ar_cls():
    from vllm_omni.model_executor.models.fish_speech.fish_speech_slow_ar import (
        FishSpeechSlowARForConditionalGeneration,
    )

    return FishSpeechSlowARForConditionalGeneration


def _model():
    cls = _slow_ar_cls()
    model = object.__new__(cls)
    torch.nn.Module.__init__(model)
    model._num_codebooks = _Q
    model._codebook_size = _CODEBOOK
    model._semantic_begin_id = _SEMANTIC_BEGIN
    model._semantic_end_id = _SEMANTIC_END
    model._audio_pad_token_id = _PAD
    model.text_config = SimpleNamespace(hidden_size=_HIDDEN)
    model._eager_text_step = None
    torch.manual_seed(0)
    model.codebook_embeddings = torch.nn.Embedding(_Q * _CODEBOOK, _HIDDEN).to(torch.bfloat16)
    text_embed = torch.nn.Embedding(_IM_END + 1, _HIDDEN).to(torch.bfloat16)
    model.embed_input_ids = lambda ids, **_: text_embed(ids.to(torch.long))
    return model


def test_frame_validity_matches_the_semantic_token_range():
    model = _model()
    layer0 = torch.tensor([_SEMANTIC_BEGIN - 1, _SEMANTIC_BEGIN, _SEMANTIC_END, _SEMANTIC_END + 1, _IM_END])
    assert model.mtp_frame_valid(layer0).tolist() == [False, True, True, False, False]


def test_eager_output_is_token_major_and_filled_after_sampling():
    model = _model()
    hidden = torch.zeros(5, _HIDDEN)
    out = model.make_omni_output(hidden, request_token_spans=[(0, 4), (4, 5)], model_intermediate_buffer=[{}, {}])
    codes = out.multimodal_outputs["codes"]["audio"]
    valid = out.multimodal_outputs["meta"]["codec_frame_valid"]
    assert (codes.shape, codes.dtype) == ((5, _Q), torch.long)
    assert (valid.shape, valid.dtype) == ((5,), torch.bool)
    assert not codes.any() and not valid.any()
    assert out.text_hidden_states is hidden


def test_eager_decode_needs_no_previous_hidden():
    model = _model()
    embeds = torch.ones(1, _HIDDEN, dtype=torch.bfloat16)
    ids, new_embeds, updates = model.preprocess(torch.tensor([_SEMANTIC_BEGIN]), embeds, _omni_is_prefill=False)
    assert new_embeds is embeds
    assert set(updates) == {"mtp_inputs"}
    assert not updates["mtp_inputs"][1].any()
    assert model.eager_decode_settled({}) is True


@pytest.mark.parametrize("flag,expect_prefill", [(True, True), (None, False)])
def test_single_token_prefill_span_follows_the_runner_flag(flag, expect_prefill):
    """A one-token prefill span (e.g. after a prefix-cache hit) is still prefill."""
    model = _model()
    prompt = torch.arange(5 * _HIDDEN, dtype=torch.bfloat16).reshape(5, _HIDDEN)
    info = {"embed": {"prefill": prompt}, "meta": {"prefill_offset": 4}}
    if flag is not None:
        info["_omni_is_prefill"] = flag
    ids, embeds, updates = model.preprocess(torch.tensor([1]), torch.zeros(1, _HIDDEN), **info)
    if expect_prefill:
        # The last prompt row, not a decode frame.
        assert ids.tolist() == [_PAD]
        assert torch.equal(embeds, prompt[4:5])
        assert updates["meta"]["prefill_offset"] == 5
        assert updates["embed"]["prefill"] is None
    else:
        assert "mtp_inputs" in updates


def test_mrv2_uses_the_per_request_tts_seed():
    from vllm import SamplingParams

    model = _model()
    assert model.get_mtp_seed(SamplingParams(extra_args={"tts_local_seed": 7})) == 7
    assert model.get_mtp_seed(SamplingParams()) is None


def test_mrv2_allocates_fresh_codec_buffers_per_step():
    model = _model()
    assert model.omni_pooler_payload_include_hidden is False
    assert model.mm_outputs_fresh_per_step is True
    hidden = torch.zeros(2, _HIDDEN)
    first = model.make_omni_output(hidden).multimodal_outputs
    first["codes"]["audio"].fill_(1)
    first["meta"]["codec_frame_valid"].fill_(True)
    second = model.make_omni_output(hidden).multimodal_outputs
    assert not second["codes"]["audio"].any()
    assert not second["meta"]["codec_frame_valid"].any()


def test_eager_text_step_is_cached_in_the_embedding_dtype():
    model = _model()
    step = model.eager_settled_text_step()
    assert step is model.eager_settled_text_step()
    assert (step.shape, step.dtype) == ((1, _HIDDEN), torch.bfloat16)
    assert not step.any()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for Qwen3-Omni talker prefill and projection dtypes.

``_thinker_to_talker_prefill`` walks the chatml segments and collects per-role
talker inputs. When a projected chatml carries no user/assistant segment that
the talker consumes (e.g. a system-only prompt, or an assistant turn that is
not the final segment), both collected lists stay empty and the previous
unconditional ``torch.cat([])`` raised ``ValueError: expected a non-empty list
of Tensors`` inside the speech pipeline.

The fix returns empty talker inputs shaped consistently with
``_get_talker_user_parts`` instead of crashing.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.data_entry_keys import OmniPayload
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import (
    Qwen3OmniMoeForConditionalGeneration,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_HIDDEN = 8
_IM_START = 1
_SYSTEM = 2
_USER = 3
_ASSISTANT = 4
_AUDIO = 5
_IMAGE = 6
_VIDEO = 7


def _make_model(dtype=torch.bfloat16) -> Qwen3OmniMoeForConditionalGeneration:
    model = object.__new__(Qwen3OmniMoeForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.model_stage = "talker"
    model.vllm_config = SimpleNamespace(model_config=SimpleNamespace(dtype=dtype))
    model.config = SimpleNamespace(
        im_start_token_id=_IM_START,
        system_token_id=_SYSTEM,
        user_token_id=_USER,
        assistant_token_id=_ASSISTANT,
        tts_pad_token_id=0,
        talker_config=SimpleNamespace(
            text_config=SimpleNamespace(hidden_size=_HIDDEN),
            codec_nothink_id=1,
            codec_think_bos_id=2,
            codec_think_eos_id=3,
            codec_pad_id=4,
            codec_bos_id=5,
        ),
    )
    model.thinker_config = SimpleNamespace(
        audio_token_id=_AUDIO,
        image_token_id=_IMAGE,
        video_token_id=_VIDEO,
    )
    model.default_tts_text_spk_type = "default"
    model.tts_text_spk_token_ids = {"default": 0}
    model.talker = torch.nn.Module()
    projection = torch.nn.Linear(_HIDDEN, _HIDDEN, bias=False, dtype=dtype)
    torch.nn.init.eye_(projection.weight)
    model.talker.text_projection = model.talker.hidden_projection = projection
    model.talker.embed_input_ids = torch.nn.Embedding(6, _HIDDEN, dtype=dtype)
    torch.nn.init.zeros_(model.talker.embed_input_ids.weight)
    return model


def _prefill(model, chatml_row):
    input_ids = torch.tensor([chatml_row], dtype=torch.long)
    thinker_result_ids = torch.tensor([chatml_row], dtype=torch.long)
    embed = torch.zeros(len(chatml_row), _HIDDEN, dtype=model.vllm_config.model_config.dtype)
    return model._thinker_to_talker_prefill(
        thinker_embed=embed,
        thinker_hidden=embed,
        multimodal_mask=None,
        input_ids=input_ids,
        thinker_result_ids=thinker_result_ids,
        speaker_id=0,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_system_only_chatml_returns_empty_talker_inputs(dtype):
    """No consumable segment -> empty tensors, not a torch.cat crash."""
    model = _make_model(dtype)
    talker_ids, talker_embeds, trailing = _prefill(
        model,
        [_IM_START, _SYSTEM, 10, 11, _IM_START, _SYSTEM],
    )
    assert talker_embeds.shape == (0, _HIDDEN)
    assert talker_embeds.dtype == dtype
    assert talker_ids.shape == (0,)
    assert talker_ids.dtype == torch.long
    assert trailing is None


def test_empty_projection_result_survives_downstream_slicing():
    """Downstream slices [start:end]; empty result must slice without error."""
    model = _make_model()
    _talker_ids, talker_embeds, _trailing = _prefill(
        model,
        [_IM_START, _SYSTEM, 10, 11, _IM_START, _SYSTEM],
    )
    assert talker_embeds[0:4].shape[0] == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_talker_suppression_is_finite_and_preserves_unmasked_logits(dtype):
    model = _make_model(dtype)
    model.model = SimpleNamespace(compute_logits=lambda x: x.clone())
    model.suppressed_tokens = torch.tensor([False, True, False])
    logits = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=dtype)
    expected = logits.clone()
    expected[:, 1] = -65504 if dtype == torch.float16 else -1e9
    torch.testing.assert_close(model.compute_logits(logits), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(("token", "merged"), [(10, False), (_AUDIO, False), (_AUDIO, True)])
def test_talker_prefill_uses_projection_dtype(dtype, token, merged):
    model = _make_model(dtype)
    ids = [_IM_START, _USER, token, _IM_START, _ASSISTANT, 10, 11, 12]
    # This value is exactly representable in FP16 but rounds to 1 in BF16.
    words = torch.full((len(ids), _HIDDEN), 1 + 2**-10)
    hidden = torch.full_like(words, 2)
    tts = words[:1].unsqueeze(0)
    payload = {
        "ids": {"prompt": ids, "all": ids},
        "embed": {"prefill": words, "tts_bos": tts, "tts_eos": tts, "tts_pad": tts},
        "meta": {"prefill_holds_accept_hidden": merged},
    }
    if merged:
        words[2] = hidden[2]
    else:
        payload["hidden_states"] = {"output": hidden}
    _, embeds, update = model.talker_preprocess_prefill(
        torch.zeros(12, dtype=torch.long), torch.zeros(12, _HIDDEN, dtype=dtype), payload
    )
    expected = words[:1].expand(12, -1).clone()
    if token == _AUDIO:
        expected[2] = hidden[2]
    torch.testing.assert_close(embeds, expected.to(dtype), rtol=0, atol=0)
    torch.testing.assert_close(update["embed"]["tts_pad_projected"], tts.to(dtype))
    assert update["hidden_states"]["trailing_text"].dtype == dtype


def test_talker_decode_cache_preserves_half_precision():
    model = _make_model(torch.float16)
    row = torch.full((1, _HIDDEN), 1 + 2**-10)
    update: OmniPayload = {}
    model._talker_cache_thinker_decode_embeds({"cached_decode": row, "decode": row}, update)
    cached = update["embed"]["cached_decode"]
    torch.testing.assert_close(cached, row.half().expand(2, -1), rtol=0, atol=0)


@pytest.mark.parametrize("resumable", [False, True])
def test_talker_decode_projects_in_stage_dtype(resumable):
    model = _make_model(torch.float16)
    row = torch.full((1, _HIDDEN), 1 + 2**-10)
    payload = {"embed": {"decode": row}, "meta": {"resumable": resumable}}
    step = model._thinker_decode_to_talker_decode(payload, torch.device("cpu"), {})
    torch.testing.assert_close(step, row.half(), rtol=0, atol=0)

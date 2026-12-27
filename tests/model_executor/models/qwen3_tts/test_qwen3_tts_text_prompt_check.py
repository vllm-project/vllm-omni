# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from array import array

import pytest
import torch

from vllm_omni.core.sched.output import OmniNewRequestData
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.model_executor.models.qwen3_tts.pipeline import QWEN3_TTS_FUSED_PIPELINE, QWEN3_TTS_PIPELINE
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    PRECOMPUTED_TEXT_IDS_KEY,
    check_text_prompt,
    check_text_update,
    has_tts_text_conditioning,
)
from vllm_omni.model_executor.models.qwen3_tts.text_lead import TextLeadError
from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_NO_TEXT = object()
_ERROR = "first item is non-blank"


def _prompt(text=_NO_TEXT, task_type="CustomVoice", buffer=None, **info):
    if text is not _NO_TEXT:
        info["text"] = text
    prompt = {"prompt_token_ids": [0] * 8, "additional_information": {"task_type": [task_type], **info}}
    if buffer is not None:
        prompt["model_intermediate_buffer"] = buffer
    return prompt


_REJECTED = {
    "empty": _prompt([""]),
    "whitespace": _prompt(["   \t\n  "]),
    "blank-str": _prompt("  "),
    "empty-list": _prompt([]),
    "none": _prompt([None]),
    "not-a-list": _prompt("Hello."),
    "missing": _prompt(),
    "base-missing": _prompt(task_type="Base"),
    "none-text-ids": _prompt([""], **{PRECOMPUTED_TEXT_IDS_KEY: None}),
    # Ids that coerce_token_ids discards; the Talker would tokenize the blank text instead.
    "empty-text-ids": _prompt(["   "], **{PRECOMPUTED_TEXT_IDS_KEY: []}),
    "nested-empty-text-ids": _prompt(["   "], **{PRECOMPUTED_TEXT_IDS_KEY: [[]]}),
    "empty-tensor-text-ids": _prompt(["   "], **{PRECOMPUTED_TEXT_IDS_KEY: torch.zeros(0, dtype=torch.long)}),
    "blank-trailing-hidden": _prompt([""], hidden_states={"trailing_text": None}),
    # The Talker writes trailing_text itself at first prefill; a client copy carries no text.
    "trailing-hidden": _prompt([""], hidden_states={"trailing_text": torch.zeros(1)}),
    # Model Runner V2 lays model_intermediate_buffer over additional_information.
    "buffer-blank-text": _prompt(["Hello."], buffer={"text": [""]}),
    "buffer-only-blank-text": _prompt(buffer={"text": ["  "]}),
    # A plain streaming update drops the buffer, so the text must be in additional_information.
    "buffer-only-text": _prompt(buffer={"text": ["Hello."]}),
    "buffer-only-text-ids": _prompt([""], buffer={PRECOMPUTED_TEXT_IDS_KEY: [[1, 2, 3]]}),
    "buffer-none-text-ids": _prompt([""], buffer={PRECOMPUTED_TEXT_IDS_KEY: None}, **{PRECOMPUTED_TEXT_IDS_KEY: [[1]]}),
    "plain-string": "Hello.",
    "text-prompt-dict": {"prompt": "Hello."},
    "token-only": {"prompt_token_ids": [0]},
    # The engine stamps a request id into every dict prompt before this check runs.
    "request-id-only": {"prompt_token_ids": [0], "additional_information": {"global_request_id": ["r"]}},
    "non-dict-info": {"prompt_token_ids": [0], "additional_information": "Hello."},
}
_ACCEPTED = {
    "text": _prompt(["Hello."]),
    "padded-text": _prompt(["  Hello.  "]),
    "first-item-only": _prompt(["Hello.", ""]),
    # Precomputed text ids carry the text; the raw string is not used.
    "text-ids": _prompt([""], **{PRECOMPUTED_TEXT_IDS_KEY: [[1, 2, 3]]}),
    "tensor-text-ids": _prompt([""], **{PRECOMPUTED_TEXT_IDS_KEY: torch.tensor([[1, 2, 3]])}),
    "buffer-text": _prompt(["Hello."], buffer={"text": ["Hi."]}),
    "buffer-text-ids": _prompt(["Hello."], buffer={PRECOMPUTED_TEXT_IDS_KEY: [[1, 2, 3]]}),
}


@pytest.mark.parametrize("prompt", list(_REJECTED.values()), ids=list(_REJECTED))
def test_prompt_without_usable_text_is_rejected(prompt):
    with pytest.raises(ValueError, match=_ERROR):
        check_text_prompt(prompt, [])
    # One bad prompt in a list rejects the call.
    with pytest.raises(ValueError, match=_ERROR):
        check_text_prompt([_prompt(["Hello."]), prompt], [])


@pytest.mark.parametrize("prompt", list(_ACCEPTED.values()), ids=list(_ACCEPTED))
def test_prompt_with_usable_text_passes_through_unchanged(prompt):
    assert check_text_prompt(prompt, []) is prompt


def _update(info=None, buffer=None):
    prompt = {"prompt_token_ids": [0] * 4, "additional_information": {"global_request_id": ["r"], **(info or {})}}
    if buffer is not None:
        prompt["model_intermediate_buffer"] = buffer
    return prompt


_REPLACE = {"meta": {"replace_streaming_prompt": True}}
_REJECTED_UPDATES = {
    # A plain stage-0 update installs its model_intermediate_buffer on the session.
    "buffer-blank-text": _update(buffer={"text": [""]}),
    "buffer-none-text-ids": _update(buffer={PRECOMPUTED_TEXT_IDS_KEY: None}),
    # A replacing update installs both payloads, so it needs a first chunk's text.
    "replace-blank-text": _update({"text": ["  "]}, buffer=_REPLACE),
    "replace-buffer-only-text": _update(buffer={"text": ["Hello."], **_REPLACE}),
    "replace-buffer-blanks-text": _update({"text": ["Hello."]}, buffer={"text": [""], **_REPLACE}),
    # The scheduler also reads the flag from additional_information, nested or as its wire key.
    "info-replace-flag-blank-text": _update({"text": [""], **_REPLACE}),
    "info-wire-replace-flag-blank-text": _update({"text": [""], "meta.replace_streaming_prompt": True}),
}
_ACCEPTED_UPDATES = {
    # AsyncOmni closes every stream with TokensPrompt([0]); the engine stamps the request id.
    "stream-close": {"prompt_token_ids": [0], "additional_information": {"global_request_id": ["r"]}},
    "text-less": _update(),
    # A plain update keeps the first chunk's additional_information.
    "plain-blank-text": _update({"text": ["  "]}),
    "buffer-text": _update(buffer={"text": ["Hello."]}),
    "replace-text": _update({"text": ["Hello."]}, buffer=_REPLACE),
    "info-replace-flag-text": _update({"text": ["Hello."], **_REPLACE}),
}


@pytest.mark.parametrize("prompt", list(_REJECTED_UPDATES.values()), ids=list(_REJECTED_UPDATES))
def test_streaming_update_that_blanks_the_text_is_rejected(prompt):
    with pytest.raises(ValueError, match=_ERROR):
        check_text_update(prompt, [])


@pytest.mark.parametrize("prompt", list(_ACCEPTED_UPDATES.values()), ids=list(_ACCEPTED_UPDATES))
def test_streaming_update_that_keeps_the_text_passes_through_unchanged(prompt):
    assert check_text_update(prompt, []) is prompt


def _mrv2_talker_info(new_req):
    buffer = OmniIntermediateBuffer(1)
    buffer.add_request(0, new_req)
    return buffer.buffers[0]


@pytest.mark.parametrize("talker_info", [_mrv2_talker_info], ids=["mrv2"])
@pytest.mark.parametrize("prompt", list(_ACCEPTED.values()), ids=list(_ACCEPTED))
def test_accepted_prompts_still_satisfy_the_talker_after_ipc(prompt, talker_info):
    # The V2 intermediate buffer merges payloads before the Talker checks the text.
    new_req = OmniNewRequestData(
        req_id="r",
        prompt_token_ids=prompt["prompt_token_ids"],
        prefill_token_ids=prompt["prompt_token_ids"],
        mm_features=[],
        sampling_params=None,
        pooling_params=None,
        packed_block_ids=(array("i", []),),
        num_computed_tokens=0,
        lora_request=None,
        additional_information=serialize_additional_information(prompt["additional_information"]),
        model_intermediate_buffer=prompt.get("model_intermediate_buffer"),
    )
    info = talker_info(new_req)
    assert has_tts_text_conditioning(info, info.get("hidden_states"), allow_blank_text=False)


def test_talker_check_keeps_accepting_blank_text():
    # Only the stage-0 check rejects blank text; the engine-side check is unchanged.
    assert has_tts_text_conditioning({"text": ["  "]})
    assert not has_tts_text_conditioning({"text": ["  "]}, allow_blank_text=False)
    assert not has_tts_text_conditioning({"text": []})
    # Likewise, the Talker keeps accepting ids it would discard and falls back to the text.
    assert has_tts_text_conditioning({"text": ["  "], PRECOMPUTED_TEXT_IDS_KEY: [[]]})


# Precomputed template ids: 3 role ids, a 3-id text, 5 closing ids.
_LEAD_IDS = {PRECOMPUTED_TEXT_IDS_KEY: [[1, 2, 3, 20, 21, 22, 4, 5, 6, 7, 8]]}
_STREAMING = {"non_streaming_mode": [False]}
_REJECTED_LEADS = {
    "malformed": (_prompt(["Hello."], text_lead=["two"], **_STREAMING), "integer >= 0"),
    "bool": (_prompt(["Hello."], text_lead=[True], **_STREAMING), "integer >= 0"),
    # CustomVoice defaults to the non-streaming prompt, which has no lead.
    "default-mode": (_prompt(["Hello."], text_lead=[2]), "non_streaming_mode=false"),
    "voice-design": (_prompt(["Hi."], "VoiceDesign", text_lead=[2], **_STREAMING), "only valid for CustomVoice"),
    "past-precomputed-ids": (_prompt(["Hi."], text_lead=[5], **_STREAMING, **_LEAD_IDS), "exceeds the text's 3"),
    # Model Runner V2 lays the buffer over additional_information.
    "buffer-past-ids": (_prompt(["Hi."], buffer={"text_lead": [5]}, **_STREAMING, **_LEAD_IDS), "exceeds"),
    "buffer-mode": (
        _prompt(["Hi."], buffer={"non_streaming_mode": [True]}, text_lead=[2], **_STREAMING),
        "non_streaming_mode=false",
    ),
}
_ACCEPTED_LEADS = {
    "fits-precomputed-ids": _prompt(["Hi."], text_lead=[4], **_STREAMING, **_LEAD_IDS),
    # Without precomputed ids stage 0 cannot count the text; the Talker lays out the largest lead.
    "raw-text": _prompt(["Hello."], text_lead=[9], **_STREAMING),
    # An input stream takes the streaming layout and has no length yet.
    "input-stream": _prompt(["Hi."], text_lead=[9], input_stream={"token_ids": [20], "final": False}, **_LEAD_IDS),
    "zero": _prompt(["Hello."], text_lead=[0]),
}


@pytest.mark.parametrize(("prompt", "message"), list(_REJECTED_LEADS.values()), ids=list(_REJECTED_LEADS))
def test_a_lead_the_talker_cannot_lay_out_is_rejected_before_submission(prompt, message):
    with pytest.raises(TextLeadError, match=message):
        check_text_prompt(prompt, [])
    # A replacing streaming update installs both payloads, so it gets the same check.
    replace = {**prompt, "model_intermediate_buffer": {**prompt.get("model_intermediate_buffer", {}), **_REPLACE}}
    with pytest.raises(TextLeadError, match=message):
        check_text_update(replace, [])


@pytest.mark.parametrize("prompt", list(_ACCEPTED_LEADS.values()), ids=list(_ACCEPTED_LEADS))
def test_a_lead_the_talker_can_lay_out_passes(prompt):
    assert check_text_prompt(prompt, []) is prompt


def test_a_plain_update_buffer_with_a_malformed_lead_is_rejected():
    # The first chunk's mode is not visible to a plain update; a malformed lead would raise in the Talker.
    with pytest.raises(TextLeadError, match="integer >= 0"):
        check_text_update(_update(buffer={"text_lead": ["two"]}), [])
    assert check_text_update(_update(buffer={"text_lead": [3]}), []) is not None


@pytest.mark.parametrize("pipeline", [QWEN3_TTS_PIPELINE, QWEN3_TTS_FUSED_PIPELINE])
def test_talker_stage_runs_the_check(pipeline):
    stage0 = next(stage for stage in pipeline.stages if stage.stage_id == 0)
    assert stage0.prompt_transform_func == "vllm_omni.model_executor.models.qwen3_tts.prompt_checks.check_tts_prompt"

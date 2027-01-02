# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 ordinary-turn Thinker rows: runner trimming -> accumulation -> llm2tts.

Each step's hidden rows and ledger are fixtures standing in for a target
forward. The row trimming (OmniAsyncOutput), accumulation (MultimodalPayload)
and Talker handoff (llm2tts) are the real code. The step plan is chosen by the
test, not by the scheduler.
"""

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from tests.model_executor.stage_input_processors.test_minicpmo_4_5_omni import _output
from tests.worker.test_omni_ar_model_runner import _async_output
from vllm_omni.model_executor.models.minicpmo_4_5.handoff import unpack_handoff_tensor
from vllm_omni.model_executor.models.minicpmo_5_5.pipeline import MINICPMO55_VERIFIED_DRAFT_START_KEY
from vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni import llm2tts
from vllm_omni.model_executor.stage_input_processors.minicpmo_5_5 import llm2tts as llm2tts_5_5
from vllm_omni.outputs.mm_outputs import MultimodalPayload
from vllm_omni.outputs.output_modality import OutputModality

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_PROMPT = [101, 102]
_EOS = 151645


def _value(step: int, token: int, position: int) -> float:
    # The step index separates a rejected row from a later row at the same
    # token and position.
    return float(step * 100000 + position * 100 + token)


def _step_payload(mocker, step: int, inputs: list[tuple[int, int]], num_rejected: int) -> dict:
    n = len(inputs)
    hidden = torch.stack([torch.full((4,), _value(step, t, p)) for t, p in inputs])
    batch = mocker.Mock(spec=InputBatch)
    batch.query_start_loc_np = np.array([0, n])
    batch.num_computed_tokens_np = np.array([inputs[0][1]], dtype=np.int32)
    batch.num_scheduled_tokens = np.array([n])
    batch.num_reqs = 1
    batch.num_tokens_after_padding = n
    output = _async_output(
        req_ids=["req-1"],
        sampler_output=SamplerOutput(
            sampled_token_ids=torch.ones(1, n, dtype=torch.long),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=torch.tensor([n - num_rejected]),
            num_rejected=torch.tensor([num_rejected]),
        ),
        num_sampled_tokens=torch.tensor([n - num_rejected]),
        num_rejected_tokens=torch.tensor([num_rejected]),
        text_hidden=hidden,
        multimodal_outputs={
            "latent": hidden,
            "latent_input_ids": torch.tensor([t for t, _ in inputs]).reshape(-1, 1),
            "latent_positions": torch.tensor([p for _, p in inputs]).reshape(-1, 1),
        },
        input_batch=batch,
        async_chunk=False,
    ).get_output()
    return output.inter_stage_outputs[0]


def _handoff(mocker, monkeypatch, steps, output_ids, *, repeat=1):
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    accumulated = MultimodalPayload()
    for index, (inputs, num_rejected) in enumerate(steps):
        payload = _step_payload(mocker, index, inputs, num_rejected)
        keep = {k: payload[k] for k in ("latent", "latent_input_ids", "latent_positions")}
        for _ in range(repeat):
            accumulated = accumulated.merged_with(MultimodalPayload.from_raw(keep, "latent"))
    accumulated.consolidate_tensors(OutputModality.from_string("latent"))
    mm = accumulated.to_dict()
    source = _output(
        prompt_ids=_PROMPT,
        output_ids=output_ids,
        latent=mm.pop("latent"),
        multimodal_output=mm,
    )
    info = llm2tts([source], prompt=[{}])[0]["model_intermediate_buffer"]
    hidden = torch.as_tensor(unpack_handoff_tensor(info["hidden_states"]["tts"]))
    return info["ids"]["tts"], hidden[:, 0].tolist()


_PREFILL = ([(101, 0), (102, 1)], 0)


@pytest.mark.parametrize("repeat", [1, 2], ids=["single-channel", "both-channels"])
def test_length_stop_without_terminal_step_drops_the_final_reply_token(mocker, monkeypatch, repeat):
    """Current MRv2 behaviour: the last sampled token never becomes a target input."""
    steps = [_PREFILL, ([(11, 2)], 0), ([(12, 3)], 0)]
    ids, rows = _handoff(mocker, monkeypatch, steps, [11, 12, 13], repeat=repeat)
    assert ids == [11, 12]
    assert rows == [_value(1, 11, 2), _value(2, 12, 3)]


def test_correction_token_at_the_length_limit_has_no_row(mocker, monkeypatch):
    # Step 1 verifies drafts 12, 99; 99 is rejected and 13 is the correction.
    steps = [_PREFILL, ([(11, 2), (12, 3), (99, 4)], 1)]
    ids, rows = _handoff(mocker, monkeypatch, steps, [11, 12, 13])
    assert ids == [11, 12]
    assert rows == [_value(1, 11, 2), _value(1, 12, 3)]


def test_length_limit_inside_accepted_drafts_keeps_every_row(mocker, monkeypatch):
    # All drafts accepted; the length limit trims the bonus token, so the
    # final committed token 13 was itself a target input.
    steps = [_PREFILL, ([(11, 2), (12, 3), (13, 4)], 0)]
    ids, rows = _handoff(mocker, monkeypatch, steps, [11, 12, 13])
    assert ids == [11, 12, 13]
    assert rows == [_value(1, 11, 2), _value(1, 12, 3), _value(1, 13, 4)]


def test_eos_stop_needs_no_row_for_the_eos_token(mocker, monkeypatch):
    steps = [_PREFILL, ([(11, 2)], 0), ([(12, 3)], 0)]
    ids, rows = _handoff(mocker, monkeypatch, steps, [11, 12, _EOS])
    assert ids == [11, 12]
    assert rows == [_value(1, 11, 2), _value(2, 12, 3)]


@pytest.mark.parametrize("repeat", [1, 2], ids=["single-channel", "both-channels"])
def test_draft_free_terminal_step_supplies_the_final_own_row(mocker, monkeypatch, repeat):
    """The consumer needs no change once a target forward consumes the final token."""
    steps = [_PREFILL, ([(11, 2)], 0), ([(12, 3)], 0), ([(13, 4)], 0)]
    ids, rows = _handoff(mocker, monkeypatch, steps, [11, 12, 13], repeat=repeat)
    assert ids == [11, 12, 13]
    assert rows == [_value(1, 11, 2), _value(2, 12, 3), _value(3, 13, 4)]


def test_rejected_row_with_the_final_id_and_position_is_not_reused(mocker, monkeypatch):
    # Draft 13 at position 4 is rejected (sampling) and the correction is also
    # 13. Only the later draft-free step's row conditions the Talker.
    steps = [_PREFILL, ([(11, 2), (12, 3), (13, 4)], 1), ([(13, 4)], 0)]
    ids, rows = _handoff(mocker, monkeypatch, steps, [11, 12, 13])
    assert ids == [11, 12, 13]
    assert rows == [_value(1, 11, 2), _value(1, 12, 3), _value(2, 13, 4)]


def test_verified_turn_prompt_extracts_marked_tts_bos_span(monkeypatch):
    """One-pass verified prompts carry an explicit verified-draft marker after <|tts_bos|>."""
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    bos, eos = 248100, 248101
    # Closed earlier turn (positions 1..3) followed by open verified turn (positions 5..8).
    prompt_ids = [10, bos, 99, eos, 20, bos, 11, 12, 13]
    latent = torch.arange(len(prompt_ids), dtype=torch.float32).unsqueeze(1).repeat(1, 4)
    mm = {
        "latent_input_ids": torch.tensor(prompt_ids).reshape(-1, 1),
        "latent_positions": torch.arange(len(prompt_ids)).reshape(-1, 1),
    }
    source = _output(prompt_ids=prompt_ids, output_ids=[eos], latent=latent, multimodal_output=mm)
    info = llm2tts_5_5([source], prompt=[{MINICPMO55_VERIFIED_DRAFT_START_KEY: 6}])[0]["model_intermediate_buffer"]
    hidden = torch.as_tensor(unpack_handoff_tensor(info["hidden_states"]["tts"]))
    assert info["ids"]["tts"] == [11, 12, 13]
    assert hidden[:, 0].tolist() == [6.0, 7.0, 8.0]


def test_ordinary_stop_only_handoff_does_not_infer_verified_draft_from_prompt_history(monkeypatch):
    """Shared 4.5/5.5 llm2tts must not infer a verified draft from an older BOS in prompt history."""
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    # MiniCPM-o 4.5 ordinary stop-only reply with an older unclosed <|tts_bos|> in prompt history.
    bos_45, eos_45 = 151703, 151704
    prompt_45 = [10, bos_45, 99, 88, 20]
    latent_45 = torch.arange(len(prompt_45), dtype=torch.float32).unsqueeze(1).repeat(1, 4)
    mm_45 = {
        "latent_input_ids": torch.tensor(prompt_45).reshape(-1, 1),
        "latent_positions": torch.arange(len(prompt_45)).reshape(-1, 1),
    }
    source_45 = _output(prompt_ids=prompt_45, output_ids=[eos_45], latent=latent_45, multimodal_output=mm_45)
    info_45 = llm2tts([source_45], prompt=[{}])[0]["model_intermediate_buffer"]
    assert info_45["ids"]["tts"] == []

    # MiniCPM-o 5.5 unmarked stop-only reply with an older unclosed <|tts_bos|> in prompt history.
    bos_55, eos_55 = 248100, 248101
    prompt_55 = [10, bos_55, 99, 88, 20]
    latent_55 = torch.arange(len(prompt_55), dtype=torch.float32).unsqueeze(1).repeat(1, 4)
    mm_55 = {
        "latent_input_ids": torch.tensor(prompt_55).reshape(-1, 1),
        "latent_positions": torch.arange(len(prompt_55)).reshape(-1, 1),
    }
    source_55 = _output(prompt_ids=prompt_55, output_ids=[eos_55], latent=latent_55, multimodal_output=mm_55)
    info_55 = llm2tts_5_5([source_55], prompt=[{}])[0]["model_intermediate_buffer"]
    assert info_55["ids"]["tts"] == []


def test_plain_turn_does_not_match_closed_earlier_tts_bos(monkeypatch):
    """A closed <|tts_bos|>...<|tts_eos|> in an earlier turn must not hijack a plain reply."""
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    bos, eos = 248100, 248101
    prompt_ids = [10, bos, 99, eos, 20]
    output_ids = [31, 32, eos]
    full_ids = prompt_ids + output_ids
    latent = torch.arange(len(full_ids) - 1, dtype=torch.float32).unsqueeze(1).repeat(1, 4)
    mm = {
        "latent_input_ids": torch.tensor(full_ids[:-1]).reshape(-1, 1),
        "latent_positions": torch.arange(len(full_ids) - 1).reshape(-1, 1),
    }
    source = _output(prompt_ids=prompt_ids, output_ids=output_ids, latent=latent, multimodal_output=mm)
    info = llm2tts([source], prompt=[{}], turn_tts_bos_id=bos, turn_tts_end_ids=(eos,))[0]["model_intermediate_buffer"]
    hidden = torch.as_tensor(unpack_handoff_tensor(info["hidden_states"]["tts"]))
    assert info["ids"]["tts"] == [31, 32]
    assert hidden[:, 0].tolist() == [5.0, 6.0]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native Talker fusion batching, including resumable prefill rows."""

import copy

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.states import RequestState

from vllm_omni.model_executor.models.nemotron_voicechat import talker_native
from vllm_omni.model_executor.models.nemotron_voicechat.nemo_vendored.ear_tts_model import (
    GatedProjectedSumRMSNorm,
    RVQEARTTSModel,
)
from vllm_omni.model_executor.models.nemotron_voicechat.nemotron_voicechat_talker import (
    NemotronVoiceChatTalkerForConditionalGeneration,
)
from vllm_omni.worker_v2.model_states.intermediate_buffer import OmniIntermediateBuffer
from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

HIDDEN = 4
INIT_LEN = 4


def make_talker(gated=False):
    model = object.__new__(NemotronVoiceChatTalkerForConditionalGeneration)
    torch.nn.Module.__init__(model)
    core = object.__new__(RVQEARTTSModel)
    torch.nn.Module.__init__(core)
    core.config = OmegaConf.create({"use_gated_fusion_for_text_audio": gated})
    core.hidden_size = HIDDEN
    core.embed_code = torch.nn.Identity()
    core.embed_context = core.embed_subword = None
    if gated:
        core.gated_fusion_audio_text = GatedProjectedSumRMSNorm(HIDDEN, HIDDEN, HIDDEN)
    core.register_buffer("rvq_embs", torch.arange(2 * 32 * HIDDEN).float().reshape(2, 32, HIDDEN))
    core.register_buffer("null_emb", torch.zeros(HIDDEN))
    model.tts = torch.nn.Module()
    model.tts.tts_model = core
    model._use_native_backbone = True
    model._dtype = torch.float32
    model._sessions = {}
    for index, step in enumerate((1, 3)):
        model._sessions[f"r{index}"] = {
            "use_native": True,
            "step": step,
            "init_len": INIT_LEN,
            "timeline": torch.arange(16),
            "cas_table": torch.arange(16 * HIDDEN).float().reshape(16, HIDDEN) + index * 100,
            "prefill_embeds": torch.full((INIT_LEN, HIDDEN), -2.0),
            "code": torch.full((1, 1, 2), index + 2, dtype=torch.long),
            "initial_code": torch.ones(1, 1, 2, dtype=torch.long),
            "codes_rows": [torch.ones(1, 2, dtype=torch.long) for _ in range(step - 1)],
            "silence_codes": torch.full((1, 1, 2), 7, dtype=torch.long),
            "text_eos_id": 3,
            "uncond_stream": None,
            "pending_step": None,
            "replaying": True,
        }
    return model


def info_for(model, request_id):
    session = model._sessions[request_id]
    return {
        "req_id": request_id,
        "_omni_num_computed_tokens": INIT_LEN + session["step"] - 1,
        "_omni_is_prefill": True,
    }


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("order", [("r0", "r1"), ("r1", "r0"), ("r1",)])
@pytest.mark.parametrize("gated", [False, True])
def test_batch_matches_scalar_feedback_and_eos(decode, order, gated, mocker):
    model = make_talker(gated)
    scalar = copy.deepcopy(model)
    infos = [info_for(model, req) for req in order]
    ids = torch.zeros(len(order), dtype=torch.long)
    expected = torch.cat([scalar.preprocess(ids[i : i + 1], None, **info)[1] for i, info in enumerate(infos)])
    embeds = torch.full((len(order), HIDDEN), -1.0)
    build = mocker.spy(talker_native, "build_decode_embeds")
    preprocess = mocker.spy(model, "preprocess")
    if decode:
        new_ids, result, updates = model.preprocess_decode_batch_mrv2(
            input_ids=ids, input_embeds=embeds, req_infos=infos
        )
        assert new_ids is ids and result is not embeds
        assert torch.all(embeds == -1)
        if len(order) == 1:
            preprocess.assert_called_once()
            assert result is preprocess.spy_return[1]
            assert updates[0] is preprocess.spy_return[2]
    else:
        updates = model.preprocess_prefill_rows_mrv2(
            entries=[(i, 1, info) for i, info in enumerate(infos)], input_ids=ids, input_embeds=embeds
        )
        result = embeds
    assert build.call_count == 1
    assert build.call_args.kwargs["prev_codes"].shape == (len(order), 1, 2)
    for row, req in enumerate(order):
        expected_code = 7 if req == "r1" else 2
        assert torch.all(build.call_args.kwargs["prev_codes"][row] == expected_code)
    torch.testing.assert_close(result, expected)
    assert updates == [{} for _ in order]
    for req in order:
        assert model._sessions[req]["pending_step"] == model._sessions[req]["step"]
        assert "replaying" not in model._sessions[req]


@pytest.mark.parametrize("prompt_span", [1, INIT_LEN])
@pytest.mark.parametrize("resumable", [False, True])
def test_mrv2_mixed_prompt_and_live_rows_write_back(prompt_span, resumable, mocker):
    model = make_talker(gated=True)
    model._sessions["prompt"] = copy.deepcopy(model._sessions["r0"])
    scalar = copy.deepcopy(model)
    order = ("r1", "r0", "prompt")
    computed = np.array([INIT_LEN + 2, INIT_LEN, 0], dtype=np.int32)
    prompt_len = np.array([INIT_LEN + 2, INIT_LEN, INIT_LEN], dtype=np.int32)
    if resumable:
        prompt_len[:2] = computed[:2] + 1
    state = object.__new__(OmniModelState)
    state.model = model
    state.has_preprocess = True
    state._static_inputs_embeds = None
    state.intermediate_buffer = OmniIntermediateBuffer(len(order))
    for slot, req in enumerate(order):
        state.intermediate_buffer.buffers[slot] = {"req_id": req}
    batch = mocker.Mock(
        spec=InputBatch,
        num_reqs=3,
        idx_mapping_np=np.array([2, 0, 1]),
        query_start_loc_np=np.array([0, prompt_span, prompt_span + 1, prompt_span + 2], dtype=np.int32),
        num_scheduled_tokens=np.array([prompt_span, 1, 1], dtype=np.int32),
    )
    request_state = mocker.Mock(
        spec=RequestState,
        prompt_len=prompt_len,
        num_computed_tokens_np=computed,
    )
    ids = torch.zeros(prompt_span + 2, dtype=torch.long)
    embeds = torch.full((prompt_span + 2, HIDDEN), -1.0)
    expected = torch.cat(
        [model._sessions["prompt"]["prefill_embeds"][:prompt_span]]
        + [scalar.preprocess(ids[:1], None, **info_for(scalar, req))[1] for req in order[:2]]
    )
    build = mocker.spy(talker_native, "build_decode_embeds")
    state.run_preprocess(
        batch,
        {"input_ids": ids, "inputs_embeds": embeds},
        request_state,
    )
    torch.testing.assert_close(embeds, expected)
    assert build.call_count == 1
    assert build.call_args.kwargs["prev_codes"].shape[0] == 2
    assert model._sessions["prompt"]["pending_step"] is None
    assert all(model._sessions[req]["pending_step"] == model._sessions[req]["step"] for req in order[:2])


@pytest.mark.parametrize("kind", ["vendored", "new", "prompt", "replay", "ahead", "multi_token", "cfg", "exhausted"])
def test_prefill_declines_rows_that_need_scalar_preprocess(kind):
    model = make_talker()
    info = info_for(model, "r0")
    span = 1
    if kind == "vendored":
        model._use_native_backbone = False
    elif kind == "new":
        model._sessions.pop("r0")
    elif kind == "prompt":
        info["_omni_num_computed_tokens"] = INIT_LEN - 1
    elif kind == "replay":
        info = info_for(model, "r1")
        info["_omni_num_computed_tokens"] -= 1
    elif kind == "ahead":
        info["_omni_num_computed_tokens"] += 1
    elif kind == "multi_token":
        span = 2
    elif kind == "cfg":
        model._sessions["r0"]["uncond_stream"] = object()
    else:
        model._sessions["r0"]["timeline"] = torch.zeros(1, dtype=torch.long)
    embeds = torch.full((span, HIDDEN), -1.0)
    assert model.preprocess_prefill_rows_mrv2(
        entries=[(0, span, info)], input_ids=torch.zeros(span, dtype=torch.long), input_embeds=embeds
    ) == [None]
    assert torch.all(embeds == -1)
    assert all(session["pending_step"] is None for session in model._sessions.values())


def test_sparse_mixed_prefill_leaves_prompt_and_padding_untouched():
    model = make_talker()
    prompt_info = dict(info_for(model, "r0"), _omni_num_computed_tokens=0)
    embeds = torch.full((8, HIDDEN), -1.0)
    updates = model.preprocess_prefill_rows_mrv2(
        entries=[(0, 2, prompt_info), (6, 1, info_for(model, "r1"))],
        input_ids=torch.zeros(8, dtype=torch.long),
        input_embeds=embeds,
    )
    assert updates == [None, {}]
    assert torch.all(embeds[:6] == -1) and torch.all(embeds[7:] == -1)
    assert torch.all(embeds[6] != -1)
    assert model._sessions["r0"]["pending_step"] is None


def test_decode_uses_scalar_fallback_for_cfg(mocker):
    model = make_talker()
    model._sessions["r0"]["uncond_stream"] = object()
    infos = [info_for(model, req) for req in ("r0", "r1")]
    embeds = torch.full((2, HIDDEN), -1.0)
    ids = torch.zeros(2, dtype=torch.long)
    scalar = mocker.patch.object(
        model, "preprocess", return_value=(ids[:1], torch.full((1, HIDDEN), 42.0), {"fallback": True})
    )
    _, result, updates = model.preprocess_decode_batch_mrv2(input_ids=ids, input_embeds=embeds, req_infos=infos)
    assert scalar.call_count == 1 and scalar.call_args.kwargs == infos[0]
    assert updates == [{"fallback": True}, {}]
    assert torch.all(result[0] == 42) and torch.all(result[1] != -1)
    assert torch.all(embeds == -1)


def test_failed_fusion_does_not_commit_pending_steps_or_output_rows(mocker):
    model = make_talker()
    ids = torch.zeros(2, dtype=torch.long)
    embeds = torch.full((2, HIDDEN), -1.0)
    entries = [(i, 1, info_for(model, req)) for i, req in enumerate(("r0", "r1"))]
    build = mocker.patch.object(talker_native, "build_decode_embeds", side_effect=RuntimeError("fusion failed"))
    with pytest.raises(RuntimeError, match="fusion failed"):
        model.preprocess_prefill_rows_mrv2(entries=entries, input_ids=ids, input_embeds=embeds)
    assert torch.all(embeds == -1)
    assert all(session["pending_step"] is None for session in model._sessions.values())
    mocker.stop(build)
    assert model.preprocess_prefill_rows_mrv2(entries=entries, input_ids=ids, input_embeds=embeds) == [{}, {}]


def test_timeline_growth_is_encoded_once_before_fusion(mocker):
    model = make_talker()
    model._sessions["r0"]["timeline"] = torch.zeros(1, dtype=torch.long)
    model._sessions["r0"]["cas_table"] = torch.zeros(1, HIDDEN)
    info = dict(info_for(model, "r0"), nvc_text_timeline=[0, 1, 2], nvc_logical_prompt_len=0)
    encode = mocker.patch.object(
        model, "_encode_cas_rows", side_effect=lambda ids: ids.float().unsqueeze(1).expand(-1, HIDDEN)
    )
    updates = model.preprocess_prefill_rows_mrv2(
        entries=[(0, 1, info)],
        input_ids=torch.zeros(1, dtype=torch.long),
        input_embeds=torch.zeros(1, HIDDEN),
    )
    assert updates == [{}] and encode.call_count == 1
    assert model._sessions["r0"]["cas_table"].shape == (3, HIDDEN)

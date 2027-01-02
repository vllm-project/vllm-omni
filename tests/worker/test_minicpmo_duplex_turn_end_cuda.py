# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise native turn-end proposals across consecutive CUDA decode steps."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu.input_batch import post_update
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler
from vllm.v1.worker.gpu.states import RequestState

from tests.core.sched.test_omni_ar_scheduler_streaming import _make_scheduler
from tests.helpers.mark import hardware_test
from tests.model_executor.models.minicpmo_4_5.test_native_duplex_sampling import TOKEN_IDS, VOCAB, _setup
from vllm_omni.engine.duplex.contracts import DuplexFence
from vllm_omni.engine.duplex.intermediate import build_duplex_append_prompt
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.sampling import DuplexDSparkVerifier, MiniCPMO45DuplexSampler
from vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni import llm2tts, unpack_handoff_tensor
from vllm_omni.request import OmniRequest, OmniStreamingUpdate
from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner, OmniAsyncOutput, OmniModelRunnerOutput

pytestmark = pytest.mark.core_model


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_turn_end_rejection_and_duplex_request_lifecycle_cuda(monkeypatch):
    device = torch.device("cuda")
    state = RequestState(1, 64, 64, 1, VOCAB, device, use_dense_all_token_ids=True)
    params = SamplingParams(temperature=0, max_tokens=12)
    bos = TOKEN_IDS["tts_bos_token_id"]
    turn_end = TOKEN_IDS["turn_eos_token_id"]
    unit_end = TOKEN_IDS["chunk_eos_token_id"]
    punctuation, continuation = 12, 13
    model, policy_states, _, _ = _setup(17, all_greedy=True, max_chars=100)
    policy_states[0].current_turn_ended = False
    policy_states[0].in_delegate_unit = False
    policy_states[0].keep_listen_this_step = False
    model.model = Mock()
    model._mrv2_sampling_infos = {}
    model._minicpmo45_duplex_request_sessions = {}
    model._minicpmo45_duplex_data_plane_helper = SimpleNamespace(sessions={})
    tokenizer = model._minicpmo45_tokenizer()
    decode = tokenizer.decode
    monkeypatch.setattr(tokenizer, "decode", lambda ids, **kw: "." if list(ids) == [punctuation] else decode(ids, **kw))
    policy = MiniCPMO45DuplexSampler(SimpleNamespace(req_states=state), model)
    policy.turn_end_enabled = True
    verifier = DuplexDSparkVerifier(policy, None, 1)

    scheduler = _make_scheduler(session_mode="duplex")
    scheduler._duplex_turn_end = True
    scheduler._scheduler_ngram = None
    scheduler.structured_output_manager = SimpleNamespace(trim_spec_tokens=lambda request, drafts: drafts)
    copy_stream = torch.Stream(device=device)
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    runner.model = model
    runner.model_state = Mock()
    runner.req_states = state
    runner.sampler = policy
    runner.draft_tokens_handler = DraftTokensHandler(device)
    runner._kstep_frames = 0
    runner._mm_rng_state = None
    runner.speculator = None
    runner.pp_handler = runner.pooling_runner = runner.encoder_cache = runner.prompt_logprobs_worker = None
    runner.lora_state = Mock()

    def make_request(request_id, seq, *, interrupted=False):
        prompt = build_duplex_append_prompt(
            request_id=request_id,
            fence=DuplexFence("session", epoch=int(interrupted)),
            session_config={},
            runtime_config={},
            seq=seq,
            turn_seq=seq,
            payload={"duplex_interruption": interrupted},
            final=False,
            prompt_token_ids=[TOKEN_IDS["unit_token_id"]],
            model_fields={},
        )
        return OmniRequest(request_id=request_id, sampling_params=params, pooling_params=None, resumable=True, **prompt)

    def slot_for(request):
        return state.req_id_to_index[request.request_id]

    def stage_prompt(request):
        slot = slot_for(request)
        state.prompt_len.np[slot] = request.num_prompt_tokens
        state.prefill_len.np[slot] = request.num_tokens
        state.total_len.stage_write_elem(slot, request.num_tokens)
        state.all_token_ids.stage_write(slot, 0, list(request.all_token_ids))
        state.apply_staged_writes()
        model._mrv2_sampling_infos[request.request_id] = {
            **request.model_intermediate_buffer,
            "sampling_params": params,
        }

    def admit(request):
        scheduler.requests = {request.request_id: request}
        request.status = RequestStatus.RUNNING
        state.add_request(
            request.request_id, request.num_prompt_tokens, list(request.all_token_ids), 0, params.max_tokens
        )
        model._minicpmo45_duplex_request_sessions[request.request_id] = "session"
        model._minicpmo45_duplex_data_plane_helper.sessions["session"] = policy_states[0]
        stage_prompt(request)

    def book(request):
        req_id = request.request_id
        drafts = request.spec_token_ids
        base_width = request.num_tokens - request.num_computed_tokens
        output = SimpleNamespace(
            num_scheduled_tokens={req_id: base_width + len(drafts)},
            total_num_scheduled_tokens=base_width + len(drafts),
            scheduled_spec_decode_tokens={req_id: drafts} if drafts else {},
            num_spec_tokens_to_schedule=1,
        )
        scheduler._limit_thinker_drafts(output)
        assert output.total_num_scheduled_tokens == output.num_scheduled_tokens[req_id]
        request.spec_token_ids = []
        return output

    def step(request, target, *, expected_drafts=0):
        req_id, slot = request.request_id, slot_for(request)
        start = request.num_computed_tokens
        planned = book(request)
        width = planned.total_num_scheduled_tokens
        n_drafts = len(planned.scheduled_spec_decode_tokens.get(req_id, []))
        assert n_drafts == expected_drafts
        runner.draft_tokens_handler.begin_step(
            SimpleNamespace(has_structured_output_spec_decode=False, scheduled_spec_decode_tokens={})
        )
        input_ids = torch.cat(
            (
                state.all_token_ids.gpu[slot, start : request.num_tokens].long(),
                state.draft_tokens[slot, :n_drafts],
            )
        )
        assert len(input_ids) == width
        positions = torch.arange(start, start + width, device=device)
        batch = SimpleNamespace(
            req_ids=[req_id],
            num_reqs=1,
            num_draft_tokens=n_drafts,
            idx_mapping_np=np.array([slot]),
            idx_mapping=torch.tensor([slot], device=device, dtype=torch.int32),
            num_computed_tokens_np=np.array([start]),
            is_prefilling_np=np.array([start < request.num_prompt_tokens]),
            num_computed_prefill_tokens_np=np.array([start]),
            prefill_len_np=np.array([request.num_prompt_tokens]),
            num_scheduled_tokens=np.array([width]),
            num_tokens_after_padding=width,
            query_start_loc_np=np.array([0, width]),
            cu_num_logits_np=np.array([0, n_drafts + 1]),
            cu_num_logits=torch.tensor([0, n_drafts + 1], device=device, dtype=torch.int32),
            seq_lens=torch.tensor([start + width], device=device, dtype=torch.int32),
            input_ids=input_ids,
            logits_indices=torch.arange(width - n_drafts - 1, width, device=device),
            has_structured_output_reqs=False,
        )
        logits = torch.full((n_drafts + 1, VOCAB), -100.0, device=device)
        logits[0, target] = 100.0
        if n_drafts:
            logits[1, unit_end] = 100.0

        def sample(hidden, batch, grammar):
            result = verifier(logits, batch) if n_drafts else policy(logits, batch)
            return result, result.num_sampled, result.num_rejected

        hidden_rows = torch.stack([input_ids, positions], dim=1).float()
        sampling = policy.sample_step(hidden_rows, batch, state, None, sample)
        result = sampling.sampler_output
        post_update(
            batch.idx_mapping,
            state.num_computed_tokens.gpu,
            state.last_sampled_tokens,
            None,
            result.sampled_token_ids,
            result.num_sampled,
            result.num_rejected,
            torch.tensor([0, width], device=device, dtype=torch.int32),
            state.all_token_ids.gpu,
            state.total_len.gpu,
        )
        output = OmniAsyncOutput(
            model_runner_output=OmniModelRunnerOutput(
                req_ids=[req_id], sampled_token_ids=None, prompt_logprobs_dict={}
            ),
            sampler_output=result,
            num_sampled_tokens=result.num_sampled,
            num_rejected_tokens=result.num_rejected,
            input_batch=batch,
            main_stream=torch.accelerator.current_stream(device),
            copy_stream=copy_stream,
            multimodal_outputs={
                "latent": hidden_rows,
                "latent_input_ids": input_ids[:, None],
                "latent_positions": positions[:, None],
            },
            finalize_multimodal=sampling.finalize_multimodal,
        ).get_output()
        assert output.sampled_token_ids == [[target]]
        assert result.num_rejected.tolist() == [n_drafts]
        request.append_output_token_ids(output.sampled_token_ids[0])
        request.num_computed_tokens += width - n_drafts
        assert state.num_computed_tokens.gpu[slot].item() == request.num_computed_tokens
        draft = SimpleNamespace(num_spec_tokens=planned.num_spec_tokens_to_schedule)
        runner._propose_draft_tokens(batch, draft, result.num_sampled, result.num_rejected, None)
        scheduler.update_draft_token_ids(runner.draft_tokens_handler.get_draft_tokens())
        return output.inter_stage_outputs[0]

    request = make_request("speech", 1)
    admit(request)
    slot = slot_for(request)
    payloads = [step(request, bos), step(request, punctuation)]
    assert request.spec_token_ids == [-1]
    assert state.draft_tokens[slot].tolist() == [turn_end]

    rejected = step(request, continuation, expected_drafts=1)
    assert rejected["latent_input_ids"].flatten().tolist() == [punctuation]
    assert request.spec_token_ids == []
    payloads.extend([rejected, step(request, unit_end)])
    prompt_ids = list(request.prompt_token_ids)
    handoff = llm2tts(
        [
            SimpleNamespace(
                request_id=request.request_id,
                prompt_token_ids=prompt_ids,
                outputs=[SimpleNamespace(token_ids=list(request.output_token_ids), text="synthetic")],
                multimodal_output={
                    **{
                        key: torch.cat([part[key] for part in payloads])
                        for key in ("latent", "latent_input_ids", "latent_positions")
                    },
                    "duplex_prompt_token_ids": prompt_ids,
                    "meta": TOKEN_IDS,
                },
            )
        ],
        prompt=[{}],
        _streaming_context=SimpleNamespace(bridge_states={"duplex": {"epoch": 0, "model_turn_id": 1}}),
    )[0]["model_intermediate_buffer"]
    assert handoff["ids"]["tts"] == [punctuation, continuation]
    torch.testing.assert_close(
        torch.as_tensor(unpack_handoff_tensor(handoff["hidden_states"]["tts"])),
        torch.tensor([[punctuation, 2], [continuation, 3]], dtype=torch.float32),
    )

    assert scheduler._update_request_as_session(request, OmniStreamingUpdate.from_request(make_request("speech", 2)))
    stage_prompt(request)
    step(request, bos)
    step(request, punctuation)
    assert request.spec_token_ids == [-1]

    late_drafts = runner.draft_tokens_handler.get_draft_tokens()
    assert scheduler._update_request_as_session(request, OmniStreamingUpdate.from_request(make_request("speech", 3)))
    assert request.spec_token_ids == []
    assert state.draft_tokens[slot].tolist() == [turn_end]
    scheduler.update_draft_token_ids(late_drafts)
    assert request.spec_token_ids == []
    stage_prompt(request)
    step(request, bos)
    assert state.draft_tokens[slot].tolist() == [-1]
    step(request, punctuation)
    assert request.spec_token_ids == [-1]

    request.model_intermediate_buffer = make_request("speech", 4, interrupted=True).model_intermediate_buffer
    interrupted = book(request)
    assert interrupted.scheduled_spec_decode_tokens == {}
    assert interrupted.total_num_scheduled_tokens == 1
    assert runner.draft_tokens_handler.get_draft_tokens().draft_token_ids == [[-1]]
    runner.finish_requests(SimpleNamespace(finished_req_ids={"speech"}, preempted_req_ids=set()))
    assert "speech" not in policy._histories
    assert runner.draft_tokens_handler.get_draft_tokens().req_ids == []

    successor = make_request("successor", 1)
    admit(successor)
    assert slot_for(successor) == slot
    assert state.draft_tokens[slot].tolist() == [0]
    step(successor, bos)
    assert successor.spec_token_ids == []
    assert "speech" not in policy._histories

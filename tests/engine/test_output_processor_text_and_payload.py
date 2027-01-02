# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for MRv2 Omni AR text detach and generation payload outputs."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import EngineCoreRequest, FinishReason
from vllm.v1.engine.logprobs import LogprobsProcessor

from tests.helpers.tokenizer import make_stop_string_tokenizer
from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.engine.stage_pool import StagePool
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.output_modality import OutputModality
from vllm_omni.outputs.output_processor import (
    MultimodalOutputProcessor,
    OmniRequestState,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Detokenizer:
    def __init__(self):
        self.output_token_ids = []
        self.output_text = ""
        self.update_calls = []

    def update(self, token_ids, stop):
        self.update_calls.append((list(token_ids), stop))
        self.output_token_ids.extend(token_ids)
        self.output_text += "X" * len(token_ids)
        return None

    def get_next_output_text(self, finished, delta):
        return self.output_text

    def num_output_tokens(self):
        return len(self.output_token_ids)


def _make_processor(output_modality, detokenizer=None):
    state = OmniRequestState(
        request_id="r",
        external_req_id="r",
        parent_req=None,
        request_index=0,
        lora_request=None,
        output_kind=RequestOutputKind.FINAL_ONLY,
        prompt="prompt" if detokenizer else None,
        prompt_token_ids=[1] if detokenizer else [],
        prompt_embeds=None,
        logprobs_processor=MagicMock(logprobs=None, cumulative_logprob=None, prompt_logprobs=None)
        if detokenizer
        else None,
        detokenizer=detokenizer,
        max_tokens_param=None,
        arrival_time=0.0,
        queue=None,
        collect_stats=False,
        stream_interval=1,
    )
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False, output_modality=output_modality)
    processor.request_states["r"] = state
    processor.external_req_ids["r"].append("r")
    return processor, state


def _rehydrated_output(*, pooling_output=None, finish_reason=FinishReason.STOP):
    """Build the post-StagePool shape without violating vLLM's wire schema."""
    return SimpleNamespace(
        request_id="r",
        new_token_ids=[42],
        pooling_output=pooling_output,
        finish_reason=finish_reason,
        stop_reason=None,
        kv_transfer_params=None,
        ec_transfer_params=None,
        routed_experts=None,
        trace_headers=None,
        prefill_stats=None,
        spec_decode_metrics=None,
        new_sampling_mask=None,
        num_nans_in_logits=0,
        multimodal_output=None,
        is_segment_finished=False,
        is_non_final_audio_chunk=False,
        output_type=None,
        num_generation_tokens=None,
        finished=True,
        # Upstream EngineCoreOutput.error is read before any other field.
        error=None,
        # Upstream EngineCoreOutput.aux_objects is read unconditionally and
        # mm_cache_miss_hashes on the no-detokenizer path; both default to None.
        aux_objects=None,
        mm_cache_miss_hashes=None,
    )


@pytest.mark.parametrize("dual_carrier", [False, True])
def test_ar_pooling_fallback_keeps_text_and_accumulates_payload_once(dual_carrier):
    detokenizer = _Detokenizer()
    processor, state = _make_processor(OutputModality.LATENT, detokenizer)

    # StagePool has already rehydrated the MRv2 carrier.  Use a structural
    # output here because upstream EngineCoreOutput strictly validates
    # pooling_output as torch.Tensor | None on construction.
    codes = torch.tensor([[1, 2], [3, 4]])
    output = _rehydrated_output(pooling_output={"codes": {"audio": codes}})

    if dual_carrier:
        output.multimodal_output = {"codes": {"audio": codes.clone()}}
    processed = processor.process_outputs([output])

    assert detokenizer.update_calls == [([42], True)]
    completion = processed.request_outputs[0].outputs[0]
    assert list(completion.token_ids) == [42]
    assert completion.text == "X"
    assert not state.mm_accumulated.is_empty
    torch.testing.assert_close(completion.multimodal_output["codes"]["audio"], codes)


@pytest.mark.parametrize("extra_pooling_key", [False, True])
def test_pooling_keys_missing_from_multimodal_output_are_flagged(monkeypatch, extra_pooling_key):
    # multimodal_output is authoritative, so a pooling-only key is dropped;
    # that breaks the producer contract and must not pass silently.
    import vllm_omni.outputs.output_processor as output_processor

    warnings = []
    monkeypatch.setattr(output_processor.logger, "warning_once", lambda msg, *args: warnings.append(msg % args))
    processor, _ = _make_processor(OutputModality.LATENT, _Detokenizer())
    codes = torch.tensor([[1, 2], [3, 4]])
    pooling = {"codes": {"audio": codes}}
    if extra_pooling_key:
        pooling["hidden_states"] = {"layers": {0: torch.ones(2, 4)}}
    output = _rehydrated_output(pooling_output=pooling)
    output.multimodal_output = {"codes": {"audio": codes.clone()}}

    completion = processor.process_outputs([output]).request_outputs[0].outputs[0]

    torch.testing.assert_close(completion.multimodal_output["codes"]["audio"], codes)
    if extra_pooling_key:
        assert warnings == ["Dropping pooling_output keys not carried by multimodal_output: hidden_states.layer_0"]
    else:
        assert warnings == []


def test_fixed_token_scores_survive_output_processing_and_stage_wrapping():
    processor, state = _make_processor(OutputModality.TEXT, _Detokenizer())
    request = EngineCoreRequest(
        request_id="r",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=SamplingParams(prompt_logprob_token_ids=[4, 5]),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    state.logprobs_processor = LogprobsProcessor.from_new_request(None, request)
    scores = torch.tensor([[-0.5, -1.5], [-0.2, -2.2]])
    processed = processor.process_outputs(
        [
            OmniEngineCoreOutput(
                request_id="r",
                new_token_ids=[42],
                prompt_token_id_logprobs=scores,
                finish_reason=FinishReason.STOP,
            )
        ]
    )

    (raw_output,) = processed.request_outputs
    final_output = OmniRequestOutput.from_stage_output(raw_output, stage_id=0)
    torch.testing.assert_close(torch.from_numpy(final_output.prompt_token_id_logprobs), scores)


@pytest.mark.parametrize("streaming", [False, True])
def test_generation_stage_mm_delivered_only_with_terminal(streaming):
    # Non-terminal chunks accumulate; the terminal output carries the audio.
    # When the first output is already terminal it is delivered directly.
    processor, _ = _make_processor(OutputModality.AUDIO)
    audio = torch.ones(1, 320)
    sr = torch.tensor(24000, dtype=torch.int32)
    mm_output = OmniEngineCoreOutput(
        request_id="r",
        new_token_ids=[],
        multimodal_output={"model_outputs": audio, "sr": sr},
        finish_reason=None if streaming else FinishReason.STOP,
    )

    processed = processor.process_outputs([mm_output])
    if streaming:
        assert processed.request_outputs == []
        processed = processor.process_outputs(
            [OmniEngineCoreOutput(request_id="r", new_token_ids=[], finish_reason=FinishReason.STOP)]
        )

    assert len(processed.request_outputs) == 1
    completion = processed.request_outputs[0].outputs[0]
    assert completion.text == ""
    assert torch.equal(completion.multimodal_output["audio"], audio)
    assert completion.multimodal_output["sr"].item() == 24000


@pytest.mark.asyncio
@pytest.mark.parametrize("distributed", [False, True])
async def test_stage_pool_records_only_the_request_it_aborts_at_a_stop_string(distributed):
    address = "tcp://replica-0"
    client = MagicMock(
        spec=StageEngineCoreClientBase,
        stage_type="llm",
        client_addresses={"input_address": address},
        abort_requests_async=AsyncMock(),
    )
    pool = StagePool(
        0, [client], output_processor=MultimodalOutputProcessor(make_stop_string_tokenizer(), log_stats=False)
    )
    finish_reasons = {"running": None, "at-max-tokens": FinishReason.LENGTH}
    for request_id in finish_reasons:
        if distributed:
            pool.bind(request_id, address)
        else:
            pool.bind_request_to_replica(request_id, 0)
        pool.output_processor.add_request(
            EngineCoreRequest(
                request_id=request_id,
                external_req_id=request_id,
                prompt_token_ids=[1],
                mm_features=None,
                sampling_params=SamplingParams(max_tokens=2, stop="assist", output_kind=RequestOutputKind.FINAL_ONLY),
                pooling_params=None,
                arrival_time=0.0,
                lora_request=None,
                cache_salt=None,
                data_parallel_rank=None,
            ),
            prompt="hello",
        )

    raw = [
        OmniEngineCoreOutput(request_id=request_id, new_token_ids=[1, 2], finish_reason=reason)
        for request_id, reason in finish_reasons.items()
    ]
    outputs = await pool.process_llm_raw_outputs(0, OmniEngineCoreOutputs(outputs=raw))

    assert [(o.finished, o.outputs[0].stop_reason) for o in outputs] == [(True, "assist")] * 2
    assert pool.frontend_aborted_request_ids == {"running"}
    client.abort_requests_async.assert_awaited_once_with(["running"])
    pool.release_binding("running")
    assert pool.frontend_aborted_request_ids == set()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU coverage for route positions in AR completion outputs."""

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import FinishReason

from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreRequest
from vllm_omni.outputs.output_processor import MultimodalOutputProcessor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

REQUEST_ID = "routed-experts"
PROMPT = (1, 2, 3, 4)
GENERATED = (5, 6, 7)
ROUTES = np.arange(24, dtype=np.uint8).reshape(6, 2, 2)


@pytest.fixture
def tiny_tokenizer() -> PreTrainedTokenizerFast:
    vocabulary = {piece: index for index, piece in enumerate(("<unk>", "a", "b", "c", "d", "x", "y", "z", "w"))}
    backend = Tokenizer(models.BPE(vocab=vocabulary, merges=[], unk_token="<unk>"))
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")


def _processor(tokenizer: PreTrainedTokenizerFast, sampling_params: SamplingParams) -> MultimodalOutputProcessor:
    processor = MultimodalOutputProcessor(tokenizer=tokenizer, log_stats=False)
    request = OmniEngineCoreRequest(
        request_id=REQUEST_ID,
        external_req_id=REQUEST_ID,
        prompt_token_ids=list(PROMPT),
        mm_features=None,
        sampling_params=sampling_params,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    processor.add_request(request, prompt=None)
    return processor


@pytest.mark.parametrize("output_kind", list(RequestOutputKind), ids=lambda kind: kind.name.lower())
@pytest.mark.parametrize("detokenize", [False, True], ids=["token-ids", "detokenize"])
@pytest.mark.parametrize("prompt_start", [0, 2, 4], ids=["full-prompt", "partial-prompt", "skip-prompt"])
def test_terminal_routes_cover_prompt_and_consumed_generation(
    tiny_tokenizer: PreTrainedTokenizerFast, output_kind: RequestOutputKind, detokenize: bool, prompt_start: int
) -> None:
    processor = _processor(
        tiny_tokenizer,
        SamplingParams(
            max_tokens=len(GENERATED),
            output_kind=output_kind,
            detokenize=detokenize,
            routed_experts_prompt_start=prompt_start,
        ),
    )
    chunks = (ROUTES[prompt_start:4], ROUTES[4:5], ROUTES[5:6])
    collected_token_ids: list[int] = []
    collected_text = ""

    for index, (token_id, rows) in enumerate(zip(GENERATED, chunks, strict=True), start=1):
        finished = index == len(GENERATED)
        outputs = processor.process_outputs(
            [
                OmniEngineCoreOutput(
                    request_id=REQUEST_ID,
                    new_token_ids=[token_id],
                    routed_experts=rows,
                    finish_reason=FinishReason.LENGTH if finished else None,
                )
            ]
        ).request_outputs
        if not finished and output_kind == RequestOutputKind.FINAL_ONLY:
            assert not outputs
            continue

        [output] = outputs
        [completion] = output.outputs
        assert output.finished is finished
        expected_tokens = list(GENERATED[:index])
        assert completion.cumulative_token_ids == expected_tokens
        if output_kind == RequestOutputKind.DELTA:
            assert list(completion.token_ids) == [token_id]
            collected_token_ids.extend(completion.token_ids)
            collected_text += completion.text
        else:
            collected_token_ids = list(completion.token_ids)
            collected_text = completion.text
        assert collected_token_ids == expected_tokens
        assert collected_text == ("xyz"[:index] if detokenize else "")

        if finished:
            assert completion.finish_reason == "length"
            route_end = len(PROMPT) + len(collected_token_ids) - 1
            np.testing.assert_array_equal(completion.routed_experts, ROUTES[prompt_start:route_end], strict=True)
        else:
            assert completion.routed_experts is None


@pytest.mark.parametrize("output_kind", list(RequestOutputKind), ids=lambda kind: kind.name.lower())
def test_stop_string_trims_surplus_tokens_and_routes(
    tiny_tokenizer: PreTrainedTokenizerFast, output_kind: RequestOutputKind
) -> None:
    prompt_start = 2
    processor = _processor(
        tiny_tokenizer, SamplingParams(output_kind=output_kind, stop=["yz"], routed_experts_prompt_start=prompt_start)
    )
    initial = processor.process_outputs(
        [OmniEngineCoreOutput(request_id=REQUEST_ID, new_token_ids=[5], routed_experts=ROUTES[prompt_start:4])]
    )
    if output_kind == RequestOutputKind.FINAL_ONLY:
        assert not initial.request_outputs
    else:
        [partial] = initial.request_outputs
        assert not partial.finished
        assert list(partial.outputs[0].token_ids) == [5]
        assert partial.outputs[0].routed_experts is None

    # The engine returns y, z, w together. The detokenizer sees the stop at yz.
    worker_rows = np.arange(16, 28, dtype=np.uint8).reshape(3, 2, 2)
    processed = processor.process_outputs(
        [OmniEngineCoreOutput(request_id=REQUEST_ID, new_token_ids=[6, 7, 8], routed_experts=worker_rows)]
    )
    assert processed.reqs_to_abort == [REQUEST_ID]
    [final] = processed.request_outputs
    [completion] = final.outputs
    assert final.finished
    assert completion.finish_reason == "stop"
    assert completion.stop_reason == "yz"
    assert completion.text == "x"
    assert list(completion.token_ids) == ([6, 7] if output_kind == RequestOutputKind.DELTA else [5, 6, 7])
    assert completion.cumulative_token_ids == [5, 6, 7]
    np.testing.assert_array_equal(completion.routed_experts, ROUTES[prompt_start:6], strict=True)

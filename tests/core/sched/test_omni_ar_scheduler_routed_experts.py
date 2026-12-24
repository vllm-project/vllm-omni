# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Routed-expert rows through the production AR scheduler and text output path."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.config import CacheConfig, SchedulerConfig, VllmConfig
from vllm.distributed.aux_output_connector.connector import AuxRequestOutput
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine import EngineCoreOutputs, FinishReason
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.request import RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.structured_output import StructuredOutputManager

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.engine import OmniEngineCoreOutputs, OmniEngineCoreRequest
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_omni.outputs import OmniModelRunnerOutput, OmniRequestOutput
from vllm_omni.outputs.output_modality import OutputModality
from vllm_omni.outputs.output_processor import MultimodalOutputProcessor
from vllm_omni.request import OmniRequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

BLOCK_SIZE = 16
ROUTES = np.arange(24, dtype=np.uint8).reshape(6, 2, 2)


def _scheduler(
    *, capture: bool = True, output_type: str = "text", max_num_batched_tokens: int = 64, async_sender: bool = False
) -> OmniARScheduler:
    config = VllmConfig()
    config.model_config = SimpleNamespace(
        multimodal_config=None,
        uses_mrope=False,
        is_encoder_decoder=False,
        max_model_len=64,
        runner_type="generate",
        is_diffusion=False,
        skip_tokenizer_init=True,
        supports_multimodal_inputs=False,
        return_sampling_mask=False,
        use_v2_model_runner=True,
        final_output=True,
        engine_output_type=output_type,
    )
    if async_sender:
        config.model_config.async_chunk = True
        config.model_config.final_output = False
        config.model_config.stage_id = 1
        config.model_config.stage_connector_config = {"extra": {"role": "sender"}}
        config.model_config.supports_native_mrv2_data_plane = True
    config.scheduler_config = SchedulerConfig(
        max_model_len=64,
        max_num_seqs=2,
        max_num_batched_tokens=max_num_batched_tokens,
        is_encoder_decoder=False,
        async_scheduling=False,
    )
    config.aux_output_config.enable_return_routed_experts = capture
    config.cache_config = CacheConfig(block_size=BLOCK_SIZE, enable_prefix_caching=True)
    config.cache_config.num_gpu_blocks = 8
    init_none_hash(sha256)
    spec = AttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=8, dtype=torch.float16)
    group = KVCacheGroup.from_layers({"layer": FullAttentionManager.layer_config(spec)})
    kv_cache = KVCacheConfig(num_blocks=8, kv_cache_tensors=[], kv_cache_groups=[group])
    return OmniARScheduler(config, kv_cache, StructuredOutputManager(config), BLOCK_SIZE)


def _add_request(
    scheduler: OmniARScheduler,
    *,
    request_id: str = "route-request",
    prompt: tuple[int, ...] = (1, 2, 3, 4),
    max_tokens: int = 3,
    prompt_start: int = 0,
    stop_token_ids: list[int] | None = None,
) -> OmniEngineCoreRequest:
    request = OmniEngineCoreRequest(
        request_id=request_id,
        external_req_id=request_id,
        prompt_token_ids=list(prompt),
        mm_features=None,
        sampling_params=SamplingParams(
            max_tokens=max_tokens,
            output_kind=RequestOutputKind.FINAL_ONLY,
            detokenize=False,
            routed_experts_prompt_start=prompt_start,
            stop_token_ids=stop_token_ids,
        ),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    scheduler.add_request(
        OmniRequest.from_engine_core_request(request, block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256))
    )
    return request


def _step(
    scheduler: OmniARScheduler,
    request: OmniEngineCoreRequest,
    token_ids: list[int],
    aux: dict[str, AuxRequestOutput] | None,
    *,
    pooler_output: list[dict[str, torch.Tensor] | None] | None = None,
    request_errors: dict[str, str] | None = None,
) -> dict[int, EngineCoreOutputs]:
    return scheduler.update_from_output(
        scheduler.schedule(),
        OmniModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[token_ids],
            pooler_output=pooler_output,
            aux_output_connector_output=aux,
            request_errors=request_errors,
        ),
    )


@pytest.mark.parametrize(
    ("capture", "general_path"),
    [
        pytest.param(True, False, id="ordinary-decode"),
        pytest.param(True, True, id="general-path"),
        pytest.param(False, False, id="capture-disabled"),
    ],
)
def test_terminal_ar_routes_match_all_forwarded_positions(capture: bool, general_path: bool) -> None:
    scheduler = _scheduler(capture=capture)
    request = _add_request(scheduler)
    req_id = request.request_id
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False, output_modality=OutputModality.TEXT)
    processor.add_request(request, prompt=None)
    encoder = MsgpackEncoder()
    decoder = MsgpackDecoder(OmniEngineCoreOutputs)
    final = None
    step_row_counts = []

    # Four prompt rows, then one per subsequent forward. The final sampled
    # token has not been forwarded, so there are six rows for seven tokens.
    for token, start, end in ((11, 0, 4), (12, 4, 5), (13, 5, 6)):
        aux = {req_id: AuxRequestOutput(token_start=start, rows=ROUTES[start:end])} if capture else None
        outputs = _step(scheduler, request, [token], aux, pooler_output=[None] if general_path else None)
        [output] = decoder.decode(encoder.encode(outputs[0])).outputs
        step_row_counts.append(0 if output.routed_experts is None else len(output.routed_experts))
        processed = processor.process_outputs([output]).request_outputs
        if token == 13:
            assert output.finish_reason == FinishReason.LENGTH
            [final] = processed
        else:
            assert output.finish_reason is None
            assert not processed

    assert final is not None
    result = OmniRequestOutput.from_stage_output(final, stage_id=0, final_output_type="text")
    [completion] = result.outputs
    assert result.finished
    assert list(completion.token_ids) == [11, 12, 13]
    if capture:
        assert step_row_counts == [4, 1, 1]
        assert completion.routed_experts.dtype == np.uint8
        np.testing.assert_array_equal(completion.routed_experts, ROUTES)
    else:
        assert step_row_counts == [0, 0, 0]
        assert completion.routed_experts is None


@pytest.mark.parametrize("async_sender", [False, True], ids=["audio-output-hold", "async-sender"])
def test_routing_rows_are_emitted_when_token_only_output_is_suppressed(async_sender: bool) -> None:
    scheduler = _scheduler(output_type="text" if async_sender else "audio", async_sender=async_sender)
    request = _add_request(scheduler)
    req_id = request.request_id
    _step(scheduler, request, [11], {req_id: AuxRequestOutput(token_start=0, rows=ROUTES[:4])})

    outputs = _step(scheduler, request, [12], {req_id: AuxRequestOutput(token_start=4, rows=ROUTES[4:5])})

    [output] = outputs[0].outputs
    assert output.new_token_ids == [12]
    assert not output.is_coalesced
    np.testing.assert_array_equal(output.routed_experts, ROUTES[4:5])


@pytest.mark.parametrize("prompt_start", [0, 2, 4], ids=["full-prompt", "partial-prompt", "empty"])
def test_last_sampled_token_has_no_fabricated_route(prompt_start: int) -> None:
    scheduler = _scheduler()
    request = _add_request(scheduler, max_tokens=1, prompt_start=prompt_start)
    req_id = request.request_id
    scheduled = scheduler.schedule()
    metadata = scheduled.aux_output_connector_metadata
    assert metadata is not None
    start = metadata.requests[req_id]
    assert start == prompt_start
    [output] = scheduler.update_from_output(
        scheduled,
        OmniModelRunnerOutput(
            req_ids=[req_id],
            sampled_token_ids=[[11]],
            aux_output_connector_output={req_id: AuxRequestOutput(token_start=start, rows=ROUTES[start:4])},
        ),
    )[0].outputs

    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False)
    processor.add_request(request, prompt=None)
    [final] = processor.process_outputs([output]).request_outputs
    [completion] = final.outputs
    assert final.finished
    assert completion.finish_reason == "length"
    assert list(completion.token_ids) == [11]
    np.testing.assert_array_equal(completion.routed_experts, ROUTES[prompt_start:4], strict=True)


def test_stop_token_trims_routing_rows_from_speculative_step() -> None:
    scheduler = _scheduler()
    request = _add_request(scheduler, max_tokens=5, prompt_start=2, stop_token_ids=[13])
    req_id = request.request_id
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False)
    processor.add_request(request, prompt=None)

    prefill = _step(scheduler, request, [11], {req_id: AuxRequestOutput(token_start=2, rows=ROUTES[2:4])})
    assert not processor.process_outputs(prefill[0].outputs).request_outputs
    scheduler.update_draft_token_ids(DraftTokenIds([req_id], [[12, 13]]))
    scheduled = scheduler.schedule()
    assert scheduled.scheduled_spec_decode_tokens == {req_id: [12, 13]}
    assert scheduled.num_scheduled_tokens == {req_id: 3}
    metadata = scheduled.aux_output_connector_metadata
    assert metadata is not None
    assert metadata.requests == {req_id: 4}

    # The worker forwarded the previous sample and both drafts before the stop check.
    worker_rows = np.arange(16, 28, dtype=np.uint8).reshape(3, 2, 2)
    [output] = scheduler.update_from_output(
        scheduled,
        OmniModelRunnerOutput(
            req_ids=[req_id],
            sampled_token_ids=[[12, 13, 14]],
            aux_output_connector_output={req_id: AuxRequestOutput(token_start=4, rows=worker_rows)},
        ),
    )[0].outputs
    assert output.new_token_ids == [12, 13]
    assert output.finish_reason == FinishReason.STOP
    assert output.stop_reason == 13
    np.testing.assert_array_equal(output.routed_experts, ROUTES[4:6], strict=True)

    [final] = processor.process_outputs([output]).request_outputs
    [completion] = final.outputs
    assert final.finished
    assert list(completion.token_ids) == [11, 12, 13]
    np.testing.assert_array_equal(completion.routed_experts, ROUTES[2:6], strict=True)


def test_routed_experts_follow_request_ids_and_skip_aborted_requests() -> None:
    scheduler = _scheduler()
    a = _add_request(scheduler, request_id="a", max_tokens=2).request_id
    b = _add_request(scheduler, request_id="b", prompt=(5, 6), max_tokens=2).request_id
    other_routes = ROUTES[:2] + 24
    first = scheduler.schedule()
    outputs = scheduler.update_from_output(
        first,
        OmniModelRunnerOutput(
            req_ids=[b, a],
            sampled_token_ids=[[21], [11]],
            aux_output_connector_output={
                b: AuxRequestOutput(token_start=0, rows=other_routes),
                a: AuxRequestOutput(token_start=0, rows=ROUTES[:4]),
            },
        ),
    )
    by_id = {out.request_id: out for out in outputs[0].outputs}
    assert by_id[a].new_token_ids == [11]
    assert by_id[b].new_token_ids == [21]
    np.testing.assert_array_equal(by_id[a].routed_experts, ROUTES[:4])
    np.testing.assert_array_equal(by_id[b].routed_experts, other_routes)

    second = scheduler.schedule()
    scheduler.finish_requests(b, RequestStatus.FINISHED_ABORTED)
    outputs = scheduler.update_from_output(
        second,
        OmniModelRunnerOutput(
            req_ids=[b, a],
            sampled_token_ids=[[22], [12]],
            aux_output_connector_output={a: AuxRequestOutput(token_start=4, rows=ROUTES[4:5])},
        ),
    )
    by_id = {out.request_id: out for out in outputs[0].outputs}
    np.testing.assert_array_equal(by_id[a].routed_experts, ROUTES[4:5])
    assert by_id[b].finish_reason == FinishReason.ABORT
    assert by_id[b].routed_experts is None


@pytest.mark.parametrize("abort", [False, True], ids=["length", "abort"])
def test_finished_route_capture_releases_request_before_next_schedule(abort: bool) -> None:
    scheduler = _scheduler()
    first = _add_request(scheduler, request_id="first", max_tokens=2 if abort else 1)
    _step(scheduler, first, [11], {"first": AuxRequestOutput(token_start=0, rows=ROUTES[:4])})
    if abort:
        scheduler.finish_requests(first.request_id, RequestStatus.FINISHED_ABORTED)

    cleanup = scheduler.schedule()
    assert cleanup.aux_output_connector_metadata.finished_requests == ("first",)
    assert not cleanup.num_scheduled_tokens
    cleanup_output = scheduler.update_from_output(cleanup, OmniModelRunnerOutput(req_ids=[], sampled_token_ids=[]))
    if abort:
        [aborted] = cleanup_output[0].outputs
        assert aborted.request_id == first.request_id
        assert aborted.finish_reason == FinishReason.ABORT

    second = _add_request(scheduler, request_id="second", prompt=(5, 6), max_tokens=1)
    scheduled = scheduler.schedule()
    assert scheduled.aux_output_connector_metadata.finished_requests == ()
    assert scheduled.aux_output_connector_metadata.requests == {second.request_id: 0}
    rows = ROUTES[4:6]
    outputs = scheduler.update_from_output(
        scheduled,
        OmniModelRunnerOutput(
            req_ids=[second.request_id],
            sampled_token_ids=[[22]],
            aux_output_connector_output={second.request_id: AuxRequestOutput(token_start=0, rows=rows)},
        ),
    )
    [output] = outputs[0].outputs
    assert output.finish_reason == FinishReason.LENGTH
    np.testing.assert_array_equal(output.routed_experts, rows, strict=True)


@pytest.mark.parametrize("output_type", ["text", "latent"])
def test_chunked_prefill_emits_routes_with_the_first_sample(output_type: str) -> None:
    scheduler = _scheduler(output_type=output_type, max_num_batched_tokens=4)
    request = _add_request(scheduler, prompt=(1, 2, 3, 4, 5, 6), max_tokens=1)

    hidden = torch.arange(8).reshape(4, 2)
    first = _step(scheduler, request, [], {}, pooler_output=[{"hidden": hidden}] if output_type == "latent" else None)
    if output_type == "latent":
        [partial] = first[0].outputs
        assert partial.new_token_ids == []
        assert partial.finish_reason is None
        assert partial.routed_experts is None
        torch.testing.assert_close(deserialize_additional_information(partial.pooling_output_payload)["hidden"], hidden)
    else:
        assert first == {}

    outputs = _step(scheduler, request, [11], {request.request_id: AuxRequestOutput(token_start=0, rows=ROUTES)})
    [output] = outputs[0].outputs
    assert output.new_token_ids == [11]
    assert output.finish_reason == FinishReason.LENGTH
    np.testing.assert_array_equal(output.routed_experts, ROUTES, strict=True)


@pytest.mark.parametrize("aux", [None, {}], ids=["no-output", "no-request"])
def test_missing_enabled_aux_output_does_not_silently_succeed(aux: dict[str, AuxRequestOutput] | None) -> None:
    scheduler = _scheduler()
    request = _add_request(scheduler)

    with pytest.raises(AssertionError, match="auxiliary output worker output is missing"):
        _step(scheduler, request, [11], aux)


def test_model_error_survives_missing_routes() -> None:
    scheduler = _scheduler()
    request = _add_request(scheduler)

    outputs = _step(scheduler, request, [], None, request_errors={request.request_id: "synthetic model error"})

    [output] = outputs[0].outputs
    assert output.finish_reason == FinishReason.ERROR
    assert output.stop_reason == "synthetic model error"
    assert output.routed_experts is None

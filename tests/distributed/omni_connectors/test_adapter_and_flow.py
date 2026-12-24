# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec, OmniTransferConfig
from vllm_omni.distributed.omni_connectors.utils.initialization import get_connectors_config_for_stage
from vllm_omni.engine.stage_init_utils import get_stage_connector_spec

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_get_connectors_for_stage():
    """Test filtering logic for stage config."""
    # Config has edges: 0->1, 1->2
    config = OmniTransferConfig(connectors={("0", "1"): ConnectorSpec(name="C1"), ("1", "2"): ConnectorSpec(name="C2")})

    # Get config for Stage 1
    # Stage 1 receives from 0 (input) and sends to 2 (output)
    # get_connectors_config_for_stage ONLY returns INPUT connectors for the worker to initialize

    stage_config = get_connectors_config_for_stage(config, stage_id=1)

    # Should contain "from_stage_0"
    assert "from_stage_0" in stage_config
    assert stage_config["from_stage_0"]["spec"]["name"] == "C1"

    # Should NOT contain "from_stage_1" or related to output
    assert "from_stage_1" not in stage_config

    # Verify Stage 2
    stage_2_config = get_connectors_config_for_stage(config, stage_id=2)
    assert "from_stage_1" in stage_2_config
    assert stage_2_config["from_stage_1"]["spec"]["name"] == "C2"


@pytest.mark.parametrize("async_chunk", [False, True])
def test_outgoing_stage_uses_sender_connector_spec(async_chunk: bool):
    config = OmniTransferConfig(
        connectors={
            ("1", "2"): ConnectorSpec(
                name="SharedMemoryConnector",
                extra={"codec_chunk_frames": 25},
            )
        }
    )

    spec = get_stage_connector_spec(config, stage_id=1, async_chunk=async_chunk)

    assert spec["name"] == "SharedMemoryConnector"
    assert spec["extra"] == {"codec_chunk_frames": 25, "role": "sender"}


def test_full_payload_consumer_uses_receiver_connector_spec():
    config = OmniTransferConfig(
        connectors={
            ("1", "2"): ConnectorSpec(
                name="SharedMemoryConnector",
                extra={"codec_chunk_frames": 25},
            )
        }
    )

    spec = get_stage_connector_spec(config, stage_id=2, async_chunk=False)

    assert spec["name"] == "SharedMemoryConnector"
    assert spec["extra"] == {"codec_chunk_frames": 25, "role": "receiver"}


@pytest.mark.parametrize("stage_id", [0, 1])
@pytest.mark.parametrize("async_chunk", [False, True])
def test_connectorless_stage_in_partial_connector_pipeline_uses_none_role(stage_id: int, async_chunk: bool):
    from types import SimpleNamespace

    from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_runtime import (
        _should_create_payload_connector,
        needs_omni_connector,
    )
    from vllm_omni.distributed.omni_connectors.utils.config import (
        stage_receives_chunks,
        stage_sends_async_output,
    )

    config = OmniTransferConfig(
        connectors={
            ("2", "3"): ConnectorSpec(
                name="SharedMemoryConnector",
                extra={"codec_chunk_frames": 25},
            )
        }
    )

    spec = get_stage_connector_spec(config, stage_id=stage_id, async_chunk=async_chunk)
    assert spec == {"extra": {"role": "none"}}

    model_config = SimpleNamespace(
        stage_id=stage_id,
        async_chunk=async_chunk,
        stage_connector_config=spec,
    )
    assert stage_receives_chunks(model_config) is False
    assert stage_sends_async_output(model_config) is False
    assert needs_omni_connector(model_config) is False
    assert _should_create_payload_connector(model_config) is False


def _make_streaming_prompt_request(prompt_len: int, output_tokens: list[int], *, num_placeholders: int = 0):
    from types import SimpleNamespace

    prompt = [0] * prompt_len
    all_tokens = [*prompt, *output_tokens]
    request = SimpleNamespace(
        prompt_token_ids=list(prompt),
        _all_token_ids=list(all_tokens),
        _output_token_ids=list(output_tokens),
        num_prompt_tokens=prompt_len,
        num_computed_tokens=len(all_tokens),
        num_output_placeholders=num_placeholders,
        block_hash_updates=0,
    )
    request.update_block_hashes = lambda: setattr(request, "block_hash_updates", request.block_hash_updates + 1)
    return request


@pytest.mark.parametrize("bad_reserve", [0, -1, True, "4"])
def test_streaming_prompt_rejects_invalid_generation_reserve(bad_reserve):
    from vllm_omni.distributed.omni_connectors.adapter import construct_next_stage_streaming_input_prompt

    request = _make_streaming_prompt_request(4, [])
    payload = {"meta": {"next_stage_prompt_len": 4, "next_stage_generation_tokens": bad_reserve}}
    with pytest.raises(ValueError, match="next_stage_generation_tokens must be a positive integer"):
        construct_next_stage_streaming_input_prompt(payload, request, max_model_len=32)


@pytest.mark.parametrize("bad_prompt_len", [0, -2, True, None])
def test_streaming_prompt_rejects_nonpositive_prompt_len_when_capacity_managed(bad_prompt_len):
    from vllm_omni.distributed.omni_connectors.adapter import construct_next_stage_streaming_input_prompt

    request = _make_streaming_prompt_request(4, [])
    payload = {"meta": {"next_stage_prompt_len": bad_prompt_len, "next_stage_generation_tokens": 8}}
    with pytest.raises(ValueError, match="positive next_stage_prompt_len"):
        construct_next_stage_streaming_input_prompt(payload, request, max_model_len=32)


def test_streaming_prompt_rejects_fresh_overflow_and_rollover_without_window():
    from vllm_omni.distributed.omni_connectors.adapter import construct_next_stage_streaming_input_prompt

    request = _make_streaming_prompt_request(10, [1, 2])
    with pytest.raises(ValueError, match="fresh streaming prompt plus generation reserve exceeds max_model_len"):
        construct_next_stage_streaming_input_prompt(
            {"meta": {"next_stage_prompt_len": 25, "next_stage_generation_tokens": 8}},
            request,
            max_model_len=32,
        )

    with pytest.raises(ValueError, match="requires window_size=1"):
        construct_next_stage_streaming_input_prompt(
            {"meta": {"next_stage_prompt_len": 15, "next_stage_generation_tokens": 8}},
            request,
            max_model_len=32,
            recompute_previous_chunks=0,
        )


def test_streaming_prompt_exact_fit_and_multi_rollover_with_placeholders():
    from vllm_omni.distributed.omni_connectors.adapter import (
        _MAX_PREVIOUS_CHUNK_GENERATION_RESERVE,
        construct_next_stage_streaming_input_prompt,
    )

    # Exact-fit boundary: computed(12) + prompt(12) + reserve(8) == limit(32) extends without rollover.
    request = _make_streaming_prompt_request(10, [101, 102])
    fit_payload = {"meta": {"next_stage_prompt_len": 12, "next_stage_generation_tokens": 8}}
    replaced = construct_next_stage_streaming_input_prompt(
        fit_payload,
        request,
        max_model_len=32,
        previous_condition_len=10,
        previous_condition_seq=0,
        condition_seq=1,
        recompute_previous_chunks=1,
        recompute_on_capacity=True,
    )
    assert replaced is False
    assert fit_payload["meta"]["streaming_prompt_recompute"] is False
    assert request.num_prompt_tokens == 24
    assert request.num_computed_tokens == 12
    assert request.block_hash_updates == 1

    # Overflow triggers one-chunk rollover while deducting uncomputed output placeholders.
    request._all_token_ids = [*request.prompt_token_ids, 201, 202, 203, 999]
    request._output_token_ids = [201, 202, 203, 999]
    request.num_computed_tokens = 28
    request.num_output_placeholders = 1
    rollover_payload = {"meta": {"next_stage_prompt_len": 8, "next_stage_generation_tokens": 6}}
    replaced = construct_next_stage_streaming_input_prompt(
        rollover_payload,
        request,
        max_model_len=32,
        previous_condition_len=12,
        previous_condition_seq=1,
        condition_seq=2,
        recompute_previous_chunks=1,
        recompute_on_capacity=True,
    )
    assert replaced is True
    assert rollover_payload["meta"]["streaming_prompt_recompute"] is True
    assert rollover_payload["meta"]["streaming_condition_seq"] == 2
    assert rollover_payload["ids"]["streaming_prompt_previous_codes"] == [201, 202, 203]
    assert request.num_prompt_tokens == 12 + 3 + 8
    assert request.num_computed_tokens == 0
    assert request._output_token_ids == []

    # Second rollover sequence retains a turn-end codec tail up to _MAX_PREVIOUS_CHUNK_GENERATION_RESERVE - 1.
    tail = list(range(10, 10 + _MAX_PREVIOUS_CHUNK_GENERATION_RESERVE - 1))
    long_request = _make_streaming_prompt_request(6, tail)
    second_rollover = {"meta": {"next_stage_prompt_len": 6, "next_stage_generation_tokens": 8}}
    replaced = construct_next_stage_streaming_input_prompt(
        second_rollover,
        long_request,
        max_model_len=200,
        previous_condition_len=6,
        previous_condition_seq=2,
        condition_seq=3,
        recompute_previous_chunks=1,
        recompute_on_capacity=False,
    )
    assert replaced is True
    assert second_rollover["ids"]["streaming_prompt_previous_codes"] == tail
    assert long_request.num_prompt_tokens == 6 + len(tail) + 6

    # Exceeding _MAX_PREVIOUS_CHUNK_GENERATION_RESERVE - 1 is rejected.
    too_many = _make_streaming_prompt_request(6, list(range(_MAX_PREVIOUS_CHUNK_GENERATION_RESERVE)))
    with pytest.raises(ValueError, match="retained too many codec tokens"):
        construct_next_stage_streaming_input_prompt(
            {"meta": {"next_stage_prompt_len": 6, "next_stage_generation_tokens": 8}},
            too_many,
            max_model_len=300,
            previous_condition_len=6,
            previous_condition_seq=3,
            condition_seq=4,
            recompute_previous_chunks=1,
            recompute_on_capacity=False,
        )


def test_streaming_prompt_explicit_replacement_resets_kv_prefix():
    from vllm_omni.distributed.omni_connectors.adapter import construct_next_stage_streaming_input_prompt

    request = _make_streaming_prompt_request(10, [1, 2, 3])
    payload = {
        "meta": {
            "replace_streaming_prompt": True,
            "next_stage_prompt_len": 5,
            "next_stage_generation_tokens": 4,
        }
    }
    replaced = construct_next_stage_streaming_input_prompt(
        payload,
        request,
        max_model_len=16,
        recompute_previous_chunks=0,
    )
    assert replaced is True
    assert payload["meta"]["streaming_prompt_recompute"] is False
    assert request.prompt_token_ids == [0] * 5
    assert request._all_token_ids == [0] * 5
    assert request._output_token_ids == []
    assert request.num_prompt_tokens == 5
    assert request.num_computed_tokens == 0
    assert request.block_hash_updates == 1

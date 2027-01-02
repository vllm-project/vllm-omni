# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock

import msgspec
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.engine import EngineCoreRequest

from vllm_omni.config.endpoint_policy import shutdown_unsupported_routes
from vllm_omni.engine.messages import NextStageInputMessage, OutputMessage
from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.entrypoints.openai import api_server
from vllm_omni.entrypoints.openai.protocol.run import RunRequest
from vllm_omni.entrypoints.openai.serving_run import (
    ServingRun,
    decode_output,
    decode_stage_input,
    encode_payload,
    run_endpoint_restrictions,
)
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.lora.request import LoRARequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_PROMPT = {"prompt": "hi"}


def _next_stage_input(requests: list[EngineCoreRequest] | None = None) -> NextStageInputMessage:
    return NextStageInputMessage(
        request_id="req-run",
        source_stage_id=0,
        receiver_stage_id=1,
        requests=requests or [],
        submit_kwargs=None,
        stage_output=None,
        prompt=_PROMPT,
        sampling_params_list=[SamplingParams(), SamplingParams()],
    )


def _engine_client(response: NextStageInputMessage | OutputMessage | None = None) -> SimpleNamespace:
    """A two-stage LLM engine client whose run calls return ``response`` (by default, a stage 1 input)."""
    response = response or _next_stage_input()
    return SimpleNamespace(
        stage_configs=[SimpleNamespace(stage_type="llm")] * 2,
        run_entry_stage=AsyncMock(return_value=response),
        run_downstream_stage=AsyncMock(return_value=response),
    )


def _run_client(engine_client: SimpleNamespace | None = None) -> TestClient:
    """A client for an app with the API router, serving /v1/run with ``engine_client``."""
    app = FastAPI()
    app.include_router(api_server.router)
    app.state.run_serving = ServingRun(engine_client or _engine_client())
    return TestClient(app)


def test_stage_input_round_trips_llm_receiver():
    """Ensure an LLM receiver's requests, including omni-only fields, survive encoding."""
    request = build_engine_core_request_from_tokens("req-run", {"prompt_token_ids": [7]}, SamplingParams(max_tokens=9))
    request.additional_information = serialize_additional_information({"codes": torch.arange(2)})
    stage_input = _next_stage_input([request])
    assert decode_stage_input(encode_payload(stage_input), ("llm", "llm")) == stage_input


@pytest.mark.parametrize("adapter_count", [0, 1, 2])
def test_stage_input_round_trips_sampling_params(adapter_count):
    """Ensure a stage's sampling params (including complex types) survive encoding."""
    adapters = [
        LoRARequest(lora_name=f"adapter-{index}", lora_int_id=index + 1, lora_path=f"/adapter-{index}")
        for index in range(adapter_count)
    ]
    if adapter_count == 1:
        lora_request = adapters[0]
        lora_scale = 0.7
    else:
        lora_request = adapters
        lora_scale = [0.3, 0.8][:adapter_count]
    stage_input = msgspec.structs.replace(
        _next_stage_input(),
        sampling_params_list=[
            SamplingParams(structured_outputs=StructuredOutputsParams(json={"type": "object"})),
            OmniDiffusionSamplingParams(
                lora_request=lora_request,
                lora_scale=lora_scale,
            ),
        ],
    )
    decoded = decode_stage_input(encode_payload(stage_input), ("llm", "diffusion"))
    assert decoded.sampling_params_list == stage_input.sampling_params_list


def test_non_final_call_returns_only_next_stage_id_and_stage_input():
    """Ensure a call that yields returns only the next stage's id and its encoded input, with no output key."""
    next_stage_input = _next_stage_input()
    body = _run_client(_engine_client(next_stage_input)).post("/v1/run", json={"stage_input": _PROMPT}).json()
    assert set(body) == {"stage_id", "stage_input"}
    assert body["stage_id"] == next_stage_input.receiver_stage_id
    assert decode_stage_input(body["stage_input"], ("llm", "llm")) == next_stage_input


@pytest.mark.asyncio
async def test_final_call_returns_encoded_output():
    """Ensure the final stage's call returns its raw output, encoded with the audio on its completion output."""
    audio = torch.arange(4.0)
    completion = CompletionOutput(index=0, text="", token_ids=[], cumulative_logprob=None, logprobs=None)
    completion.multimodal_output = {"audio": audio}
    final_output = RequestOutput(
        request_id="run-final",
        prompt=None,
        prompt_token_ids=[],
        prompt_logprobs=None,
        outputs=[completion],
        finished=True,
    )
    serving = ServingRun(
        _engine_client(OutputMessage(request_id="run-final", stage_id=1, engine_outputs=final_output, finished=True))
    )
    request = RunRequest(stage_id=1, stage_input=encode_payload(_next_stage_input()))
    response = await serving.run(request, request_id="run-final")
    output = decode_output(response.output)
    assert type(output) is RequestOutput
    assert torch.equal(output.outputs[0].multimodal_output["audio"], audio)


@pytest.mark.asyncio
async def test_entry_stage_call_rejects_encoded_stage_input():
    """Ensure stage 0 rejects an encoded stage input instead of running it as a text prompt."""
    engine_client = _engine_client()
    request = RunRequest(stage_id=0, stage_input=encode_payload(_next_stage_input()))
    with pytest.raises(OmniClientError):
        await ServingRun(engine_client).run(request, request_id="run-bad")
    engine_client.run_entry_stage.assert_not_awaited()


@pytest.mark.asyncio
async def test_downstream_stage_call_rejects_stage_input_built_for_another_stage():
    """Ensure a call is rejected when its stage_input was built for a different stage than its stage_id."""
    engine_client = _engine_client()
    stage_input = _next_stage_input()
    request = RunRequest(stage_id=stage_input.receiver_stage_id + 1, stage_input=encode_payload(stage_input))
    with pytest.raises(OmniClientError):
        await ServingRun(engine_client).run(request, request_id="run-bad")
    engine_client.run_downstream_stage.assert_not_awaited()


@pytest.mark.asyncio
async def test_downstream_stage_call_rejects_sampling_params():
    """Ensure a downstream call can't set sampling params, since its stage_input already carries them."""
    engine_client = _engine_client()
    request = RunRequest(stage_id=1, stage_input=encode_payload(_next_stage_input()), sampling_params=[{}])
    with pytest.raises(OmniClientError):
        await ServingRun(engine_client).run(request, request_id="run-bad")
    engine_client.run_downstream_stage.assert_not_awaited()


@pytest.mark.asyncio
async def test_call_forwards_requested_replica_to_current_stage():
    engine_client = _engine_client()
    serving = ServingRun(engine_client)

    await serving.run(RunRequest(stage_input=_PROMPT, replica_id=1), request_id="run-entry")
    assert engine_client.run_entry_stage.call_args.kwargs["requested_replica_id"] == 1

    await serving.run(
        RunRequest(stage_id=1, stage_input=encode_payload(_next_stage_input()), replica_id=0),
        request_id="run-downstream",
    )
    assert engine_client.run_downstream_stage.call_args.kwargs["requested_replica_id"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("replica_id", [None, 0, 1])
async def test_entry_stage_forwards_none_and_nonnegative_replica_ids(replica_id: int | None):
    engine_client = _engine_client()

    await ServingRun(engine_client).run(
        RunRequest(stage_input=_PROMPT, replica_id=replica_id),
        request_id="run-entry",
    )

    assert engine_client.run_entry_stage.call_args.kwargs["requested_replica_id"] == replica_id


@pytest.mark.parametrize("replica_id", ["abc", "1", 1.5, True, -1])
def test_run_request_rejects_non_strict_or_negative_replica_id(replica_id):
    with pytest.raises(ValidationError):
        RunRequest(stage_input=_PROMPT, replica_id=replica_id)


def test_run_route_returns_400_for_malformed_stage_input():
    """Ensure a stage_input that isn't a valid payload is a client error, not a server error."""
    response = _run_client().post("/v1/run", json={"stage_id": 1, "stage_input": "not a payload"})
    assert response.status_code == 400


@pytest.mark.parametrize(
    "stage_ids",
    [{"receiver_stage_id": 9999}, {"receiver_stage_id": -1}, {"receiver_stage_id": "1"}, {"source_stage_id": 1}],
)
def test_run_route_returns_400_for_stage_ids_outside_pipeline(stage_ids):
    """Ensure a stage_input whose source stage doesn't precede a receiver in the pipeline is a client error."""
    stage_input = msgspec.structs.replace(_next_stage_input(), **stage_ids)
    body = {"stage_id": stage_input.receiver_stage_id, "stage_input": encode_payload(stage_input)}
    response = _run_client().post("/v1/run", json=body)
    assert response.status_code == 400


def test_run_route_keeps_client_error_status():
    """Ensure a client error raised during a run call keeps its status code."""
    status_code = 422
    engine_client = _engine_client()
    engine_client.run_entry_stage.side_effect = OmniClientError("bad prompt", status_code=status_code)
    response = _run_client(engine_client).post("/v1/run", json={"stage_input": _PROMPT})
    assert response.status_code == status_code


def test_invalid_requested_replica_only_fails_that_http_request():
    engine_client = _engine_client()

    async def route_entry(*_args, requested_replica_id, **_kwargs):
        if requested_replica_id == 99:
            raise OmniClientError("replica_id 99 does not exist")
        return _next_stage_input()

    engine_client.run_entry_stage.side_effect = route_entry
    client = _run_client(engine_client)

    invalid = client.post("/v1/run", json={"stage_input": _PROMPT, "replica_id": 99})
    valid = client.post("/v1/run", json={"stage_input": _PROMPT, "replica_id": 0})

    assert invalid.status_code == 400
    assert "replica_id 99 does not exist" in invalid.json()["detail"]
    assert valid.status_code == 200
    assert engine_client.run_entry_stage.await_count == 2


@pytest.mark.parametrize("value", ["", "0"])
def test_run_route_rejects_calls_unless_enabled_by_env(monkeypatch: pytest.MonkeyPatch, value: str):
    """Ensure /v1/run returns 400 naming VLLM_OMNI_ENABLE_RUN_ENDPOINT unless that variable turns it on."""
    monkeypatch.setenv("VLLM_OMNI_ENABLE_RUN_ENDPOINT", value)
    client = _run_client()
    shutdown_unsupported_routes(client.app, run_endpoint_restrictions())

    response = client.post("/v1/run", json={"stage_input": _PROMPT})

    assert response.status_code == 400
    assert "VLLM_OMNI_ENABLE_RUN_ENDPOINT" in response.text


def test_run_route_serves_calls_when_enabled_by_env(monkeypatch: pytest.MonkeyPatch):
    """Ensure /v1/run serves calls when VLLM_OMNI_ENABLE_RUN_ENDPOINT=1."""
    monkeypatch.setenv("VLLM_OMNI_ENABLE_RUN_ENDPOINT", "1")
    client = _run_client()
    shutdown_unsupported_routes(client.app, run_endpoint_restrictions())

    response = client.post("/v1/run", json={"stage_input": _PROMPT})

    assert response.status_code == 200


def test_stage_input_non_map_returns_400():
    """A valid MessagePack payload that is not a map must return HTTP 400, not HTTP 500."""
    client = _run_client()
    for payload in ([], 42):
        encoded = base64.standard_b64encode(msgspec.msgpack.encode(payload)).decode("ascii")
        response = client.post("/v1/run", json={"stage_id": 1, "stage_input": encoded})
        assert response.status_code == 400, response.json()
        assert "stage_input must decode to a map" in response.json().get("detail", "")


def test_stage_input_map_round_trips_with_test_client():
    """A valid map stage_input is still accepted by the run endpoint through ServingRun."""
    stage_input = _next_stage_input()
    response = _run_client().post(
        "/v1/run",
        json={"stage_id": stage_input.receiver_stage_id, "stage_input": encode_payload(stage_input)},
    )
    assert response.status_code == 200, response.json()

def test_stage_input_unknown_field_or_wrong_type_returns_400():
    """A map with an unknown field or a wrongly typed field must return HTTP 400, not HTTP 500."""
    stage_input = _next_stage_input()
    decoded = msgspec.msgpack.decode(base64.standard_b64decode(encode_payload(stage_input)))
    assert isinstance(decoded, dict)
    for bad in ({**decoded, "unexpected_field": 1}, {**decoded, "requests": None}):
        encoded = base64.standard_b64encode(msgspec.msgpack.encode(bad)).decode("ascii")
        response = _run_client().post(
            "/v1/run", json={"stage_id": stage_input.receiver_stage_id, "stage_input": encoded}
        )
        assert response.status_code == 400, response.json()
    # The unmodified map still works, so the check rejects only bad input.
    ok = _run_client().post(
        "/v1/run", json={"stage_id": stage_input.receiver_stage_id, "stage_input": encode_payload(stage_input)}
    )
    assert ok.status_code == 200, ok.json()

def _raw_decoded_stage_input() -> dict:
    """Return the decoded MessagePack map for a valid stage input."""
    stage_input = _next_stage_input()
    decoded = msgspec.msgpack.decode(base64.standard_b64decode(encode_payload(stage_input)))
    assert isinstance(decoded, dict)
    return decoded


def _encode_map(mapping: dict) -> str:
    return base64.standard_b64encode(msgspec.msgpack.encode(mapping)).decode("ascii")


def test_decode_stage_input_rejects_integer_keys():
    """A map with integer keys must raise ValueError, not TypeError."""
    encoded = _encode_map({1: "x", 2: "y"})
    with pytest.raises(ValueError, match="stage_input keys must be strings"):
        decode_stage_input(encoded, ("llm", "llm"))


def test_decode_stage_input_rejects_mixed_keys():
    """A map with string and integer keys must raise ValueError, not TypeError."""
    encoded = _encode_map({**_raw_decoded_stage_input(), 1: "x"})
    with pytest.raises(ValueError, match="stage_input keys must be strings"):
        decode_stage_input(encoded, ("llm", "llm"))


def test_decode_stage_input_rejects_requests_none():
    """A map with requests set to None must raise ValueError naming requests."""
    encoded = _encode_map({**_raw_decoded_stage_input(), "requests": None})
    with pytest.raises(ValueError, match="requests"):
        decode_stage_input(encoded, ("llm", "llm"))


def test_decode_stage_input_rejects_bad_receiver_stage_id_type():
    """A receiver_stage_id that is not a strict int must raise ValueError naming the field."""
    for receiver_stage_id in (True, "1"):
        encoded = _encode_map({**_raw_decoded_stage_input(), "receiver_stage_id": receiver_stage_id})
        with pytest.raises(ValueError, match="receiver_stage_id"):
            decode_stage_input(encoded, ("llm", "llm"))


def test_decode_stage_input_rejects_bad_sampling_params_list():
    """sampling_params_list must be a list of dicts with one entry per stage."""
    decoded = _raw_decoded_stage_input()
    for sampling_params_list in ("not-a-list", [{}], [None, {}]):
        encoded = _encode_map({**decoded, "sampling_params_list": sampling_params_list})
        with pytest.raises(ValueError, match="sampling_params_list"):
            decode_stage_input(encoded, ("llm", "llm"))


def test_decode_stage_input_accepts_valid_map():
    """A valid map still decodes through the field checks."""
    decoded = decode_stage_input(encode_payload(_next_stage_input()), ("llm", "llm"))
    assert decoded.receiver_stage_id == 1
    assert decoded.requests == []


def test_stage_input_integer_keys_returns_400():
    """A map with integer keys must return HTTP 400, not HTTP 500."""
    response = _run_client().post("/v1/run", json={"stage_id": 1, "stage_input": _encode_map({1: "x", 2: "y"})})
    assert response.status_code == 400, response.json()
    assert "stage_input keys must be strings" in response.json().get("detail", "")


def test_stage_input_mixed_keys_returns_400():
    """A map with string and integer keys must return HTTP 400, not HTTP 500."""
    encoded = _encode_map({**_raw_decoded_stage_input(), 1: "x"})
    response = _run_client().post("/v1/run", json={"stage_id": 1, "stage_input": encoded})
    assert response.status_code == 400, response.json()
    assert "stage_input keys must be strings" in response.json().get("detail", "")


def test_stage_input_requests_none_returns_400():
    """A map with requests set to None must return HTTP 400, not HTTP 500."""
    encoded = _encode_map({**_raw_decoded_stage_input(), "requests": None})
    response = _run_client().post("/v1/run", json={"stage_id": 1, "stage_input": encoded})
    assert response.status_code == 400, response.json()
    assert "requests" in response.json().get("detail", "")


def test_stage_input_valid_map_reaches_downstream_engine():
    """A valid map still returns HTTP 200 and reaches the downstream engine."""
    stage_input = _next_stage_input()
    engine_client = _engine_client()
    response = _run_client(engine_client).post(
        "/v1/run",
        json={"stage_id": stage_input.receiver_stage_id, "stage_input": encode_payload(stage_input)},
    )
    assert response.status_code == 200, response.json()
    engine_client.run_downstream_stage.assert_awaited_once()

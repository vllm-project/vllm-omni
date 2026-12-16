# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Client-side round trip of the MiniMax H3 standalone encoder output."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import FinishReason

from vllm_omni.data_entry_keys import flatten_payload
from vllm_omni.engine.messages import OutputMessage
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.openai import api_server
from vllm_omni.entrypoints.openai.serving_run import ServingRun, decode_output, encode_payload
from vllm_omni.model_executor.models.minimax_h3.conditioning import (
    MINIMAX_H3_ENCODER_LAYOUT_KEY,
    MINIMAX_H3_ENCODER_REQUEST_KEY,
    MiniMaxH3EncoderConditioning,
    MiniMaxH3EncoderMediaConditioning,
)
from vllm_omni.model_executor.models.minimax_h3.encoder import (
    _MEDIA_CONDITIONING_CACHE_KEY,
    MiniMaxH3StandaloneEncoder,
)
from vllm_omni.model_executor.stage_input_processors.minimax_h3 import prepare_standalone_encoder_prompt
from vllm_omni.outputs.output_processor import OmniRequestState
from vllm_omni.utils.mm_outputs import build_mm_cpu
from vllm_omni.worker_v2.omni_ar_model_runner import OmniARModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _conditioning(with_media: bool) -> MiniMaxH3EncoderConditioning:
    if not with_media:
        return MiniMaxH3EncoderConditioning(
            hidden_states=torch.randn(3, 5120, dtype=torch.bfloat16),
            token_tags=torch.tensor([1, 0, 1], dtype=torch.int64),
            task="t2va",
            height=256,
            width=448,
            num_frames=17,
            latent_t=5,
            audio_t=10,
        )
    return MiniMaxH3EncoderConditioning(
        hidden_states=torch.randn(4, 5120, dtype=torch.bfloat16),
        token_tags=torch.tensor([1, 1, 0, 0], dtype=torch.int64),
        task="ref2va",
        height=256,
        width=448,
        num_frames=17,
        latent_t=5,
        audio_t=10,
        visual_condition=torch.arange(12 * 96, dtype=torch.float32).reshape(12, 96),
        visual_condition_shapes=((1, 4, 4), (2, 4, 4)),
        audio_condition=torch.arange(10 * 32, dtype=torch.float32).reshape(10, 32),
        audio_condition_lengths=(3, 2),
        ref_blocks=(
            {"kind": "image", "latent_t": 1, "latent_h": 4, "latent_w": 4},
            {"kind": "video_audio", "ref_audio_t": 3, "latent_t": 2, "latent_h": 4, "latent_w": 4},
            {"kind": "audio", "ref_audio_t": 2},
        ),
        keyframe_frame_indices=(0, 16),
    )


def _runner_payload(payload: dict) -> dict:
    # Encoder.make_omni_output emits dotted private layout metadata and [N, 1]
    # token roles; the runner flattens the nested categories.
    payload = dict(payload)
    payload[f"kv_metadata.{MINIMAX_H3_ENCODER_LAYOUT_KEY}"] = payload.pop("kv_metadata")[MINIMAX_H3_ENCODER_LAYOUT_KEY]
    payload["meta"] = {"token_role_ids": payload["meta"]["token_role_ids"].reshape(-1, 1)}
    return flatten_payload(payload)


def _request_state(num_tokens: int) -> OmniRequestState:
    return OmniRequestState(
        request_id="r",
        external_req_id="r",
        parent_req=None,
        request_index=0,
        lora_request=None,
        output_kind=RequestOutputKind.CUMULATIVE,
        prompt=None,
        prompt_token_ids=list(range(num_tokens)),
        prompt_embeds=None,
        logprobs_processor=None,
        detokenizer=None,
        max_tokens_param=None,
        arrival_time=0.0,
        queue=None,
        collect_stats=False,
        stream_interval=1,
    )


@pytest.mark.parametrize("with_media", [False, True])
def test_standalone_encoder_run_output_decodes_to_nested_payload(with_media):
    original = _conditioning(with_media)
    expected = original.to_omni_payload()
    runner = _runner_payload(expected)
    client_keys = MiniMaxH3StandaloneEncoder.omni_client_multimodal_output_keys
    assert set(runner) == set(client_keys)
    state = _request_state(original.hidden_states.shape[0])
    state.add_multimodal_tensor({key: runner[key] for key in client_keys}, mm_type=None)
    request_output = state.make_request_output([0], None, FinishReason.LENGTH, None)
    assert request_output is not None
    result = decode_output(encode_payload(request_output))
    payload = result.outputs[0].multimodal_output
    assert "hidden" not in payload
    assert "hidden_states.output" not in payload
    features = payload["hidden_states"]["output"]
    assert features.dtype == torch.bfloat16
    assert features.ndim == 2 and features.shape[1] == 5120
    torch.testing.assert_close(features, expected["hidden_states"]["output"], rtol=0, atol=0)
    torch.testing.assert_close(
        payload["meta"]["token_role_ids"].reshape(-1),
        expected["meta"]["token_role_ids"].reshape(-1),
        rtol=0,
        atol=0,
    )
    for key in ("embedding", "speech_feat"):
        torch.testing.assert_close(payload["embed"][key], expected["embed"][key], rtol=0, atol=0)
    conditioning = MiniMaxH3EncoderConditioning.from_omni_payload(payload)
    assert conditioning.token_tags.shape[0] == features.shape[0]
    for name in (
        "task",
        "height",
        "width",
        "num_frames",
        "latent_t",
        "audio_t",
        "visual_condition_shapes",
        "audio_condition_lengths",
        "ref_blocks",
        "keyframe_frame_indices",
    ):
        assert getattr(conditioning, name) == getattr(original, name)


def _publish_encoder_output(original, monkeypatch):
    """Exercise the real make_omni_output plus the runner's pooler payload build."""
    client_keys = MiniMaxH3StandaloneEncoder.omni_client_multimodal_output_keys

    encoder = object.__new__(MiniMaxH3StandaloneEncoder)
    encoder._token_tags = original.token_tags
    encoder._component_leader = True
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None, raising=False)

    info = {
        "meta": {MINIMAX_H3_ENCODER_REQUEST_KEY: {}},
        _MEDIA_CONDITIONING_CACHE_KEY: MiniMaxH3EncoderMediaConditioning(
            task="t2va",
            height=256,
            width=448,
            num_frames=17,
            latent_t=5,
            audio_t=10,
        ),
    }
    output = encoder.make_omni_output(
        original.hidden_states,
        model_intermediate_buffer=[info],
        request_sample_eligible=[True],
    )

    # This single-stage latent deployment publishes the runner's full per-request
    # pooler payload without a client-key partition. Assert the complete,
    # unfiltered key set so an unexpected extra field cannot reach clients
    # unnoticed.
    mm_cpu = build_mm_cpu(output.multimodal_outputs or {})
    num_tokens = original.hidden_states.shape[0]
    [runner_flat] = OmniARModelRunner._build_pooler_output_from_cpu(
        hidden_cpu=None,
        mm_cpu=mm_cpu,
        query_start_loc_np=np.array([0, num_tokens]),
        num_scheduled_tokens=np.array([num_tokens]),
        num_reqs=1,
        engine_output_type="latent",
    )
    assert set(runner_flat) == set(client_keys)

    state = _request_state(num_tokens)
    state.add_multimodal_tensor(runner_flat, mm_type=None)
    request_output = state.make_request_output([0], None, FinishReason.LENGTH, None)
    assert request_output is not None
    return request_output


@pytest.mark.parametrize(
    ("overrides", "status"),
    [
        ({"max_tokens": None, "min_tokens": 2}, 400),
        ({"max_tokens": 2, "ignore_eos": True}, 400),
        ({"max_tokens": None}, 400),
        ({"temperature": 0.0}, 200),
        (None, 200),
    ],
)
def test_standalone_encoder_publication_path_matches_client_contract(monkeypatch, overrides, status):
    original = _conditioning(False)
    expected = original.to_omni_payload()
    omni = object.__new__(AsyncOmni)

    async def submit(*, request_id, prompt, sampling_params_list, **kwargs):
        prepare_standalone_encoder_prompt(prompt, sampling_params_list)
        [sampling] = sampling_params_list
        assert sampling.max_tokens == 1 and not sampling.ignore_eos
        assert sampling.output_kind == RequestOutputKind.FINAL_ONLY
        output = _publish_encoder_output(original, monkeypatch)
        omni.request_states[request_id].queue.put_nowait(
            OutputMessage(request_id=request_id, stage_id=0, engine_outputs=output, finished=True)
        )

    extra_args = {"task": "t2va", "target": {"aspect_ratio": "16:9", "duration_seconds": 4}}
    defaults = {"max_tokens": 1, "temperature": 0.0, "detokenize": False, "extra_args": extra_args}
    omni.engine = SimpleNamespace(
        num_stages=1, stage_configs=[{"default_sampling_params": defaults}], add_request_async=submit
    )
    omni.default_sampling_params_list = [SamplingParams(**defaults)]
    omni.request_states = {}
    omni._final_output_handler = lambda: None
    app = FastAPI()
    app.include_router(api_server.router)
    app.state.run_serving = ServingRun(omni)
    body: dict[str, Any] = {"stage_input": {"prompt": "A quiet lake at sunrise."}}
    if overrides is not None:
        body["sampling_params"] = [{"extra_args": extra_args, **overrides}]
    with TestClient(app) as client:
        response = client.post("/v1/run", json=body)
    assert response.status_code == status, response.text
    if status == 400:
        assert "requires max_tokens=1" in response.json()["detail"]
        return
    result = decode_output(response.json()["output"])
    payload = result.outputs[0].multimodal_output

    features = payload["hidden_states"]["output"]
    assert features.shape[0] == len(result.prompt_token_ids)
    layout = MINIMAX_H3_ENCODER_LAYOUT_KEY
    torch.testing.assert_close(payload["kv_metadata"][layout], expected["kv_metadata"][layout], rtol=0, atol=0)
    torch.testing.assert_close(features, expected["hidden_states"]["output"], rtol=0, atol=0)
    torch.testing.assert_close(
        payload["meta"]["token_role_ids"].reshape(-1),
        expected["meta"]["token_role_ids"].reshape(-1),
        rtol=0,
        atol=0,
    )
    for key in ("embedding", "speech_feat"):
        torch.testing.assert_close(payload["embed"][key], expected["embed"][key], rtol=0, atol=0)
    conditioning = MiniMaxH3EncoderConditioning.from_omni_payload(payload)
    assert conditioning.token_tags.shape[0] == features.shape[0]

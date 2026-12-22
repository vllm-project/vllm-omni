# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from dataclasses import dataclass, field

import numpy as np
import pybase64
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from vllm.config.speech_to_text import SpeechToTextConfig
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import RequestOutputKind

from vllm_omni.entrypoints.hy_simulmt import InferenceRequest, Revision
from vllm_omni.entrypoints.openai.api_server import realtime_websocket
from vllm_omni.entrypoints.openai.hy_simulmt_backend import HySimulMTBackend

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass
class HFConfig:
    architectures: list[str] = field(default_factory=lambda: ["HYV3SpeechForCausalLM"])


@dataclass
class ModelConfig:
    is_encoder_decoder: bool = False
    max_model_len: int = 258
    hf_config: HFConfig = field(default_factory=HFConfig)


class Model:
    def __init__(self):
        self.params = None

    def get_generation_prompt(self, params):
        self.params = params
        return {"prompt": "model-owned-prompt", "multi_modal_data": {"audio": params.audio}}

    def post_process_output(self, text: str, model_config: ModelConfig) -> str:
        assert self.params is not None
        assert model_config is self.params.model_config
        return text.removeprefix("<think></think>")


class Renderer:
    def __init__(self):
        self.prompts = []

    async def render_cmpl_async(self, prompts):
        self.prompts.extend(prompts)
        return [{"type": "token", "prompt_token_ids": [1, 2]}]


class Engine:
    def __init__(self):
        self.calls = []
        self.aborted = []
        self.closed = False
        self.block = None
        self.output = True
        self.finish_reason = "stop"

    async def generate(self, prompt, params, request_id):
        self.calls.append((prompt, params, request_id))
        try:
            if self.block is not None:
                self.block.set()
                await asyncio.Event().wait()
            if self.output:
                yield RequestOutput(
                    request_id=request_id,
                    prompt=None,
                    prompt_token_ids=[1, 2],
                    prompt_logprobs=None,
                    outputs=[
                        CompletionOutput(
                            index=0,
                            text="<think></think>result",
                            token_ids=[3],
                            cumulative_logprob=None,
                            logprobs=None,
                            finish_reason=self.finish_reason,
                        )
                    ],
                    finished=True,
                )
        finally:
            self.closed = True

    async def abort(self, request_id):
        self.aborted.append(request_id)


class Serving:
    def __init__(self):
        self.model_config = ModelConfig()
        self.asr_config = SpeechToTextConfig()
        self.model_cls = Model()
        self.renderer = Renderer()
        self.engine_client = Engine()
        self.default_sampling_params = {"stop_token_ids": [99], "temperature": 0.7}

    def _is_model_supported(self, name):
        return name == "test-model"


def request(language="en"):
    return InferenceRequest(
        "connection:0:0:1",
        Revision(0, 0, 1, "partial"),
        np.array([-32768, 0, 32767], dtype="<i2").tobytes(),
        language,
        "previous",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["en", "zh"])
async def test_adapter_uses_model_prompt_renderer_and_engine(language):
    serving = Serving()
    serving.default_sampling_params["max_tokens"] = 192
    backend = HySimulMTBackend(serving)
    assert await backend.infer(request(language)) == "result"
    params = serving.model_cls.params
    assert params is not None
    np.testing.assert_array_equal(params.audio, [-1.0, 0.0, 32767 / 32768])
    assert params.language == language
    assert params.to_language == ("zh" if language == "en" else "en")
    assert params.request_prompt == "previous"
    assert params.task_type == "transcribe"
    assert len(serving.renderer.prompts) == 1
    _, sampling, request_id = serving.engine_client.calls[0]
    assert request_id == request().request_id
    assert sampling.temperature == 0
    assert sampling.max_tokens == 192
    assert sampling.output_kind == RequestOutputKind.FINAL_ONLY
    assert sampling.stop_token_ids == [99]
    assert serving.engine_client.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("configured_budget", [None, 512])
async def test_adapter_caps_output_at_remaining_context(configured_budget):
    serving = Serving()
    if configured_budget is not None:
        serving.default_sampling_params["max_tokens"] = configured_budget
    assert await HySimulMTBackend(serving).infer(request()) == "result"
    assert serving.engine_client.calls[0][1].max_tokens == 256


@pytest.mark.asyncio
async def test_adapter_rejects_truncated_translation():
    serving = Serving()
    serving.engine_client.finish_reason = "length"
    with pytest.raises(RuntimeError, match="output token limit"):
        await HySimulMTBackend(serving).infer(request())
    assert serving.engine_client.closed


@pytest.mark.asyncio
async def test_adapter_abort_and_generator_cleanup():
    serving = Serving()
    serving.engine_client.block = asyncio.Event()
    backend = HySimulMTBackend(serving)
    task = asyncio.create_task(backend.infer(request()))
    await asyncio.wait_for(serving.engine_client.block.wait(), timeout=5)
    task.cancel()
    await backend.cancel(request().request_id)
    with pytest.raises(asyncio.CancelledError):
        await task
    assert serving.engine_client.aborted == [request().request_id]
    assert serving.engine_client.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [True, False])
async def test_adapter_rejects_missing_or_aborted_output(empty):
    serving = Serving()
    serving.engine_client.output = not empty
    serving.engine_client.finish_reason = "abort"
    with pytest.raises(RuntimeError):
        await HySimulMTBackend(serving).infer(request())
    assert serving.engine_client.closed


def test_actual_realtime_route_reaches_model_serving_adapter():
    serving = Serving()
    app = FastAPI()
    app.state.openai_serving_transcription = serving
    app.add_api_websocket_route("/v1/realtime", realtime_websocket)
    with TestClient(app) as client, client.websocket_connect("/v1/realtime?model=test-model") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", "session": {"translation": {"language": "en"}}})
        assert ws.receive_json()["type"] == "session.updated"
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "event_id": "append",
                "audio": pybase64.b64encode(request().pcm16).decode(),
            }
        )
        assert ws.receive_json()["type"] == "input_audio_buffer.appended"
        ws.send_json({"type": "input_audio_buffer.commit", "event_id": "commit", "final": True})
        assert ws.receive_json()["type"] == "input_audio_buffer.committed"
        assert ws.receive_json()["text"] == "result"
        assert ws.receive_json()["type"] == "transcription.done"
    assert len(serving.engine_client.calls) == 1


def test_non_hy_model_retains_existing_route():
    serving = Serving()
    serving.model_config.hf_config.architectures = ["OtherModel"]

    class ExistingHandler:
        async def handle_websocket(self, websocket):
            await websocket.accept()
            await websocket.send_json({"type": "existing-route"})
            await websocket.close()

    app = FastAPI()
    app.state.openai_serving_transcription = serving
    app.state.openai_realtime_handler = ExistingHandler()
    app.add_api_websocket_route("/v1/realtime", realtime_websocket)
    with TestClient(app) as client, client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "existing-route"
    assert not serving.engine_client.calls

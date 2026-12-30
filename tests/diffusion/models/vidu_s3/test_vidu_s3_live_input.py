# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""A ``/v1/realtime/video`` live session over the real Vidu S3 pipeline, AR runner and step scheduler."""

import asyncio
import base64
import io
from contextlib import contextmanager

import numpy as np
import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from PIL import Image

from tests.diffusion.models.vidu_s3.test_vidu_s3_unit_stream import _pipeline, _Stage
from vllm_omni.diffusion.models.vidu_s3 import pipeline_vidu_s3 as vidu
from vllm_omni.diffusion.models.vidu_s3.live_input import ViduS3AvatarInput, ViduS3EditingInput
from vllm_omni.entrypoints.openai.serving_video_output_stream import OmniStreamingVideoOutputHandler
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

UNIT = 24_000


class _DiffusionStage:
    stage_type = "diffusion"
    final_output = True
    final_output_type = "video"
    diffusion_config = None
    engine_args = None


class _Engine:
    """The engine client of the endpoint, stepping the real stage in the event loop."""

    def __init__(self, pipe) -> None:
        self.stage = _Stage(pipe)
        self.stage_configs = [_DiffusionStage()]
        self.default_sampling_params_list = [OmniDiffusionSamplingParams()]
        self.free_pages = self.stage.free_pages
        self.audio: list[np.ndarray] = []
        self.requests: list[str] = []

    async def generate(self, *, prompt, request_id, sampling_params_list):
        del sampling_params_list
        self.requests.append(request_id)
        self.stage.open(request_id, prompt["prompt"], prompt["multi_modal_data"]["vidu_s3_unit"])
        try:
            while True:
                for result in self._step():
                    yield self._output(request_id, result)
                await asyncio.sleep(0.001)
        finally:
            self.stage.abort(request_id)
            self._step()

    def _step(self) -> list:
        scheduled = self.stage.scheduler.schedule()
        if not scheduled.scheduled_request_ids and not scheduled.finished_req_ids:
            return []
        output = self.stage.runner.execute_stepwise(scheduled)
        self.stage.scheduler.update_from_output(scheduled, output)
        return [output.get_request_output(request_id).result for request_id in scheduled.scheduled_request_ids]

    def _output(self, request_id, result) -> OmniRequestOutput:
        output = OmniRequestOutput.from_diffusion(
            request_id=request_id, images=[], custom_output=result.custom_output, finished=False
        )
        output.error = result.error
        if result.output is not None:
            payload = vidu.vidu_s3_post_process(result.output)["payload"]
            output._multimodal_output = {**payload, "metadata": dict(result.output["metadata"])}
            if "audio" in payload:
                self.audio.append(payload["audio"][:, 0])
        return output

    async def submit_interaction_async(self, request_id, *, interaction, on_error=None):
        del on_error
        self.stage.send(request_id, interaction["event"]["multi_modal_data"]["vidu_s3_unit"])

    async def abort(self, request_id, *, timeout=None):
        del request_id, timeout


class _Client:
    def __init__(self, ws) -> None:
        self.ws = ws
        self.chunks: list[dict] = []
        self.messages: list[dict] = []

    def _receive(self) -> dict:
        message = self.ws.receive_json()
        if message["type"] == "video.chunk_metadata":
            self.ws.receive_bytes()
            if message["kind"] == "media":
                self.chunks.append(message)
        else:
            assert message["type"] != "error", message
            self.messages.append(message)
        return message

    def send(self, kind: str, *data: bytes, **fields) -> dict:
        self.ws.send_json({"type": f"session.input.{kind}", **fields})
        for item in data:
            self.ws.send_bytes(item)
        while not (message := self._receive())["type"].startswith("session.input."):
            pass
        return message

    def prompt(self, event_id: str, text: str) -> None:
        self.ws.send_json(
            {"type": "session.interaction", "interaction": {"event_id": event_id, "event": {"prompt": text}}}
        )

    def wait_for_chunks(self, count: int) -> None:
        while len(self.chunks) < count:
            self._receive()

    def wait_for_event(self, event_id: str) -> int:
        while True:
            for index, chunk in enumerate(self.chunks):
                if event_id in chunk["completed_event_ids"]:
                    return index
            self._receive()

    def finish(self) -> None:
        self.send("finish")
        while (message := self._receive())["type"] != "session.done":
            pass
        assert not message["stopped"]


def _png(level: int) -> bytes:
    data = io.BytesIO()
    Image.new("RGB", (16, 16), (level, level, level)).save(data, format="PNG")
    return data.getvalue()


def _pcm(level: int, units: int = 1) -> bytes:
    return np.full(units * UNIT, level, dtype="<i2").tobytes()


@contextmanager
def _session(pipe, live_input):
    pipe._encode_update = lambda text: pipe._encode_text([text], None)
    engine = _Engine(pipe)
    app = FastAPI()
    handler = OmniStreamingVideoOutputHandler(
        engine_client=engine,
        model_name="m",
        stage_configs=engine.stage_configs,
        stall_timeout=5,
        live_input_class=live_input,
    )

    @app.websocket("/v1/realtime/video")
    async def endpoint(websocket: WebSocket):
        await handler.handle_session(websocket)

    with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json(
            {
                "type": "session.start",
                "prompt": "a person talks",
                "image_reference": {"image_url": "data:image/png;base64," + base64.b64encode(_png(1)).decode()},
                "extra_params": {"live_input": True},
            }
        )
        assert ws.receive_json()["type"] == "video.start"
        yield _Client(ws), engine
    assert engine.stage.free_pages == engine.free_pages


def test_avatar_session_updates_resets_cancels_and_finishes(tmp_path, monkeypatch):
    pipe, calls = _pipeline(tmp_path, monkeypatch, "avatar")
    with _session(pipe, ViduS3AvatarInput) as (client, engine):
        client.send("append", _pcm(1, 2))
        client.wait_for_chunks(2)
        client.prompt("p1", "wave both hands")
        client.send("reference", _png(200), event_id="r1")
        client.send("append", _pcm(2, 2))
        client.wait_for_chunks(4)
        switched = client.wait_for_event("r1")
        client.send("reset", event_id="k1")
        client.send("append", _pcm(3, 2))
        client.wait_for_chunks(6)
        reset = client.wait_for_event("k1")
        client.send("append", _pcm(4, 8))
        cancelled = client.send("cancel")
        client.send("append", _pcm(5) + _pcm(6)[:100])
        client.finish()

    new_histories = {0, switched, reset, cancelled["next_chunk_index"]}
    assert [chunk["generation_chunk_index"] for chunk in client.chunks] == list(range(len(client.chunks)))
    assert [index for index, chunk in enumerate(client.chunks) if chunk["num_frames"] == 13] == sorted(new_histories)
    assert all(chunk["num_audio_samples"] == chunk["num_frames"] * 2_000 for chunk in client.chunks)
    assert len(client.chunks) == cancelled["next_chunk_index"] + 2
    assert len(engine.requests) == 2
    # The reopened rollout keeps the updated prompt, three words long, and speaks the new speech only.
    assert calls[-3].mode == "prefill" and calls[-3].prompt.size(1) == 3
    levels = [round(float(audio[-1]) * 32768) for audio in engine.audio[-2:]]
    assert levels == [5, 0] and round(float(engine.audio[-1][0]) * 32768) == 6


def test_editing_session_updates_resets_cancels_and_finishes(tmp_path, monkeypatch):
    pipe, calls = _pipeline(tmp_path, monkeypatch, "editing")
    sent = 0

    def camera(client, count):
        nonlocal sent
        for _ in range(count):
            client.send("append", _png(sent))
            sent += 1

    with _session(pipe, ViduS3EditingInput) as (client, engine):
        camera(client, 5)
        client.wait_for_chunks(2)
        client.prompt("p1", "heavy snow falls")
        client.send("reference", _png(200), _png(210), event_id="r1", images=2)
        # The camera goes on while the update is prepared.
        while not any("r1" in chunk["completed_event_ids"] for chunk in client.chunks):
            camera(client, 1)
        switched = client.wait_for_event("r1")
        client.send("reset", event_id="k1")
        camera(client, 9)
        reset = client.wait_for_event("k1")
        client.send("commit")
        client.wait_for_chunks(reset + 3)
        cancelled = client.send("cancel")
        camera(client, 3)
        client.finish()

    heads = [index for index, chunk in enumerate(client.chunks) if chunk["num_frames"] == 1]
    assert heads == [0, switched, reset, cancelled["next_chunk_index"]]
    assert [chunk["generation_chunk_index"] for chunk in client.chunks] == list(range(len(client.chunks)))
    completed = [event_id for chunk in client.chunks for event_id in chunk["completed_event_ids"]]
    assert sorted(completed) == ["k1", "p1", "r1"]
    assert len(engine.requests) == 2
    reopened = [request for request in calls if request.mode == "prefill"][-1]
    assert reopened.prompt.size(1) == 3 and len(reopened.reference_latents) == 2

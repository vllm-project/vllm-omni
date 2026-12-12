# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from fastapi import HTTPException
from safetensors.torch import save_file

from vllm_omni.engine.omni_engine_base import _derive_supported_tasks
from vllm_omni.entrypoints.openai.serving_replay import replay_trajectory
from vllm_omni.model_executor.models.cosyvoice3.trajectory_connector import get_trajectory_mode

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _stage(model_stage="cosyvoice3_talker", output="token"):
    return SimpleNamespace(model_stage=model_stage, final_output=True, final_output_type=output, is_comprehension=False)


@pytest.mark.parametrize("mode", [None, "rollout", "replay", "invalid"])
def test_cosyvoice3_trajectory_mode(mode):
    config = SimpleNamespace(get_from_extra_config=lambda key, default: default if mode is None else mode)
    if mode == "invalid":
        with pytest.raises(ValueError, match="trajectory_mode"):
            get_trajectory_mode(config)
    else:
        assert get_trajectory_mode(config) == (mode or "replay")


def test_single_final_token_stage_serves_speech():
    assert _derive_supported_tasks([_stage()]) == ("speech",)
    assert _derive_supported_tasks([_stage(), _stage()]) == ("generate",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "stages", "name", "detail"),
    [
        (False, [], "sample", "not enabled"),
        (True, [], "sample", "single-stage"),
        (True, [_stage(output="audio")], "sample", "single-stage"),
        (True, [_stage(model_stage="other")], "sample", "No replay adapter"),
        (True, [_stage()], "missing", "Trajectory not found"),
    ],
)
async def test_replay_admission(monkeypatch, tmp_path, enabled, stages, name, detail):
    monkeypatch.delenv("VLLM_OMNI_REPLAY_DIR", raising=False)
    if enabled:
        monkeypatch.setenv("VLLM_OMNI_REPLAY_DIR", str(tmp_path))
    with pytest.raises(HTTPException, match=detail) as exc:
        await replay_trajectory(name, SimpleNamespace(stage_configs=stages))
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_replay_drains_generator_and_preserves_eos(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_OMNI_REPLAY_DIR", str(tmp_path))
    prefix = torch.ones(2, 896)
    save_file(
        dict(prefix_embeddings=prefix, generated_token_ids=torch.tensor([29, 6562])), tmp_path / "sample.safetensors"
    )
    completed = []

    async def generate(*, prompt, request_id, sampling_params_list):
        assert prompt["prompt_token_ids"] == [0, 0, 29, 6562]
        assert prompt["prompt_is_token_ids"] == [False, False, True, True]
        torch.testing.assert_close(prompt["prompt_embeds"][:2], prefix)
        assert sampling_params_list[0].max_tokens == 1
        yield SimpleNamespace(finished=True, final_output_type="token", outputs=[SimpleNamespace(token_ids=[42])])
        completed.append(request_id)

    response = await replay_trajectory("sample", SimpleNamespace(stage_configs=[_stage()], generate=generate))
    assert response == {"token_ids": [42]}
    assert len(completed) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response_mode", "stream", "timestamps", "output_type", "expected"),
    [
        ("token", False, False, "token", "success"),
        ("token", True, False, "token", "non-streaming"),
        ("token", False, True, "token", "without timestamps"),
        ("token", False, False, "audio", "single-stage token pipeline"),
        ("audio", False, False, "token", 'requires response_mode="token"'),
    ],
)
async def test_speech_token_branch(response_mode, stream, timestamps, output_type, expected):
    from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech

    completed = []

    async def check_model(request):
        return None

    async def generate():
        yield SimpleNamespace(finished=True, final_output_type="token", outputs=[SimpleNamespace(token_ids=[6562])])
        completed.append(True)

    async def prepare(request, **kwargs):
        return None, generate(), None

    handler = SimpleNamespace(
        _validate_speech_sample_rate=lambda request: None,
        _diffusion_mode=False,
        _check_model=check_model,
        engine_client=SimpleNamespace(stage_configs=[_stage(output=output_type)]),
        _prepare_speech_generation=prepare,
        create_error_response=lambda message: message,
    )
    request = SimpleNamespace(
        voice=None, response_mode=response_mode, is_streaming=lambda: stream, word_timestamps=timestamps
    )
    response = await OmniOpenAIServingSpeech.create_speech(handler, request)
    if expected == "success":
        assert response.body == b'{"token_ids":[6562]}'
        assert completed == [True]
    else:
        assert expected in response
        assert not completed


@pytest.mark.parametrize("mode", ["rollout", "replay"])
def test_trajectory_writer_preserves_values_and_releases_lock(tmp_path, mode):
    import fcntl
    import os
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from vllm_omni.model_executor.models.cosyvoice3.replay import load_replay_trajectory
    from vllm_omni.model_executor.models.cosyvoice3.trajectory_connector import CosyVoice3TrajectoryConnector

    path = tmp_path / "rollout.safetensors"
    lock_path = str(path) + ".lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_WRONLY, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    tensors = {
        "prefix_embeddings": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
        "generated_token_ids": torch.tensor([0, 29, 6562]),
    }
    if mode == "replay":
        layers = [torch.arange(12, dtype=torch.bfloat16).reshape(3, 4) + 16 * i for i in range(4)]
        tensors = {"hidden_states": torch.stack(layers, dim=1), "token_ids": torch.tensor([0, 29, 6562])}
        assert tensors["hidden_states"].shape == (3, 4, 4)
    copy_started = threading.Event()
    copy_done = threading.Event()
    reader_started = threading.Event()

    def wait_for_copy():
        copy_started.set()
        assert copy_done.wait(timeout=3)

    def read():
        reader_started.set()
        return load_replay_trajectory(path)

    with ThreadPoolExecutor(max_workers=2) as executor:
        writer = executor.submit(
            CosyVoice3TrajectoryConnector._write_tensors,
            tensors,
            SimpleNamespace(synchronize=wait_for_copy),
            str(path),
            fd,
        )
        try:
            assert copy_started.wait(timeout=3)
            reader = executor.submit(read)
            assert reader_started.wait(timeout=3)
            assert not path.exists()
            assert not reader.done()
        finally:
            copy_done.set()
        writer.result(timeout=3)
        loaded = reader.result(timeout=3)

    assert loaded.keys() == tensors.keys()
    for name, expected in tensors.items():
        torch.testing.assert_close(loaded[name], expected, rtol=0, atol=0)
    with open(lock_path, "rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path.unlink()
    os.unlink(lock_path)


@pytest.mark.parametrize(("mode", "enabled"), [("rollout", False), ("replay", True)])
def test_cosyvoice3_aux_capture_follows_trajectory_mode(mode, enabled):
    from vllm_omni.model_executor.models.cosyvoice3.trajectory_speculator import CosyVoice3TrajectorySpeculator

    speculator = object.__new__(CosyVoice3TrajectorySpeculator)
    speculator.trajectory_mode = mode
    assert speculator.uses_aux_hidden_states is enabled


def test_rollout_mkdir_failure_releases_preacquired_lock(tmp_path):
    import fcntl
    import os

    from vllm_omni.model_executor.models.cosyvoice3.trajectory_connector import CosyVoice3TrajectoryConnector

    occupied = tmp_path / "occupied"
    occupied.touch()
    lock_path = tmp_path / "preacquired.lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_WRONLY, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    connector = SimpleNamespace(
        trajectory_mode="rollout",
        _is_tp_rank_zero=True,
        _lock_fds={"r": lock_fd},
        prefix_embeddings={"r": torch.zeros(1, 4)},
    )
    pending = SimpleNamespace(req_id="r", filename=str(occupied / "rollout.safetensors"))
    try:
        with pytest.raises(FileExistsError):
            CosyVoice3TrajectoryConnector._submit_async_write(connector, pending)
        assert not connector._lock_fds
        with lock_path.open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        if "r" in connector._lock_fds:
            os.close(connector._lock_fds.pop("r"))


@pytest.mark.asyncio
async def test_replay_checks_path_before_loading(monkeypatch, tmp_path):
    directory = tmp_path / "trajectories"
    directory.mkdir()
    monkeypatch.setenv("VLLM_OMNI_REPLAY_DIR", str(directory))
    engine = SimpleNamespace(stage_configs=[_stage()])

    with pytest.raises(HTTPException, match="Invalid trajectory ID") as exc:
        await replay_trajectory("nested/sample", engine)
    assert exc.value.status_code == 400

    outside = tmp_path / "sample.safetensors"
    outside.touch()
    (directory / "sample.safetensors").symlink_to(outside)
    with pytest.raises(HTTPException, match="Trajectory not found") as exc:
        await replay_trajectory("sample", engine)
    assert exc.value.status_code == 404


@pytest.mark.parametrize(("output_type", "status_code"), [("token", 400), ("audio", 200)])
def test_batch_speech_route_rejects_token_pipeline(output_type, status_code):
    from unittest.mock import AsyncMock

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from vllm_omni.entrypoints.openai.api_server import router
    from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech

    generate = AsyncMock(return_value=("audio", "audio/wav"))
    handler = SimpleNamespace(
        engine_client=SimpleNamespace(stage_configs=[_stage(output=output_type)], errored=False),
        _diffusion_mode=False,
        _batch_max_items=8,
        _check_model=AsyncMock(return_value=None),
        _merge_batch_item=lambda request, item: item,
        _validate_tts_request=lambda request: None,
        _generate_audio_bytes=generate,
    )

    async def create_batch(request):
        return await OmniOpenAIServingSpeech.create_speech_batch(handler, request)

    handler.create_speech_batch = create_batch
    app = FastAPI()
    app.include_router(router)
    app.state.openai_serving_speech = handler
    app.state.enable_server_load_tracking = False

    with TestClient(app) as client:
        response = client.post("/v1/audio/speech/batch", json={"items": [{"input": "hello"}]})
    assert response.status_code == status_code
    if output_type == "token":
        assert "token-only pipeline" in response.json()["detail"]
        generate.assert_not_awaited()
    else:
        assert response.json()["succeeded"] == 1
        generate.assert_awaited_once()

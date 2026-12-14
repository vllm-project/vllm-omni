# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import atexit
import base64
import json
import os
import tempfile
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import numpy as np
import pytest
import websockets
import yaml
from huggingface_hub import snapshot_download

from tests.e2e.online_serving.nemotron_voicechat_realtime_duplex import (
    DEFAULT_INSTRUCTIONS,
    FRAME_SAMPLES,
    _read_wav,
    _stream,
    parse_args,
    run,
)
from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServer, OmniServerParams, get_model_prefix
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.clients.duplex import (
    DuplexClient,
    DuplexClientError,
    EventCollector,
    SessionConfig,
    build_realtime_url,
    wait_for_condition,
    write_pcm16_wav,
)
from vllm_omni.clients.nemotron_voicechat import create_duplex_session_config
from vllm_omni.config.stage_config import resolve_deploy_yaml

MODEL = os.environ.get("VLLM_TEST_NEMOTRON_VOICECHAT_MODEL", "nvidia/NVIDIA-NemotronLabs-VoiceChat-11B")
DEPLOY_CONFIG = os.environ.get(
    "VLLM_TEST_NEMOTRON_VOICECHAT_DEPLOY_CONFIG",
    get_deploy_config_path("nemotron_labs_voicechat_duplex.yaml"),
)
TOKENIZER = os.environ.get("VLLM_TEST_NEMOTRON_VOICECHAT_LLM_PATH")

# The client gives up after CLIENT_TIMEOUT_S. The server-side stage-input
# deadline must fire first, otherwise a stalled stream surfaces as a bare
# client TimeoutError with no server-side error at all. See #6816.
CLIENT_TIMEOUT_S = 300
SERVER_INPUT_WAIT_TIMEOUT_S = 240
DISCONNECT_GRACE_S = 1.0
REAPER_INTERVAL_S = 1.0
LIFECYCLE_INPUT_FRAMES = 190
LIFECYCLE_MIN_AUDIO_CHUNKS = 8

_SERVER_ENV: dict[str, str] = {"VLLM_OMNI_INPUT_WAIT_TIMEOUT_S": str(SERVER_INPUT_WAIT_TIMEOUT_S)}
if TOKENIZER:
    _SERVER_ENV["NEMOTRON_VOICECHAT_LLM_PATH"] = TOKENIZER


def _server_params() -> OmniServerParams:
    """Resolve the production duplex profile with a short cleanup clock.

    The lifecycle tests need detached sessions to expire quickly. Keeping the
    production config as the base means the test still exercises the real
    deploy inheritance and stage layout rather than a hand-written substitute.
    """
    config = resolve_deploy_yaml(DEPLOY_CONFIG)
    config.setdefault("duplex_session", {}).update(
        {
            "disconnect_grace_s": DISCONNECT_GRACE_S,
            "reaper_interval_s": REAPER_INTERVAL_S,
        }
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as handle:
        yaml.safe_dump(config, handle)
    atexit.register(Path(handle.name).unlink, missing_ok=True)
    return OmniServerParams(
        model=MODEL,
        stage_config_path=handle.name,
        env_dict=_SERVER_ENV,
    )


def _model_root() -> Path:
    model_prefix = get_model_prefix()
    root = Path(model_prefix) / MODEL if model_prefix else Path(MODEL)
    if not root.is_dir():
        root = Path(snapshot_download(MODEL, local_files_only=True))
    return root


def _realtime_url(omni_server: OmniServer) -> str:
    return f"ws://{omni_server.host}:{omni_server.port}/v1/realtime"


def _session_config(*, auto_response: bool = True) -> SessionConfig:
    config = create_duplex_session_config(
        instructions=DEFAULT_INSTRUCTIONS,
        idle_timeout_s=CLIENT_TIMEOUT_S,
    )
    config.auto_response = auto_response
    return config


@asynccontextmanager
async def _collected_client(omni_server: OmniServer, *, auto_response: bool = True):
    """Open one Nemotron realtime client with an event collector attached."""
    client = DuplexClient(
        _realtime_url(omni_server),
        model=omni_server.model,
        config=_session_config(auto_response=auto_response),
        handshake_timeout_s=CLIENT_TIMEOUT_S,
        reconnect=None,
        heartbeat_interval_s=None,
    )
    collector = EventCollector()
    consume_task = asyncio.create_task(collector.consume(client))
    await asyncio.sleep(0)
    try:
        async with client:
            yield client, collector
    finally:
        consume_task.cancel()
        with suppress(asyncio.CancelledError, DuplexClientError):
            await consume_task


def _write_artifacts(path: Path, collector: EventCollector) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "events.jsonl").write_text(
        "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in collector.events),
        encoding="utf-8",
    )
    audio = collector.audio_bytes()
    if audio:
        write_pcm16_wav(path / "output.wav", audio, sample_rate_hz=collector.output_sample_rate_hz)


def _errors_excluding(collector: EventCollector, event: dict[str, object]) -> list[dict[str, object]]:
    return [item for item in collector.errors() if item is not event]


pytestmark = [pytest.mark.slow, pytest.mark.omni, pytest.mark.advanced_model]


async def _drain_response_audio(collector: EventCollector, response_id: str) -> None:
    await wait_for_condition(
        lambda: len(collector.response_audio.get(response_id, ())) >= LIFECYCLE_MIN_AUDIO_CHUNKS,
        timeout_s=CLIENT_TIMEOUT_S,
        label="recovery audio packets",
    )
    await asyncio.sleep(0.5)


def _assert_usable_audio(collector: EventCollector, response_id: str) -> None:
    audio = collector.audio_bytes(response_id)
    assert audio
    assert len(audio) % 2 == 0
    assert len(collector.response_audio[response_id]) >= LIFECYCLE_MIN_AUDIO_CHUNKS
    sample_rate = collector.output_sample_rate_hz
    assert sample_rate > 0
    samples_per_80ms = round(sample_rate * 0.08)
    assert samples_per_80ms > 0
    assert len(audio) >= LIFECYCLE_MIN_AUDIO_CHUNKS * samples_per_80ms * 2
    samples = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768.0
    frame_rms = np.sqrt(np.mean(np.square(samples.reshape(-1, samples_per_80ms)), axis=1))
    assert int(np.count_nonzero(frame_rms >= 0.001)) >= 1


@hardware_test(res={"cuda": ["H100", "B200"]}, num_cards=1)
@pytest.mark.parametrize("omni_server", [pytest.param(_server_params, id="native-duplex")], indirect=True)
def test_native_duplex_turn_taking_streams_model_audio(omni_server, tmp_path: Path) -> None:
    root = _model_root()
    args = parse_args(
        (
            f"--url ws://{omni_server.host}:{omni_server.port}/v1/realtime --model {omni_server.model} "
            f"--input-wav {root / 'turn_taking.wav'} --input-channel 0 --max-frames 190 "
            f"--minimum-audio-chunks 48 --minimum-audio-rms 0.001 --no-realtime --timeout-s {CLIENT_TIMEOUT_S} "
            f"--output-dir {tmp_path / 'native_duplex'}"
        ).split()
    )
    result = asyncio.run(run(args))
    assert result["ok"] is True
    input_frames = result["input_frames"]
    event_counts = result["event_counts"]
    audio_bytes = result["audio_bytes"]
    assert isinstance(input_frames, int) and input_frames == 190
    assert isinstance(event_counts, dict) and int(str(event_counts.get("response.speak", 0))) > 0
    assert isinstance(audio_bytes, int)
    assert audio_bytes >= input_frames * 1764 * 2 // 4


@hardware_test(res={"cuda": ["H100", "B200"]}, num_cards=1)
@pytest.mark.parametrize("omni_server", [pytest.param(_server_params, id="native-duplex")], indirect=True)
def test_cancel_response_then_followup_completes(omni_server, tmp_path: Path) -> None:
    async def scenario() -> None:
        root = _model_root()
        pcm = _read_wav(root / "turn_taking.wav")
        recovery_pcm = _read_wav(root / "tool_call.wav")
        async with _collected_client(omni_server) as (client, collector):
            await _stream(client, pcm, max_frames=LIFECYCLE_INPUT_FRAMES, realtime=False)
            await client.commit()
            created = await client.wait_for("response.created", timeout_s=CLIENT_TIMEOUT_S)
            cancelled_id = created.response_id
            assert cancelled_id
            await client.cancel_response(cancelled_id)
            cancelled = await client.wait_for("response.done", timeout_s=CLIENT_TIMEOUT_S)
            assert cancelled.response_id == cancelled_id
            assert cancelled.raw["response"]["status"] == "cancelled", cancelled.raw

            await _stream(client, recovery_pcm, max_frames=LIFECYCLE_INPUT_FRAMES, realtime=False)
            await client.commit()
            followup = await client.wait_for("response.done", timeout_s=CLIENT_TIMEOUT_S)
            assert followup.response_id != cancelled_id
            assert followup.raw["response"]["status"] == "completed", followup.raw
            await _drain_response_audio(collector, followup.response_id)
            _assert_usable_audio(collector, followup.response_id)
            assert not collector.errors()
        _write_artifacts(tmp_path / "cancel_and_followup", collector)

    asyncio.run(scenario())


@hardware_test(res={"cuda": ["H100", "B200"]}, num_cards=1)
@pytest.mark.parametrize("omni_server", [pytest.param(_server_params, id="native-duplex")], indirect=True)
def test_invalid_audio_is_rejected_and_session_remains_usable(omni_server, tmp_path: Path) -> None:
    async def scenario() -> None:
        root = _model_root()
        recovery_pcm = _read_wav(root / "tool_call.wav")
        async with _collected_client(omni_server) as (client, collector):
            await client.send(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(b"not-a-pcm-frame").decode("ascii"),
                    "format": "audio/pcm",
                }
            )
            await wait_for_condition(
                lambda: bool(collector.errors()),
                timeout_s=CLIENT_TIMEOUT_S,
                label="invalid audio error",
            )
            error = collector.errors()[0]
            assert error["error"]["code"] == "bad_audio", error

            await _stream(client, recovery_pcm, max_frames=LIFECYCLE_INPUT_FRAMES, realtime=False)
            await client.commit()
            done = await client.wait_for("response.done", timeout_s=CLIENT_TIMEOUT_S)
            assert done.raw["response"]["status"] == "completed", done.raw
            await _drain_response_audio(collector, done.response_id)
            _assert_usable_audio(collector, done.response_id)
            assert not _errors_excluding(collector, error)
        _write_artifacts(tmp_path / "invalid_audio_recovery", collector)

    asyncio.run(scenario())


@hardware_test(res={"cuda": ["H100", "B200"]}, num_cards=1)
@pytest.mark.parametrize("omni_server", [pytest.param(_server_params, id="native-duplex")], indirect=True)
def test_disconnect_expires_and_releases_session_slot(omni_server, tmp_path: Path) -> None:
    async def resume_expired(session_id: str, resume_token: str) -> dict[str, object]:
        resume_url = build_realtime_url(_realtime_url(omni_server), model=omni_server.model, autostart=False)
        async with websockets.connect(resume_url, max_size=None) as ws:
            await ws.send(
                json.dumps(
                    {
                        "type": "session.resume",
                        "session_id": session_id,
                        "resume_token": resume_token,
                        "last_received_server_event_seq": 0,
                    }
                )
            )
            while True:
                event = json.loads(await asyncio.wait_for(ws.recv(), timeout=CLIENT_TIMEOUT_S))
                if event.get("type") in {"error", "session.resumed"}:
                    return event

    async def scenario() -> None:
        root = _model_root()
        pcm = _read_wav(root / "turn_taking.wav")
        recovery_pcm = pcm[LIFECYCLE_INPUT_FRAMES * FRAME_SAMPLES :]
        collector = EventCollector()
        async with _collected_client(omni_server) as (client, first_collector):
            collector = first_collector
            session_id = client.session_id
            resume_token = client.resume_token
            assert isinstance(session_id, str) and session_id
            assert isinstance(resume_token, str) and resume_token
            await client._ws.close()

        deadline = asyncio.get_running_loop().time() + 10.0
        while True:
            expired = await resume_expired(session_id, resume_token)
            expired_error = expired.get("error")
            if (
                expired.get("type") == "error"
                and isinstance(expired_error, dict)
                and expired_error.get("code") == "session_resume_expired"
            ):
                break
            if asyncio.get_running_loop().time() >= deadline:
                raise AssertionError(f"detached session did not expire in time: {expired}")
            await asyncio.sleep(0.25)

        async with _collected_client(omni_server) as (client, followup_collector):
            assert client.session_id != session_id
            await _stream(client, recovery_pcm, max_frames=LIFECYCLE_INPUT_FRAMES, realtime=False)
            await client.commit()
            done = await client.wait_for("response.done", timeout_s=CLIENT_TIMEOUT_S)
            assert done.raw["response"]["status"] == "completed", done.raw
            await _drain_response_audio(followup_collector, done.response_id)
            _assert_usable_audio(followup_collector, done.response_id)
            assert not followup_collector.errors()
            _write_artifacts(tmp_path / "disconnect_readmission", followup_collector)
        _write_artifacts(tmp_path / "disconnect_expiry", collector)

    asyncio.run(scenario())

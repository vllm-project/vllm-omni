# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Live E2E coverage for the public duplex client (``vllm_omni.clients.duplex``).

Drives a real MiniCPM-o 4.5 duplex session end to end through
:class:`DuplexClient`: session handshake with reference audio, paced PCM
streaming, a speak response consumed via :class:`ResponseHandle` with
incremental playback acks, a forced transport drop recovered by automatic
``session.resume``, and a clean close. The live server needs real weights (``--run-level
advanced_model``): random weights may never emit the turn terminator that
completes the response. The CUDA smoke checks also exercise concurrent speech
and cancellation on the same deployment.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path

import pytest

from tests.e2e.online_serving.helpers.minicpmo_4_5_duplex import (
    CORE_SERVER_PARAMS,
    realtime_url,
    resolve_ref_audio,
    validated_input_wav,
)
from tests.helpers.mark import hardware_test
from vllm_omni.clients.duplex import (
    AUDIO_DELTA_TYPES,
    DuplexClient,
    EventCollector,
    ReconnectPolicy,
    ResponseDone,
    ResponseHandle,
    audio_data_url,
    read_pcm16_wav,
)
from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config

pytestmark = pytest.mark.omni

_SESSION_TIMEOUT_S = 900.0
_MAX_LISTEN_ROUNDS = 30


async def _run_live_session(*, url: str, model: str, ref_audio: Path, input_wav: Path) -> dict[str, object]:
    # temperature 0.0 keeps the response-required reply short and
    # deterministic (same as the validated demo driver).
    config = create_duplex_session_config(ref_audio=audio_data_url(ref_audio), temperature=0.0)
    client = DuplexClient(
        url,
        model=model,
        config=config,
        reconnect=ReconnectPolicy(max_attempts=5, backoff_s=(0.25, 1.0)),
        # Short interval so the periodic heartbeat path runs during the
        # session — including across the forced transport drop below.
        heartbeat_interval_s=5.0,
    )
    collector = EventCollector()
    pcm = read_pcm16_wav(input_wav)
    summary: dict[str, object] = {}
    # Subscribe before opening so session.created/session.updated cannot race
    # past the collector. This retains the standalone protocol smoke's checks.
    collector_task = asyncio.create_task(collector.consume(client))
    try:
        await asyncio.sleep(0)
        async with client:
            summary["session_id"] = client.session_id
            summary["resume_token_issued"] = client.resume_token is not None

            # Phase 1: stream the validated utterance and consume one speak response.
            await client.stream_pcm(pcm, chunk_ms=200)
            await client.commit()
            listens = 0
            async for response in client.responses():
                if response.decision == "listen":
                    listens += 1
                    if listens > _MAX_LISTEN_ROUNDS:
                        raise AssertionError(f"no speak response after {listens} listen decisions")
                    continue
                chunk_count = 0
                audio_byte_count = 0
                async for chunk in response.audio():
                    chunk_count += 1
                    audio_byte_count += len(chunk)
                    await client.ack_playback(response.played_ms)
                summary.update(
                    {
                        "decision": response.decision,
                        "listen_rounds": listens,
                        "audio_chunks": chunk_count,
                        "audio_bytes": audio_byte_count,
                        "played_ms": response.played_ms,
                        "transcript": response.transcript,
                    }
                )
                break

            # Phase 2: force-drop the transport underneath the client and require
            # the automatic session.resume path to bring the session back.
            resumed_waiter = asyncio.create_task(client.wait_for("session.resumed", timeout_s=90.0))
            await asyncio.sleep(0.1)  # let the waiter subscribe before the drop
            assert client._ws is not None
            await client._ws.close()
            resumed = await resumed_waiter
            summary["resumed_session_id"] = resumed.session_id or client.session_id

            # The resumed transport must be live: a heartbeat gets acknowledged.
            ack_waiter = asyncio.create_task(client.wait_for("session.heartbeat_ack", timeout_s=30.0))
            await asyncio.sleep(0.1)
            await client.send({"type": "session.heartbeat"})
            await ack_waiter
            summary["post_resume_heartbeat_ok"] = True

            await client.close()
            await asyncio.wait_for(collector_task, timeout=10.0)

    finally:
        collector_task.cancel()
        with suppress(asyncio.CancelledError):
            await collector_task

    summary["error_events"] = collector.errors()
    summary["protocol_event_types"] = [event["type"] for event in collector.events]
    summary["timing"] = collector.timing_summary(after_s=0.0)
    return summary


@pytest.mark.core_model
@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", CORE_SERVER_PARAMS, indirect=True)
def test_duplex_client_live_session(omni_server) -> None:
    summary = asyncio.run(
        asyncio.wait_for(
            _run_live_session(
                url=realtime_url(omni_server),
                model=omni_server.model,
                ref_audio=resolve_ref_audio(),
                input_wav=validated_input_wav(),
            ),
            timeout=_SESSION_TIMEOUT_S,
        )
    )
    assert summary["decision"] == "speak", summary
    audio_chunks = summary["audio_chunks"]
    played_ms = summary["played_ms"]
    assert isinstance(audio_chunks, int) and audio_chunks > 0, summary
    assert isinstance(played_ms, int | float) and played_ms > 0, summary
    assert summary["transcript"], summary
    assert summary["resume_token_issued"] is True, summary
    assert summary["post_resume_heartbeat_ok"] is True, summary
    event_types = summary["protocol_event_types"]
    assert isinstance(event_types, list), summary
    assert "session.created" in event_types, summary
    assert "session.updated" in event_types, summary
    assert event_types[-1] == "session.closed", summary
    assert summary["error_events"] == [], summary


def _speech_client(omni_server) -> DuplexClient:
    return DuplexClient(
        realtime_url(omni_server),
        model=omni_server.model,
        config=create_duplex_session_config(temperature=0.0),
        reconnect=None,
    )


async def _first_audio(client: DuplexClient, prompt: str) -> ResponseHandle:
    await client.append_text(prompt)
    async for response in client.responses():
        if response.decision == "listen":
            continue
        assert await anext(response.audio(), b""), "Expected a non-empty audio chunk"
        assert response.decision == "speak"
        assert response.response_id
        return response
    pytest.fail("Session closed before SPEAK")


async def _expect_done(response: ResponseHandle, status: str) -> None:
    await response.wait()
    assert isinstance(response.done_event, ResponseDone)
    payload = response.done_event.raw["response"]
    assert isinstance(payload, dict) and payload["status"] == status, payload


@pytest.mark.core_model
@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.parametrize("omni_server", CORE_SERVER_PARAMS, indirect=True)
def test_duplex_concurrent_speech(omni_server) -> None:
    async def overlap() -> None:
        async with _speech_client(omni_server) as first, _speech_client(omni_server) as second:
            assert first.session_id and second.session_id and first.session_id != second.session_id
            prompt = "Count out loud from one to twenty in English. Start now."
            responses = await asyncio.gather(_first_audio(first, prompt), _first_audio(second, prompt))
            assert not any(response.finished for response in responses), "Speech did not overlap"
            await asyncio.gather(*(_expect_done(response, "completed") for response in responses))

    asyncio.run(asyncio.wait_for(overlap(), timeout=120))


@pytest.mark.core_model
@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.parametrize("omni_server", CORE_SERVER_PARAMS, indirect=True)
def test_duplex_cancel_and_continue(omni_server) -> None:
    client = _speech_client(omni_server)
    collector = EventCollector()

    async def turns() -> str:
        async with client:
            first = await _first_audio(client, "Count slowly out loud from one to fifty in English. Start now.")
            assert first.response_id and not first.finished
            await client.cancel_response(first.response_id)
            await _expect_done(first, "cancelled")
            second = await _first_audio(client, "Stop counting. Say hello in English.")
            assert second.response_id != first.response_id
            await _expect_done(second, "completed")
            return first.response_id

    async def run() -> None:
        _, cancelled_id = await asyncio.gather(collector.consume(client), turns())
        assert not collector.errors()
        cancelled = False
        for event in collector.events:
            if collector.response_id(event) != cancelled_id:
                continue
            if event["type"] == "response.done":
                cancelled = True
            elif cancelled:
                assert event["type"] not in AUDIO_DELTA_TYPES, "Audio arrived after cancellation"
        assert cancelled

    asyncio.run(asyncio.wait_for(run(), timeout=120))

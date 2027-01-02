# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CI coverage for the MiniCPM-o 4.5 native-duplex Realtime API."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import importlib.util
import json
import uuid
import warnings
import wave
from pathlib import Path
from typing import TypedDict

import pytest
import regex as re
import websockets

from tests.e2e.online_serving.helpers.minicpmo_4_5_duplex import (
    DUPLEX_SERVER,
    MODEL,
    SERVER_PARAMS,
    demo_args,
    duplex_camera_frames,
    multi_session_args,
    realtime_url,
    resolve_ref_audio,
    validated_input_wav,
    validated_wav,
)
from tests.e2e.online_serving.helpers.minicpmo_duplex_recognition import evaluate_session, load_manifest, unpack_inputs
from tests.e2e.online_serving.helpers.minicpmo_realtime_duplex_scenarios import (
    DemoState,
    _read_wav_pcm16,
    _ref_audio_data_url,
    _send_pcm16,
    _write_wav,
    run_demo,
)
from tests.e2e.online_serving.helpers.minicpmo_window_e2e import run_window_turn
from tests.e2e.online_serving.run_minicpmo_realtime_duplex_multi_session import (
    run_multi_session,
)
from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.clients.duplex import build_realtime_url, metric_mean
from vllm_omni.clients.video_stacking import concat_frames_b64

pytestmark = pytest.mark.omni

_CONCURRENCY_SERVER_PARAMS = [pytest.param(DUPLEX_SERVER, id="real-weights")]


def _assert_positive_int(value: object) -> None:
    assert isinstance(value, int)
    assert value > 0


def _assert_request_metrics(metrics: object, *, expected_count: int) -> None:
    assert isinstance(metrics, list)
    assert len(metrics) == expected_count
    for request_index, request in enumerate(metrics):
        assert isinstance(request["session_id"], str)
        assert request["request_index"] == request_index
        assert isinstance(request["response_id"], str)
        assert request["ttft_ms"] is not None and request["ttft_ms"] >= 0
        assert request["ttfp_ms"] >= 0
        # TTFT/TTFP are anchored on the server's accepted native append, which
        # the engine announces on response.created and every audio delta; the
        # client only falls back to its own receive clock without it.
        assert request["source"] == "server_request_start_and_client_receive", request
        origin = request["measurement_origin"]
        assert origin["ttft"].startswith("accepted native-append start"), origin
        assert origin["ttfp"].startswith("accepted native-append start"), origin
        assert request["rtf"] is not None and request["rtf"] >= 0
        assert request["audio_generation_ms"] >= 0
        assert request["audio_duration_ms"] > 0


def _assert_session_metrics(metrics: object, *, expected_count: int) -> None:
    assert isinstance(metrics, dict)
    assert isinstance(metrics["session_id"], str)
    assert metrics["audio_turn_count"] == expected_count
    ttft_ms = metric_mean(metrics["ttft_ms"])
    ttfp_ms = metric_mean(metrics["ttfp_ms"])
    rtf = metric_mean(metrics["rtf"])
    assert ttft_ms is not None and ttft_ms >= 0
    assert ttfp_ms is not None and ttfp_ms >= 0
    assert rtf is not None and rtf >= 0


async def _receive_protocol_events(
    ws, required_types: set[str], *, timeout_s: float, event_log: list[dict[str, object]] | None = None
) -> list[dict[str, object]]:
    async def receive() -> list[dict[str, object]]:
        events: list[dict[str, object]] = [] if event_log is None else event_log
        seen: set[str] = set()
        while not required_types.issubset(seen):
            raw = await ws.recv()
            if not isinstance(raw, str):
                continue
            event = json.loads(raw)
            if not isinstance(event, dict):
                continue
            events.append(event)
            event_type = event.get("type")
            if event_type == "error":
                raise AssertionError(f"WebSocket protocol smoke received an error: {event}")
            if isinstance(event_type, str):
                seen.add(event_type)
        return events

    return await asyncio.wait_for(receive(), timeout=timeout_s)


async def _run_protocol_smoke(*, url: str, model: str, ref_audio: Path) -> list[dict[str, object]]:
    websocket_url = build_realtime_url(url, model, autostart=False)
    async with websockets.connect(websocket_url, max_size=64 * 1024 * 1024) as ws:
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "model": model,
                        "modalities": ["audio", "text"],
                        "ref_audio": _ref_audio_data_url(str(ref_audio)),
                    },
                }
            )
        )
        events = await _receive_protocol_events(
            ws,
            {"session.created", "session.updated"},
            timeout_s=60,
        )
        await ws.send(json.dumps({"type": "session.close"}))
        events.extend(await _receive_protocol_events(ws, {"session.closed"}, timeout_s=60))
    return events


async def _run_streaming_text_input(
    *, url: str, model: str, output_dir: Path, with_audio: bool, timeout_s: float = 120.0
) -> dict[str, object]:
    """Require facts from separate text fragments and, optionally, spoken PCM."""
    events: list[dict[str, object]] = []
    sent: list[dict[str, object]] = []
    waveform = bytearray()
    transcript: list[str] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    async with websockets.connect(build_realtime_url(url, model, autostart=False), max_size=64 * 1024 * 1024) as ws:

        async def send(event: dict[str, object]) -> None:
            sent.append(event)
            await ws.send(json.dumps(event))

        await send(
            {
                "type": "session.update",
                "session": {
                    "model": model,
                    "modalities": ["text", "audio"],
                    "instructions": "You are a concise assistant. Use the text and speech in this conversation. Answer in English.",
                    "input_audio_format": "pcm16",
                    "output_audio_format": "pcm16",
                    "temperature": 0,
                    "extra_body": {"auto_response": True, "force_listen_count": 0},
                },
            }
        )
        events.extend(await _receive_protocol_events(ws, {"session.created"}, timeout_s=60))
        created = next(e for e in events if e["type"] == "session.created")
        session = created["session"]
        assert isinstance(session, dict)
        assert "text" in session["capabilities"]["optional_input_modalities"]
        await send({"type": "input.text.append", "text": "Remember the code word ", "force_listen": True})
        await asyncio.sleep(0.2)
        await send({"type": "input.text.append", "text": "blue whale. ", "force_listen": True})
        if with_audio:
            path = validated_wav(
                Path(__file__).resolve().parents[2] / "assets/minicpmo_4_5/text_stream_number_16k.wav",
                "aa0d189849262dcc2a921740e5bdc124aebb1412e82bed0c2488099063afa413",
            )
            with wave.open(str(path)) as wav:
                pcm = wav.readframes(wav.getnframes())
            # Complete model units without a commit; keep the real speech and
            # its natural trailing silence, padding only the final partial unit.
            pcm += bytes((-len(pcm)) % 32000)
            for offset in range(0, len(pcm), 6400):
                await send(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(pcm[offset : offset + 6400]).decode(),
                        "format": "pcm16",
                        "sample_rate_hz": 16000,
                        "is_speech": True,
                        "force_listen": True,
                    }
                )
                if offset == 6400:
                    await send(
                        {
                            "type": "input.text.append",
                            "text": "Listen to the spoken secret number. ",
                            "force_listen": True,
                        }
                    )
                await asyncio.sleep(0.2)
        else:
            await send({"type": "input.text.append", "text": "The secret number is seven. ", "force_listen": True})
        await send(
            {"type": "input.text.append", "text": "What are the code word and the secret number? Say both briefly."}
        )
        try:
            await _receive_protocol_events(ws, {"response.done"}, timeout_s=timeout_s, event_log=events)
        finally:
            (output_dir / "input.json").write_text(json.dumps(sent, ensure_ascii=False, indent=2))
            (output_dir / "events.json").write_text(json.dumps(events, ensure_ascii=False, indent=2))
            await send({"type": "session.close"})
            events.extend(await _receive_protocol_events(ws, {"session.closed"}, timeout_s=30))
    for event in events:
        if event["type"] == "response.output_audio_transcript.delta":
            transcript.append(str(event.get("delta", "")))
        if event["type"] == "response.output_audio.delta":
            delta = event["delta"]
            assert isinstance(delta, str)
            waveform.extend(base64.b64decode(delta))
    with wave.open(str(output_dir / "response.wav"), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(waveform)
    answer = "".join(transcript)
    result = {
        "transcript": answer,
        "audio_bytes": len(waveform),
        "with_audio": with_audio,
        "response_statuses": [
            response["status"]
            for e in events
            if e["type"] == "response.done" and isinstance(response := e.get("response"), dict)
        ],
    }
    (output_dir / "events.json").write_text(json.dumps(events, ensure_ascii=False, indent=2))
    (output_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    assert result["response_statuses"] == ["completed"], result
    assert len(waveform) > 0, result
    # Native transcript chunks may omit whitespace at their boundaries.
    assert re.search(r"blue\s*whale", answer.lower()) and re.search(r"\b(?:seven|7)\b", answer.lower()), result
    return result


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
@pytest.mark.parametrize("with_audio", [False, True], ids=["text", "text-and-speech"])
def test_duplex_streaming_text_input(omni_server, tmp_path: Path, with_audio: bool) -> None:
    asyncio.run(
        _run_streaming_text_input(
            url=realtime_url(omni_server),
            model=omni_server.model,
            output_dir=tmp_path,
            with_audio=with_audio,
        )
    )


async def _run_text_only_response_create(
    *,
    url: str,
    model: str,
    ref_audio: Path,
    text: str,
    timeout_s: float = 120.0,
) -> dict[str, object]:
    """Drive a text prompt with no audio and return the server's answer.

    A Realtime client asks for speech from text with a user message item
    followed by ``response.create``. A model-native duplex session generates
    from audio units, so this returns whatever the server answers rather than
    assuming a response.
    """
    websocket_url = build_realtime_url(url, model, autostart=False)
    async with websockets.connect(websocket_url, max_size=64 * 1024 * 1024) as ws:
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "model": model,
                        "modalities": ["audio", "text"],
                        "output_audio_format": "pcm16",
                        "turn_detection": None,
                        "temperature": 0.0,
                        "ref_audio": _ref_audio_data_url(str(ref_audio)),
                        "extra_body": {"auto_response": False},
                    },
                }
            )
        )
        await _receive_protocol_events(ws, {"session.created", "session.updated"}, timeout_s=60)
        await ws.send(
            json.dumps(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": text}],
                    },
                }
            )
        )
        await ws.send(json.dumps({"type": "response.create"}))

        async def receive_outcome() -> dict[str, object]:
            while True:
                raw = await ws.recv()
                if not isinstance(raw, str):
                    continue
                event = json.loads(raw)
                if isinstance(event, dict) and event.get("type") in {"error", "response.done"}:
                    return event

        return await asyncio.wait_for(receive_outcome(), timeout=timeout_s)


class _SeededAudioResult(TypedDict):
    audio_bytes: int
    transcript: str
    output_text: str
    event_types: list[str]


class _SeededTurnResult(TypedDict):
    audio_bytes: int
    transcript: str
    output_text: str
    event_types: list[str]


async def _run_seeded_text_to_audio(
    *,
    url: str,
    model: str,
    ref_audio: Path | None,
    text: str,
    modalities: tuple[str, ...] = ("audio", "text"),
    silence_seconds: float = 12.0,
    timeout_s: float = 180.0,
) -> _SeededAudioResult:
    """Speak a seeded text: the duplex route's text-to-speech shape.

    A model-native session takes its text once, in the session context
    (``duplex_initial_user_text``), and then generates per audio unit. Silence
    carries no content of its own, so it only advances the clock and lets the
    model answer the seeded turn.
    """
    websocket_url = build_realtime_url(url, model, autostart=False)
    audio_bytes = 0
    transcript: list[str] = []
    output_text: list[str] = []
    seen: list[str] = []
    session_payload: dict[str, object] = {
        "model": model,
        "modalities": list(modalities),
        "input_audio_format": "pcm16",
        "output_audio_format": "pcm16",
        "turn_detection": None,
        "temperature": 0.0,
        "extra_body": {
            "auto_response": True,
            "force_listen_count": 0,
            "duplex_initial_user_text": text,
        },
    }
    if ref_audio is not None:
        session_payload["ref_audio"] = _ref_audio_data_url(str(ref_audio))
    async with websockets.connect(websocket_url, max_size=64 * 1024 * 1024) as ws:
        await ws.send(json.dumps({"type": "session.update", "session": session_payload}))

        async def reader() -> None:
            nonlocal audio_bytes
            while True:
                raw = await ws.recv()
                if not isinstance(raw, str):
                    continue
                event = json.loads(raw)
                if not isinstance(event, dict):
                    continue
                event_type = event.get("type")
                if isinstance(event_type, str):
                    seen.append(event_type)
                delta = event.get("delta")
                if event_type == "response.output_audio.delta" and isinstance(delta, str):
                    audio_bytes += len(base64.b64decode(delta))
                elif event_type == "response.output_audio_transcript.delta" and isinstance(delta, str):
                    transcript.append(delta)
                elif event_type == "response.output_text.delta" and isinstance(delta, str):
                    output_text.append(delta)
                elif event_type == "error":
                    raise AssertionError(f"seeded text turn received an error: {event}")

        reader_task = asyncio.create_task(reader())
        silence = bytes(2 * 16_000 * 200 // 1000)
        sent_ms = 0
        try:
            while sent_ms < silence_seconds * 1000 and "response.done" not in seen:
                sent_ms += 200
                await ws.send(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(silence).decode("ascii"),
                            "input_audio_format": "pcm16",
                            "sample_rate_hz": 16_000,
                            "duration_ms": 200,
                            "audio_end_ms": sent_ms,
                        }
                    )
                )
                await asyncio.sleep(0.2)
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout_s
            while loop.time() < deadline and "response.done" not in seen:
                await asyncio.sleep(0.5)
            if reader_task.done():
                await reader_task
            # Close explicitly. Dropping the socket parks the session in its
            # disconnect grace, where it keeps holding an admission slot and
            # starves the tests that follow.
            await ws.send(json.dumps({"type": "session.close"}))
            deadline = loop.time() + 30
            while loop.time() < deadline and "session.closed" not in seen:
                await asyncio.sleep(0.25)
        finally:
            reader_task.cancel()
    return {
        "audio_bytes": audio_bytes,
        "transcript": "".join(transcript),
        "output_text": "".join(output_text),
        "event_types": seen,
    }


@pytest.mark.core_model
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
def test_duplex_websocket_protocol_smoke(omni_server) -> None:
    ref_audio = resolve_ref_audio()
    events = asyncio.run(
        _run_protocol_smoke(
            url=realtime_url(omni_server),
            model=omni_server.model,
            ref_audio=ref_audio,
        )
    )
    event_types = [event.get("type") for event in events]
    assert "session.created" in event_types
    assert "session.updated" in event_types
    assert event_types[-1] == "session.closed"


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
def test_duplex_single_session_response_required(omni_server, tmp_path: Path) -> None:
    args = demo_args(
        omni_server=omni_server,
        input_wav=validated_input_wav(),
        ref_audio=resolve_ref_audio(),
        output_dir=tmp_path / "single_session",
    )
    args.turns = 2
    # Require a response to a complete utterance. Cropping this 5.47 s fixture
    # at 1.4 s can legitimately leave the native model listening on a later turn.
    args.turn_duration_ms = [0] * args.turns
    result = asyncio.run(run_demo(args))
    assert result["ok"] is True
    _assert_positive_int(result["audio_delta_count"])
    assert result["done_count"] == 2
    assert result["error_count"] == 0
    assert result["all_audio_responses_have_transcript"] is True
    assert result["transcript_delta_done_ok"] is True
    _assert_request_metrics(result["request_metrics"], expected_count=2)
    _assert_session_metrics(result["session_metrics"], expected_count=2)


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
def test_duplex_single_session_video_input(omni_server, tmp_path: Path) -> None:
    """Audio plus a 1 fps camera track, the omni-duplex video contract.

    Frames ride the audio appends, so the response contract is unchanged: what
    this covers is that interleaved vision input keeps the turn intact instead
    of stalling or erroring out mid-segment.
    """
    args = demo_args(
        omni_server=omni_server,
        input_wav=validated_input_wav(),
        ref_audio=resolve_ref_audio(),
        output_dir=tmp_path / "video_input",
    )
    args.turns = 2
    args.turn_duration_ms = [args.first_turn_ms] * args.turns
    frames = duplex_camera_frames(seconds=4, cache_dir=tmp_path / "camera")
    args.video_frames_b64 = frames
    # Each unit also carries a composite of its interior sub-frames, so the
    # append exercises the official two-image frame_list that carries motion.
    args.video_stacked_frames_b64 = [concat_frames_b64([frames[index]] * 2) for index in range(len(frames))]

    result = asyncio.run(run_demo(args))

    assert result["ok"] is True
    assert result["video_frame_count"] == 4
    assert result["video_stacked_frame_count"] == 4
    _assert_positive_int(result["audio_delta_count"])
    assert result["done_count"] == 2
    assert result["error_count"] == 0
    assert result["all_audio_responses_have_transcript"] is True
    assert result["transcript_delta_done_ok"] is True
    _assert_request_metrics(result["request_metrics"], expected_count=2)
    _assert_session_metrics(result["session_metrics"], expected_count=2)


def _duplex_decisions(events: list[dict[str, object]]) -> int:
    """Units that reached a listen-or-speak outcome, not an open response."""
    return sum(event.get("type") in {"response.listen", "response.done"} for event in events)


def _open_responses(events: list[dict[str, object]]) -> int:
    created = sum(event.get("type") == "response.created" for event in events)
    done = sum(event.get("type") == "response.done" for event in events)
    return created - done


def _audio_delta_bytes(events: list[dict[str, object]]) -> int:
    total = 0
    for event in events:
        if event.get("type") != "response.output_audio.delta":
            continue
        delta = event.get("delta")
        if isinstance(delta, str):
            total += len(base64.b64decode(delta))
    return total


async def _collect_socket_events(ws, events: list[dict[str, object]], stop: asyncio.Event) -> None:
    try:
        while not stop.is_set():
            raw = await ws.recv()
            if not isinstance(raw, str):
                continue
            event = json.loads(raw)
            if isinstance(event, dict):
                events.append(event)
    except websockets.exceptions.ConnectionClosed:
        return


async def _wait_for_events(events: list[dict[str, object]], predicate, *, timeout_s: float, label: str) -> None:
    async def wait() -> None:
        while not predicate():
            if any(event.get("type") == "error" for event in events):
                raise AssertionError(next(event for event in events if event.get("type") == "error"))
            await asyncio.sleep(0.05)

    try:
        await asyncio.wait_for(wait(), timeout=timeout_s)
    except TimeoutError as exc:
        seen = [event.get("type") for event in events]
        raise AssertionError(f"timed out waiting for {label}; events={seen}") from exc


class _VideoThenAudioResult(TypedDict):
    vision_decisions: int
    audio_bytes: int
    error_count: int


async def _run_video_only_then_audio(
    *,
    url: str,
    model: str,
    ref_audio: Path,
    frames: list[str],
    speech_pcm16: bytes,
) -> _VideoThenAudioResult:
    """VISION units with no PCM, then one speech turn on the same session.

    Each frame is its own append and must settle (listen, or a speak response
    that finishes) before the next input. The committed speech turn then has to
    produce audio on that same session.
    """
    events: list[dict[str, object]] = []
    speech_at = 0
    stop = asyncio.Event()
    websocket_url = build_realtime_url(url, model, autostart=False)
    async with websockets.connect(websocket_url, max_size=64 * 1024 * 1024) as ws:
        reader = asyncio.create_task(_collect_socket_events(ws, events, stop))
        try:
            await ws.send(
                json.dumps(
                    {
                        "type": "session.update",
                        "session": {
                            "model": model,
                            "modalities": ["audio", "text"],
                            "input_audio_format": "pcm16",
                            "output_audio_format": "pcm16",
                            "turn_detection": None,
                            "temperature": 0.0,
                            "ref_audio": _ref_audio_data_url(str(ref_audio)),
                            "extra_body": {"auto_response": True, "force_listen_count": 0},
                        },
                    }
                )
            )
            await _wait_for_events(
                events,
                lambda: any(event.get("type") == "session.created" for event in events),
                timeout_s=60,
                label="session.created",
            )
            for index, frame in enumerate(frames):
                decisions_before = _duplex_decisions(events)
                await ws.send(json.dumps({"type": "input_audio_buffer.append", "video_frames": [frame]}))
                await _wait_for_events(
                    events,
                    lambda decisions_before=decisions_before: (
                        _duplex_decisions(events) > decisions_before and _open_responses(events) == 0
                    ),
                    timeout_s=180,
                    label=f"vision unit {index} decision",
                )
            speech_at = len(events)
            await _send_pcm16(
                ws,
                speech_pcm16,
                chunk_ms=200,
                realtime_delay=True,
                hints={"transcript": "duplex CI speech"},
            )
            await ws.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))
            await _wait_for_events(
                events,
                lambda: (
                    _audio_delta_bytes(events[speech_at:]) > 0
                    and any(event.get("type") == "response.done" for event in events[speech_at:])
                ),
                timeout_s=180,
                label="audio response after the vision units",
            )
            await ws.send(json.dumps({"type": "session.close"}))
            await _wait_for_events(
                events,
                lambda: any(event.get("type") == "session.closed" for event in events),
                timeout_s=60,
                label="session.closed",
            )
        finally:
            stop.set()
            reader.cancel()
            try:
                await reader
            except asyncio.CancelledError:
                pass
    return {
        "vision_decisions": _duplex_decisions(events[:speech_at]),
        "audio_bytes": _audio_delta_bytes(events[speech_at:]),
        "error_count": sum(event.get("type") == "error" for event in events),
    }


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
def test_duplex_video_only_units_then_audio_input(omni_server, tmp_path: Path) -> None:
    """Frame-only VISION units, then the speech turn the audio duplex test uses.

    A muted camera and a clip with no soundtrack send frames without PCM. The
    following speech turn is the same committed full utterance as
    ``test_duplex_single_session_response_required``, so a session that accepted
    video still has to answer audio. A cropped window can legitimately leave the
    native model listening.
    """
    frames = duplex_camera_frames(seconds=2, cache_dir=tmp_path / "camera")
    speech = _read_wav_pcm16(validated_input_wav())
    result = asyncio.run(
        _run_video_only_then_audio(
            url=realtime_url(omni_server),
            model=omni_server.model,
            ref_audio=resolve_ref_audio(),
            frames=frames,
            speech_pcm16=speech,
        )
    )

    assert result["error_count"] == 0
    assert result["vision_decisions"] == 2
    assert result["audio_bytes"] > 0


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
@pytest.mark.parametrize(
    ("locale", "text"),
    [
        ("en", "Please say exactly: the quick brown fox jumps over the lazy dog."),
        ("zh", "请朗读：今天天气很好，我们一起去公园散步。"),
    ],
)
def test_duplex_seeded_text_to_audio(omni_server, locale: str, text: str) -> None:
    """text -> audio over the duplex route, in both locales.

    This is the case the deleted turn-based ``text -> audio`` tests covered.
    It is also the shape the Seed-TTS Realtime backend uses, so it guards the
    benchmark path as well as the modality.
    """
    result = asyncio.run(
        _run_seeded_text_to_audio(
            url=realtime_url(omni_server),
            model=omni_server.model,
            ref_audio=resolve_ref_audio(),
            text=text,
        )
    )

    assert "response.done" in result["event_types"], result["event_types"]
    assert int(result["audio_bytes"]) > 0, f"{locale} seeded text produced no audio"
    assert str(result["transcript"]).strip(), f"{locale} seeded text produced audio with no transcript"


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
def test_duplex_seeded_text_to_audio_uses_model_default_reference_audio(omni_server) -> None:
    """Audio-output sessions can use the prompt bundled with the model."""
    result = asyncio.run(
        _run_seeded_text_to_audio(
            url=realtime_url(omni_server),
            model=omni_server.model,
            ref_audio=None,
            text="Please say: the quick brown fox jumps over the lazy dog.",
        )
    )

    assert "response.done" in result["event_types"], result["event_types"]
    assert int(result["audio_bytes"]) > 0, "seeded text with the model default produced no audio"
    assert str(result["transcript"]).strip(), "seeded text with the model default produced no transcript"


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
def test_duplex_seeded_text_to_text_needs_no_reference_voice(omni_server) -> None:
    """Text-only sessions do not need to load or send a reference voice.

    The model is model-native and may still speak its answer, so this checks the
    text side and verifies that the text-only configuration skips reference
    audio loading; it does not assert the absence of audio.
    """
    result = asyncio.run(
        _run_seeded_text_to_audio(
            url=realtime_url(omni_server),
            model=omni_server.model,
            ref_audio=None,
            text="What is the capital of France? Answer in one short sentence.",
            modalities=("text",),
        )
    )

    assert "response.done" in result["event_types"], result["event_types"]
    produced_text = str(result["output_text"]) or str(result["transcript"])
    assert produced_text.strip(), f"text-only session produced nothing: {result['event_types']}"


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
def test_duplex_seeded_text_to_long_audio_output(omni_server) -> None:
    """A longer answer, so Code2Wav runs across many frames rather than one.

    Replaces the deleted ``text_to_audio_long_output`` case. The assertion is
    on the amount of audio rather than its content: the point is that a long
    answer streams to completion, not that the model says any given word.
    """
    result = asyncio.run(
        _run_seeded_text_to_audio(
            url=realtime_url(omni_server),
            model=omni_server.model,
            ref_audio=resolve_ref_audio(),
            text="What is the capital of China? Answer in about 40 words.",
            silence_seconds=30.0,
            timeout_s=240.0,
        )
    )

    assert "response.done" in result["event_types"], result["event_types"]
    # 24 kHz mono pcm16: 2 s of speech is 96000 bytes, comfortably more than a
    # single Code2Wav frame and well under a 40-word answer.
    assert int(result["audio_bytes"]) > 96_000, f"expected a long answer, got {result['audio_bytes']} bytes"
    assert str(result["transcript"]).strip()


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
def test_duplex_seeded_long_form_generation(omni_server) -> None:
    """Long-form Chinese generation, replacing the deleted long-form case."""
    result = asyncio.run(
        _run_seeded_text_to_audio(
            url=realtime_url(omni_server),
            model=omni_server.model,
            ref_audio=resolve_ref_audio(),
            text="帮我讲一个100字的故事。",
            silence_seconds=30.0,
            timeout_s=240.0,
        )
    )

    assert "response.done" in result["event_types"], result["event_types"]
    assert int(result["audio_bytes"]) > 96_000, f"expected long-form audio, got {result['audio_bytes']} bytes"
    assert str(result["transcript"]).strip()


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
def test_duplex_sequential_sessions_are_independent(omni_server) -> None:
    """A second session must answer its own prompt, not replay the first one.

    Replaces the deleted ``sequential_requests_independent`` case. Sessions are
    engine-resident now, so this is the check that one session's context does
    not leak into the next one on the same stages.
    """
    first = asyncio.run(
        _run_seeded_text_to_audio(
            url=realtime_url(omni_server),
            model=omni_server.model,
            ref_audio=resolve_ref_audio(),
            text="What is the capital of France? Answer in one short sentence.",
        )
    )
    second = asyncio.run(
        _run_seeded_text_to_audio(
            url=realtime_url(omni_server),
            model=omni_server.model,
            ref_audio=resolve_ref_audio(),
            text="What is the capital of China? Answer in one short sentence.",
        )
    )

    for result in (first, second):
        assert "response.done" in result["event_types"], result["event_types"]
        assert int(result["audio_bytes"]) > 0
        assert str(result["transcript"]).strip()

    # Different prompts must not produce the same answer: that would mean the
    # second session inherited the first one's context.
    assert str(first["transcript"]).strip() != str(second["transcript"]).strip()


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
def test_duplex_text_only_response_create_is_rejected(omni_server) -> None:
    """A duplex session generates from audio: a text-only prompt is refused, not ignored.

    Every session on this route is model-native, and such a model decides per
    audio unit whether to speak: conversation items are context, not a turn.
    Refusing is the point -- opening a response the model never fills costs the
    caller the session's whole idle timeout to discover. A text prompt reaches
    the model through the session's seeded opening turn
    (``initial_user_text``) instead, which is what ``/v1/chat/completions``
    uses and what the Seed-TTS Realtime backend has to be ported to.
    """
    outcome = asyncio.run(
        _run_text_only_response_create(
            url=realtime_url(omni_server),
            model=omni_server.model,
            ref_audio=resolve_ref_audio(),
            text="Please say: the quick brown fox jumps over the lazy dog.",
        )
    )

    assert outcome.get("type") == "error", outcome
    error = outcome.get("error")
    assert isinstance(error, dict), outcome
    assert error.get("code") == "text_only_turn_unsupported", outcome
    assert error.get("type") == "invalid_request_error", outcome


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
def test_duplex_single_session_still_image_input(omni_server, tmp_path: Path) -> None:
    """A spoken turn with one still image attached.

    The still-image case is a one-element frame list, which the client repeats
    on every unit of the turn: unlike the camera track it never advances, so
    this covers the image path the turn-based ``image -> text + audio`` request
    used to cover.
    """
    args = demo_args(
        omni_server=omni_server,
        input_wav=validated_input_wav(),
        ref_audio=resolve_ref_audio(),
        output_dir=tmp_path / "still_image",
    )
    args.turns = 2
    args.turn_duration_ms = [args.first_turn_ms] * args.turns
    args.video_frames_b64 = duplex_camera_frames(seconds=1, cache_dir=tmp_path / "still")[:1]

    result = asyncio.run(run_demo(args))

    assert result["ok"] is True
    assert result["video_frame_count"] == 1
    assert result["video_stacked_frame_count"] == 0
    _assert_positive_int(result["audio_delta_count"])
    assert result["done_count"] == 2
    assert result["error_count"] == 0
    assert result["all_audio_responses_have_transcript"] is True
    assert result["transcript_delta_done_ok"] is True
    _assert_request_metrics(result["request_metrics"], expected_count=2)
    _assert_session_metrics(result["session_metrics"], expected_count=2)


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
def test_duplex_two_sessions_resume_and_takeover(omni_server, tmp_path: Path) -> None:
    result = asyncio.run(
        run_multi_session(
            multi_session_args(
                omni_server=omni_server,
                input_wav=validated_input_wav(),
                ref_audio=resolve_ref_audio(),
                output_dir=tmp_path / "multi_session",
                response_required=True,
            )
        )
    )
    assert result["ok"] is True
    assert result["session_count"] == 2
    assert result["resume"]["ok"] is True
    assert result["takeover"]["ok"] is True
    assert not result["failures"]
    assert all(session["audio_delta_count"] > 0 for session in result["sessions"])
    assert all(session["done_count"] == 1 for session in result["sessions"])
    assert all(session["error_count"] == 0 for session in result["sessions"])
    for session in result["sessions"]:
        _assert_request_metrics(session["request_metrics"], expected_count=1)
        _assert_session_metrics(session["session_metrics"], expected_count=1)


def _assert_complete(result, *, require_audio=False):
    assert result["created"] == 1
    assert result["committed"] > 0
    assert result["done"] > 0
    assert result["closed"] == 1
    assert result["errors"] == []
    if require_audio:
        assert result["audio_bytes"] > 0


@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
@pytest.mark.parametrize("mode,reference", [("basic", False), ("context", False), ("context", True)])
def test_window_rebuild_and_next_session(omni_server, mode, reference):
    for _ in range(2):
        result = asyncio.run(
            run_window_turn(
                url=realtime_url(omni_server),
                model=omni_server.model,
                input_wav=validated_input_wav(),
                mode=mode,
                ref_audio=resolve_ref_audio() if reference else None,
            )
        )
        _assert_complete(result, require_audio=reference)


@hardware_test(res={"cuda": ["H100", "B200"], "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.full_model
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
@pytest.mark.parametrize("mode,camera", [("basic", False), ("context", False), ("context", True)])
def test_window_continuous_input(omni_server, tmp_path, mode, camera):
    frames = duplex_camera_frames(seconds=4, cache_dir=tmp_path / "camera") if camera else None
    result = asyncio.run(
        run_window_turn(
            url=realtime_url(omni_server),
            model=omni_server.model,
            input_wav=validated_input_wav(),
            mode=mode,
            repeats=24,
            ref_audio=resolve_ref_audio(),
            video_frames=frames,
        )
    )
    _assert_complete(result, require_audio=True)
    assert isinstance(result["input_seconds"], (int, float)) and result["input_seconds"] > 120
    if camera:
        assert isinstance(result["frames_sent"], int) and result["frames_sent"] >= 120


@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
@pytest.mark.parametrize("mode", ["off", "basic", "context"])
def test_window_buffered_flush(omni_server, mode):
    result = asyncio.run(
        run_window_turn(
            url=realtime_url(omni_server),
            model=omni_server.model,
            input_wav=validated_input_wav(),
            mode=mode,
            ref_audio=resolve_ref_audio(),
            buffered_flush=True,
        )
    )
    _assert_complete(result, require_audio=True)


@pytest.mark.advanced_model
@pytest.mark.skip(
    reason=(
        "Intermittent long-video scene-coverage failures (including the final scene); "
        "tracked in https://github.com/vllm-project/vllm-omni/issues/10417"
    )
)
@hardware_test(res={"cuda": ["H100", "B200"]}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
def test_duplex_long_video_scene_recognition(omni_server, tmp_path: Path, monkeypatch) -> None:
    manifest = load_manifest()
    wav, frames = unpack_inputs(tmp_path / "input")
    reference = resolve_ref_audio()
    assert hashlib.sha256(reference.read_bytes()).hexdigest() == manifest["reference_audio_sha256"], (
        "Reference voice differs from the validated fixture; do not silently compare another conditioning input."
    )
    repo = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(
        "minicpmo_recognition_demo", repo / "examples/online_serving/minicpmo/realtime_duplex_demo.py"
    )
    assert spec is not None and spec.loader is not None
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    monkeypatch.setattr(demo, "_resolve_duplex_av_inputs", lambda **kwargs: (str(wav), frames, [None] * len(frames)))
    attempts_root = repo / "tests/e2e/online_serving/results/minicpmo_duplex_recognition" / uuid.uuid4().hex
    args = argparse.Namespace(
        output_dir=str(attempts_root / "attempt_0"),
        input_wav=str(wav),
        input_video=None,
        video_fps=1,
        frame_max_side=0,
        stack_frames=1,
        url=realtime_url(omni_server),
        model=omni_server.model,
        ref_audio=str(reference),
        temperature=0.0,
        instructions=manifest["instructions"],
        sliding_window_mode="off",
        basic_window_high_tokens=8000,
        basic_window_low_tokens=6000,
        context_max_units=24,
        context_previous_max_tokens=500,
        timeout_s=90,
        chunk_ms=200,
        no_realtime_pacing=False,
        tail_silence_s=8.2,
        final_create_response=True,
        post_commit_replay_seconds=15.0,
        require_audio=True,
    )
    for attempt in range(2):
        attempt_dir = attempts_root / f"attempt_{attempt}"
        args.output_dir = str(attempt_dir)
        result = asyncio.run(demo.run_demo(args))
        events = [json.loads(line) for line in (attempt_dir / "events.jsonl").read_text().splitlines()]
        report = evaluate_session(
            result["transcript"],
            events,
            manifest["scenes"],
            forced_response_windows=result["post_commit"]["forced_response_windows"],
        )
        report["fixture_archive_sha256"] = manifest["archive_sha256"]
        report["reference_audio_sha256"] = manifest["reference_audio_sha256"]
        report["scope"] = "12 scene descriptions plus response completion; not all-question accuracy or token parity"
        report["post_commit"] = result["post_commit"]
        report["attempt"] = attempt
        if attempt > 0:
            report["retry_reason"] = (
                "coverage-only failure on the previous attempt (see the "
                "attempt_0 recognition.json for the retained first pass)"
            )
        (attempt_dir / "recognition.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        assert result["ok"], result
        assert result["video_frames_sent"] == 180, result
        assert result["post_commit"]["input_had_residual_model_unit"] is True, result
        if report["passed"]:
            break
        if attempt == 0 and not report["protocol_errors"]:
            warnings.warn(f"duplex scene coverage failed once, retrying: {report}")
            continue
        assert report["passed"], report
    if report["passed"] and report["attempt"] > 0:
        first_pass = json.loads((attempts_root / "attempt_0" / "recognition.json").read_text(encoding="utf-8"))
        assert (attempts_root / "attempt_0" / "events.jsonl").exists()
        assert first_pass["passed"] is False and not first_pass["protocol_errors"], first_pass


async def _run_interrupted_recall(
    *,
    url: str,
    model: str,
    cancel: str,
    secret: str,
    event_path: Path,
    interruptions: int = 1,
    text_only: bool = False,
    check_clear: bool = False,
):
    """Send the follow-up immediately after cancel, without playback ACKs or filler inputs."""
    state = DemoState()
    events = state.events
    commands = []
    try:
        async with websockets.connect(build_realtime_url(url, model, autostart=False), max_size=None) as ws:

            async def send(event):
                commands.append({"after_received_events": len(events), **event})
                await ws.send(json.dumps(event))

            async def receive_until(predicate, *, timeout=60):
                async def receive():
                    while True:
                        event = json.loads(await ws.recv())
                        event.pop("resume_token", None)
                        state.add(event)
                        assert event.get("type") != "error", event
                        if predicate(event):
                            return event

                return await asyncio.wait_for(receive(), timeout=timeout)

            await send(
                {
                    "type": "session.update",
                    "session": {
                        "model": model,
                        "modalities": ["text"] if text_only else ["text", "audio"],
                        "temperature": 0.0,
                        "extra_body": {"auto_response": True, "force_listen_count": 0},
                        "turn_detection": None,
                        "overlap_policy": "listen_only",
                        "playback_commit_policy": "ack_only",
                    },
                }
            )
            await receive_until(lambda e: e.get("type") == "session.updated")
            remember = f"Remember the secret word {secret}. Do not say it unless asked."
            question = "What is the secret word I asked you to remember? Say only that word."
            if text_only:
                remember = f"Remember my secret word {secret}. Do not say it unless asked."
                question = "What was my secret word? Say only that word in English."
            await send(
                {
                    "type": "input.text.append",
                    "text": remember,
                    "force_listen": True,
                }
            )
            audio_types = {"response.output_audio.delta", "response.audio.delta"}
            count_prompt = "Count slowly out loud from one to fifty in English. Say each number. Start now."
            if text_only:
                count_prompt = (
                    "Count slowly from one to one thousand, spelling out every number in English, "
                    "one at a time. Start now."
                )
            for index in range(interruptions):
                await send(
                    {
                        "type": "input.text.append",
                        "text": count_prompt,
                    }
                )
                if text_only:
                    output = await receive_until(
                        lambda e: e.get("type") == "response.output_text.delta"
                        and ("five" in e["delta"].casefold() or e["delta"].strip() == "5"),
                        timeout=120,
                    )
                else:
                    output = await receive_until(lambda e: e.get("type") in audio_types and e.get("delta"))
                old_id = output["response_id"]
                assert not any(
                    e.get("type") == "response.done" and e.get("response", {}).get("id") == old_id for e in events
                ), "The counting response must still be active when interrupted"
                await send({"type": cancel, "response_id": old_id})
                if index == interruptions - 1:
                    await send(
                        {
                            "type": "input.text.append",
                            "text": question,
                        }
                    )
                cancelled = await receive_until(
                    lambda e: e.get("type") == "response.done" and e.get("response", {}).get("id") == old_id
                )
                assert cancelled["response"]["status"] == "cancelled", cancelled
                if index < interruptions - 1:
                    await asyncio.sleep(0.2)
            boundary = len(events)
            done = await receive_until(
                lambda e: e.get("type") == "response.done" and e.get("response", {}).get("id") != old_id
            )
            tail = events[boundary:]
            transcript_types = {
                "response.output_audio_transcript.delta",
                "response.audio_transcript.delta",
                "response.output_text.delta",
            }
            new_id = done["response"]["id"]
            transcript = "".join(
                e.get("delta", "") for e in tail if e.get("type") in transcript_types and e.get("response_id") == new_id
            )
            packets = [e for e in tail if e.get("type") in audio_types and e.get("delta")]
            if check_clear:
                samples = 0
                for packet, pcm in zip(packets, state.response_audio_deltas[new_id], strict=True):
                    samples += len(pcm) // 2
                    sent_ms = packet["metadata"]["playback"]["sent_ms"]
                    assert abs(samples * 1000 / packet["sample_rate_hz"] - sent_ms) <= 1, packet["metadata"]
                played_ms = done["response"]["metadata"]["playback"]["sent_ms"]
                await send({"type": "playback.ack", "response_id": new_id, "played_ms": played_ms})
                await receive_until(lambda e: e["type"] == "playback.acknowledged")
                await send({"type": "output_audio_buffer.clear"})
                await receive_until(lambda e: e["type"] == "output_audio_buffer.cleared")
                await send({"type": "input_audio_buffer.append", "audio": base64.b64encode(bytes(32000)).decode()})
                await send({"type": "output_audio_buffer.clear"})
                await receive_until(lambda e: e["type"] == "output_audio_buffer.cleared")
            await send({"type": "session.close"})
            await receive_until(lambda e: e.get("type") == "session.closed")
            if check_clear:
                assert sum(e["type"] == "output_audio_buffer.cleared" for e in events) == 2
            assert state.stale_audio_delta_count() == 0, "Received audio for a cancelled response"
            assert done["response"]["status"] == "completed", done
            if text_only:
                assert not packets, tail
                assert all(e["response_id"] == new_id for e in tail if e["type"] == "response.output_text.delta"), tail
            else:
                assert packets and all(e["response_id"] == new_id for e in packets), tail
            return transcript
    finally:
        event_path.write_text(json.dumps(events, ensure_ascii=False, indent=2))
        event_path.with_suffix(".commands.json").write_text(json.dumps(commands, ensure_ascii=False, indent=2))
        transcripts = [
            f"{e['response_id']}  {e.get('transcript', e.get('text', ''))}"
            for e in events
            if e["type"] in {"response.output_audio_transcript.done", "response.output_text.done"}
        ]
        event_path.with_suffix(".txt").write_text("\n".join(transcripts) + "\n")
        for response_id, chunks in state.response_audio_deltas.items():
            _write_wav(
                event_path.with_name(f"{response_id}.wav"), b"".join(chunks), sample_rate_hz=state.output_sample_rate_hz
            )


def _recalls_own_secret(transcript: str, secret: str, session_secrets: tuple[str, ...]) -> bool:
    words = set("".join(c if c.isalnum() else " " for c in transcript.casefold()).split())
    counting_words = (
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty".split()
    )
    return (
        words.intersection(session_secrets) == {secret}
        and words.isdisjoint(counting_words)
        and not any(word.isdigit() for word in words)
    )


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", _CONCURRENCY_SERVER_PARAMS, indirect=True)
@pytest.mark.parametrize("sessions", [1, 4])
def test_duplex_overlapping_turns(omni_server, tmp_path: Path, sessions: int):
    args = multi_session_args(
        omni_server=omni_server,
        input_wav=validated_input_wav(),
        ref_audio=resolve_ref_audio(),
        output_dir=tmp_path / f"concurrency_{sessions}",
        response_required=True,
    )
    args.sessions = sessions
    args.turns = 2
    args.turn_duration_ms = [0] * args.turns
    args.allow_extra_responses = True
    args.synchronized_start = True
    args.disconnect_session_index = None
    args.takeover_session_index = None
    result = asyncio.run(run_multi_session(args))
    assert result["ok"] is True, json.dumps(result, ensure_ascii=False, indent=2)
    assert result["session_count"] == sessions
    assert result["identity_isolation_ok"] is True
    assert not result["failures"]
    session_results = result["sessions"]
    assert isinstance(session_results, list), result
    for session in session_results:
        assert session["audio_delta_count"] > 0, session
        assert session["done_count"] >= args.turns, session
        assert session["turn_outcomes"] == ["speak"] * args.turns, session
        assert session["error_count"] == 0, session


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", _CONCURRENCY_SERVER_PARAMS, indirect=True)
def test_duplex_new_session_during_long_response(omni_server):
    ref_audio = resolve_ref_audio()

    async def speak(text, delay):
        await asyncio.sleep(delay)
        return await _run_seeded_text_to_audio(
            url=realtime_url(omni_server),
            model=omni_server.model,
            ref_audio=ref_audio,
            text=text,
            silence_seconds=30.0,
        )

    async def overlap():
        return await asyncio.gather(
            speak("What is the capital of China? Answer in about 40 words.", 0),
            speak("What is the capital of France? Answer in one short sentence.", 2),
        )

    first, second = asyncio.run(overlap())
    for result in (first, second):
        assert "response.done" in result["event_types"], result
        assert result["audio_bytes"] > 0, result
        assert str(result["transcript"]).strip(), result
    assert first["audio_bytes"] > 96_000, first
    assert str(first["transcript"]).strip() != str(second["transcript"]).strip()


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", _CONCURRENCY_SERVER_PARAMS, indirect=True)
@pytest.mark.parametrize(
    "cancel,sessions,interruptions",
    [
        ("response.cancel", 1, 1),
        ("response.cancel", 2, 1),
        ("response.cancel", 1, 2),
    ],
)
def test_duplex_immediate_recall_after_interrupt(
    omni_server, tmp_path: Path, cancel: str, sessions: int, interruptions: int
):
    secrets = ("robin", "squirrel")[:sessions]

    async def recall():
        return await asyncio.gather(
            *(
                _run_interrupted_recall(
                    url=realtime_url(omni_server),
                    model=omni_server.model,
                    cancel=cancel,
                    secret=secret,
                    event_path=tmp_path / f"{secret}.json",
                    interruptions=interruptions,
                    check_clear=sessions == 1 and interruptions == 1,
                )
                for secret in secrets
            )
        )

    for secret, transcript in zip(secrets, asyncio.run(recall()), strict=True):
        assert _recalls_own_secret(transcript, secret, secrets), (secret, transcript)


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_server", _CONCURRENCY_SERVER_PARAMS, indirect=True)
def test_duplex_server_answers_image_chat_from_the_image(omni_server, openai_client):
    """The duplex Thinker also serves /v1/chat/completions: its image features must reach the prompt."""
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (224, 224), (255, 0, 0)).save(buffer, format="JPEG")
    image_url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    request_config = {
        "model": omni_server.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": "What color is this image? Answer with one word."},
                ],
            }
        ],
        "stream": True,
        "modalities": ["text"],
        "key_words": {"text": ["red"]},
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    openai_client.send_omni_request(request_config)


@pytest.mark.advanced_model
@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize(
    "omni_server",
    [
        OmniServerParams(
            model=MODEL,
            stage_config_path=get_deploy_config_path("minicpmo_4_5_duplex_thinker_only.yaml"),
            use_stage_cli=False,
            server_args=["--trust-remote-code"],
        )
    ],
    indirect=True,
)
def test_thinker_only_recall_after_interrupted_continuation(omni_server, tmp_path: Path):
    transcript = asyncio.run(
        _run_interrupted_recall(
            url=realtime_url(omni_server),
            model=omni_server.model,
            cancel="response.cancel",
            secret="robin",
            event_path=tmp_path / "robin.json",
            text_only=True,
        )
    )
    assert _recalls_own_secret(transcript, "robin", ("robin",)), transcript

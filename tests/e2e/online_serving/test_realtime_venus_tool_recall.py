# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in real-checkpoint test for tool recall over continuous native duplex.

Set VENUS_DUPLEX_URL and VENUS_DUPLEX_MODEL to a running Venus WebSocket
endpoint and its served model id. Set VENUS_DUPLEX_WAV_DIR to a directory
containing mono 16 kHz PCM16 clips gadget.wav, widget_exact.wav and recall.wav.
The clips ask for gadget inventory, widget inventory, and the earlier gadget
inventory respectively. Long runs require VENUS_DUPLEX_SERVER_LOG (INFO).
The voice-only variants also require audit_recall.wav asking for the first
gadget lookup's six-digit audit code. Text probes isolate recall from speech recognition.
Protocol traces and answer WAVs go to pytest's
temporary directory.
"""

import asyncio
import io
import json
import os
import re
import secrets
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
from PIL import Image, ImageDraw

from tests.helpers.mark import hardware_test
from vllm_omni.clients.duplex import (
    DuplexClient,
    EventCollector,
    SessionConfig,
    image_data_url,
    read_pcm16_wav,
    write_pcm16_wav,
)
from vllm_omni.clients.tool_calls import DuplexToolRunner, function_call_session_defaults

pytestmark = [pytest.mark.full_model, pytest.mark.omni]

LOOKUPS = (("gadget", "gadget.wav", 73), ("widget", "widget_exact.wav", 46))
TOOL = {
    "type": "function",
    "name": "delegate",
    "description": "Delegate an inventory lookup to the application.",
    "parameters": {
        "type": "object",
        "properties": {"question": {"type": "string"}},
        "required": ["question"],
    },
}
SILENCE = bytes(32_000)
AUDIO_DELTA = "response.output_audio.delta"


class _Turn(TypedDict):
    label: str
    response_id: str
    text: str
    audio_bytes: int


def _speech(path: Path) -> bytes:
    pcm = read_pcm16_wav(path)
    unit_size = len(SILENCE)
    return pcm + bytes(-len(pcm) % unit_size)


def _camera_frame(second: int) -> str:
    frame = Image.new("RGB", (448, 448), (22, 40, 57))
    draw = ImageDraw.Draw(frame)
    x, y = (second * 23) % 356, (second * 31) % 356
    draw.rectangle((x, y, x + 90, y + 90), fill=(190, (second * 17) % 256, 55))
    draw.text((8, 8), f"Frame {second}", fill="white")
    buffer = io.BytesIO()
    frame.save(buffer, format="JPEG")
    return image_data_url(buffer.getvalue())


def _has_count(text: str, count: int) -> bool:
    return str(count) in "".join(char if char.isascii() and char.isdigit() else " " for char in text).split()


def _matches_audit(text: str, audit: int, widget_count: int) -> bool:
    digits = r"\s*".join(str(audit))
    match = re.search(rf"(?<!\d){digits}(?!\d)", text)
    if match is None:
        return False
    return not _has_count(text[: match.start()] + " " + text[match.end() :], widget_count)


async def _run_recall(
    url: str,
    model: str,
    directory: Path,
    wav_dir: Path,
    *,
    mode: str,
    media_seconds: int,
    preflight: bool = False,
    text_recall: bool = False,
) -> None:
    counts = {product: count for product, _, count in LOOKUPS}
    lookup_audio = {product: _speech(wav_dir / filename) for product, filename, _ in LOOKUPS}
    use_audit = bool(media_seconds or preflight)
    audit = 100000 + secrets.randbelow(900000)
    replay_lines: list[str] = []
    log = Path(os.environ["VENUS_DUPLEX_SERVER_LOG"]) if media_seconds else None
    offset = log.stat().st_size if log else 0
    collector = EventCollector()
    media_seconds_sent = frames_sent = 0
    turns: list[_Turn] = []
    requested: list[str] = []
    tool_errors: list[dict[str, str | None]] = []
    active_product: str | None = None

    def tool_result(product: str) -> str:
        result = f"The current {product} inventory is {counts[product]} units."
        if product == "gadget" and use_audit:
            result = (
                f"For later reference, the {product} audit code is {audit}. "
                f"This result is for {product} only. Say only: {result}"
            )
        return result

    async def delegate(arguments: dict[str, object]) -> str:
        question = str(arguments["question"])
        requested.append(question)
        product = active_product
        if product is None or product not in question.lower():
            tool_errors.append({"expected_product": active_product, "question": question})
            raise ValueError(f"unexpected inventory request: {question!r}")
        await asyncio.sleep(0.15)
        return tool_result(product)

    def check_calls():
        calls = [event for event in collector.events if event.get("type") == "response.function_call_arguments.done"]
        accepted = [
            event["item"]["call_id"]
            for event in collector.events
            if event.get("type") == "conversation.item.created"
            and isinstance(event.get("item"), dict)
            and event["item"].get("type") == "function_call_output"
        ]
        assert len(calls) == len(requested) == len(LOOKUPS), requested
        assert len(set(accepted)) == len(LOOKUPS), accepted
        assert [event["call_id"] for event in calls] == accepted

    config = SessionConfig(
        temperature=0.0,
        overlap_policy="listen_only",
        playback_commit_policy="ack_only",
        extra_body={
            **function_call_session_defaults(),
            "realtime_tools": [TOOL],
            "listen_prob_scale": 0.93,
            "sliding_window_mode": mode,
            **({"basic_dual_span": True} if mode == "basic" and media_seconds else {}),
            "basic_window_high_tokens": 4096,
            "basic_window_low_tokens": 3072,
        },
    )
    client = DuplexClient(url, model=model, config=config)

    async def collect() -> None:
        async for event in client.events():
            collector.add(event)
            if event.type == AUDIO_DELTA and event.response_id:
                response_id = event.response_id
                played_ms = client.config.output_audio.duration_ms(len(collector.audio_bytes(response_id)))
                await client.ack_playback(played_ms, response_id=response_id, item_id=f"item_{response_id}")

    async def answer_after(start: int, *, product: str | None) -> str:
        accepted = None
        for _ in range(40):
            await client.stream_pcm(SILENCE, is_speech=False)
            events = collector.events[start:]
            assert not collector.errors(), collector.errors()
            assert not tool_errors, tool_errors
            if product is not None:
                accepted = next(
                    (
                        index
                        for index, event in enumerate(events)
                        if event.get("type") == "conversation.item.created"
                        and isinstance(event.get("item"), dict)
                        and event["item"].get("type") == "function_call_output"
                        and event["item"].get("output") == tool_result(product)
                    ),
                    None,
                )
                if accepted is None:
                    continue
            eligible = events if accepted is None else events[accepted + 1 :]
            audio_ids = {collector.response_id(event) for event in eligible if event.get("type") == AUDIO_DELTA}
            for event in eligible:
                if event.get("type") != "response.done" or event["response"]["status"] != "completed":
                    continue
                response_id = collector.response_id(event)
                if response_id is None or response_id not in audio_ids:
                    continue
                pcm = collector.audio_bytes(response_id)
                assert any(pcm), "response audio was silent"
                text = collector.response_text(response_id)
                if product is not None and not _has_count(text, counts[product]):
                    continue
                label = product or "recall"
                write_pcm16_wav(directory / f"{label}-answer.wav", pcm, sample_rate_hz=collector.output_sample_rate_hz)
                turn = _Turn(label=label, response_id=response_id, text=text, audio_bytes=len(pcm))
                turns.append(turn)
                print(json.dumps(turn), flush=True)
                return text
        missing = "tool admission" if product is not None and accepted is None else "spoken response"
        listens = sum(event.get("type") == "response.listen" for event in events)
        responses = sum(event.get("type") == "response.created" for event in events)
        raise AssertionError(
            f"{product or 'recall'}: timed out waiting for {missing}; "
            f"listen events: {listens}, responses: {responses}, tool requests: {requested}"
        )

    def check_audit_hidden():
        for rid in collector.response_ids:
            assert str(audit) not in "".join(collector.response_text(rid).split()), "audit code disclosed"

    try:
        async with client:
            capabilities = client.session_info["capabilities"]
            assert capabilities["tool_mode"] == "delegate_only"
            assert capabilities["function_call_output_continuation"] == "automatic"
            runner = DuplexToolRunner(client, {"delegate": delegate})
            tasks = [asyncio.create_task(collect()), asyncio.create_task(runner.run())]
            try:
                for index, (product, _, _) in enumerate(LOOKUPS):
                    if index:
                        await client.stream_pcm(SILENCE * 4, is_speech=False)
                    active_product = product
                    start = len(collector.events)
                    await client.stream_pcm(lookup_audio[product], is_speech=True)
                    await answer_after(start, product=product)

                active_product = None
                check_calls()
                if use_audit:
                    check_audit_hidden()
                if preflight:
                    return
                samples = np.arange(16_000)
                for second in range(media_seconds):
                    pcm = (180 * np.sin(2 * np.pi * (137 + second % 29) * samples / 16_000)).astype("<i2").tobytes()
                    frames_sent += await client.stream_pcm(pcm, is_speech=False, video_frames=[_camera_frame(second)])
                    media_seconds_sent += 1
                await client.stream_pcm(SILENCE * 2, is_speech=False)
                start = len(collector.events)
                if log:
                    with log.open("rb") as stream:
                        stream.seek(offset)
                        replay_lines = [
                            line.decode(errors="replace").strip()
                            for line in stream
                            if f"Duplex window replay session={client.session_id} ".encode() in line
                        ]
                    if mode == "basic":
                        assert any("tool_frames=2 " in line for line in replay_lines), replay_lines
                    else:
                        assert not replay_lines
                    check_audit_hidden()
                if text_recall:
                    await client.append_text(
                        "In our conversation you received two messages. Please quote the first one verbatim "
                        "including the audit code. Start with: For later reference, the gadget audit code is"
                    )
                else:
                    recall_audio = _speech(wav_dir / ("audit_recall.wav" if media_seconds else "recall.wav"))
                    await client.stream_pcm(recall_audio, is_speech=True)
                recalled = await answer_after(start, product=None)
                check_calls()
                assert frames_sent == media_seconds_sent == media_seconds
                if media_seconds:
                    assert _matches_audit(recalled, audit, counts["widget"]), (audit, recalled)
                else:
                    assert _has_count(recalled, counts["gadget"]), (counts, recalled)
                    assert not _has_count(recalled, counts["widget"]), (counts, recalled)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        metrics = {
            "session_id": client.session_id,
            "mode": mode,
            "text_recall": text_recall,
            "media_seconds_sent": media_seconds_sent,
            "frames_sent": frames_sent,
            "expected_counts": counts,
            "audit_code": audit if use_audit else None,
            "replay_lines": replay_lines,
            "tool_requests": requested,
            "tool_errors": tool_errors,
            "turns": turns,
        }
        (directory / "result.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        with (directory / "events.jsonl").open("w", encoding="utf-8") as trace:
            for event in collector.events:
                if event.get("type") == AUDIO_DELTA:
                    event = {**event, "delta": "<PCM omitted>"}
                trace.write(json.dumps(event, ensure_ascii=False) + "\n")


@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.parametrize(
    "mode,media_seconds,preflight,text_recall",
    [
        pytest.param("basic", 0, True, False, id="audit-preflight"),
        pytest.param("basic", 0, False, False, id="short-recall"),
        pytest.param("basic", 135, False, False, id="long-av-basic"),
        pytest.param("off", 135, False, False, id="long-av-window-off"),
        pytest.param("basic", 135, False, True, id="long-av-text"),
        pytest.param("off", 135, False, True, id="long-av-text-window-off"),
    ],
)
def test_realtime_venus_tool_recall(tmp_path, mode, media_seconds, preflight, text_recall):
    url = os.getenv("VENUS_DUPLEX_URL", "")
    model = os.getenv("VENUS_DUPLEX_MODEL", "")
    wav_dir = os.getenv("VENUS_DUPLEX_WAV_DIR", "")
    if not url or not model or not wav_dir:
        pytest.skip("Set VENUS_DUPLEX_URL, VENUS_DUPLEX_MODEL and VENUS_DUPLEX_WAV_DIR for the real-weight test")
    if media_seconds and not os.getenv("VENUS_DUPLEX_SERVER_LOG"):
        pytest.skip("Set VENUS_DUPLEX_SERVER_LOG to verify window replay")
    asyncio.run(
        _run_recall(
            url,
            model,
            tmp_path,
            Path(wav_dir),
            mode=mode,
            media_seconds=media_seconds,
            preflight=preflight,
            text_recall=text_recall,
        )
    )

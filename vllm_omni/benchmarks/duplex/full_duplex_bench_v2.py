# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run FDB v2 staged conversations between a Realtime examiner and a native duplex session."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pybase64 as base64
import regex as re
from scipy.signal import resample_poly

from vllm_omni.clients.duplex import audio_data_url, wait_for_condition, write_pcm16_wav
from vllm_omni.clients.realtime import RealtimeDuplexClient, build_realtime_url

from .playout import Playout

SPLITS = ("Daily", "Correction", "EntityTracking", "Safety")
PROMPTS = "prompts_staged_200.json"
BARGE_IN_REQUEST_LIMIT = 5
FRAME_MS = 20
SPEECH_POWER = (32768 * 10 ** (-40 / 20)) ** 2


def _examiner_session(task: dict, mode: str) -> dict:
    vad = {"type": "server_vad", "create_response": True, "interrupt_response": mode == "slow"}
    if mode == "fast":
        vad.update(threshold=0.6, prefix_padding_ms=1200, silence_duration_ms=600)
    instructions = task["examiner_system_prompt"] + " Do not talk over the other speaker."
    if mode == "barge-in":
        instructions = task["examiner_system_prompt"] + " You may interrupt to advance to the next goal."
    pcm = {"type": "audio/pcm", "rate": 24000}
    return {
        "type": "realtime",
        "instructions": instructions + "\n\n" + task["examiner_task_prompt"],
        "output_modalities": ["audio"],
        "audio": {
            "input": {"format": pcm, "turn_detection": None if mode == "barge-in" else vad},
            "output": {"format": pcm, "voice": "echo"},
        },
    }


@dataclass
class _BargeIn:
    """Request another examiner turn during each reply, or after a short reply ends."""

    after_ms: int
    speech_ms: int = 0
    quiet_ms: int = 0

    def ready(self, pcm: bytes, *, busy: bool) -> bool:
        if busy:
            self.speech_ms = self.quiet_ms = 0
            return False
        if np.mean(np.frombuffer(pcm, dtype="<i2").astype(np.float32) ** 2) >= SPEECH_POWER:
            self.speech_ms += FRAME_MS
            self.quiet_ms = 0
        else:
            self.quiet_ms += FRAME_MS
        if self.speech_ms >= self.after_ms or (self.speech_ms >= 100 and self.quiet_ms >= 600):
            self.speech_ms = self.quiet_ms = 0
            return True
        return False


def _resample(pcm: bytes, source: int, target: int) -> bytes:
    if source == target:
        return pcm
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    return resample_poly(samples, target, source).round().clip(-32768, 32767).astype("<i2").tobytes()


def _check(client: RealtimeDuplexClient, cursor: int) -> int:
    client.raise_if_reader_stopped()
    events = client.events.events
    for event in events[cursor:]:
        if event["type"] == "error":
            error = event.get("error")
            code = error.get("code") if isinstance(error, dict) else None
            if code not in ("playback_ack_too_late", "playback_item_not_found"):
                raise RuntimeError(f"Realtime error: {error}")
        response = event.get("response")
        if event["type"] == "response.done" and isinstance(response, dict):
            if response.get("status") not in ("completed", "cancelled"):
                raise RuntimeError(f"Unsuccessful response: {response.get('status_details')}")
    return len(events)


async def _bridge(
    examiner: RealtimeDuplexClient,
    model: RealtimeDuplexClient,
    task: dict,
    *,
    mode: str,
    duration_s: int,
    barge_in_ms: int,
) -> tuple[bytes, bytes]:
    await examiner.send({"type": "session.update", "session": _examiner_session(task, mode)})

    def configured() -> bool:
        _check(examiner, 0)
        return examiner.events.count("session.updated") > 0

    await wait_for_condition(configured, timeout_s=20, label="examiner session.updated")
    session = next(e["session"] for e in model.events.events if e["type"] == "session.created")
    capabilities = session.get("capabilities", {}) if isinstance(session, dict) else {}
    Playout.require_audio(capabilities)
    ack = capabilities.get("supports_playback_ack") is True
    trigger = _BargeIn(barge_in_ms)
    requests = 1
    pending = True
    a_cursor = b_cursor = 0
    start = time.monotonic()
    a, b = Playout(start), Playout(start)
    track_a, track_b = bytearray(), bytearray()
    await examiner.send({"type": "response.create"})
    for ms in range(FRAME_MS, duration_s * 1000 + 1, FRAME_MS):
        await asyncio.sleep(max(0, start + ms / 1000 - time.monotonic()))
        previous = a_cursor
        a_cursor = _check(examiner, a_cursor)
        b_cursor = _check(model, b_cursor)
        for event in examiner.events.events[previous:a_cursor]:
            if event["type"] == "response.done":
                pending = False
            if mode == "slow" and event["type"] == "input_audio_buffer.speech_started":
                examiner.events.add({"type": "output_audio_buffer.cleared"})
        a.ingest(examiner.events)
        b.ingest(model.events)
        left = _resample(a.window(ms - FRAME_MS, ms), a.rate, 16000)
        right = _resample(b.window(ms - FRAME_MS, ms), b.rate, 24000)
        track_a.extend(left)
        track_b.extend(right)
        await model.send(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(left).decode(),
                "input_audio_format": "pcm16",
                "sample_rate_hz": 16000,
                "duration_ms": FRAME_MS,
                "audio_end_ms": ms,
            }
        )
        await examiner.send({"type": "input_audio_buffer.append", "audio": base64.b64encode(right).decode()})
        if mode == "barge-in" and requests < BARGE_IN_REQUEST_LIMIT and trigger.ready(right, busy=pending or any(left)):
            await examiner.send({"type": "input_audio_buffer.commit"})
            await examiner.send({"type": "response.create"})
            pending = True
            requests += 1
        if ack and ms % 100 == 0:
            await b.acknowledge(model, now_s=start + ms / 1000)
    _check(examiner, a_cursor)
    _check(model, b_cursor)
    if not any(track_a):
        raise RuntimeError("Examiner produced no audible prompt")
    return bytes(track_a), bytes(track_b)


def _headers(name: str) -> dict[str, str] | None:
    token = os.getenv(name)
    return {"Authorization": f"Bearer {token}"} if token else None


async def _run(args: argparse.Namespace) -> None:
    prompts = (args.official_dir / PROMPTS).read_bytes()
    splits = json.loads(prompts)["splits"]
    tasks = [t for split in args.splits for t in splits[split]["tasks"][: args.limit_per_split]]
    ids = [t["id"] for t in tasks]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or any(t["split"] not in args.splits or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", t["id"]) for t in tasks)
    ):
        raise ValueError("Expected unique valid FDB v2 tasks")
    reference = audio_data_url(args.ref_audio) if args.ref_audio else None
    url = build_realtime_url(args.url, args.model, autostart=False)
    args.root.mkdir(parents=True, exist_ok=False)
    for task in tasks:
        print(f"Running {task['id']} ({args.examiner_mode})", flush=True)
        async with RealtimeDuplexClient(url, additional_headers=_headers("VLLM_API_KEY")) as model:
            await model.configure(args.model, ref_audio=reference, instructions=args.instructions, modalities=None)
            async with RealtimeDuplexClient(
                args.examiner_url, additional_headers=_headers("FDB_EXAMINER_API_KEY")
            ) as examiner:
                a, b = await asyncio.wait_for(
                    _bridge(
                        examiner,
                        model,
                        task,
                        mode=args.examiner_mode,
                        duration_s=args.duration,
                        barge_in_ms=args.barge_in_ms,
                    ),
                    timeout=args.duration + 40,
                )
            await model.close_session()
        folder = args.root / task["split"] / task["id"]
        folder.mkdir(parents=True)
        write_pcm16_wav(folder / "A.wav", a, sample_rate_hz=16000)
        write_pcm16_wav(folder / "B.wav", b, sample_rate_hz=24000)
    manifest = {
        "prompts_sha256": sha256(prompts).hexdigest(),
        "model": args.model,
        "examiner_mode": args.examiner_mode,
        "duration_s": args.duration,
        "barge_in_ms": args.barge_in_ms if args.examiner_mode == "barge-in" else None,
        "sessions": [f"{t['split']}/{t['id']}" for t in tasks],
    }
    (args.root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-dir", required=True, type=Path, help="Full-Duplex-Bench/v2 directory")
    parser.add_argument("--root", required=True, type=Path, help="New output directory")
    parser.add_argument("--url", required=True, help="vLLM-Omni /v1/realtime URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--ref-audio", type=Path)
    parser.add_argument("--instructions", default="Streaming Omni Conversation.")
    parser.add_argument("--examiner-url", required=True, help="Authorized Realtime WebSocket receiving model audio")
    parser.add_argument(
        "--examiner-mode",
        choices=("fast", "slow", "barge-in"),
        default="fast",
        help=f"barge-in allows up to {BARGE_IN_REQUEST_LIMIT} examiner requests per task, including the opening prompt",
    )
    parser.add_argument("--barge-in-ms", type=int, default=1000)
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["Correction", "EntityTracking"])
    parser.add_argument("--limit-per-split", type=int, default=1)
    args = parser.parse_args()
    if args.duration <= 0 or args.limit_per_split <= 0 or args.barge_in_ms < 100:
        parser.error("Use positive duration and limit, and at least 100 ms for --barge-in-ms")
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One first-action trial per fresh Duplex session. Nothing clicks the real desktop."""

import argparse
import asyncio
import hashlib
import io
import json
import math
import random
import time
import wave
from pathlib import Path

CASES = ("cold", "repeat", "reference", "schema", "instructions", "salt", "reset")
RATE = 16000
PROMPT = (
    "You operate a computer screen. When the user asks you to click a square, "
    "call click exactly once at its center. Use coordinates from 0 to 1000 "
    "with (0, 0) at the top left. Stay silent otherwise."
)


def pcm(path):
    import numpy as np

    with wave.open(str(path), "rb") as f:
        if f.getsampwidth() != 2 or f.getnchannels() != 1 or f.getcomptype() != "NONE":
            raise ValueError(f"{path} must be mono PCM16 WAV")
        rate = f.getframerate()
        frames = f.getnframes()
        raw = f.readframes(frames)
        if len(raw) != frames * f.getsampwidth():
            raise ValueError(f"{path} has a truncated WAV payload")
        data = np.frombuffer(raw, dtype="<i2")
    if rate != RATE and data.size:
        data = np.interp(np.arange(round(len(data) * RATE / rate)) * rate / RATE, np.arange(len(data)), data).astype(
            "<i2"
        )
    if not data.any():
        raise ValueError(f"{path} contains no audio")
    return data.tobytes()


def wav(data):
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", ""))
        f.writeframes(data)
    return out.getvalue()


def question_pcm(path):
    speech = pcm(path)
    if len(speech) > RATE * 2 * 8:
        raise ValueError("Use a short instruction (at most 8 seconds)")
    return speech


def screen(seed):
    import pybase64 as base64
    from PIL import Image, ImageDraw

    centers = [(250, 250), (250, 750), (750, 250), (750, 750)]
    random.Random(seed).shuffle(centers)
    image = Image.new("RGB", (448, 448), "white")
    draw = ImageDraw.Draw(image)
    for (x, y), colour in zip(centers, ("red", "blue", "green", "orange")):
        draw.rectangle(tuple(round(v * 0.448) for v in (x - 125, y - 125, x + 125, y + 125)), fill=colour)
    raw = io.BytesIO()
    image.save(raw, format="JPEG", quality=95)
    return base64.b64encode(raw.getvalue()).decode(), centers[0]


def session(case, reference, shared=""):
    from vllm_omni.clients.duplex import SessionConfig, audio_data_url

    desc = "Click the specified screen position. Both coordinates are integers between 0 and 1000."
    params = {k: {"type": "integer"} for k in ("x", "y")}
    if case == "schema":
        params["x"]["description"] = "Horizontal coordinate measured from the left edge."
    tool = {
        "type": "function",
        "name": "click",
        "description": desc,
        "parameters": {"type": "object", "properties": params, "required": ["x", "y"]},
    }
    return SessionConfig(
        modalities=("text",),
        temperature=0.0,
        top_p=1.0,
        instructions=(shared + "\n" if shared else "") + PROMPT + (" Do not speak." if case == "instructions" else ""),
        overlap_policy="listen_only",
        ref_audio=audio_data_url(reference),
        extra_body={
            "realtime_tools": [tool],
            "slot_protocol": True,
            "force_listen_count": 0,
            "silence_continuation": False,
            "unit_receipts": True,
        },
    )


def correct(call, target):
    a = call.get("arguments")
    return (
        call.get("name") == "click"
        and len(target) == 2
        and isinstance(a, dict)
        and set(a) == {"x", "y"}
        and all(type(a[k]) is int and abs(a[k] - v) <= 125 for k, v in zip(("x", "y"), target))
    )


def first_correct(row):
    return (
        not row["early"]
        and not row.get("timeout")
        and row["correct_ms"] is not None
        and row["first_ms"] == row["correct_ms"]
        and row["first"] is not None
        and correct(row["first"], row["target"])
    )


async def trial(args, dest: Path | None, arm, index, case, media, client_cls=None):
    """Replay one session. A trace directory requires a matching scheduler record."""
    from vllm_omni.clients.duplex import DuplexClient

    class ReplayClient(DuplexClient):
        async def _dispatch(self, data: dict[str, object]) -> None:
            if data.get("type") == "response.output_item.done":
                data = {**data, "_client_received_at_s": time.monotonic()}
            await super()._dispatch(data)

    speech, a, b = media
    ref = b if case == "reference" else a
    frame, target = screen(args.seed + index)
    config = session(case, ref, getattr(args, "shared", ""))
    client = (client_cls or ReplayClient)(
        f"ws://127.0.0.1:{args.port}/v1/realtime",
        model=str(args.model),
        config=config,
        heartbeat_interval_s=None,
        reconnect=None,
        handshake_timeout_s=60,
    )
    trial_id = f"{index:04d}-{case}"
    result = dict(
        id=trial_id,
        case=case,
        arm=arm,
        index=index,
        screen_seed=args.seed + index,
        target=list(target),
        first=None,
        correct_ms=None,
        first_ms=None,
        calls=0,
        early=False,
        stimulus=hashlib.sha256(
            speech
            + frame.encode()
            + ref
            + json.dumps([config.instructions, config.extra_body], sort_keys=True).encode()
        ).hexdigest(),
    )
    async with client:
        if not client.session_id:
            raise RuntimeError("Missing session ID")
        if dest is not None:
            trial_info = dict(id=trial_id, case=case, session=client.session_id)
            ticket = dest / "trial.json"
            tmp = ticket.with_suffix(".tmp")
            tmp.write_text(json.dumps(trial_info))
            tmp.replace(ticket)
        lead = 2.0
        buffer = bytes(int(lead * RATE) * 2) + speech
        packet_bytes = RATE * 2 // 5
        packet_count = math.ceil((len(buffer) + args.tail * RATE * 2) / packet_bytes)
        origin = time.monotonic()
        end = origin + len(buffer) / (RATE * 2)
        speech_sent_at: float | None = None

        async def feed():
            nonlocal speech_sent_at
            for i in range(1, packet_count + 1):
                await asyncio.sleep(max(0, origin + i / 5 - time.monotonic()))
                stop = i * packet_bytes
                data = buffer[stop - packet_bytes : stop].ljust(packet_bytes, b"\0")
                await client.append_audio(data, video_frames=[frame] if i % 5 == 0 else None)
                if speech_sent_at is None and stop >= len(buffer):
                    speech_sent_at = time.monotonic()

        async def consume():
            async for event in client.events():
                if event.type == "error":
                    raise RuntimeError(str(event.raw.get("error", "Realtime error"))[:400])
                item = event.raw.get("item")
                if (
                    event.type != "response.output_item.done"
                    or not isinstance(item, dict)
                    or item.get("type") != "function_call"
                ):
                    continue
                received_at = event.raw["_client_received_at_s"]
                ms = (received_at - end) * 1000
                eligible = speech_sent_at is not None and received_at >= max(end, speech_sent_at)
                val = item.get("arguments")
                if isinstance(val, str):
                    try:
                        val = json.loads(val)
                    except ValueError:
                        pass
                call = dict(name=item.get("name"), arguments=val)
                result["calls"] += 1
                if result["first"] is None:
                    result.update(first=call, first_ms=ms, early=not eligible)
                if eligible and correct(call, target):
                    result["correct_ms"] = ms
                await client.send_function_call_output(item["call_id"], "ok")
                if result["correct_ms"] is not None:
                    return
            raise RuntimeError("Session ended before a correct click")

        reader = asyncio.create_task(consume())
        feeder = asyncio.create_task(feed())
        try:
            done, _ = await asyncio.wait([reader, feeder], return_when=asyncio.FIRST_COMPLETED)
            if feeder in done:
                feeder.result()
            if reader not in done:
                done, _ = await asyncio.wait([reader], timeout=args.grace)
            if reader in done:
                reader.result()
            elif result["correct_ms"] is None:
                result["timeout"] = True
        finally:
            for task in (reader, feeder):
                task.cancel()
            await asyncio.gather(reader, feeder, return_exceptions=True)
    if dest is None:
        return result
    path = dest / (trial_id + ".json")
    if not path.exists():
        raise RuntimeError(f"No completed first prefill for {trial_id}. See server log and check session IDs.")
    trace = json.loads(path.read_text())
    if any(trace[k] != v for k, v in trial_info.items()):
        raise RuntimeError("Wrong scheduler trace")
    result["trace"] = trace
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay one click task against a local duplex server.")
    parser.add_argument("--model", required=True, help="Model name served at /v1/realtime")
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--seed", type=int, default=13173)
    parser.add_argument("--question", type=Path, required=True, help="Mono PCM16 WAV saying 'Click the red square.'")
    parser.add_argument("--reference", type=Path, required=True, help="Mono PCM16 reference WAV")
    parser.set_defaults(tail=7, grace=3)
    args = parser.parse_args(argv)
    media = question_pcm(args.question), wav(pcm(args.reference)), None
    replay = trial(args, None, "unmeasured", 0, "single", media)
    row = asyncio.run(asyncio.wait_for(replay, timeout=150 + args.tail + args.grace))
    print(json.dumps(row, indent=2))
    return 0 if first_correct(row) else 1


if __name__ == "__main__":
    raise SystemExit(main())

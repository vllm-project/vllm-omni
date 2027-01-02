# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise a running MiniCPM-o duplex server and save the received audio and timing trace."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from time import monotonic_ns

from vllm_omni.clients.duplex import (
    DuplexClient,
    EventCollector,
    acknowledge_collected_playback,
    read_pcm16_wav,
    write_pcm16_wav,
)
from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config

WAV = Path("tests/assets/minicpmo_4_5/response_required_16k.wav")
SHORT = ("Please say: seven.", "What is the capital of France? Answer in one short sentence.")


async def session(args: argparse.Namespace, ready: list[asyncio.Event], pcm: bytes, slot: int) -> dict:
    short = args.scenario == "short"
    cancel = args.scenario == "cancel" and slot == 0
    config = create_duplex_session_config(
        modalities=("text", "audio"),
        temperature=0.0,
        instructions=None if short else "Answer in detail, using at least three sentences.",
        extra_body={"duplex_initial_user_text": SHORT[slot % 2], "auto_response": True, "force_listen_count": 0}
        if short
        else {"force_listen_count": 5, "ls_speak_threshold": 0.0},
    )
    seen = EventCollector()
    acknowledged: dict[str, int] = {}
    finished = asyncio.Event()
    packets: list[tuple[int, int]] = []
    times: dict[str, int] = {}
    async with DuplexClient(
        args.url, model=args.model, config=config, reconnect=None, heartbeat_interval_s=None, handshake_timeout_s=90
    ) as client:
        client.attach_event_collector(seen)
        session_key = hashlib.sha256(str(client.session_id).encode()).hexdigest()[:16]

        async def receive() -> None:
            async for event in client.events():
                now = monotonic_ns()
                seen.add(event, received_at_s=now / 1e9)
                times.setdefault(event.type, now)
                if event.type == "error":
                    raise RuntimeError(f"Session {slot} received an error event")
                if event.type == "response.output_audio.delta":
                    size = seen.events[-1]["_client_pcm_bytes"]
                    if not isinstance(size, int) or not size:
                        continue
                    if finished.is_set():
                        raise RuntimeError(f"Session {slot} received audio after response.done")
                    packets.append((now, size))
                    if cancel and len(packets) == 1:
                        times["cancel_sent"] = monotonic_ns()
                        await client.cancel_response(event.response_id)
                    elif not cancel:
                        await acknowledge_collected_playback(client, seen, acknowledged_bytes=acknowledged)
                elif event.type == "response.done":
                    response = event.raw["response"]
                    expected = "cancelled" if cancel else "completed"
                    if not isinstance(response, dict) or response.get("status") != expected or finished.is_set():
                        raise RuntimeError(f"Unexpected response status for session {slot}")
                    finished.set()

        async def send() -> None:
            ready[slot].set()
            await asyncio.gather(*(event.wait() for event in ready))
            await asyncio.sleep(slot * args.spacing_ms / 1000)
            times["start"] = monotonic_ns()
            await client.stream_pcm(pcm, chunk_ms=1000, realtime=False)
            await client.commit(create_response=False)
            await finished.wait()
            await client.close()

        await asyncio.gather(receive(), send())

    if len(seen.response_ids) != 1 or not packets or "session.closed" not in times:
        raise RuntimeError(f"Incomplete session {slot}")
    (response_id,) = seen.response_ids
    audio = seen.audio_bytes(response_id)
    text = seen.response_text(response_id).strip()
    if not any(audio) or len(audio) != sum(size for _, size in packets) or (not cancel and not text):
        raise RuntimeError(f"Incomplete output for session {slot}")
    rate = seen.output_sample_rate_hz
    if rate != 24000:
        raise ValueError(f"Expected 24 kHz audio, received {rate} Hz")
    path = args.output_dir / f"{slot}.wav"
    await asyncio.to_thread(write_pcm16_wav, path, audio, sample_rate_hz=rate)
    return {
        "slot": slot,
        "session": session_key,
        "cancelled": cancel,
        "transcript": text,
        "first_pcm_ms": (packets[0][0] - times["start"]) / 1e6,
        "duration_s": len(audio) / (2 * rate),
        "elapsed_ms": (times["response.done"] - times["start"]) / 1e6,
        "packets_ns_bytes": packets,
        "events_ns": times,
    }


async def run(args: argparse.Namespace) -> None:
    pcm = bytes(32000) if args.scenario == "short" else read_pcm16_wav(WAV)
    ready = [asyncio.Event() for _ in range(args.sessions)]
    outputs = await asyncio.gather(*(session(args, ready, pcm, i) for i in range(args.sessions)))
    report = {
        "scenario": args.scenario,
        "spacing_ms": args.spacing_ms,
        "input_sha256": hashlib.sha256(pcm).hexdigest(),
        "sessions": outputs,
    }
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for row in outputs:
        print(
            "session={slot} first_pcm_ms={first_pcm_ms:.2f} duration_s={duration_s:.2f} elapsed_ms={elapsed_ms:.2f}".format(
                **row
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="ws://127.0.0.1:8000/v1/realtime")
    parser.add_argument("--scenario", choices=("speech", "short", "cancel"), default="speech")
    parser.add_argument("--sessions", type=int, default=4)
    parser.add_argument("--spacing-ms", type=int, default=60)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.sessions < 1 or args.spacing_ms < 0:
        parser.error("Use at least one session and nonnegative spacing.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    asyncio.run(asyncio.wait_for(run(args), timeout=240))

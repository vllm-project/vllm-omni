# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Measure paced Realtime session delivery with a fake backend or a served model."""

import argparse
import asyncio
import json
import math
import os
import platform
import socket
import wave
from collections import Counter
from pathlib import Path
from time import monotonic
from uuid import uuid4

import pybase64
from websockets.asyncio.client import connect

SAMPLE_RATE = 16_000
CADENCE_MS = 200


def distribution(values: list[float]) -> dict[str, int | float | None]:
    ordered = sorted(values)

    def percentile(q: float) -> float | None:
        return round(ordered[math.ceil(q * len(ordered)) - 1] * 1000, 2) if ordered else None

    return {"count": len(ordered), "p50_ms": percentile(0.5), "p95_ms": percentile(0.95)}


async def run_session(
    url: str, model: str, language: str, pcm: bytes, *, headers: dict[str, str] | None = None
) -> tuple[list[float], float, int]:
    async with connect(url, additional_headers=headers) as ws:

        async def receive() -> dict:
            return json.loads(await ws.recv())

        async def send(kind: str, **fields: object) -> str:
            event_id = uuid4().hex
            await ws.send(json.dumps({"type": kind, "event_id": event_id, **fields}))
            return event_id

        if (await receive())["type"] != "session.created":
            raise RuntimeError("Server did not create a Realtime session")
        await send(
            "session.update", session={"model": model, "translation": {"language": language, "cadence_ms": CADENCE_MS}}
        )
        if (await receive())["type"] != "session.updated":
            raise RuntimeError("Server rejected the benchmark configuration")

        acknowledgements: asyncio.Queue[dict] = asyncio.Queue()
        partial_arrivals: list[float] = []
        final_arrivals: list[float] = []
        retries = 0

        async def read() -> None:
            while True:
                event = await receive()
                kind = event["type"]
                if kind == "transcription.segment":
                    target = partial_arrivals if event["status"] == "partial" else final_arrivals
                    target.append(monotonic())
                elif kind == "transcription.done":
                    return
                elif kind == "error" and not event["retryable"]:
                    raise RuntimeError(event["error"])
                elif kind in ("input_audio_buffer.appended", "input_audio_buffer.committed", "error"):
                    acknowledgements.put_nowait(event)

        async def audio_command(kind: str, expected: str, **fields: object) -> None:
            nonlocal retries
            while True:
                request_id = await send(kind, **fields)
                event = await acknowledgements.get()
                if event["request_event_id"] != request_id:
                    raise RuntimeError("Unexpected audio command acknowledgement")
                if event["type"] == expected:
                    return
                if event.get("code") != "backpressure":
                    raise RuntimeError(str(event))
                retries += 1
                await asyncio.sleep(0.02)

        reader = asyncio.create_task(read())
        start = monotonic()
        block = SAMPLE_RATE * 2 * CADENCE_MS // 1000
        try:

            async def write() -> float:
                for offset in range(0, len(pcm), block):
                    chunk = pcm[offset : offset + block]
                    audio_time = (offset + len(chunk)) / (2 * SAMPLE_RATE)
                    await asyncio.sleep(max(0, start + audio_time - monotonic()))
                    await audio_command(
                        "input_audio_buffer.append",
                        "input_audio_buffer.appended",
                        audio=pybase64.b64encode(chunk).decode("ascii"),
                    )
                committed_at = monotonic()
                await audio_command("input_audio_buffer.commit", "input_audio_buffer.committed", final=True)
                return committed_at

            writer = asyncio.create_task(write())
            try:
                await asyncio.gather(writer, reader)
                if len(final_arrivals) != 1:
                    raise RuntimeError("Expected exactly one final hypothesis")
                return [arrival - start for arrival in partial_arrivals], final_arrivals[0] - writer.result(), retries
            finally:
                writer.cancel()
                await asyncio.gather(writer, return_exceptions=True)
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)


async def run(
    url: str,
    model: str,
    language: str,
    pcm: bytes,
    rounds: int,
    *,
    headers: dict[str, str] | None = None,
    queue_samples: list[float] | None = None,
) -> list[dict]:
    rows = []
    for concurrency in (1, 4, 8):
        if queue_samples is not None:
            queue_samples.clear()
        outcomes: Counter[str] = Counter()
        first_partials = []
        finals = []
        partials = retries = 0
        for _ in range(rounds):

            async def session() -> tuple[list[float], float, int]:
                async with asyncio.timeout(45):
                    return await run_session(url, model, language, pcm, headers=headers)

            results = await asyncio.gather(*(session() for _ in range(concurrency)), return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    outcomes[type(result).__name__] += 1
                    continue
                arrivals, final, retry_count = result
                if arrivals:
                    first_partials.append(arrivals[0])
                partials += len(arrivals)
                finals.append(final)
                retries += retry_count
        rows.append(
            {
                "concurrency": concurrency,
                "completed": len(finals),
                "failures": dict(outcomes),
                "partials": partials,
                "backpressure_retries": retries,
                "paced_start_to_first_partial": distribution(first_partials),
                "commit_to_final": distribution(finals),
            }
        )
        if queue_samples is not None:
            rows[-1]["controller_queue"] = distribution(queue_samples)
    return rows


async def run_fake(args: argparse.Namespace, pcm: bytes) -> list[dict]:
    import uvicorn
    from fastapi import FastAPI, WebSocket

    from vllm_omni.entrypoints.hy_simulmt import InferenceRequest
    from vllm_omni.entrypoints.hy_simulmt_controller import ControllerEvent
    from vllm_omni.entrypoints.openai.hy_simulmt_realtime import HySimulMTRealtimeConnection

    workers = asyncio.Semaphore(args.fake_workers)
    queue_samples: list[float] = []

    class BenchConnection(HySimulMTRealtimeConnection):
        async def _emit(self, event: ControllerEvent) -> None:
            queue_samples.append(event.queue_delay)
            await super()._emit(event)

    class Backend:
        async def infer(self, request: InferenceRequest) -> str:
            async with workers:
                await asyncio.sleep(args.fake_inference_ms / 1000)
            return str(request.revision.revision_id)

        async def cancel(self, request_id: str) -> None:
            return None

    app = FastAPI()

    @app.websocket("/v1/realtime")
    async def realtime(ws: WebSocket) -> None:
        await BenchConnection(ws, Backend(), lambda name: name == args.model).handle_connection()

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("Fake server failed to start")
                    await asyncio.sleep(0.01)
            return await run(
                f"ws://127.0.0.1:{port}/v1/realtime",
                args.model,
                args.language,
                pcm,
                args.rounds,
                queue_samples=queue_samples,
            )
        finally:
            server.should_exit = True
            await task


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fake", action="store_true")
    mode.add_argument("--url")
    parser.add_argument("--model", default="hy-simulmt")
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--fake-workers", type=int, default=2)
    parser.add_argument("--fake-inference-ms", type=float, default=80)
    args = parser.parse_args()
    if min(args.rounds, args.fake_workers) < 1 or not 0 <= args.fake_inference_ms < 45_000:
        parser.error("Rounds and workers must be positive, and fake inference must be under 45 seconds")
    if args.url and not args.wav:
        parser.error("--url requires --wav")
    if args.wav:
        with wave.open(str(args.wav), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, SAMPLE_RATE):
                parser.error("Expected mono PCM16 WAV at 16 kHz")
            pcm = audio.readframes(min(audio.getnframes(), 30 * SAMPLE_RATE + 1))
        if not 0 < len(pcm) <= 30 * SAMPLE_RATE * 2:
            parser.error("Expected between one sample and 30 seconds")
    else:
        pcm = bytes(SAMPLE_RATE * 2)

    if args.fake:
        rows = asyncio.run(run_fake(args, pcm))
    else:
        api_key = os.getenv("VLLM_API_KEY")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        rows = asyncio.run(run(args.url, args.model, args.language, pcm, args.rounds, headers=headers))
    print(
        json.dumps(
            {
                "mode": "fake" if args.fake else "served",
                "model": args.model,
                "language": args.language,
                "audio_samples": len(pcm) // 2,
                "cadence_ms": CADENCE_MS,
                "rounds": args.rounds,
                "fake_workers": args.fake_workers if args.fake else None,
                "fake_inference_ms": args.fake_inference_ms if args.fake else None,
                "platform": platform.platform(),
                "python": platform.python_version(),
                "results": rows,
            },
            indent=2,
        )
    )
    return int(any(row["failures"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())

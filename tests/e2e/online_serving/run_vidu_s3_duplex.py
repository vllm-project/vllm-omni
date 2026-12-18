# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise a Vidu S3 duplex server with the official Vidu-S3 assets.

Run once per deployment. See docs/serving/realtime_duplex_api.md.
"""

import argparse
import asyncio
import io
import json
import time
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pybase64 as base64
import websockets
from PIL import Image

from vllm_omni.clients.vidu_s3 import create_duplex_session_config

DELTA = "response.output_audio.delta"
ACK = "input_audio_buffer.processed"
APPEND = "input_audio_buffer.append"
TIMEOUT = 180


def jpeg(image):
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Session:
    def __init__(self, ws, output):
        self.ws = ws
        self.output = output
        self.chunk = self.frame = self.epoch = self.acks = self.sent = 0
        self.records = []
        self.units = 0

    async def send(self, kind, **fields):
        if kind == APPEND:
            self.sent += 1
        await self.ws.send(json.dumps({"type": kind, **fields}))

    async def receive(self, kind):
        """Read in wire order. No output can hide behind a control or an ack."""
        deadline = time.monotonic() + TIMEOUT
        while True:
            event = json.loads(await asyncio.wait_for(self.ws.recv(), deadline - time.monotonic()))
            name = event["type"]
            if name == "error":
                raise AssertionError(event["error"])
            if name == ACK:
                self.acks += 1
                assert event["input_index"] == self.acks <= self.sent, event
                assert not event.get("decision"), event
                assert all(unit["decision"] == "speak" for unit in event["units"]), event
                self.units += len(event["units"])
                assert self.units <= len(self.records), "rendered unit acknowledged before its delta"
                if kind != ACK:
                    continue
            if name == kind:
                return event
            assert name not in (DELTA, "session.closed", "session.expired"), (kind, name)

    async def acknowledged(self):
        while self.acks < self.sent:
            await self.receive(ACK)

    async def reference(self, path):
        with Image.open(path) as image:
            url = "data:image/jpeg;base64," + jpeg(image)
        item = {"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": url}]}
        await self.send("conversation.item.create", item=item)

    async def render(self, count, start, speech=None):
        event = await self.receive(DELTA)
        elapsed = time.monotonic() - start
        video = event["video"]
        stop = self.frame + count
        expected = {
            "codec": "jpeg",
            "chunk_index": self.chunk,
            "frame_start": self.frame,
            "frame_stop": stop,
            "audio_start_sample": self.frame * 2000,
            "audio_stop_sample": stop * 2000,
            "video_time_base": [1, 24],
            "audio_time_base": [1, 48000],
        }
        for key, value in expected.items():
            assert video[key] == value, (key, video[key], value)
        frames = video["frames"]
        assert len(frames) == count
        for raw in frames:
            data = base64.b64decode(raw, validate=True)
            with Image.open(io.BytesIO(data)) as image:
                assert image.format == "JPEG" and image.size == (video["width"], video["height"])
                image.load()
        # Save one sample per chunk for visual review, including every switch head.
        (self.output / f"{self.epoch}-{self.chunk:04}.jpg").write_bytes(data)
        audio = np.frombuffer(base64.b64decode(event["delta"], validate=True), dtype="<i2")
        target = np.zeros(count * 2000, dtype=np.float32)
        if speech is not None:
            target[-24000:] = speech
        np.testing.assert_allclose(audio.astype(float), np.clip(target * 32768, -32768, 32767), atol=1)
        updates = video.get("updates", [])
        for update in updates:
            assert not update["type"].endswith(".failed"), update
            assert update["chunk_seq"] == self.chunk, update
        row = dict(epoch=self.epoch, chunk=self.chunk, frames=count, elapsed_s=elapsed, updates=updates)
        print(json.dumps(row), flush=True)
        self.records.append(row)
        self.chunk += 1
        self.frame = stop
        return updates


async def stream(session, chunks, submit, frames, expected=None):
    """Keep two media units in flight and replenish as each delta arrives."""
    from collections import deque

    pending: deque[float] = deque()
    for index in range(chunks):
        pending.append(time.monotonic())
        await submit(index)
        if len(pending) == 2:
            updates = await session.render(frames, pending.popleft(), expected)
            assert not updates
    while pending:
        updates = await session.render(frames, pending.popleft(), expected)
        assert not updates
    await session.acknowledged()


async def avatar(session, assets, prompt, chunks, control=None):
    import soundfile
    from scipy.signal import resample_poly

    samples, rate = soundfile.read(assets / "avatar_example_audio.wav", always_2d=True)
    speech = resample_poly(samples.mean(axis=1), 48000, rate).astype("<f4")
    assert speech.size >= 24000 and np.isfinite(speech).all()
    await session.reference(assets / "avatar_example_image.png")

    async def append(pcm):
        await session.send(APPEND, audio=base64.b64encode(pcm.tobytes()).decode("ascii"))

    # A partial append must be acknowledged without rendering. Send ahead
    # before reading either completed chunk to exercise the duplex queue.
    start = time.monotonic()
    await append(speech[:8000])
    await session.acknowledged()
    await append(speech[8000:24000])
    second = np.take(speech, np.arange(24000, 48000), mode="wrap")
    await append(second)
    await session.render(13, start, speech[:24000])
    await session.render(12, start, second)
    await session.acknowledged()
    assert session.units == 2

    if control is not None:
        for _ in range(2, control + 1):
            start = time.monotonic()
            await append(second)
            updates = await session.render(12, start, second)
            assert not updates
            await session.acknowledged()
        await session.send("session.close")
        return

    # A -> B -> A exercises both cold and cached text conditions.
    for revision, text in enumerate(("The person smiles and raises one hand.", prompt), 2):
        start = time.monotonic()
        await session.send("session.update", session={"instructions": text})
        for _ in range(8):
            await append(second)
            updates = await session.render(12, start, second)
            await session.acknowledged()
            if updates:
                assert len(updates) == 1 and updates[0]["type"] == "prompt.applied"
                assert updates[0]["revision"] == revision
                break
        else:
            raise AssertionError(f"Prompt {revision} never applied")

    await stream(session, chunks, lambda _: append(second), 12, second)
    await append(np.full(4000, -0.25, dtype="<f4"))
    await session.acknowledged()
    await session.send("input_audio_buffer.clear")
    await session.receive("input_audio_buffer.cleared")
    start = time.monotonic()
    await append(speech[:5000])
    await session.acknowledged()
    await session.send("session.close")
    await session.render(12, start, np.pad(speech[:5000], (0, 19000)))


async def editing(session, assets, chunks):
    import av

    with av.open(str(assets / "editing_example_source.mp4")) as source:
        frames = [jpeg(frame.to_image()) for _, frame in zip(range(18), source.decode(video=0))]
    assert len(frames) == 18
    await session.reference(assets / "editing_example_subject.webp")

    async def camera(pos, count):
        for i in range(pos, pos + count, 2):
            await session.send(APPEND, video_frames=frames[i : min(pos + count, i + 2)])

    start = time.monotonic()
    await camera(0, 1)
    await camera(1, 4)
    await session.render(1, start)
    await session.render(4, start)
    await session.acknowledged()
    assert session.units == 2

    for pos, revision in ((5, 1), (10, 2)):
        start = time.monotonic()
        if revision == 1:
            await session.send("session.update", session={"instructions": "Snow falls in the background."})
        else:
            await session.reference(assets / "editing_example_background.png")
        # Send only one frame. Even if it gets buffered before T5 is ready,
        # the preparation acknowledgement must wake it without another append.
        await camera(0, 1)  # Identical head pixels isolate prompt and reference changes.
        updates = await session.render(1, start)
        assert len(updates) == 1 and updates[0]["type"] == "editing.switched"
        assert updates[0]["revision"] == revision
        start = time.monotonic()
        await camera(pos + 1, 4)
        updates = await session.render(4, start)
        assert not updates
        await session.acknowledged()

    await stream(session, chunks, lambda i: camera(1 + i % 14, 4), 4)
    await camera(15, 2)
    await session.acknowledged()
    await session.send("response.cancel")
    session.epoch += 1
    session.frame = session.chunk = 0
    start = time.monotonic()
    await camera(17, 1)
    updates = await session.render(1, start)
    assert not updates
    await session.acknowledged()
    await session.send("session.close")


async def replay(args, output, control=None):
    prompt = "A person speaks to the camera." if args.task == "avatar" else "A sunny garden in the background."
    config = create_duplex_session_config(prompt=prompt, extra_body={"input_clock_unit_timeout_s": TIMEOUT})
    query = urlencode({"duplex": 1, "autostart": 0, "model": args.model})
    output.mkdir(parents=True, exist_ok=True)
    async with websockets.connect(f"{args.url}?{query}", max_size=32 * 1024 * 1024, open_timeout=TIMEOUT) as ws:
        session = Session(ws, output)
        await session.send("session.update", session=config.to_session_payload(model=args.model))
        await session.receive("session.created")
        if args.task == "avatar":
            await avatar(session, args.assets, prompt, args.stream_chunks, control)
        else:
            await editing(session, args.assets, args.stream_chunks)
        await session.receive("session.closed")
        assert session.acks == session.sent
        return session


def pixel_change(first, second):
    with Image.open(first) as a, Image.open(second) as b:
        assert a.size == b.size
        return float(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)).mean())


async def verify(args):
    if not __debug__:
        raise RuntimeError("Run the checks without Python optimization")
    if args.stream_chunks < 3:
        raise ValueError("Use at least three streaming chunks to exercise the sliding window")
    output = args.output / args.task
    session = await replay(args, output)
    report = dict(model=args.model, task=args.task, inputs=session.sent, chunks=session.records)
    if args.check_effect:
        # Use a fixed seed and identical inputs. A receipt alone cannot show
        # that the condition was consumed by the backbone.
        if args.task == "avatar":
            applied = next(row["chunk"] for row in session.records if row["updates"])
            control = output / "control"
            await replay(args, control, applied)
            before = pixel_change(output / "0-0001.jpg", control / "0-0001.jpg")
            after = pixel_change(output / f"0-{applied:04}.jpg", control / f"0-{applied:04}.jpg")
            assert after > before, ("no prompt effect above replay drift", before, after)
            report["pixel_mae"] = dict(replay=before, prompt=after)
        else:
            prompt = pixel_change(output / "0-0000.jpg", output / "0-0002.jpg")
            reference = pixel_change(output / "0-0002.jpg", output / "0-0004.jpg")
            assert prompt > 0 and reference > 0, ("unchanged switch head", prompt, reference)
            report["pixel_mae"] = dict(prompt=prompt, reference=reference)
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["avatar", "editing"])
    parser.add_argument("--url", default="ws://127.0.0.1:8099/v1/realtime")
    parser.add_argument("--model", default="GensPI/Vidu-S3")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stream-chunks", type=int, default=6)
    parser.add_argument("--check-effect", action="store_true", help="Compare generated pixels on fixed inputs")
    asyncio.run(verify(parser.parse_args()))

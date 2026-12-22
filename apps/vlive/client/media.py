# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Independent audio and display producers. Only the newest unsent image waits."""

import asyncio
import time
from collections.abc import Awaitable, Callable

from apps.vlive.client.control import Frame, Pacer
from apps.vlive.core.audio.pcm import PACKET_MS, level
from apps.vlive.core.audio.speech import new_detector
from apps.vlive.core.desktop.actions import require

from .failures import CaptureError
from .records import trace


class Media:
    def __init__(self, device, wire, gate, gateway, unit, interrupt):
        self.device = device
        self.wire = wire
        self.gate = gate
        self.gateway = gateway
        self.unit = unit
        self.interrupt = interrupt
        self.pacer = Pacer()
        self.audio = wire.ticket.audio if wire.ticket else 0
        self.video = wire.ticket.video if wire.ticket else 0
        self.frames = 0
        self.pending = None
        self.focus = None
        self.focus_version = 0
        self.force = True
        self.latest = None
        self.level = 0
        self.observed = None
        self.cleared_through = self.detected = self.audio

    def target(self):
        target = self.device.focus() if self.gate.enabled else ()
        if self.focus != target:
            trace("focus", initial=self.focus is None)
            self.focus = target
            self.focus_version += 1
            self.gate.latest = self.pending = None
            self.gate.sent.clear()
            self.force = True
        return target

    async def capture(self):
        screen = self.device.screen()
        await screen.open()
        try:
            await self.consume(screen)
        finally:
            await screen.close()

    async def consume(self, screen):
        while self.gate.active:
            target = self.target()
            version = self.focus_version
            if self.gateway and hasattr(screen, "capture_still"):
                try:
                    async with asyncio.timeout(0.35):
                        stamp, image = await screen.sample(True)
                except TimeoutError:
                    # An idle display may produce no complete stream callbacks.
                    # A new grant or posted action cannot reuse cached pixels.
                    latest = self.gate.latest
                    if (
                        not self.force
                        and latest
                        and latest.captured > self.gate.barrier
                        and time.monotonic_ns() - latest.captured < 2_000_000_000
                    ):
                        continue
                    trace("screen_refresh")
                    try:
                        async with asyncio.timeout(1):
                            stamp, image = await screen.capture_still()
                    except (TimeoutError, CaptureError):
                        trace("screen_refresh_failed")
                        continue
            else:
                stamp, image = await screen.sample(self.gateway)
            if self.gate.latest and stamp <= self.gate.latest.captured:
                continue
            ui = None
            if image and self.gate.enabled and target == self.target() and version == self.focus_version:
                ui = await asyncio.to_thread(self.device.snapshot, target)
            if target == self.target() and version == self.focus_version and image and stamp > self.gate.barrier:
                self.frames += 1
                if (
                    self.force
                    or self.gate.latest
                    and self.gate.latest.captured <= self.gate.barrier
                    or self.latest != image
                    or (self.gate.latest and ui != self.gate.latest.ui)
                    or not self.gateway
                    or not self.gate.latest
                    or stamp - self.gate.latest.captured > 2_000_000_000
                ):
                    self.video += 1
                    anchor = self.gate.anchor
                    after = anchor[0] if anchor and stamp > anchor[2] else ""
                    f = Frame(f"v{self.video}", stamp, image, target, ui, after)
                    self.latest = image
                    self.force = False
                    trace("frame", id=f.id, captured=stamp)
                    if self.pending:
                        trace("drop", id=self.pending.id)
                    self.gate.latest = self.pending = f

    def voice(self, mark, index):
        g = self.gate
        if mark == "s":
            if g.voice:
                self.interrupt(False)
            trace("speech_started", packet=index)
        elif not g.voice:
            # Manual takeover revoked this utterance. Never re-arm on its tail.
            return "."
        if mark in "sv":
            g.voice = index
        if mark == "e":
            trace("speech_stopped", packet=index)
        return mark

    def audio_submitted(self, index):
        g = self.gate
        if 0 < g.voice <= index and not g.ready:
            self.force = True
            g.ready = True
            trace("audio_ready", packet=index)

    async def detect(self, detector, get, packets):
        # Keep revocation independent of WebSocket backpressure.
        while self.gate.active:
            stamp, chunk = await get()
            if stamp <= self.gate.barrier and not self.gate.voice:
                continue
            epoch = self.gate.epoch
            mark = await asyncio.to_thread(detector.mark, chunk)
            if epoch != self.gate.epoch:
                continue
            self.detected += 1
            self.level = level(chunk)
            mark = self.voice(mark, self.detected)
            if packets.full():
                raise CaptureError("Audio backlog")
            packets.put_nowait((stamp, chunk, mark))

    async def stream(self):
        detector = await asyncio.to_thread(new_detector)
        packets = asyncio.Queue(maxsize=2000 // PACKET_MS)
        async with self.device.microphone() as (get, _), asyncio.TaskGroup() as group:
            producer = group.create_task(self.detect(detector, get, packets))
            try:
                await self.upload(packets)
            finally:
                producer.cancel()

    async def upload(self, queue):
        while self.gate.active:
            batch = [await queue.get()]
            remaining = self.unit - self.audio % self.unit
            if self.gateway and queue.qsize() >= 4:
                trace("audio_backlog", queued_ms=queue.qsize() * PACKET_MS)
                for _ in range(min(remaining - 1, queue.qsize())):
                    batch.append(queue.get_nowait())
            start = self.audio
            marks = "".join(
                "." if start + i <= self.cleared_through else mark for i, (_, _, mark) in enumerate(batch, 1)
            )
            self.audio += len(batch)
            boundary = self.audio % self.unit == 0
            frame = self.pending
            if frame and (frame.captured <= self.gate.barrier or frame.target != self.target()):
                self.pending = frame = None
                self.force = True
            version = self.focus_version
            joint = bool(frame and self.gateway and boundary and len(batch) == 1)
            async with asyncio.timeout(2):
                await self.wire.audio_packet(
                    self.audio,
                    b"".join(d for _, d, _ in batch),
                    frame if joint else None,
                    marks if self.gateway else None,
                )
            self.audio_submitted(self.audio)
            if self.wire.ticket:
                self.wire.ticket.audio = self.audio
            for i, (captured, _, _) in enumerate(batch, 1):
                trace("sent", id=f"a{start + i}", captured=captured)
            if boundary:
                self.pacer.submitted += 1
            now = time.monotonic_ns()
            if not joint and version != self.focus_version:
                continue
            if not self.gateway and frame and frame.captured > self.gate.barrier and self.pacer.allow(now):
                async with asyncio.timeout(2):
                    await self.wire.video_packet(frame)
                self.pacer.last = now
                self.pacer.submitted += 1
            elif not joint:
                continue
            if self.pending is frame:
                self.pending = None
            if self.wire.ticket:
                self.wire.ticket.video = int(frame.id[1:])
            trace("sent", id=frame.id, bytes=len(frame.jpeg), **({"joint": self.audio} if joint else {}))
            if version != self.focus_version:
                continue
            self.gate.submitted(frame)
            anchor = self.gate.anchor
            if anchor and anchor != self.observed and frame.captured > anchor[2]:
                self.observed = anchor
                trace("observation_after_action", response=anchor[0], frame=frame.id)

    def batch_frames(self, epoch: int, source: Frame) -> Callable[[], Awaitable[Frame]]:
        """Bind subsequent observations to one uninterrupted foreground target."""
        version = self.focus_version
        self.gate.require_source(epoch, source)
        require(self.target() == source.target)

        async def next_frame() -> Frame:
            frame = await self.fresh()
            self.gate.require_source(epoch, frame)
            require(version == self.focus_version and frame.target == source.target == self.target())
            return frame

        return next_frame

    async def fresh(self) -> Frame:
        after = time.monotonic_ns()
        self.force = True
        async with asyncio.timeout(3):
            while True:
                if self.gate.sent:
                    frame = next(reversed(self.gate.sent.values()))
                    if frame.captured > after:
                        return frame
                await asyncio.sleep(0.02)

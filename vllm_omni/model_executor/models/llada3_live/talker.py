# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stream the native Talker alongside one AsyncOmni Thinker."""

import asyncio
import re
from concurrent.futures import TimeoutError
from contextlib import aclosing
from dataclasses import dataclass
from queue import SimpleQueue
from threading import Event

import numpy as np

from .protocol import SpeechText
from .stream import stream_thinker


@dataclass(frozen=True)
class SpeechEvent:
    """A Thinker update or one mono float32 24 kHz frame. Flush playback on epoch change."""

    epoch: int
    state: str | None = None
    text: str = ""
    turn_eos: bool = False
    pcm: np.ndarray | None = None


class LiveTalker:
    """One dedicated Talker runtime. Only parser-approved fragments reach synthesis."""

    def __init__(self, model, select_instruct, *, speaker="llada_female"):
        self.model = model
        self.select_instruct = select_instruct
        self.speaker = speaker
        self.busy = False

    @classmethod
    def from_pretrained(cls, path, *, device="auto", speaker="llada_female"):
        from vllm.platforms import current_platform

        from .instruct import select_instruct
        from .speech_decode import SpeechDecoder

        if device == "auto":
            device = current_platform.device_type
        return cls(SpeechDecoder(path, device), select_instruct, speaker=speaker)

    async def stream(self, engine, request_id, session, chunks):
        """Consume the same ordered (PCM, feedback) pairs as stream_thinker."""
        if self.busy:
            raise RuntimeError("Talker already in use")
        self.busy = True
        loop = asyncio.get_running_loop()
        updates = asyncio.Queue(maxsize=8)
        turns = SimpleQueue()
        stopped = Event()
        epoch = 0

        async def produce():
            nonlocal epoch
            decoder = SpeechText(session.protocol.tokenizer)
            fragments = None
            attrs = []
            listening = True
            try:
                async with aclosing(stream_thinker(engine, request_id, session, chunks)) as decisions:
                    async for decision in decisions:
                        if decision.state == "listen" and not listening:
                            epoch += 1
                        listening = decision.state == "listen"
                        text = decoder.push(decision)
                        attrs.extend(decision.attributes)
                        await updates.put(SpeechEvent(epoch, decision.state, text, decision.turn_eos))
                        if fragments is None and text.strip():
                            fragments = SimpleQueue()
                            lang = "chinese" if re.search(r"[\u3400-\u9fff]", text) else "english"
                            turns.put((epoch, fragments, lang, self.select_instruct(attrs)))
                        if fragments is not None and text:
                            fragments.put(text)
                        if decision.ends_speech:
                            if fragments is not None:
                                fragments.put(None)
                                fragments = None
                            attrs.clear()
            finally:
                if fragments is not None:
                    fragments.put(None)
                turns.put(None)

        def synthesize():
            for generation, fragments, language, instruct in iter(turns.get, None):
                if stopped.is_set():
                    return
                if generation != epoch:
                    continue
                frames = self.model.synthesize_stream(
                    iter(fragments.get, None), language=language, speaker=self.speaker, instruct=instruct
                )
                try:
                    for frame in frames:
                        if stopped.is_set() or generation != epoch:
                            break
                        event = SpeechEvent(generation, pcm=np.array(frame, dtype=np.float32, copy=True))
                        pending = asyncio.run_coroutine_threadsafe(updates.put(event), loop)
                        while not stopped.is_set():
                            try:
                                pending.result(timeout=0.1)
                                break
                            except TimeoutError:
                                continue
                        if stopped.is_set():
                            pending.cancel()
                            return
                finally:
                    frames.close()

        async def run(work):
            try:
                await work
            except Exception as exc:
                await updates.put(exc)
            else:
                if not stopped.is_set():
                    await updates.put(None)

        producer = asyncio.create_task(run(produce()))
        worker = asyncio.create_task(run(asyncio.to_thread(synthesize)))
        try:
            remaining = 2
            while remaining:
                event = await updates.get()
                if isinstance(event, Exception):
                    raise event
                if event is None:
                    remaining -= 1
                elif event.pcm is None or event.epoch == epoch:
                    yield event
        finally:
            stopped.set()
            producer.cancel()
            turns.put(None)
            await asyncio.gather(producer, return_exceptions=True)
            # Release a worker awaiting space for its final notification.
            while not updates.empty():
                updates.get_nowait()
            await worker
            self.busy = False

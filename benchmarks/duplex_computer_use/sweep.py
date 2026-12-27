# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-session standalone visual pacing and sustained silent action throughput."""

from __future__ import annotations

import argparse
import asyncio
import math
import time
from collections.abc import Mapping

from benchmarks.duplex_computer_use.episode import FOLLOW_UP, HIT, STALE_POSITION, Episode
from benchmarks.duplex_computer_use.paths import LEAD_IN_S, SAMPLE_RATE, Microphone, NativeToolPath, PathOptions, World
from benchmarks.duplex_computer_use.report import _verified_silent_hits, percentile
from vllm_omni.clients.duplex import DuplexEvent, ErrorEvent


class SilentEpisode(Episode):
    """Use the first hit to open a timed window instead of requesting a colour correction."""

    def __init__(self, seed: int, timeout_s: float, window_s: float, drain_s: float):
        super().__init__(seed, timeout_s=timeout_s)
        self.window_s = window_s
        self.drain_s = drain_s
        self.start: float | None = None

    @property
    def longest_s(self) -> float:
        return self.timeout_s + self.window_s + self.drain_s

    def _close(self, at: float, *, hit: bool) -> None:
        current = self._current
        assert current is not None
        current.closed_at = at if hit else current.deadline
        current.hit = hit
        if not hit:
            self.done = True
            return
        if self.start is None:
            self.start = at
        self.screen.advance()
        self._open(FOLLOW_UP, at)
        self.opportunities[-1].deadline = self.start + self.window_s


class SweepPath(NativeToolPath):
    """Schedule audio and standalone frames against independent absolute deadlines."""

    def __init__(self, options: PathOptions, episode: SilentEpisode, fps: float, *, connect=None):
        super().__init__(options, World(episode), connect=connect)
        self.episode = episode
        self.fps = fps

    async def on_event(self, event: DuplexEvent) -> None:
        if isinstance(event, ErrorEvent):
            raise RuntimeError(f"{event.code}: {event.message}")
        await super().on_event(event)

    async def _stream(self, voice: Mapping[str, Mapping[str, bytes]]) -> None:
        episode = self.episode
        mic = Microphone()
        epoch = time.monotonic()
        self.world.note("microphone_started", epoch)
        chunk_s = self.audio_chunk_ms / 1000
        samples = round(SAMPLE_RATE * chunk_s)
        speech = None
        remaining = 0
        audio = frame = 1
        while not episode.done:
            audio_due = epoch + audio * chunk_s
            frame_due = epoch + frame / self.fps
            due = min(audio_due, frame_due)
            if episode.start is not None:
                due = min(due, episode.start + episode.window_s)
            await asyncio.sleep(max(0, due - time.monotonic()))
            now = time.monotonic()
            episode.tick(now)
            if episode.done:
                break
            if now >= audio_due:
                pcm = mic.read(samples)
                await self.client.append_audio(pcm)
                sent = time.monotonic()
                self.world.note("audio_sent", sent)
                if remaining:
                    remaining = max(0, remaining - len(pcm))
                    if not remaining:
                        assert speech is not None
                        speech["ends_at_s"] = sent
                        episode.speak(ends_at=sent)
                elif episode.target is None and audio_due - epoch >= LEAD_IN_S:
                    colour = episode.first_colour
                    clip = voice["first"][colour]
                    mic.say(clip)
                    remaining = len(clip)
                    speech = self.world.note("speech", utterance="first", colour=colour)
                audio += 1
            now = time.monotonic()
            episode.tick(now)
            if not episode.done and now >= frame_due:
                deadline = episode.opportunities[-1].deadline if episode.opportunities else None
                await self.send_standalone_frame(deadline=deadline)
                frame = max(frame + 1, math.floor((now - epoch) * self.fps) + 1)
        if episode.start is not None:
            end = episode.start + episode.window_s
            await asyncio.sleep(max(0, end + episode.drain_s - time.monotonic()))
            self.world.note("drain_finished")


def window_metrics(world: World, start: float, duration: float, drain: float) -> dict:
    """Join in-window sends with the first matching VISION receipt on the same client clock."""
    end = start + duration
    sends = {}
    receipts = {}
    audio = 0
    before_hit = {}
    pending_ages = None
    stale = 0
    for row in world.trace:
        at = row["at_s"]
        if row["kind"] == "server_event":
            event = row["event"]
            if event["type"] == "input_audio_buffer.unit_done" and event.get("modality") == "vision":
                receipts.setdefault(event.get("request_event_id"), at)
        if pending_ages is None:
            if row["kind"] == "frame_sent":
                before_hit[row["frame_id"]] = row["send_started_s"]
            elif row["kind"] == "click" and row["outcome"] == HIT:
                pending_ages = [(start - before_hit[key]) * 1000 for key in before_hit.keys() - receipts.keys()]
                receipts.clear()
            continue
        if row["kind"] == "click" and start <= at < end and row["outcome"] == STALE_POSITION:
            stale += 1
        if row["kind"] == "frame_sent" and start <= row["send_started_s"] <= at < end:
            sends[row["frame_id"]] = row["send_started_s"]
        if row["kind"] == "audio_sent" and start <= at < end:
            audio += 1
    if pending_ages is None:
        raise ValueError("silent window requires an initial hit")
    delays = []
    late = 0
    for key, sent in sends.items():
        received = receipts.get(key)
        if received is None or received < sent:
            continue
        if received < end:
            delays.append((received - sent) * 1000)
        elif received < end + drain:
            late += 1
    targets = [o.as_dict() for o in world.episode.opportunities if o.kind == FOLLOW_UP]
    ordered = _verified_silent_hits({"opportunities": targets, "trace": world.trace})
    return {
        "window_s": duration,
        "pending_frames_at_first_hit": len(pending_ages),
        "oldest_pending_frame_ms_at_first_hit": max(pending_ages, default=None),
        "audio_chunks": audio,
        "frames_sent": len(sends),
        "sends_per_s": len(sends) / duration,
        "matched_receipts": len(delays),
        "receipts_per_s": len(delays) / duration,
        "late_receipts": late,
        "unmatched": len(sends) - late - len(delays),
        "live_receipt_p50_ms": percentile(delays, 0.5),
        "live_receipt_p90_ms": percentile(delays, 0.9),
        "raw_hits": sum(t["hit"] for t in targets),
        "stale_clicks": stale,
        "ordered_hits": ordered,
        "ordered_hits_per_s": ordered / duration,
    }


async def run_sweep(args: argparse.Namespace, voice: Mapping[str, Mapping[str, bytes]], *, connect=None) -> dict:
    episode = SilentEpisode(args.seed, args.timeout_s, args.window_s, args.drain_s)
    options = PathOptions(url=args.url, model=args.model, frame_mode="standalone")
    path = SweepPath(options, episode, args.fps, connect=connect)
    failure = None
    summary = None
    try:
        await path.run(voice)
    except Exception as exc:
        failure = repr(exc)
    if failure is None and episode.start is None:
        failure = "no correct initial click"
    if failure is None and episode.start is not None:
        if not any(r["kind"] == "drain_finished" for r in path.world.trace):
            failure = "session ended before receipt drain finished"
        else:
            summary = window_metrics(path.world, episode.start, args.window_s, args.drain_s)
    return {
        "config": {
            "path": "native-tools",
            "frame_mode": "standalone",
            "fps": args.fps,
            "seed": args.seed,
            "audio_chunk_ms": path.audio_chunk_ms,
            "timeout_s": args.timeout_s,
            "window_s": args.window_s,
            "drain_s": args.drain_s,
            "model": args.model,
        },
        "failure": failure,
        "window_start_s": episode.start,
        "summary": summary,
        "trace": path.world.trace,
        "opportunities": [o.as_dict() for o in episode.opportunities],
    }

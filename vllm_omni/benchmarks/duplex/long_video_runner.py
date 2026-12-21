# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Paced visual observations followed by one MCQ in a persistent session."""

from __future__ import annotations

import asyncio
import hashlib
import math
import tempfile
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast

import pybase64 as base64

from vllm_omni.benchmarks.data_modules.long_video_dataset import VideoQuestion
from vllm_omni.benchmarks.duplex_session_metrics import collect_duplex_session_metrics
from vllm_omni.clients.duplex import DuplexClient, EventCollector, SessionConfig, build_realtime_url


@dataclass(frozen=True)
class PreparedVideo:
    frames: tuple[Path, ...]
    duration_s: float
    sha256: str
    timestamps_s: tuple[float, ...]


def prepare_video(
    case: VideoQuestion, directory: Path, *, fps: float, max_edge: int, stop: threading.Event | None = None
) -> PreparedVideo:
    """Decode chronologically to bounded-size PNG images on disk, never past the query time."""
    import av

    def check_cancelled() -> None:
        if stop is not None and stop.is_set():
            raise InterruptedError("Video preparation cancelled")

    check_cancelled()
    digest = hashlib.sha256()
    with case.video.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            check_cancelled()
            digest.update(block)
    paths: list[Path] = []
    timestamps: list[float] = []
    with av.open(str(case.video)) as container:
        stream = container.streams.video[0]
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = container.duration / av.time_base
        else:
            raise ValueError("Video has no duration")
        end = case.end_s if case.end_s is not None else duration
        if not math.isfinite(end) or not 0 < end <= 3600:
            raise ValueError("Visual-session videos must be between 0 and 3600 seconds")
        if end > duration + 0.1:
            raise ValueError(f"Video ends at {duration}s before query time {end}s")
        start = float((stream.start_time or 0) * stream.time_base)
        for frame in container.decode(stream):
            check_cancelled()
            if frame.pts is None:
                raise ValueError("Video frame has no timestamp")
            timestamp = float(frame.pts * stream.time_base) - start
            if timestamp >= end:
                break
            if timestamp + 1e-6 < len(paths) / fps:
                continue
            image = frame.to_image()
            image.thumbnail((max_edge, max_edge))
            path = directory / f"{len(paths):06d}.png"
            image.save(path)
            paths.append(path)
            timestamps.append(timestamp)
    if not paths or len(paths) < math.floor(end * fps):
        raise ValueError(f"Incomplete video: decoded {len(paths)} frames for {end}s at {fps} FPS")
    return PreparedVideo(tuple(paths), end, digest.hexdigest(), tuple(timestamps))


async def replay_video(
    case: VideoQuestion,
    prepared: PreparedVideo,
    *,
    url: str,
    model: str,
    timeout_s: float,
    extra_body: dict[str, Any],
    headers: dict[str, str] | None = None,
    events: list[dict[str, Any]] | None = None,
    completed_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """At most one observation response is in flight; record any pacing lag.

    The question is submitted after the prefix/full-video clock expires,
    together with its final sampled frame. It never sees the answer key.
    Reconnection and retries are deliberately explicit test scenarios, rather
    than hidden retries inside an accuracy measurement.
    """
    if extra_body.get("auto_response", False) is not False:
        raise ValueError("Visual-session QA requires explicit commits: auto_response must be false")
    collector = EventCollector()
    config = SessionConfig(
        modalities=("text",),
        auto_response=False,
        temperature=0.0,
        max_output_tokens=256,
        idle_timeout_s=timeout_s,
        extra_body=extra_body,
    )
    url = build_realtime_url(url, model, autostart=False)
    async with DuplexClient(url, model=model, config=config, extra_headers=headers, reconnect=None) as client:
        capabilities = cast(dict[str, Any], client.session_info.get("capabilities", {}))
        required = capabilities.get("required_input_modalities", [])
        optional = capabilities.get("optional_input_modalities", [])
        if "audio" in required or "video" not in (*required, *optional):
            raise ValueError("Visual-session QA requires a session accepting video without mandatory audio")
        client.attach_event_collector(collector)

        # Each explicit commit has one response, and steps run serially.
        response_done: asyncio.Future[str] | None = None

        async def consume() -> None:
            async for event in client.events():
                collector.add(event)
                if event.type == "response.done" and event.response_id:
                    if cast(dict[str, Any], event.raw["response"])["status"] != "completed":
                        raise RuntimeError(f"Observation failed: {event.raw}")
                    if response_done is not None and not response_done.done():
                        response_done.set_result(event.response_id)
                if event.type == "error":
                    raise RuntimeError(str(event.raw))

        reader = asyncio.create_task(consume())

        async def step(frame: Path, query: str | None = None) -> str:
            nonlocal response_done
            response_done = asyncio.get_running_loop().create_future()
            encoded = await asyncio.to_thread(lambda: base64.b64encode(frame.read_bytes()).decode("ascii"))
            if query is not None:
                await client.send(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": query}],
                        },
                    }
                )
            await client.append_audio(b"", video_frames=[encoded])
            await client.commit(create_response=True)
            await asyncio.wait((reader, response_done), return_when=asyncio.FIRST_COMPLETED)
            # A final response and a session close can arrive in the same read.
            if response_done.done():
                return response_done.result()
            reader.result()
            raise RuntimeError("Session reader ended before response.done")

        started = time.monotonic()
        lags: list[float] = []
        try:
            for frame, timestamp in zip(prepared.frames, prepared.timestamps_s, strict=True):
                target = started + timestamp
                await asyncio.sleep(max(0, target - time.monotonic()))
                lags.append(max(0, time.monotonic() - target))
                await asyncio.wait_for(step(frame), timeout=timeout_s)
            await asyncio.sleep(max(0, started + prepared.duration_s - time.monotonic()))
            question_sent = time.monotonic()
            response_id = await asyncio.wait_for(step(prepared.frames[-1], case.prompt), timeout=timeout_s)
            question_done = time.monotonic()
            first_text = next(
                (
                    received
                    for event, received in zip(collector.events, collector.event_received_at_s, strict=True)
                    if collector.response_id(event) == response_id
                    and event.get("delta")
                    and event.get("type")
                    in {"response.output_text.delta", "response.text.delta", "response.output_audio_transcript.delta"}
                ),
                None,
            )
            metrics = collect_duplex_session_metrics(
                collector,
                stream_start=started,
                session_id=client.session_id,
            )
            result = completed_result if completed_result is not None else {}
            result.update(
                {
                    "text": collector.response_text(response_id),
                    "response_id": response_id,
                    "session_id": client.session_id,
                    "input_frames": len(prepared.frames),
                    "input_frame_timestamps_s": list(prepared.timestamps_s),
                    "query_frame_repeated": True,
                    "input_duration_s": prepared.duration_s,
                    "video_sha256": prepared.sha256,
                    "elapsed_s": question_done - started,
                    "query_completion_ms": (question_done - question_sent) * 1000,
                    "query_ttft_ms": (first_text - question_sent) * 1000 if first_text is not None else None,
                    "pacing_max_lag_s": max(lags),
                    "pacing_mean_lag_s": sum(lags) / len(lags),
                    "request_metrics": metrics.request_metrics,
                    "session_metrics": metrics.session_metrics,
                    "output_tokens": metrics.output_tokens,
                }
            )
            if capabilities.get("supports_session_stats"):
                try:
                    stats = await client.get_session_stats()
                    metrics = collect_duplex_session_metrics(
                        collector,
                        stream_start=started,
                        session_id=client.session_id,
                        session_stats=stats,
                    )
                except asyncio.CancelledError:
                    result["session_stats_error"] = "Session statistics collection was interrupted"
                    raise
                except Exception as exc:
                    result["session_stats_error"] = f"{type(exc).__name__}: {str(exc) or 'session.stats.get failed'}"
                else:
                    result.update(
                        request_metrics=metrics.request_metrics,
                        session_metrics=metrics.session_metrics,
                        output_tokens=metrics.output_tokens,
                    )
            return result
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            if events is not None:
                events.extend(
                    event
                    for event in collector.events
                    if cast(str, event.get("type", "")).startswith("response.")
                    or event.get("type") in {"error", "input_audio_buffer.committed"}
                )


async def run_video_question(
    case: VideoQuestion,
    *,
    fps: float,
    max_edge: int,
    url: str,
    model: str,
    timeout_s: float,
    extra_body: dict[str, Any],
    headers: dict[str, str] | None = None,
    events: list[dict[str, Any]] | None = None,
    completed_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    with ExitStack() as files:
        directory = Path(files.enter_context(tempfile.TemporaryDirectory(prefix="omni-long-video-")))
        stop = threading.Event()
        preparation = asyncio.get_running_loop().run_in_executor(
            None, partial(prepare_video, case, directory, fps=fps, max_edge=max_edge, stop=stop)
        )
        try:
            prepared = await asyncio.shield(preparation)
        except asyncio.CancelledError:
            stop.set()
            # A decoder inside a blocking read still owns its files until it exits.
            cleanup = files.pop_all()

            def discard(done: asyncio.Future[PreparedVideo]) -> None:
                if not done.cancelled():
                    done.exception()
                cleanup.close()

            preparation.add_done_callback(discard)
            raise
        return await replay_video(
            case,
            prepared,
            url=url,
            model=model,
            timeout_s=timeout_s,
            extra_body=extra_body,
            headers=headers,
            events=events,
            completed_result=completed_result,
        )

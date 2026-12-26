# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One LingBot-World rollout against SGLang Diffusion's realtime WebSocket.

This module only translates the wire protocol. Workload construction, chunk
records, metric math and result assembly stay in ``workload.py`` and
``serving.py``, so a SGLang record and a vLLM-Omni record use the same metric
definitions:

* the clock starts right after the session-opening message is sent
  (``session.start`` for vLLM-Omni, ``init`` here);
* a chunk *arrives* when its last media bytes land (vLLM-Omni: the binary fMP4
  fragment; here: the payload of the batch with ``is_final_frame_batch``);
* the session wall time ends when the server says the rollout is complete
  (vLLM-Omni: ``session.done``; here: close code 1000 "generation complete").

Protocol facts below were checked against SGLang v1.0.0 (the tag pinned by
``docker/Dockerfile.sglang-diffusion``), ``python/sglang/multimodal_gen``:

* route ``/v1/realtime_video/generate``; every message is a msgpack binary frame
  (``runtime/entrypoints/openai/realtime/realtime_video_api.py``);
* ``init`` schema: ``RealtimeVideoGenerationsRequest`` in
  ``runtime/entrypoints/openai/protocol.py`` (``type="init"``, ``size``,
  ``max_chunks``, ``first_frame`` bytes or URL, ``condition_inputs``,
  ``realtime_output_format``, ``realtime_output_pacing``,
  ``realtime_causal_sink_size``, ``realtime_causal_kv_cache_num_frames``; other
  request fields such as ``quality`` pass through ``extra="allow"``);
* ``condition_inputs.camera_actions`` is one action list per *latent* frame,
  sampled ``num_frames_per_block`` at a time
  (``adapters/lingbot_world_realtime_adapter.py``,
  ``runtime/realtime/states/camera_control.py``);
* raw RGB output: ``frame_batch_header`` followed by a separate binary payload
  when the payload is at least 64 KiB, otherwise one ``frame_batch`` map with an
  inline ``payload``; at most 16 frames per batch
  (``realtime_output_adapter.py``);
* one ``chunk_stats`` map after each chunk's frames, ``error`` maps for
  failures, and close code 1000 with reason "generation complete" once
  ``max_chunks`` chunks were sent (``realtime_video_api.py``);
* realtime LingBot ignores a request ``flow_shift`` (``build_realtime_sampling_params``
  does not forward it); the V2 pipeline config fixes ``flow_shift=5.0``
  (``configs/pipeline_configs/lingbot_world.py``);
* a request ``num_frames`` would enlarge the per-chunk condition clip
  (``_condition_num_frames``), so the rollout length is sent as ``max_chunks``
  only.
"""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import Callable, Mapping
from typing import Any

import pybase64 as base64

from .client import BenchmarkError, SessionResult, realtime_video_base_url
from .workload import FRAMES_PER_BLOCK, ChunkRecord, Workload

SGLANG_WS_PATH = "/v1/realtime_video/generate"
RAW_RGB_CONTENT_TYPE = "application/x-raw-rgb"
RAW_RGB_CHANNELS = 3
COMPLETE_CLOSE_CODE = 1000
COMPLETE_CLOSE_REASON = "generation complete"
# LingBotWorldV2CausalDMDConfig.flow_shift in SGLang v1.0.0. The realtime path
# does not accept a per-request value, so any other workload value cannot run.
SGLANG_LINGBOT_V2_FLOW_SHIFT = 5.0

# Fields the protocol mapping owns. Extra init fields must not redefine them,
# or the SGLang rollout would silently differ from the shared workload.
_MAPPED_INIT_FIELDS = frozenset(
    {
        "type",
        "model",
        "prompt",
        "negative_prompt",
        "first_frame",
        "size",
        "width",
        "height",
        "fps",
        "seed",
        "max_chunks",
        "num_frames",
        "condition_inputs",
        "flow_shift",
        "realtime_output_format",
        "realtime_output_pacing",
        "enable_frame_interpolation",
        "enable_upscaling",
    }
)


def sglang_realtime_video_url(value: str) -> str:
    """Return SGLang's realtime WS endpoint for a base or full URL."""
    base = realtime_video_base_url(value).removesuffix(SGLANG_WS_PATH)
    for scheme, replacement in (("https://", "wss://"), ("http://", "ws://")):
        if base.startswith(scheme):
            base = replacement + base[len(scheme) :]
            break
    return base + SGLANG_WS_PATH


def flatten_camera_script(script: list[list[list[str]]]) -> list[list[str]]:
    """vLLM-Omni's per-chunk script as SGLang's per-latent-frame action list."""
    flattened: list[list[str]] = []
    for chunk_index, actions in enumerate(script):
        if len(actions) != FRAMES_PER_BLOCK:
            raise ValueError(f"camera_action_script[{chunk_index}] must hold {FRAMES_PER_BLOCK} action lists")
        flattened.extend([list(frame) for frame in actions])
    return flattened


def _first_frame(image_reference: str) -> bytes | str:
    """Send URLs as URLs (the server fetches them, as vLLM-Omni does) and data URLs as bytes."""
    if image_reference.startswith(("http://", "https://")):
        return image_reference
    if image_reference.startswith("data:"):
        header, _, data = image_reference.partition(",")
        if not header.endswith(";base64"):
            raise BenchmarkError("SGLang first_frame data URLs must be base64 encoded")
        return base64.b64decode(data)
    raise BenchmarkError(f"Unsupported first-frame reference for SGLang: {image_reference[:32]}...")


def sglang_init_payload(workload: Workload, model: str, init_extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The msgpack ``init`` map for one shared :class:`Workload`."""
    if workload.prompt_updates:
        raise BenchmarkError("SGLang realtime has no transition_chunks prompt update; remove prompt_updates")
    if workload.extra_params:
        raise BenchmarkError(f"SGLang realtime cannot apply workload extra_params: {sorted(workload.extra_params)}")
    if workload.flow_shift != SGLANG_LINGBOT_V2_FLOW_SHIFT:
        raise BenchmarkError(
            f"SGLang LingBot realtime fixes flow_shift={SGLANG_LINGBOT_V2_FLOW_SHIFT}; "
            f"the workload asks for {workload.flow_shift}"
        )
    extra = dict(init_extra or {})
    if overlap := sorted(set(extra) & _MAPPED_INIT_FIELDS):
        raise BenchmarkError(f"SGLang init extras must not redefine workload fields: {overlap}")
    payload: dict[str, Any] = {
        "type": "init",
        "model": model,
        "prompt": workload.prompt,
        "first_frame": _first_frame(workload.image_reference),
        "size": f"{workload.width}x{workload.height}",
        "fps": workload.fps,
        "seed": workload.seed,
        "max_chunks": workload.num_chunks,
        "condition_inputs": {"camera_actions": flatten_camera_script(workload.camera_script)},
        # Lossless raw RGB, sent as soon as a chunk is decoded. Pacing would hold
        # chunks back to playback speed and hide generation speed.
        "realtime_output_format": "raw",
        "realtime_output_pacing": False,
    }
    if workload.negative_prompt is not None:
        payload["negative_prompt"] = workload.negative_prompt
    payload.update(extra)
    return payload


class _ChunkAssembler:
    """Validate frame batches in wire order and close a chunk on its final batch."""

    def __init__(self, workload: Workload) -> None:
        self.width = workload.width
        self.height = workload.height
        self.bytes_per_frame = workload.width * workload.height * RAW_RGB_CHANNELS
        self.chunk_index = 0
        self.batch_index = 0
        self.num_batches: int | None = None
        self.frames = 0
        self.bytes = 0
        self.request_id: str | None = None

    def add(self, header: Mapping[str, Any], payload: bytes) -> tuple[int, int, int] | None:
        """Return ``(chunk_index, byte_length, num_frames)`` when a chunk completes."""
        if header.get("chunk_index") != self.chunk_index:
            raise BenchmarkError(f"Frame batch for chunk {header.get('chunk_index')}; expected {self.chunk_index}")
        if header.get("frame_batch_index") != self.batch_index:
            raise BenchmarkError(
                f"Chunk {self.chunk_index} batch {header.get('frame_batch_index')}; expected {self.batch_index}"
            )
        num_batches = header.get("num_frame_batches")
        if not isinstance(num_batches, int) or num_batches < 1:
            raise BenchmarkError(f"Invalid num_frame_batches {num_batches!r}")
        if self.num_batches is None:
            self.num_batches = num_batches
        elif num_batches != self.num_batches:
            raise BenchmarkError(f"Chunk {self.chunk_index} changed num_frame_batches mid-chunk")
        if header.get("content_type") != RAW_RGB_CONTENT_TYPE or header.get("encoding", "raw") != "raw":
            raise BenchmarkError(
                f"Expected raw RGB frames, got {header.get('content_type')!r}/{header.get('encoding')!r}"
            )
        if (header.get("width"), header.get("height"), header.get("channels")) != (
            self.width,
            self.height,
            RAW_RGB_CHANNELS,
        ):
            raise BenchmarkError(
                f"Frame geometry {header.get('width')}x{header.get('height')}x{header.get('channels')} "
                f"differs from the workload {self.width}x{self.height}x{RAW_RGB_CHANNELS}"
            )
        num_frames = header.get("num_frames")
        if not isinstance(num_frames, int) or num_frames < 1:
            raise BenchmarkError(f"Invalid num_frames {num_frames!r}")
        expected = num_frames * self.bytes_per_frame
        if len(payload) != expected or header.get("total_size", expected) != expected:
            raise BenchmarkError(
                f"Chunk {self.chunk_index} batch {self.batch_index}: {len(payload)} payload bytes, "
                f"expected {expected} for {num_frames} frames"
            )
        if self.request_id is None and isinstance(header.get("request_id"), str):
            self.request_id = header["request_id"]
        self.frames += num_frames
        self.bytes += len(payload)
        final = bool(header.get("is_final_frame_batch"))
        if final != (self.batch_index == num_batches - 1):
            raise BenchmarkError(f"Chunk {self.chunk_index}: is_final_frame_batch disagrees with num_frame_batches")
        if not final:
            self.batch_index += 1
            return None
        completed = (self.chunk_index, self.bytes, self.frames)
        self.chunk_index += 1
        self.batch_index = 0
        self.num_batches = None
        self.frames = 0
        self.bytes = 0
        return completed


def _decode(message: bytes) -> dict[str, Any]:
    import msgspec.msgpack

    try:
        decoded = msgspec.msgpack.decode(message)
    except msgspec.DecodeError as exc:
        raise BenchmarkError(f"Undecodable SGLang message ({len(message)} bytes)") from exc
    if not isinstance(decoded, dict):
        raise BenchmarkError("SGLang realtime messages must be msgpack maps")
    return decoded


async def run_sglang_session(
    url: str,
    model: str,
    workload: Workload,
    *,
    first_chunk_timeout: float,
    chunk_timeout: float,
    init_extra: Mapping[str, Any] | None = None,
    print_chunks: bool = False,
    on_failure: Callable[[SessionResult, BaseException | None], None] | None = None,
    extra_headers: Mapping[str, str] | None = None,
    insecure: bool = False,
) -> SessionResult:
    """Drive one SGLang rollout and timestamp every chunk as its last bytes land."""
    import msgspec.msgpack
    from websockets.asyncio.client import connect
    from websockets.exceptions import ConnectionClosed

    connect_options: dict[str, Any] = {"max_size": None, "ping_interval": None, "compression": None}
    if extra_headers:
        connect_options["additional_headers"] = dict(extra_headers)
    if insecure and url.startswith("wss://"):
        import ssl

        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        connect_options["ssl"] = context

    payload = sglang_init_payload(workload, model, init_extra)
    assembler = _ChunkAssembler(workload)
    records: list[ChunkRecord] = []
    events: list[dict[str, Any]] = []
    chunk_stats: list[dict[str, Any]] = []
    done_event: dict[str, Any] = {}
    pending_header: dict[str, Any] | None = None
    ttfc_s: float | None = None
    last_arrival: float | None = None
    started: float | None = None
    complete = False
    try:
        async with connect(url, **connect_options) as websocket:
            await websocket.send(msgspec.msgpack.encode(payload))
            started = time.perf_counter()
            while True:
                timeout = first_chunk_timeout if not records else chunk_timeout
                deadline = started + (last_arrival if last_arrival is not None else 0.0) + timeout
                remaining = deadline - time.perf_counter()
                try:
                    if remaining <= 0:
                        raise asyncio.TimeoutError
                    message = await asyncio.wait_for(websocket.recv(), timeout=remaining)
                except asyncio.TimeoutError as exc:
                    raise BenchmarkError(
                        f"No media chunk for {timeout:g} s after {len(records)} chunk(s); "
                        "the server may still be loading or warming up."
                    ) from exc
                except ConnectionClosed as exc:
                    close = exc.rcvd
                    code = close.code if close is not None else None
                    reason = close.reason if close is not None else None
                    done_event = {"type": "websocket.close", "code": code, "reason": reason}
                    if code != COMPLETE_CLOSE_CODE or reason != COMPLETE_CLOSE_REASON:
                        raise BenchmarkError(
                            f"SGLang closed the session after {len(records)} chunk(s): code={code} reason={reason!r}"
                        ) from exc
                    break
                now = time.perf_counter()
                if isinstance(message, str):
                    raise BenchmarkError("SGLang realtime sends msgpack binary frames only; got text")

                if pending_header is not None:
                    header, pending_header = pending_header, None
                    batch_payload = bytes(message)
                else:
                    event = _decode(message)
                    event_type = event.get("type")
                    if event_type == "frame_batch_header":
                        events.append(event)
                        pending_header = event
                        continue
                    if event_type == "chunk_stats":
                        events.append(event)
                        chunk_stats.append(event)
                        continue
                    if event_type == "error":
                        events.append(event)
                        raise BenchmarkError(
                            f"Server rejected the session after {len(records)} chunk(s): {event.get('content')}"
                        )
                    if event_type != "frame_batch":
                        raise BenchmarkError(f"Unexpected SGLang realtime message type {event_type!r}")
                    batch_payload = event.pop("payload", None)
                    if not isinstance(batch_payload, bytes):
                        raise BenchmarkError("Inline frame_batch has no payload bytes")
                    events.append(event)
                    header = event

                completed = assembler.add(header, batch_payload)
                if completed is None:
                    continue
                index, byte_length, num_frames = completed
                arrival = now - started
                if ttfc_s is None:
                    ttfc_s = arrival
                records.append(
                    ChunkRecord(
                        index=index,
                        arrival_s=arrival,
                        inter_arrival_s=arrival - (last_arrival if last_arrival is not None else 0.0),
                        byte_length=byte_length,
                        num_frames=num_frames,
                    )
                )
                last_arrival = arrival
                if print_chunks:
                    print(
                        f"  chunk {index:3d}  t={arrival:8.3f}s  "
                        f"interval={records[-1].inter_arrival_s * 1000:8.1f}ms  "
                        f"frames={num_frames:3d}  bytes={byte_length}",
                        flush=True,
                    )
            wall_s = time.perf_counter() - started

        if pending_header is not None:
            raise BenchmarkError("SGLang closed between a frame_batch_header and its payload")
        if assembler.batch_index:
            raise BenchmarkError(f"SGLang closed in the middle of chunk {assembler.chunk_index}")
        if not records:
            raise BenchmarkError("The session finished without delivering a single media chunk.")
        if len(records) != workload.num_chunks:
            raise BenchmarkError(f"Expected {workload.num_chunks} chunks, received {len(records)}.")
        stats_indices = [stats.get("chunk_index") for stats in chunk_stats]
        if stats_indices != list(range(workload.num_chunks)):
            raise BenchmarkError(f"chunk_stats indices are not one per chunk in order: {stats_indices}")
        done_event["chunk_stats"] = len(chunk_stats)
        result = SessionResult(
            request_id=assembler.request_id,
            records=records,
            media=b"",
            ttfc_s=ttfc_s,
            video_start_s=None,
            wall_s=wall_s,
            done_event=done_event,
            events=events,
        )
        complete = True
        return result
    finally:
        if not complete and on_failure is not None:
            partial = SessionResult(
                request_id=assembler.request_id,
                records=records,
                media=b"",
                ttfc_s=ttfc_s,
                video_start_s=None,
                wall_s=time.perf_counter() - started if started is not None else 0.0,
                done_event=done_event,
                events=events,
            )
            try:
                on_failure(partial, sys.exc_info()[1])
            except Exception as callback_error:
                print(f"Could not retain failed session: {type(callback_error).__name__}", file=sys.stderr)

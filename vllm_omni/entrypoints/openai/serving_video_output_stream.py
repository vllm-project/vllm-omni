# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""WebSocket handler for streaming generated video chunks.

Protocol:
    Client -> Server:
        {"type": "session.start", "model": "...", "prompt": "...", "format": "m4s", ...}
        {
            "type": "session.interaction",
            "interaction": {
                "event_id": "...",
                "event": {"prompt": "..."},
                "transition_chunks": (optional, integer),
            },
        }
        {"type": "session.playback", "position_seconds": 1.25}  # opt-in playback feedback
        {"type": "session.stop"}
        {"type": "session.ping"}  # optional; refreshes stall clock

    Server -> Client:
        {"type": "video.start", "request_id": "...", "config": {...}, "format": "m4s"}
        {"type": "video.chunk_metadata", ...}
        <binary frame: fragmented MP4 bytes>
        {"type": "session.interaction.queued", "request_id": "...", "event_id": "..."}
        {"type": "session.done", ...}
        {"type": "session.pong"}  # reply to session.ping
        {"type": "error", "message": "..."}
"""

from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from collections.abc import AsyncGenerator, Coroutine, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import aclosing, asynccontextmanager, suppress
from http import HTTPStatus
from pathlib import Path
from typing import Any, cast

import anyio
import numpy as np
import torch
from fastapi import HTTPException, WebSocket, WebSocketDisconnect
from PIL import Image
from starlette.websockets import WebSocketState
from vllm.logger import init_logger

from vllm_omni.diffusion.interaction.proxy import ProxyStreamSpec
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.async_omni_base import ABORT_TIMEOUT_S
from vllm_omni.entrypoints.openai.errors import InvalidInputReferenceError
from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest, VideoParams
from vllm_omni.entrypoints.openai.stage_params import (
    build_stage_sampling_params_list,
    get_default_sampling_params_list,
    resolve_diffusion_sampling_params,
)
from vllm_omni.entrypoints.openai.utils import is_video_generation_pipeline, parse_lora_requests
from vllm_omni.entrypoints.openai.video.proxy_ingress import ProxyIngress
from vllm_omni.entrypoints.openai.video_api_utils import (
    FragmentedMP4VideoEncoder,
    StreamingVideoFormat,
    _resolve_audio_sample_rate,
    create_streaming_video_encoder,
    decode_input_reference,
)
from vllm_omni.entrypoints.websocket import WebSocketTransport, receive_text_with_timeout
from vllm_omni.inputs.data import (
    OmniDiffusionSamplingParams,
    OmniInteractionEvent,
    OmniInteractionPrompt,
    OmniTextPrompt,
)
from vllm_omni.model_executor.models.minimax_h3.continuation_request import CONTINUE_FROM, CONTINUE_INTO
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.output_metadata import DiffusionPayloadValue

logger = init_logger(__name__)

_DEFAULT_STALL_TIMEOUT = 60.0
_DEFAULT_START_TIMEOUT = 10.0
_CONTROL_POLL_INTERVAL = 1.0
_MAX_START_MESSAGE_SIZE = 4 * 1024 * 1024
_MAX_CONTROL_MESSAGE_SIZE = 128 * 1024
_MAX_INTERACTION_QUEUE_SIZE = 64
_MAX_INTERACTION_HISTORY_SIZE = 4096
_MAX_CONTROL_RESPONSE_QUEUE_SIZE = 64
_MAX_PERF_SEND_WAIT_ENTRIES = 512
_PERF_EARLY_CLOSE_WAIT_TIMEOUT = 1.0
_STALL_ERROR_SEND_TIMEOUT = 1.0
_DONE_SEND_TIMEOUT = 1.0
_STALL_LOCK_WAIT_FALLBACK = 5.0
_STALL_MEDIA_SEND_GRACE_S = 2.0
_STALL_WATCHDOG_DRAIN_TIMEOUT = 1.5
_perf_counter = time.perf_counter


def _resolve_stall_lock_timeout(idle_timeout: float | None) -> float:
    if idle_timeout is not None and math.isfinite(idle_timeout) and idle_timeout > 0:
        return idle_timeout
    return _STALL_LOCK_WAIT_FALLBACK


def _summarize_perf_ms(
    values: list[float],
    *,
    total_count: int | None = None,
    total_sum: float | None = None,
    overall_max: float | None = None,
) -> dict[str, Any]:
    count = len(values) if total_count is None else total_count
    if count <= 0 or not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    ordered = sorted(values)
    n = len(ordered)

    def _pct(fraction: float) -> float:
        if n == 1:
            return ordered[0]
        pos = fraction * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        weight = pos - lo
        return ordered[lo] * (1.0 - weight) + ordered[hi] * weight

    mean_val = (sum(ordered) / n) if total_sum is None else (total_sum / count)
    max_val = ordered[-1] if overall_max is None else overall_max
    summary: dict[str, Any] = {
        "count": count,
        "mean": round(mean_val, 4),
        "p50": round(_pct(0.5), 4),
        "p95": round(_pct(0.95), 4),
        "max": round(max_val, 4),
    }
    if count > n:
        summary["truncated"] = True
        summary["partial_percentiles"] = True
        summary["percentiles_sample_count"] = n
    return summary


class _VideoStreamPerfState:
    """Opt-in per-session performance diagnostic collector for `/v1/realtime/video`."""

    __slots__ = (
        "prev_stage_durations",
        "pending_media_samples",
        "next_result_index",
        "trailer_queue_ms",
        "trailer_flush_ms",
        "send_wait_count",
        "send_wait_sum_ms",
        "send_wait_max_ms",
        "send_wait_retained_ms",
        "send_wait_entries",
        "cancelled_send_wait_ms",
    )

    def __init__(self) -> None:
        self.prev_stage_durations: dict[str, float] = {}
        self.pending_media_samples: list[dict[str, Any]] = []
        self.next_result_index: int = 0
        self.trailer_queue_ms: float | None = None
        self.trailer_flush_ms: float | None = None
        self.send_wait_count: int = 0
        self.send_wait_sum_ms: float = 0.0
        self.send_wait_max_ms: float = 0.0
        self.send_wait_retained_ms: list[float] = []
        self.send_wait_entries: list[dict[str, Any]] = []
        self.cancelled_send_wait_ms: float | None = None

    def compute_stage_deltas_ms(self, raw_stage_durations: Any) -> dict[str, float]:
        deltas: dict[str, float] = {}
        if not isinstance(raw_stage_durations, dict):
            return deltas
        for key, value in raw_stage_durations.items():
            if not isinstance(key, str) or key.endswith("_ms") or key.startswith("ar_stage_"):
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                continue
            current_s = float(value)
            prev_s = self.prev_stage_durations.get(key, 0.0)
            deltas[key] = round(max(0.0, current_s - prev_s) * 1000.0, 4)
            self.prev_stage_durations[key] = current_s
        return deltas

    def resolve_generation_chunk_index(self, result: OmniRequestOutput) -> int:
        seq_idx = self.next_result_index
        self.next_result_index += 1
        chunk_index = getattr(result, "chunk_index", None)
        if isinstance(chunk_index, int) and not isinstance(chunk_index, bool):
            return chunk_index
        multimodal_output = getattr(result, "multimodal_output", None)
        if isinstance(multimodal_output, dict):
            metadata = multimodal_output.get("metadata")
            if isinstance(metadata, dict):
                ar_diff = metadata.get("ar_diffusion")
                if isinstance(ar_diff, dict):
                    ar_idx = ar_diff.get("chunk_index")
                    if isinstance(ar_idx, int) and not isinstance(ar_idx, bool):
                        return ar_idx
                stream_meta = metadata.get("stream")
                if isinstance(stream_meta, dict):
                    stream_idx = stream_meta.get("generation_chunk_index")
                    if isinstance(stream_idx, int) and not isinstance(stream_idx, bool):
                        return stream_idx
        return seq_idx

    @staticmethod
    def extract_peak_memory_mb(result: OmniRequestOutput) -> float | None:
        raw = getattr(result, "peak_memory_mb", None)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw) and raw > 0.0:
            return float(raw)
        return None

    def attach_media_perf(
        self,
        result: OmniRequestOutput,
        encoded_chunks: list[tuple[bytes, dict[str, Any]]],
        encode_queue_ms: float,
        media_encode_ms: float,
    ) -> None:
        gen_chunk_idx = self.resolve_generation_chunk_index(result)
        stage_deltas_ms = self.compute_stage_deltas_ms(getattr(result, "stage_durations", None))
        peak_mem = self.extract_peak_memory_mb(result)

        sample: dict[str, Any] = {
            "generation_chunk_index": gen_chunk_idx,
            "stage_durations_ms": stage_deltas_ms,
            "stage_durations_inclusive": True,
            "encode_queue_ms": round(encode_queue_ms, 4),
            "media_encode_ms": round(media_encode_ms, 4),
            "peak_memory_mb": round(float(peak_mem), 4) if peak_mem is not None else None,
            "memory_scope": "request_peak_reserved_mib",
            "memory_rank": 0,
        }

        if not encoded_chunks:
            self.pending_media_samples.append(sample)
            return

        for packet_idx, (_chunk, metadata) in enumerate(encoded_chunks):
            if packet_idx == 0:
                perf_payload: dict[str, Any] = {
                    "schema_version": 1,
                    **sample,
                }
                if self.pending_media_samples:
                    perf_payload["pending_samples"] = list(self.pending_media_samples)
                    self.pending_media_samples.clear()
                metadata["perf"] = perf_payload
            else:
                metadata["perf"] = {
                    "schema_version": 1,
                    "generation_chunk_index": gen_chunk_idx,
                    "worker_metrics_emitted": False,
                }

    def build_trailer_perf(self) -> dict[str, Any]:
        perf: dict[str, Any] = {
            "schema_version": 1,
            "encode_queue_ms": round(self.trailer_queue_ms, 4) if self.trailer_queue_ms is not None else None,
            "trailer_flush_ms": round(self.trailer_flush_ms, 4) if self.trailer_flush_ms is not None else None,
        }
        if self.pending_media_samples:
            perf["pending_samples"] = list(self.pending_media_samples)
            self.pending_media_samples.clear()
        return perf

    def record_send_wait(self, transport_chunk_index: int, send_wait_ms: float) -> None:
        self.send_wait_count += 1
        self.send_wait_sum_ms += send_wait_ms
        if self.send_wait_count == 1 or send_wait_ms > self.send_wait_max_ms:
            self.send_wait_max_ms = send_wait_ms
        if len(self.send_wait_entries) < _MAX_PERF_SEND_WAIT_ENTRIES:
            self.send_wait_retained_ms.append(send_wait_ms)
            self.send_wait_entries.append(
                {
                    "transport_chunk_index": transport_chunk_index,
                    "send_wait_ms": round(send_wait_ms, 4),
                }
            )

    def build_done_perf(self, chunks_sent: int) -> dict[str, Any]:
        done_perf: dict[str, Any] = {
            "schema_version": 1,
            "chunks_sent": chunks_sent,
            "trailer_flush_ms": round(self.trailer_flush_ms, 4) if self.trailer_flush_ms is not None else None,
            "send_wait_ms": list(self.send_wait_entries),
            "send_wait_ms_truncated": self.send_wait_count > len(self.send_wait_entries),
            "send_wait_ms_summary": _summarize_perf_ms(
                self.send_wait_retained_ms,
                total_count=self.send_wait_count,
                total_sum=self.send_wait_sum_ms,
                overall_max=self.send_wait_max_ms,
            ),
        }
        if self.cancelled_send_wait_ms is not None:
            done_perf["cancelled_send_wait_ms"] = round(self.cancelled_send_wait_ms, 4)
        if self.pending_media_samples:
            done_perf["pending_samples"] = list(self.pending_media_samples)
        return done_perf

    def terminal_summary(self, chunks_sent: int | None = None) -> dict[str, Any]:
        return self.build_done_perf(self.send_wait_count if chunks_sent is None else chunks_sent)


class _SessionProgress:
    """Tracks last server-side progress for stall-timeout enforcement."""

    def __init__(self) -> None:
        self._last_at = time.monotonic()

    def touch(self) -> None:
        self._last_at = time.monotonic()

    def stalled_for(self, stall_timeout: float) -> bool:
        return time.monotonic() - self._last_at > stall_timeout


class _SessionAbort:
    """Aborts one session's engine request at most once, however many paths ask for it."""

    __slots__ = ("_handler", "_request_id", "_task")

    def __init__(self, handler: OmniStreamingVideoOutputHandler, request_id: str) -> None:
        self._handler = handler
        self._request_id = request_id
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._handler._abort_request(self._request_id))

    def start_if_failed(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled() and task.exception() is not None:
            self.start()

    async def run(self) -> None:
        self.start()
        await self.join()

    async def join(self) -> None:
        if self._task is not None:
            await asyncio.shield(self._task)


class OmniStreamingVideoOutputHandler:
    """Handles `/v1/realtime/video` sessions for generated video output."""

    def __init__(
        self,
        engine_client: AsyncOmni,
        model_name: str | None = None,
        stage_configs: list[Any] | None = None,
        stall_timeout: float = _DEFAULT_STALL_TIMEOUT,
        start_timeout: float = _DEFAULT_START_TIMEOUT,
        stall_media_send_grace_s: float = _STALL_MEDIA_SEND_GRACE_S,
        *,
        allowed_local_media_path: str = "",
        proxy_spec: ProxyStreamSpec | None = None,
    ) -> None:
        self._engine_client = engine_client
        self._model_name = model_name
        self._stage_configs = stage_configs
        self._stall_timeout = stall_timeout
        self._start_timeout = start_timeout
        self._stall_media_send_grace_s = stall_media_send_grace_s
        self._proxy_spec = proxy_spec
        self._local_media_root = Path(allowed_local_media_path).resolve() if allowed_local_media_path else None

    @staticmethod
    def _get_config_field(obj: Any, key: str) -> Any:
        if obj is None:
            return None
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    @classmethod
    def _get_config_bool(cls, obj: Any, key: str) -> bool | None:
        val = cls._get_config_field(obj, key)
        return val if isinstance(val, bool) else None

    def _is_video_stream_perf_enabled(self) -> bool:
        """Resolve once per session whether stage 0 enables diffusion pipeline profiling."""
        key = "enable_diffusion_pipeline_profiler"
        stage_configs = self._stage_configs or getattr(self._engine_client, "stage_configs", None)
        if isinstance(stage_configs, (list, tuple)) and stage_configs:
            stage0 = stage_configs[0]
            flag = self._get_config_bool(stage0, key)
            if flag is not None:
                return flag
            for attr in ("diffusion_config", "engine_args", "od_config", "model_config"):
                nested = self._get_config_field(stage0, attr)
                flag = self._get_config_bool(nested, key)
                if flag is not None:
                    return flag
                if attr == "engine_args" and nested is not None:
                    for sub_attr in ("model_config", "engine_extras"):
                        flag = self._get_config_bool(self._get_config_field(nested, sub_attr), key)
                        if flag is not None:
                            return flag

        get_od_config = getattr(self._engine_client, "get_diffusion_od_config", None)
        if callable(get_od_config):
            try:
                od_config = get_od_config()
            except Exception:
                od_config = None
            flag = self._get_config_bool(od_config, key)
            if flag is not None:
                return flag
            flag = self._get_config_bool(self._get_config_field(od_config, "model_config"), key)
            if flag is not None:
                return flag

        for attr in ("od_config", "omni_config", "model_config"):
            cfg = getattr(self._engine_client, attr, None)
            flag = self._get_config_bool(cfg, key)
            if flag is not None:
                return flag
            if attr == "od_config":
                flag = self._get_config_bool(self._get_config_field(cfg, "model_config"), key)
                if flag is not None:
                    return flag

        return False

    async def warmup(self, request_path: str, *, timeout: float = 180.0) -> None:
        """Drain a configured generation and its encoder before HTTP admission.

        The file uses the session.start schema, with an explicit finite frame
        count and no playback pacing: this internal consumer has no player.
        Model-specific inputs and dimensions belong in the request, not here.
        """
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("video output warmup timeout must be finite and positive")
        raw = await asyncio.to_thread(Path(request_path).read_text, encoding="utf-8")
        message = json.loads(raw)
        if not isinstance(message, dict) or message.get("type", "session.start") != "session.start":
            raise ValueError("video output warmup must be a session.start JSON object")
        output_format = self._coerce_output_format(message.get("format", "m4s"))
        request = VideoGenerationRequest(**self._coerce_request_data(message))
        if request.resolve_video_params().num_frames is None:
            raise ValueError("video output warmup requires an explicit num_frames")
        if request.streaming_buffer_seconds is not None:
            raise ValueError("video output warmup does not support playback pacing")
        if request.model is not None and self._model_name is not None and request.model != self._model_name:
            raise ValueError("video output warmup model does not match the served model")

        request_id = f"video_warmup-{uuid.uuid4().hex}"
        started = time.monotonic()
        complete = False

        async def drain() -> None:
            frames = 0
            byte_count = 0
            async with aclosing(
                self._stream_video_bytes(request, request_id, output_format, _SessionProgress())
            ) as stream:
                async for chunk, metadata in stream:
                    frames += metadata["num_frames"]
                    byte_count += len(chunk)
            if frames == 0 or byte_count == 0:
                raise RuntimeError("video output warmup completed without encoded video")

        logger.info("Running streaming video startup warmup from %s", request_path)
        try:
            await asyncio.wait_for(drain(), timeout=timeout)
            complete = True
        finally:
            if not complete:
                with anyio.CancelScope(shield=True):
                    await self._abort_request(request_id)
        logger.info("Streaming video startup warmup completed in %.2f seconds", time.monotonic() - started)

    async def handle_session(self, websocket: WebSocket) -> None:
        transport = WebSocketTransport(websocket)
        if "vllm.video.timeline.v1" in getattr(websocket, "scope", {}).get("subprotocols", ()):
            await websocket.accept(subprotocol="vllm.video.timeline.v1")
            try:
                start = await self._receive_start(transport)
                if start is not None:
                    await self._handle_timeline(websocket, start[0])
            except WebSocketDisconnect:
                logger.debug("Timeline video client disconnected")
            except Exception as exc:
                logger.warning("Timeline video session ended: %s", exc)
                await self._send_error(transport, str(exc))
            finally:
                if websocket.client_state == websocket.application_state == WebSocketState.CONNECTED:
                    with suppress(asyncio.TimeoutError, WebSocketDisconnect):
                        await asyncio.wait_for(websocket.close(), timeout=self._stall_timeout)
            return
        await websocket.accept()

        request_id: str | None = None
        stop_event = asyncio.Event()
        stall_triggered = asyncio.Event()
        terminal_sent = asyncio.Event()
        terminal_delivered = asyncio.Event()
        send_lock = asyncio.Lock()
        control_task: asyncio.Task[None] | None = None
        interaction_delivery_task: asyncio.Task[None] | None = None
        response_task: asyncio.Task[None] | None = None
        session_abort: _SessionAbort | None = None
        response_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=_MAX_CONTROL_RESPONSE_QUEUE_SIZE)
        interaction_queue: asyncio.Queue[OmniInteractionPrompt] = asyncio.Queue(maxsize=_MAX_INTERACTION_QUEUE_SIZE)
        stopped = False
        disconnected = False
        cancelled = False
        chunks_sent = 0
        generation_done = False
        interaction_event_ids: set[str] = set()
        request: VideoGenerationRequest | None = None
        # Single-slot stamp shared with the control loop: when session.stop was
        # received, so session.done can report the cancellation response latency.
        stop_received_at: list[float] = []
        perf_state = _VideoStreamPerfState() if self._is_video_stream_perf_enabled() else None

        try:
            start = await self._receive_start(transport)
            if start is None:
                return
            request, output_format = start
            pacing = request.streaming_pacing
            proxy = None
            if self._proxy_spec is not None:
                try:
                    proxy = ProxyIngress(self._proxy_spec.for_session(request.extra_params))
                except ValueError as exc:
                    await self._send_error(transport, str(exc))
                    return
                video_params = request.resolve_video_params()
                start_error = proxy.validate_start(
                    num_frames=video_params.num_frames,
                    fps=video_params.fps,
                    streaming_buffer_seconds=request.streaming_buffer_seconds,
                )
                if start_error is not None:
                    await self._send_error(transport, start_error)
                    return
            # Unpaced sessions keep the pre-backpressure unbounded sends.
            idle_timeout = pacing.idle_timeout_s if pacing is not None and pacing.enabled else None
            if request.streaming_buffer_seconds is not None:
                validate_pacing = getattr(self._engine_client, "validate_streaming_playback_request", None)
                if callable(validate_pacing):
                    try:
                        validate_pacing()
                    except ValueError as exc:
                        await self._send_error(transport, str(exc))
                        return

            request_id = f"video_stream-{uuid.uuid4().hex}"
            session_abort = _SessionAbort(self, request_id)
            progress = _SessionProgress()
            await asyncio.wait_for(
                self._send_json(
                    transport,
                    {
                        "type": "video.start",
                        "request_id": request_id,
                        "format": output_format,
                        "config": self._public_start_config(request),
                        **({"proxy": proxy.start_metadata()} if proxy is not None else {}),
                    },
                    send_lock,
                ),
                timeout=idle_timeout,
            )
            progress.touch()

            response_task = asyncio.create_task(
                self._control_response_loop(
                    transport,
                    response_queue,
                    send_lock,
                    stop_event,
                    request_id,
                    idle_timeout,
                    terminal_sent=terminal_sent,
                )
            )
            response_task.add_done_callback(session_abort.start_if_failed)
            interaction_delivery_task = asyncio.create_task(
                self._interaction_delivery_loop(
                    interaction_queue,
                    response_queue=response_queue,
                    stop_event=stop_event,
                    websocket=transport,
                    request_id=request_id,
                    send_lock=send_lock,
                    progress=progress,
                    interaction_event_ids=interaction_event_ids,
                    track_playback=request.streaming_buffer_seconds is not None,
                    session_abort=session_abort,
                    proxy=proxy,
                )
            )
            control_task = asyncio.create_task(
                self._control_loop(
                    transport,
                    request_id,
                    stop_event,
                    send_lock,
                    progress,
                    interaction_event_ids,
                    interaction_queue,
                    request.streaming_buffer_seconds is not None,
                    stop_received_at=stop_received_at,
                    response_queue=response_queue,
                    perf_state=perf_state,
                    idle_timeout=idle_timeout,
                    stall_triggered=stall_triggered,
                    terminal_sent=terminal_sent,
                    terminal_delivered=terminal_delivered,
                    session_abort=session_abort,
                    proxy=proxy,
                )
            )
            if proxy is not None:
                await proxy.wait_for_bootstrap(stop_event, self._stall_timeout)
            stream = self._stream_video_bytes(
                request,
                request_id,
                output_format,
                progress,
                perf_state=perf_state,
                stop_event=stop_event,
                proxy=proxy,
            )
            async with aclosing(stream) as chunks:
                async for chunk, metadata in chunks:
                    if stop_event.is_set() or stall_triggered.is_set():
                        stopped = True
                        break

                    chunk_sent = False
                    send_started_at = _perf_counter() if perf_state is not None else 0.0

                    async def send_chunk() -> None:
                        nonlocal chunk_sent, chunks_sent
                        async with self._hold_send_lock_unless(
                            send_lock, stop_event, stall_triggered, terminal_sent
                        ) as acquired:
                            if not acquired:
                                return
                            metadata["transport_chunk_index"] = chunks_sent
                            try:
                                await transport.send_json(metadata)
                                await transport.send_bytes(chunk)
                            except asyncio.CancelledError:
                                if perf_state is not None:
                                    perf_state.cancelled_send_wait_ms = max(
                                        0.0, (_perf_counter() - send_started_at) * 1000.0
                                    )
                                raise
                            chunk_sent = True
                            if perf_state is not None:
                                perf_state.record_send_wait(
                                    chunks_sent,
                                    max(0.0, (_perf_counter() - send_started_at) * 1000.0),
                                )
                            chunks_sent += 1

                    await self._await_stall_aware_send(
                        send_chunk(),
                        stall_triggered=stall_triggered,
                        stop_event=stop_event,
                        idle_timeout=idle_timeout,
                        post_stall_grace_s=self._stall_media_send_grace_s,
                    )
                    if not chunk_sent:
                        stopped = True
                        break
                    if stop_event.is_set() or stall_triggered.is_set():
                        stopped = True
                        break
                    progress.touch()
                    if proxy is not None and "source_frames_consumed" in metadata:
                        if proxy.sequence.consume(metadata["source_frames_consumed"]):
                            response_queue.put_nowait(proxy.credit_message())

            if not stop_event.is_set() and not stall_triggered.is_set():

                async def drain_controls() -> None:
                    await interaction_queue.join()
                    await response_queue.join()

                drain_task = asyncio.create_task(drain_controls())
                stop_task = asyncio.create_task(stop_event.wait())
                stall_task = asyncio.create_task(stall_triggered.wait())
                try:
                    done, _ = await asyncio.wait(
                        {drain_task, stop_task, stall_task},
                        timeout=idle_timeout,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not done:
                        raise asyncio.TimeoutError("Timed out draining streaming controls")
                    if drain_task in done:
                        await drain_task
                finally:
                    drain_task.cancel()
                    stop_task.cancel()
                    stall_task.cancel()
                    await asyncio.gather(drain_task, stop_task, stall_task, return_exceptions=True)
            if stall_triggered.is_set():
                return
            done_payload: dict[str, Any] = {
                "type": "session.done",
                "request_id": request_id,
                "chunks": chunks_sent,
                "stopped": stopped or stop_event.is_set(),
                **({"stop_latency_s": time.monotonic() - stop_received_at[0]} if stop_received_at else {}),
            }
            if perf_state is not None:
                done_payload["perf"] = perf_state.build_done_perf(chunks_sent)

            async def send_done() -> None:
                nonlocal generation_done
                async with self._hold_send_lock_unless(send_lock, stall_triggered, terminal_sent) as acquired:
                    if not acquired:
                        return
                    generation_done = True
                    terminal_sent.set()
                    await transport.send_json(done_payload)
                    terminal_delivered.set()

            if idle_timeout is None:
                done_timeout = _DONE_SEND_TIMEOUT
            elif stop_event.is_set():
                done_timeout = min(idle_timeout, _DONE_SEND_TIMEOUT)
            else:
                done_timeout = idle_timeout
            try:
                await self._await_stall_aware_send(
                    send_done(),
                    stall_triggered=stall_triggered,
                    idle_timeout=done_timeout,
                    post_stall_grace_s=0.0,
                )
            except asyncio.TimeoutError:
                if stall_triggered.is_set():
                    return
                if stop_event.is_set():
                    logger.debug("Timed out sending stopped session.done")
                    return
                raise
        except asyncio.CancelledError:
            cancelled = True
            raise
        except WebSocketDisconnect:
            disconnected = True
            logger.info("Streaming video output: client disconnected")
        except Exception as e:
            if stall_triggered.is_set():
                return
            if stop_event.is_set():
                try:
                    stopped_done_payload: dict[str, Any] = {
                        "type": "session.done",
                        "request_id": request_id,
                        "chunks": chunks_sent,
                        "stopped": True,
                        **({"stop_latency_s": time.monotonic() - stop_received_at[0]} if stop_received_at else {}),
                    }
                    if perf_state is not None:
                        stopped_done_payload["perf"] = perf_state.build_done_perf(chunks_sent)

                    async def send_stopped_done() -> None:
                        async with send_lock:
                            if stall_triggered.is_set() or terminal_sent.is_set():
                                return
                            terminal_sent.set()
                            await transport.send_json(stopped_done_payload)
                            terminal_delivered.set()

                    await asyncio.wait_for(send_stopped_done(), timeout=1.0)
                except Exception:
                    logger.debug("Failed to send stopped session.done", exc_info=True)
                return
            err_msg = str(e)
            logger.exception("Streaming video output session error: %s", err_msg)

            async def send_session_error() -> None:
                async with send_lock:
                    if stall_triggered.is_set() or terminal_sent.is_set():
                        return
                    terminal_sent.set()
                    await self._send_error(
                        transport,
                        err_msg,
                        perf=perf_state.build_done_perf(chunks_sent) if perf_state is not None else None,
                    )
                    terminal_delivered.set()

            try:
                await asyncio.wait_for(send_session_error(), timeout=1.0)
            except Exception:
                pass
        finally:
            # ASGI disconnect cancellation can arrive after session.done, while
            # we await a child. Finish reaping every task and aborting unfinished
            # generation before leaving the session's cancellation scope.
            with anyio.CancelScope(shield=True):
                stop_event.set()
                should_drain_stall_watchdog = stall_triggered.is_set() and not disconnected and not cancelled
                if control_task is not None and not should_drain_stall_watchdog:
                    control_task.cancel()
                if interaction_delivery_task is not None and request_id is not None:
                    interaction_delivery_task.cancel()
                    await asyncio.gather(interaction_delivery_task, return_exceptions=True)
                    await self._release_queued_interactions(
                        interaction_queue,
                        request_id=request_id,
                        track_playback=request is not None and request.streaming_buffer_seconds is not None,
                        interaction_event_ids=interaction_event_ids,
                    )
                if response_task is not None:
                    response_task.cancel()
                    await asyncio.gather(response_task, return_exceptions=True)
                if control_task is not None:
                    if should_drain_stall_watchdog:
                        # response_task has already been cancelled and reaped, freeing
                        # send_lock if a blocked control writer (e.g. session.pong) held
                        # it. Give the stall watchdog a bounded window to finish sending
                        # the terminal stall error before cancelling it.
                        _, pending = await asyncio.wait(
                            {control_task},
                            timeout=_STALL_WATCHDOG_DRAIN_TIMEOUT,
                        )
                        if pending:
                            control_task.cancel()
                    await asyncio.gather(control_task, return_exceptions=True)
                if should_drain_stall_watchdog and not terminal_sent.is_set():
                    await self._send_stall_error(
                        transport,
                        send_lock=send_lock,
                        terminal_sent=terminal_sent,
                        perf_state=perf_state,
                        lock_timeout=_STALL_ERROR_SEND_TIMEOUT,
                        send_timeout=_STALL_ERROR_SEND_TIMEOUT,
                    )
                if session_abort is not None:
                    if not generation_done:
                        session_abort.start()
                    await session_abort.join()

    async def _handle_timeline(self, websocket: WebSocket, request: VideoGenerationRequest) -> None:
        from vllm_omni.diffusion.models.hy_nomas.processing_hy_nomas import normalize_request
        from vllm_omni.entrypoints.openai.video.generation.timeline import (
            TimelineSession,
            timeline_stage,
        )
        from vllm_omni.experimental.ar_diffusion.consumer import ARDiffusionOmniTickConsumer
        from vllm_omni.experimental.ar_diffusion.session import ARDiffusionSession, ARDiffusionWorkerLifecycle

        if request.streaming_buffer_seconds is not None:
            raise ValueError("Timeline sessions are paced by session.next and do not accept playback pacing.")
        stages = list(self._stage_configs or self._engine_client.stage_configs)
        stage_id, ar = timeline_stage(stages)
        if "|||" in request.prompt:
            raise ValueError("Each timeline segment accepts one Hy-Nomas prompt.")
        prompt, params, vp = await self._build_prompt_and_sampling_params(request)
        if params.extra_args.keys() & {"session_id", "reset", "close_session", "ar_diffusion_tick"}:
            raise ValueError("Timeline lifecycle fields are owned by the WebSocket session.")
        if "video_codec_options" in params.extra_args:
            raise ValueError("Timeline sessions require the fixed H.264 codec profile.")
        codec_options = {"preset": "ultrafast", "tune": "zerolatency"}
        if vp.num_frames is None and params.num_frames in (None, 1) and "duration" not in params.extra_args:
            params.num_frames = 4 * (ar.chunk_latent_frames - 1) + 1
        normalized = normalize_request(prompt, params)
        params.seed = normalized.seed
        if normalized.width > ar.width or normalized.height > ar.height:
            raise ValueError("Timeline resolution exceeds the deployed ar_width/ar_height.")
        if (normalized.num_frames - 1) // 4 + 1 > ar.max_chunk_latent_frames:
            raise ValueError("Each timeline segment must fit one Hy-Nomas tick.")
        fps = vp.fps or params.resolved_frame_rate or 24
        if fps != 24:
            raise ValueError("Hy-Nomas timeline sessions require 24 fps.")
        consumer = ARDiffusionOmniTickConsumer(
            self._engine_client,
            prompt_provider=lambda tick: prompt,
            sampling_params_list=build_stage_sampling_params_list(
                stages,
                get_default_sampling_params_list(self._engine_client),
                diffusion_params=params,
                replace_diffusion_params=True,
            ),
            diffusion_stage_id=stage_id,
            output_modalities=["video"],
        )
        session = ARDiffusionSession(
            f"video_timeline-{uuid.uuid4().hex}",
            tick_consumer=consumer,
            lifecycle=ARDiffusionWorkerLifecycle(
                self._engine_client, stage_ids=[stage_id], timeout=self._stall_timeout
            ),
            max_pending_events=1,
        )

        def encode_segment(result: OmniRequestOutput) -> tuple[int, int, bytes]:
            videos = self._extract_video_outputs(result)
            if len(videos) != 1:
                raise ValueError("A Hy-Nomas timeline tick must return one video.")
            start = self._extract_stream_metadata(result).get("frame_start")
            if type(start) is not int or start < 0:
                raise ValueError("Missing stable frame_start from the Hy-Nomas worker.")
            frames = self._num_video_frames(videos[0])
            encoder = create_streaming_video_encoder(output_format="m4s", fps=fps, video_codec_options=codec_options)
            try:
                media = encoder.encode(videos[0])
            finally:
                trailer = encoder.close()
            data = media + trailer
            if bool(data) != bool(frames):
                raise ValueError("Timeline encoder produced an incomplete segment.")
            return start, frames, data

        try:
            timeline = TimelineSession(
                websocket,
                session,
                encode_segment,
                max_command_size=_MAX_CONTROL_MESSAGE_SIZE,
                timeout=self._stall_timeout,
            )
            await timeline.run(request.model_dump(exclude_none=True))
        finally:
            with anyio.CancelScope(shield=True):
                await session.close()
        await timeline.send("session.done", chunks=session.chunk_index, num_frames=timeline.frame_end, stopped=True)

    async def _receive_start(
        self, websocket: WebSocketTransport
    ) -> tuple[VideoGenerationRequest, StreamingVideoFormat] | None:
        raw = await receive_text_with_timeout(websocket, self._start_timeout)
        if raw is None:
            await self._send_error(websocket, "Timeout waiting for session.start")
            return None

        if len(raw) > _MAX_START_MESSAGE_SIZE:
            await self._send_error(websocket, "session.start message too large")
            return None

        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            await self._send_error(websocket, "Invalid JSON in session.start")
            return None

        if not isinstance(msg, dict):
            await self._send_error(websocket, "session.start must be a JSON object")
            return None

        if msg.get("type") != "session.start":
            await self._send_error(websocket, f"Expected session.start, got: {msg.get('type')}")
            return None

        try:
            output_format = self._coerce_output_format(msg.pop("format", "m4s"))
        except ValueError as e:
            await self._send_error(websocket, str(e))
            return None

        request_data = self._coerce_request_data(msg)
        try:
            request = VideoGenerationRequest(**request_data)
            self._validate_local_media(request.extra_params)
        except ValueError as e:
            await self._send_error(websocket, f"Invalid session.start: {e}")
            return None

        configured_model = self._model_name
        if request.model is not None and configured_model is not None and request.model != configured_model:
            await self._send_error(
                websocket,
                f"Model mismatch: request specifies '{request.model}' but server is running '{configured_model}'.",
            )
            return None

        # Reject invalid references before acknowledging the session with video.start.
        try:
            self._validate_reference_limits(request)
        except HTTPException as exc:
            await self._send_error(websocket, exc.detail, code=exc.status_code)
            return None
        return request, output_format

    @staticmethod
    def _public_start_config(request: VideoGenerationRequest) -> dict[str, Any]:
        config = request.model_dump(exclude_none=True)
        extra_params = config.get("extra_params")
        if isinstance(extra_params, dict) and "audio_base64" in extra_params:
            extra_params = {key: value for key, value in extra_params.items() if key != "audio_base64"}
            if extra_params:
                config["extra_params"] = extra_params
            else:
                config.pop("extra_params", None)
        return config

    def _validate_local_media(self, extra_params: dict[str, Any] | None) -> None:
        if not extra_params:
            return
        for field in ("image_path", "audio_path", "video_path"):
            if value := extra_params.get(field):
                extra_params[field] = self._resolve_local_media_path(value)
        if references := extra_params.get("reference_image_paths"):
            if not isinstance(references, list):
                raise ValueError("reference_image_paths must be a list of local media paths.")
            extra_params["reference_image_paths"] = [self._resolve_local_media_path(path) for path in references]

    def _resolve_local_media_path(self, value: object) -> str:
        root = self._local_media_root
        if root is None:
            raise ValueError("Server-local media requires --allowed-local-media-path.")
        if not root.is_dir():
            raise ValueError("--allowed-local-media-path must point to a directory.")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Local media paths must be non-empty strings.")
        try:
            path = Path(value).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError("Invalid local media path.") from exc
        if root not in path.parents:
            raise ValueError("Local media path is outside --allowed-local-media-path.")
        return str(path)

    @staticmethod
    def _coerce_request_data(msg: dict[str, Any]) -> dict[str, Any]:
        request_data = {k: v for k, v in msg.items() if k not in {"type", "format", "sampling_params"}}
        sampling_params = msg.get("sampling_params")
        if isinstance(sampling_params, dict):
            extra_params = dict(request_data.get("extra_params") or {})
            for key, value in sampling_params.items():
                if key in VideoGenerationRequest.model_fields and key not in request_data:
                    request_data[key] = value
                else:
                    extra_params[key] = value
            if extra_params:
                request_data["extra_params"] = extra_params
        return request_data

    @staticmethod
    def _coerce_output_format(raw_format: Any) -> StreamingVideoFormat:
        if raw_format == "m4s":
            return cast(StreamingVideoFormat, raw_format)
        raise ValueError("Invalid session.start format: expected 'm4s'.")

    async def _control_response_loop(
        self,
        websocket: WebSocketTransport,
        response_queue: asyncio.Queue[dict[str, Any]],
        send_lock: asyncio.Lock,
        stop_event: asyncio.Event,
        request_id: str,
        timeout: float | None,
        *,
        terminal_sent: asyncio.Event | None = None,
    ) -> None:
        try:
            while True:
                payload = await response_queue.get()
                try:

                    async def _send() -> None:
                        async with send_lock:
                            if terminal_sent is not None and terminal_sent.is_set():
                                return
                            await websocket.send_json(payload)

                    await asyncio.wait_for(_send(), timeout=timeout)
                finally:
                    response_queue.task_done()
        except Exception:
            stop_event.set()
            raise

    @staticmethod
    async def _await_stall_aware_send(
        send_coro: Coroutine[Any, Any, None],
        *,
        stall_triggered: asyncio.Event,
        idle_timeout: float | None,
        post_stall_grace_s: float,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        """Await a websocket send while racing against stall, stop and idle_timeout.

        If stall_triggered or the optional stop_event fires while the send is still in
        flight, give it a bounded grace window (capped by any remaining idle_timeout)
        so recoverable slow sends can complete and record perf diagnostics before
        teardown, while permanently wedged sends are cancelled and reaped so send_lock
        is released.
        """
        send_deadline = (time.monotonic() + idle_timeout) if idle_timeout is not None else None
        send_task = asyncio.create_task(send_coro)
        interrupt_tasks = [asyncio.create_task(stall_triggered.wait())]
        if stop_event is not None:
            interrupt_tasks.append(asyncio.create_task(stop_event.wait()))
        try:
            done, _ = await asyncio.wait(
                {send_task, *interrupt_tasks},
                timeout=idle_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if send_task in done:
                send_task.result()
                return
            if not done:
                send_task.cancel()
                await asyncio.gather(send_task, return_exceptions=True)
                raise asyncio.TimeoutError("Timed out sending streaming video frame")

            grace_timeout = max(0.0, post_stall_grace_s)
            if send_deadline is not None:
                grace_timeout = min(grace_timeout, max(0.0, send_deadline - time.monotonic()))
            if grace_timeout > 0.0:
                _, pending = await asyncio.wait({send_task}, timeout=grace_timeout)
            else:
                pending = {send_task}
            if not pending:
                send_task.result()
                return
            send_task.cancel()
            result = (await asyncio.gather(send_task, return_exceptions=True))[0]
            if isinstance(result, WebSocketDisconnect):
                raise result
        finally:
            for interrupt_task in interrupt_tasks:
                interrupt_task.cancel()
            if not send_task.done():
                send_task.cancel()
            await asyncio.gather(send_task, *interrupt_tasks, return_exceptions=True)

    @staticmethod
    async def _acquire_send_lock_unless(
        send_lock: asyncio.Lock,
        *abort_events: asyncio.Event,
    ) -> bool:
        """Acquire send_lock unless any abort event is or becomes set first.

        Performs no awaits after acquiring ``send_lock`` so cancellation cannot
        interrupt return before the caller's ``try/finally`` releases the lock.
        """
        if any(ev.is_set() for ev in abort_events):
            return False
        if not abort_events:
            await send_lock.acquire()
            return True

        acquire_task = asyncio.create_task(send_lock.acquire())
        wait_tasks = [asyncio.create_task(ev.wait()) for ev in abort_events]

        def _release_if_acquired(task: asyncio.Task[bool]) -> None:
            if not task.cancelled() and task.exception() is None and task.result() is True:
                send_lock.release()

        def _cancel_waiters() -> None:
            for task in wait_tasks:
                if not task.done():
                    task.cancel()

        def _cleanup_acquire() -> None:
            if acquire_task.done():
                _release_if_acquired(acquire_task)
            else:
                acquire_task.cancel()
                acquire_task.add_done_callback(_release_if_acquired)

        try:
            done, _ = await asyncio.wait(
                {acquire_task, *wait_tasks},
                return_when=asyncio.FIRST_COMPLETED,
            )
        except BaseException:
            _cancel_waiters()
            _cleanup_acquire()
            raise

        # Synchronous from here to return (zero awaits) so CancelledError cannot
        # split lock acquisition from the caller's release block.
        _cancel_waiters()

        if acquire_task in done:
            acquired = acquire_task.result() is True
            if not acquired:
                return False
            if any(ev.is_set() for ev in abort_events):
                send_lock.release()
                return False
            return True

        _cleanup_acquire()
        return False

    @staticmethod
    @asynccontextmanager
    async def _hold_send_lock_unless(
        send_lock: asyncio.Lock,
        *abort_events: asyncio.Event,
    ) -> AsyncGenerator[bool, None]:
        """Context manager owning ``send_lock`` acquired via ``_acquire_send_lock_unless``."""
        acquired = await OmniStreamingVideoOutputHandler._acquire_send_lock_unless(
            send_lock,
            *abort_events,
        )
        try:
            yield acquired
        finally:
            if acquired:
                send_lock.release()

    @staticmethod
    async def _send_stall_error(
        websocket: WebSocketTransport,
        *,
        send_lock: asyncio.Lock,
        terminal_sent: asyncio.Event,
        perf_state: _VideoStreamPerfState | None,
        lock_timeout: float | None = None,
        send_timeout: float = _STALL_ERROR_SEND_TIMEOUT,
    ) -> bool:
        effective_lock_timeout = _resolve_stall_lock_timeout(lock_timeout)
        try:
            await asyncio.wait_for(send_lock.acquire(), timeout=effective_lock_timeout)
        except Exception:
            return not terminal_sent.is_set()

        try:
            if terminal_sent.is_set():
                return False
            payload: dict[str, Any] = {
                "type": "error",
                "message": "Stall timeout: no generation progress",
            }
            if perf_state is not None:
                payload["perf"] = perf_state.terminal_summary()
            terminal_sent.set()
            await asyncio.wait_for(websocket.send_json(payload), timeout=send_timeout)
            return True
        except Exception:
            return not terminal_sent.is_set()
        finally:
            send_lock.release()

    @staticmethod
    async def _send_json(
        websocket: WebSocketTransport, payload: dict[str, Any], send_lock: asyncio.Lock | None
    ) -> None:
        if send_lock is None:
            await websocket.send_json(payload)
        else:
            async with send_lock:
                await websocket.send_json(payload)

    async def _control_loop(
        self,
        websocket: WebSocketTransport,
        request_id: str,
        stop_event: asyncio.Event,
        send_lock: asyncio.Lock,
        progress: _SessionProgress,
        interaction_event_ids: set[str],
        interaction_queue: asyncio.Queue[OmniInteractionPrompt],
        track_playback: bool = False,
        *,
        stop_received_at: list[float],
        response_queue: asyncio.Queue[dict[str, Any]],
        session_abort: _SessionAbort,
        perf_state: _VideoStreamPerfState | None = None,
        idle_timeout: float | None = None,
        stall_triggered: asyncio.Event | None = None,
        terminal_sent: asyncio.Event | None = None,
        terminal_delivered: asyncio.Event | None = None,
        proxy: ProxyIngress | None = None,
    ) -> None:
        stall_triggered = stall_triggered or asyncio.Event()
        terminal_sent = terminal_sent or asyncio.Event()
        terminal_delivered = terminal_delivered or asyncio.Event()
        try:
            while not stop_event.is_set():
                if progress.stalled_for(self._stall_timeout):
                    if terminal_delivered.is_set():
                        return
                    stall_triggered.set()
                    stop_event.set()
                    send_task = asyncio.create_task(
                        self._send_stall_error(
                            websocket,
                            send_lock=send_lock,
                            terminal_sent=terminal_sent,
                            perf_state=perf_state,
                            lock_timeout=_resolve_stall_lock_timeout(idle_timeout),
                        )
                    )
                    session_abort.start()
                    try:
                        await send_task
                    finally:
                        if not send_task.done():
                            send_task.cancel()
                            await asyncio.gather(send_task, return_exceptions=True)
                    return

                poll_timeout = min(_CONTROL_POLL_INTERVAL, self._stall_timeout)
                try:
                    raw = await receive_text_with_timeout(websocket, poll_timeout)
                except (WebSocketDisconnect, KeyError) as exc:
                    if isinstance(exc, KeyError):
                        await self._send_error(websocket, "Expected a JSON control message", send_lock=send_lock)
                    stop_event.set()
                    await session_abort.run()
                    return

                if raw is None:
                    continue

                if len(raw) > _MAX_CONTROL_MESSAGE_SIZE:
                    await self._send_error(
                        websocket, "control message too large", send_lock=send_lock, response_queue=response_queue
                    )
                    continue

                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    await self._send_error(
                        websocket, "Invalid JSON message", send_lock=send_lock, response_queue=response_queue
                    )
                    continue

                if not isinstance(msg, dict):
                    await self._send_error(
                        websocket,
                        "WebSocket messages must be JSON objects",
                        send_lock=send_lock,
                        response_queue=response_queue,
                    )
                    continue

                msg_type = msg.get("type")
                if msg_type == "session.stop":
                    if not stop_received_at:
                        stop_received_at.append(time.monotonic())
                    stop_event.set()
                    await session_abort.run()
                    return
                if msg_type == "session.ping":
                    progress.touch()
                    response_queue.put_nowait({"type": "session.pong"})
                    continue
                if msg_type == "session.proxy.append" and proxy is not None:
                    try:
                        rgb = await asyncio.wait_for(websocket.receive_bytes(), timeout=self._start_timeout)
                        packet = proxy.receive(msg, rgb)
                    except (ValueError, OverflowError) as exc:
                        await self._send_error(websocket, str(exc), send_lock=send_lock, response_queue=response_queue)
                        continue
                    except (asyncio.TimeoutError, WebSocketDisconnect, KeyError):
                        stop_event.set()
                        await session_abort.run()
                        return
                    if packet is not None:
                        interaction_queue.put_nowait(proxy.interaction_prompt(packet))
                    response_queue.put_nowait(proxy.credit_message())
                    progress.touch()
                    continue
                if proxy is not None and msg_type in ("session.interaction", "session.playback"):
                    await self._send_error(
                        websocket,
                        "Proxy sessions accept structural video controls",
                        send_lock=send_lock,
                        response_queue=response_queue,
                    )
                    continue
                if msg_type == "session.playback":
                    position = msg.get("position_seconds")
                    try:
                        if (
                            isinstance(position, bool)
                            or not isinstance(position, (int, float))
                            or not math.isfinite(position)
                            or position < 0
                        ):
                            raise ValueError
                    except (ValueError, OverflowError):
                        await self._send_error(
                            websocket,
                            "position_seconds must be finite and non-negative",
                            send_lock=send_lock,
                            response_queue=response_queue,
                        )
                        continue
                    try:
                        await self._engine_client.update_streaming_playback(request_id, position)
                    except Exception:
                        logger.exception("Failed to update streaming playback for %s", request_id)
                        await self._send_error(
                            websocket, "Failed to update playback", send_lock=send_lock, response_queue=response_queue
                        )
                        stop_event.set()
                        await session_abort.run()
                        return
                    progress.touch()
                    continue
                if msg_type == "session.interaction":
                    await self._handle_interaction(
                        websocket,
                        msg,
                        request_id=request_id,
                        send_lock=send_lock,
                        response_queue=response_queue,
                        interaction_event_ids=interaction_event_ids,
                        interaction_queue=interaction_queue,
                        stop_event=stop_event,
                        progress=progress,
                        track_playback=track_playback,
                        session_abort=session_abort,
                    )
                    continue
                await self._send_error(
                    websocket, f"Unknown message type: {msg_type}", send_lock=send_lock, response_queue=response_queue
                )

        except asyncio.QueueFull:
            if not stop_event.is_set():
                stop_event.set()
                await session_abort.run()
            await self._send_error(
                websocket, "control response queue is full", code="control_queue_full", send_lock=send_lock
            )

    async def _interaction_delivery_loop(
        self,
        interaction_queue: asyncio.Queue[OmniInteractionPrompt],
        *,
        websocket: WebSocketTransport,
        response_queue: asyncio.Queue[dict[str, Any]],
        stop_event: asyncio.Event,
        request_id: str,
        send_lock: asyncio.Lock,
        progress: _SessionProgress,
        interaction_event_ids: set[str],
        track_playback: bool,
        session_abort: _SessionAbort,
        proxy: ProxyIngress | None = None,
    ) -> None:
        """Deliver accepted interactions in ingress order without blocking the reader."""

        async def on_rejected(event_id: str, reason: str) -> None:
            # A rejection that arrives after the queued ack is reported as a
            # correlated error; the generation keeps streaming.
            logger.info("Interaction %s rejected for request %s: %s", event_id, request_id, reason)
            interaction_event_ids.discard(event_id)
            await self._send_error(
                websocket,
                "Failed to apply interaction",
                code="interaction_failed",
                request_id=request_id,
                event_id=event_id,
                send_lock=send_lock,
                response_queue=response_queue,
            )
            if proxy is not None:
                stop_event.set()
                await session_abort.run()

        try:
            while True:
                interaction = await interaction_queue.get()
                try:
                    try:
                        if proxy is not None:
                            await proxy.engine_ready.wait()
                        if track_playback:
                            await self._engine_client.submit_interaction_async(
                                request_id,
                                interaction=interaction,
                                track_playback=True,
                                on_error=on_rejected,
                            )
                        else:
                            await self._engine_client.submit_interaction_async(
                                request_id,
                                interaction=interaction,
                                on_error=on_rejected,
                            )
                        progress.touch()
                    except asyncio.CancelledError:
                        await self._release_interaction_reservation(request_id, interaction["event_id"], track_playback)
                        raise
                    except Exception:
                        logger.exception("Failed to apply interaction for request %s", request_id, exc_info=True)
                        interaction_event_ids.discard(interaction["event_id"])
                        await self._release_interaction_reservation(request_id, interaction["event_id"], track_playback)
                        await self._send_error(
                            websocket,
                            "Failed to apply interaction",
                            code="interaction_failed",
                            request_id=request_id,
                            event_id=interaction["event_id"],
                            send_lock=send_lock,
                            response_queue=response_queue,
                        )
                        if proxy is not None:
                            stop_event.set()
                            await session_abort.run()
                            return
                finally:
                    interaction_queue.task_done()

        except asyncio.QueueFull:
            stop_event.set()
            await session_abort.run()

    async def _release_interaction_reservation(self, request_id: str, event_id: str, track_playback: bool) -> None:
        if not track_playback:
            return
        try:
            await self._engine_client.release_streaming_interaction(request_id, event_id)
        except Exception:
            logger.debug("Failed to release interaction reservation", exc_info=True)

    async def _release_queued_interactions(
        self,
        interaction_queue: asyncio.Queue[OmniInteractionPrompt],
        *,
        request_id: str,
        track_playback: bool,
        interaction_event_ids: set[str],
    ) -> None:
        while True:
            try:
                interaction = interaction_queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            interaction_event_ids.discard(interaction["event_id"])
            await self._release_interaction_reservation(request_id, interaction["event_id"], track_playback)
            interaction_queue.task_done()

    async def _abort_request(self, request_id: str) -> None:
        try:
            # Bound both the coroutine and the executor thread waiting for the
            # orchestrator acknowledgement, including inside shielded cleanup.
            await asyncio.wait_for(
                self._engine_client.abort(request_id, timeout=ABORT_TIMEOUT_S),
                timeout=ABORT_TIMEOUT_S,
            )
        except Exception:
            logger.debug("Failed to abort streaming video request %s", request_id, exc_info=True)

    async def _handle_interaction(
        self,
        websocket: WebSocketTransport,
        msg: dict[str, Any],
        *,
        request_id: str,
        send_lock: asyncio.Lock,
        interaction_event_ids: set[str],
        interaction_queue: asyncio.Queue[OmniInteractionPrompt],
        stop_event: asyncio.Event,
        progress: _SessionProgress,
        track_playback: bool = False,
        response_queue: asyncio.Queue[dict[str, Any]],
        session_abort: _SessionAbort | None = None,
    ) -> None:
        interaction = msg.get("interaction")
        if not isinstance(interaction, dict):
            await self._send_error(
                websocket,
                "session.interaction requires an interaction object",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return

        event_id = interaction.get("event_id")
        if event_id is None:
            event_id = uuid.uuid4().hex
        elif not isinstance(event_id, str) or not event_id or len(event_id) > 128:
            await self._send_error(
                websocket,
                "session.interaction event_id must be a non-empty string of at most 128 characters",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return

        event = interaction.get("event")
        if not isinstance(event, dict):
            await self._send_error(
                websocket,
                "session.interaction requires event object",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return
        prompt = event.get("prompt")
        multi_modal_data = event.get("multi_modal_data")
        has_prompt = isinstance(prompt, str) and bool(prompt.strip())
        has_mm = isinstance(multi_modal_data, dict) and bool(multi_modal_data)
        if not has_prompt and not has_mm:
            await self._send_error(
                websocket,
                "session.interaction requires a non-empty event.prompt and/or non-empty event.multi_modal_data",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return
        if "prompt" in event and prompt is not None and not has_prompt:
            await self._send_error(
                websocket,
                "session.interaction event.prompt must be a non-empty string when provided",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return
        if "multi_modal_data" in event and multi_modal_data is not None and not has_mm:
            await self._send_error(
                websocket,
                "session.interaction event.multi_modal_data must be a non-empty object when provided",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return
        if has_mm:
            assert isinstance(multi_modal_data, dict)
            for modality, payload in multi_modal_data.items():
                if not isinstance(payload, dict):
                    await self._send_error(
                        websocket,
                        f"session.interaction multi_modal_data[{modality!r}] must be an object",
                        send_lock=send_lock,
                        response_queue=response_queue,
                    )
                    return

        if "negative_prompt" in event and event["negative_prompt"] is not None:
            await self._send_error(
                websocket,
                "session.interaction negative_prompt is not supported in this release",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return

        normalized_event: dict[str, Any] = {}
        if has_prompt:
            normalized_event["prompt"] = prompt
        if has_mm:
            normalized_event["multi_modal_data"] = multi_modal_data
        # Preserve other event fields that OmniInteractionEvent may carry.
        for key, value in event.items():
            if key not in normalized_event and key not in ("prompt", "multi_modal_data"):
                normalized_event[key] = value

        normalized: OmniInteractionPrompt = {
            "event_id": event_id,
            "event": cast(OmniInteractionEvent, normalized_event),
        }
        transition_chunks = interaction.get("transition_chunks")
        if transition_chunks is not None:
            try:
                if (
                    isinstance(transition_chunks, bool)
                    or not isinstance(transition_chunks, (int, float))
                    or (isinstance(transition_chunks, float) and not transition_chunks.is_integer())
                ):
                    raise ValueError
                normalized["transition_chunks"] = int(transition_chunks)
            except (TypeError, ValueError):
                await self._send_error(
                    websocket,
                    "session.interaction transition_chunks must be an integer",
                    send_lock=send_lock,
                    response_queue=response_queue,
                )
                return
            if normalized["transition_chunks"] < 0:
                await self._send_error(
                    websocket,
                    "session.interaction transition_chunks must be >= 0",
                    send_lock=send_lock,
                    response_queue=response_queue,
                )
                return

        if event_id in interaction_event_ids:
            await self._send_error(
                websocket,
                "event_id_conflict",
                code="event_id_conflict",
                request_id=request_id,
                event_id=event_id,
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return

        if len(interaction_event_ids) >= _MAX_INTERACTION_HISTORY_SIZE:
            await self._send_error(
                websocket,
                "interaction history is full; start a new session",
                code="interaction_history_full",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return
        interaction_event_ids.add(event_id)

        received_at: float | None = None
        reservation_attempted = False
        try:
            if interaction_queue.full():
                raise asyncio.QueueFull
            if track_playback:
                reservation_attempted = True
                received_at = await self._engine_client.reserve_streaming_interaction(request_id, event_id)
            response_queue.put_nowait(
                {
                    "type": "session.interaction.queued",
                    "request_id": request_id,
                    "event_id": event_id,
                    **({"received_at": received_at} if received_at is not None else {}),
                }
            )
            interaction_queue.put_nowait(normalized)
        except asyncio.QueueFull:
            interaction_event_ids.discard(event_id)
            await self._release_interaction_reservation(request_id, event_id, reservation_attempted)
            stop_event.set()
            if session_abort is None:
                await self._abort_request(request_id)
            else:
                await session_abort.run()
            await self._send_error(
                websocket,
                "interaction queue is full",
                code="interaction_queue_full",
                request_id=request_id,
                event_id=event_id,
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return
        except asyncio.CancelledError:
            interaction_event_ids.discard(event_id)
            await self._release_interaction_reservation(request_id, event_id, reservation_attempted)
            raise
        except Exception:
            logger.exception("Failed to reserve interaction for request %s", request_id, exc_info=True)
            interaction_event_ids.discard(event_id)
            await self._release_interaction_reservation(request_id, event_id, reservation_attempted)
            await self._send_error(
                websocket,
                "Failed to queue interaction",
                code="interaction_failed",
                request_id=request_id,
                event_id=event_id,
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return

        progress.touch()

    async def _stream_video_bytes(
        self,
        request: VideoGenerationRequest,
        request_id: str,
        output_format: StreamingVideoFormat,
        progress: _SessionProgress,
        *,
        perf_state: _VideoStreamPerfState | None = None,
        proxy: ProxyIngress | None = None,
        stop_event: asyncio.Event | None = None,
    ) -> AsyncGenerator[tuple[bytes, dict[str, Any]], None]:
        """Yield encoded video bytes from diffusion streaming outputs."""
        if stop_event is None:
            prompt, gen_params, vp = await self._build_prompt_and_sampling_params(request)
        else:
            if stop_event.is_set():
                return
            prep_task = asyncio.create_task(self._build_prompt_and_sampling_params(request))
            stop_task = asyncio.create_task(stop_event.wait())
            try:
                done, _ = await asyncio.wait({prep_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
                if stop_event.is_set() or stop_task in done:
                    return
                prompt, gen_params, vp = await prep_task
            finally:
                for task in (prep_task, stop_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(prep_task, stop_task, return_exceptions=True)
        if proxy is not None:
            media = prompt.get("multi_modal_data") or {}
            prompt["multi_modal_data"] = {**media, **proxy.bootstrap_media()}
            gen_params.fps = gen_params.frame_rate = proxy.spec.fps
            vp.fps = proxy.spec.fps
        video_codec_options = {"preset": "ultrafast", "threads": "0", "tune": "zerolatency"}
        if isinstance(request.extra_params, dict) and "video_codec_options" in request.extra_params:
            video_codec_options = request.extra_params["video_codec_options"]

        output_fps = vp.fps or gen_params.resolved_frame_rate or 16
        encoder = create_streaming_video_encoder(
            output_format=output_format,
            fps=output_fps,
            video_codec_options=video_codec_options,
        )
        pacing = request.streaming_pacing
        max_output_bytes = pacing.max_output_bytes if pacing is not None and pacing.enabled else None
        # Encoding must not block playback feedback, interactions, or stop.
        # One worker also serializes close behind an encode that is still
        # running when its asyncio waiter is cancelled.
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-stream-encoder")
        loop = asyncio.get_running_loop()
        close_future: Future[bytes] | None = None

        def close_encoder() -> bytes:
            try:
                return encoder.close()
            except Exception:
                logger.exception("Failed to close streaming video encoder for %s", request_id)
                raise

        def submit_close_encoder() -> Future[bytes]:
            if perf_state is None:
                return executor.submit(close_encoder)
            trailer_submitted_at = _perf_counter()

            def close_encoder_timed() -> bytes:
                started_at = _perf_counter()
                perf_state.trailer_queue_ms = max(0.0, (started_at - trailer_submitted_at) * 1000.0)
                try:
                    return close_encoder()
                finally:
                    perf_state.trailer_flush_ms = max(0.0, (_perf_counter() - started_at) * 1000.0)

            return executor.submit(close_encoder_timed)

        try:
            async for result in self._iter_generation_outputs(prompt, gen_params, request_id, progress):
                if result.error:
                    raise RuntimeError(str(result.error))
                if proxy is not None:
                    proxy.engine_ready.set()
                if perf_state is not None:
                    submitted_at = _perf_counter()

                    def _encode_timed(
                        _result: OmniRequestOutput = result,
                        _submitted_at: float = submitted_at,
                    ) -> tuple[list[tuple[bytes, dict[str, Any]]], float, float]:
                        started_at = _perf_counter()
                        queue_ms = max(0.0, (started_at - _submitted_at) * 1000.0)
                        chunks = list(self._encode_generation_result(_result, request_id, encoder))
                        encode_ms = max(0.0, (_perf_counter() - started_at) * 1000.0)
                        return chunks, queue_ms, encode_ms

                    encoded_chunks, encode_queue_ms, media_encode_ms = await loop.run_in_executor(
                        executor, _encode_timed
                    )
                    perf_state.attach_media_perf(result, encoded_chunks, encode_queue_ms, media_encode_ms)
                else:
                    encoded_chunks = await loop.run_in_executor(
                        executor, lambda: list(self._encode_generation_result(result, request_id, encoder))
                    )
                for chunk, metadata in encoded_chunks:
                    if max_output_bytes is not None and len(chunk) > max_output_bytes:
                        raise ValueError("encoded streaming chunk exceeds streaming_pacing.max_output_bytes")
                    yield (chunk, metadata)

            close_future = submit_close_encoder()
            # Shield the queued close: cancelling the session must not cancel
            # the cleanup operation before the encoder thread gets to it.
            close_waiter = asyncio.wrap_future(close_future)
            close_waiter.add_done_callback(lambda future: None if future.cancelled() else future.exception())
            final_chunk = await asyncio.shield(close_waiter)
            if max_output_bytes is not None and len(final_chunk or b"") > max_output_bytes:
                raise ValueError("encoded streaming trailer exceeds streaming_pacing.max_output_bytes")
            if final_chunk:
                trailer_metadata = self._build_chunk_metadata(
                    request_id=request_id,
                    kind="trailer",
                    byte_length=len(final_chunk),
                    num_frames=0,
                    stream_metadata={},
                )
                if perf_state is not None:
                    trailer_metadata["perf"] = perf_state.build_trailer_perf()
                yield (final_chunk, trailer_metadata)
        finally:
            try:
                if close_future is None:
                    close_future = submit_close_encoder()
                    if perf_state is not None:
                        close_waiter = asyncio.wrap_future(close_future)
                        close_waiter.add_done_callback(
                            lambda future: None if future.cancelled() else future.exception()
                        )
                        try:
                            await asyncio.wait_for(
                                asyncio.shield(close_waiter),
                                timeout=_PERF_EARLY_CLOSE_WAIT_TIMEOUT,
                            )
                        except Exception:
                            pass
            finally:
                # Do not join a running encode on the event-loop thread. The
                # executor drains its queued close and then releases its worker.
                executor.shutdown(wait=False)

    def _encode_generation_result(
        self,
        result: OmniRequestOutput,
        request_id: str,
        encoder: FragmentedMP4VideoEncoder,
    ) -> Iterator[tuple[bytes, dict[str, Any]]]:
        """Encode one result, preserving metadata even when the muxer buffers all bytes."""
        videos = self._extract_video_outputs(result)
        audio, audio_sample_rate = self._extract_audio_output(result)
        if audio is not None and len(videos) != 1:
            raise ValueError("A streaming result with audio must contain exactly one video.")
        stream_metadata = self._extract_stream_metadata(result)
        for index, video in enumerate(videos):
            chunk = encoder.encode(video, audio, audio_sample_rate=audio_sample_rate)
            metadata = self._build_chunk_metadata(
                request_id=request_id,
                kind="media",
                byte_length=len(chunk),
                num_frames=self._num_video_frames(video),
                stream_metadata=stream_metadata if index == 0 else {},
            )
            if audio is not None:
                metadata["num_audio_samples"] = self._num_audio_samples(audio)
                metadata["audio_sample_rate"] = encoder.audio_sample_rate
            yield (chunk, metadata)

    async def _build_prompt_and_sampling_params(
        self,
        request: VideoGenerationRequest,
    ) -> tuple[OmniTextPrompt, OmniDiffusionSamplingParams, VideoParams]:
        """Build text-only diffusion inputs for the streaming endpoint.

        Raises:
            HTTPException: 400 for references this model cannot take or decode, an invalid ``lora``, or when
                ``extra_params`` is not an object or sets ``preencode_mp4``, ``continue_from`` or
                ``continue_into``, none of which streaming sessions support.
        """
        prompt: OmniTextPrompt = OmniTextPrompt(prompt=request.prompt)
        if request.negative_prompt is not None:
            prompt["negative_prompt"] = request.negative_prompt

        gen_params = resolve_diffusion_sampling_params(get_default_sampling_params_list(self._engine_client))
        gen_params.streaming_buffer_seconds = request.streaming_buffer_seconds
        if request.streaming_pacing is not None and request.streaming_pacing.enabled:
            gen_params.streaming_max_output_bytes = request.streaming_pacing.max_output_bytes
            gen_params.streaming_idle_timeout_s = request.streaming_pacing.idle_timeout_s
        vp = request.resolve_video_params()
        input_image = await self._decode_image_reference(request, max_images=self._validate_reference_limits(request))
        if input_image is not None:
            prompt["multi_modal_data"] = {"image": input_image}

        if vp.width is not None and vp.height is not None:
            gen_params.width = vp.width
            gen_params.height = vp.height
        if vp.num_frames is not None:
            gen_params.num_frames = vp.num_frames
        if vp.fps is not None:
            gen_params.fps = vp.fps
            gen_params.frame_rate = float(vp.fps)

        provided_fields = request.model_fields_set
        if "num_inference_steps" in provided_fields and request.num_inference_steps is not None:
            gen_params.num_inference_steps = request.num_inference_steps
        if "quality" in provided_fields:
            gen_params.quality = request.quality
        if "guidance_scale" in provided_fields and request.guidance_scale is not None:
            gen_params.guidance_scale = request.guidance_scale
        if "guidance_scale_2" in provided_fields and request.guidance_scale_2 is not None:
            gen_params.guidance_scale_2 = request.guidance_scale_2
        if "true_cfg_scale" in provided_fields and request.true_cfg_scale is not None:
            gen_params.true_cfg_scale = request.true_cfg_scale
        if "seed" in provided_fields and request.seed is not None:
            gen_params.seed = request.seed
        if "boundary_ratio" in provided_fields and request.boundary_ratio is not None:
            gen_params.boundary_ratio = request.boundary_ratio
        if "flow_shift" in provided_fields and request.flow_shift is not None:
            gen_params.extra_args["flow_shift"] = request.flow_shift

        if request.extra_params is not None:
            if not isinstance(request.extra_params, dict):
                raise HTTPException(
                    status_code=HTTPStatus.BAD_REQUEST.value,
                    detail="extra_params must be a JSON object/dict.",
                )
            # Worker-side pre-encoding produces one progressive MP4, which this
            # path's incremental fMP4 encoder cannot consume; streaming already
            # overlaps encoding through that encoder instead.
            if request.extra_params.get("preencode_mp4"):
                raise HTTPException(
                    status_code=HTTPStatus.BAD_REQUEST.value,
                    detail="preencode_mp4 is not supported for streaming video sessions.",
                )
            for key in (CONTINUE_FROM, CONTINUE_INTO):
                if request.extra_params.get(key) is not None:
                    raise HTTPException(
                        status_code=HTTPStatus.BAD_REQUEST.value,
                        detail=(
                            f"{key} is not supported for streaming video sessions; "
                            "use POST /v1/videos or POST /v1/videos/sync."
                        ),
                    )
            gen_params.extra_args.update(request.extra_params)
            gen_params.extra_args.pop("latent_cache_key", None)

        self._apply_lora(request.lora, gen_params)
        return prompt, gen_params, vp

    def _validate_reference_limits(self, request: VideoGenerationRequest) -> int:
        """Validate reference types and return the maximum ordered image count."""
        from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
        from vllm_omni.entrypoints.openai.serving_video import _stage_diffusion_model_class_name

        engine_client = getattr(self, "_engine_client", None)
        get_od_config = getattr(engine_client, "get_diffusion_od_config", None)
        od_config = get_od_config() if callable(get_od_config) else getattr(engine_client, "od_config", None)
        names = [getattr(od_config, "model_class_name", None)]
        names.extend(_stage_diffusion_model_class_name(stage) for stage in getattr(self, "_stage_configs", None) or ())
        models = [get_diffusion_model_metadata(name) for name in names if name]
        image_only = next((model for model in models if model.image_only_references), None)
        if image_only is not None:
            if request.video_reference is not None or request.audio_reference is not None:
                raise HTTPException(HTTPStatus.BAD_REQUEST.value, detail="This model supports only image references.")
            limit = image_only.max_multimodal_image_inputs or 1
            images = request.image_reference
            if images is None or (isinstance(images, list) and not 1 <= len(images) <= limit):
                raise HTTPException(400, detail=f"This model requires between 1 and {limit} image references.")
            return limit
        limits = [
            metadata.max_multimodal_image_inputs
            for metadata in models
            if metadata.supports_multimodal_inputs and metadata.max_multimodal_image_inputs
        ]
        return max(limits, default=1)

    @staticmethod
    async def _decode_image_reference(
        request: VideoGenerationRequest, *, max_images: int = 1
    ) -> Image.Image | list[Image.Image] | None:
        """Decode the session's image reference, or an ordered list for models that accept several."""
        image_reference = request.image_reference
        if isinstance(image_reference, list):
            if max_images <= 1:
                raise HTTPException(
                    HTTPStatus.BAD_REQUEST.value, detail="image_reference must be a single image reference."
                )
            if not 1 <= len(image_reference) <= max_images:
                raise HTTPException(
                    HTTPStatus.BAD_REQUEST.value,
                    detail=f"image_reference must list between 1 and {max_images} images.",
                )
            images = []
            for index, item in enumerate(image_reference):
                try:
                    media_data = await decode_input_reference(item, None, None)
                except InvalidInputReferenceError as exc:
                    raise HTTPException(
                        HTTPStatus.BAD_REQUEST.value, detail=f"image_reference[{index}]: {exc}"
                    ) from exc
                if not isinstance(media_data, Image.Image):
                    raise HTTPException(
                        HTTPStatus.BAD_REQUEST.value,
                        detail=f"image_reference[{index}] must resolve to an image.",
                    )
                images.append(media_data)
            return images
        try:
            media_data = await decode_input_reference(
                image_reference,
                None,
                None,
            )
        except InvalidInputReferenceError as exc:
            raise HTTPException(HTTPStatus.BAD_REQUEST.value, detail=str(exc)) from exc
        if media_data is not None and not isinstance(media_data, Image.Image):
            raise HTTPException(
                HTTPStatus.BAD_REQUEST.value,
                detail="image_reference must resolve to an image.",
            )
        return media_data

    @staticmethod
    def _apply_lora(lora_body: Any, gen_params: OmniDiffusionSamplingParams) -> None:
        try:
            lora_requests, lora_scales = parse_lora_requests(lora_body)
        except ValueError as e:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=str(e),
            ) from e

        if not lora_requests:
            return

        assert lora_scales is not None
        gen_params.lora_request = lora_requests
        gen_params.lora_scale = lora_scales

    async def _iter_generation_outputs(
        self,
        prompt: OmniTextPrompt,
        gen_params: OmniDiffusionSamplingParams,
        request_id: str,
        progress: _SessionProgress,
    ) -> AsyncGenerator[OmniRequestOutput, None]:
        stage_configs = self._stage_configs or self._engine_client.stage_configs
        if not stage_configs:
            raise HTTPException(
                status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
                detail="Stage configs not found. Start server with an omni diffusion model.",
            )

        if not is_video_generation_pipeline(stage_configs):
            raise HTTPException(
                status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
                detail="No final video output stage found in video generation pipeline.",
            )

        sampling_params_list = build_stage_sampling_params_list(
            list(stage_configs),
            get_default_sampling_params_list(self._engine_client),
            diffusion_params=gen_params,
            replace_diffusion_params=True,
        )

        async for output in self._engine_client.generate(
            prompt=prompt,
            request_id=request_id,
            sampling_params_list=sampling_params_list,
        ):
            progress.touch()
            yield output

    @staticmethod
    def _normalize_video_outputs(videos: DiffusionPayloadValue | None) -> list[DiffusionPayloadValue]:
        if videos is None:
            return []
        if isinstance(videos, (torch.Tensor, np.ndarray)) and videos.ndim == 5:
            return [videos[i] for i in range(videos.shape[0])]
        if isinstance(videos, list):
            if not videos:
                return []
            first = videos[0]
            if isinstance(first, (torch.Tensor, np.ndarray)) and first.ndim == 5:
                flattened: list[DiffusionPayloadValue] = []
                for item in videos:
                    if isinstance(item, (torch.Tensor, np.ndarray)) and item.ndim == 5:
                        flattened.extend([item[i] for i in range(item.shape[0])])
                    else:
                        flattened.append(item)
                return flattened
            if isinstance(first, list):
                return videos
            if isinstance(first, (torch.Tensor, np.ndarray)) and first.ndim == 3:
                return [videos]
            if isinstance(first, Image.Image):
                return [videos]
            return videos
        return [videos]

    def _extract_video_outputs(self, result: OmniRequestOutput) -> list[DiffusionPayloadValue]:
        videos: DiffusionPayloadValue | None = None
        if result.images:
            # Video frames may be list[list[Image.Image]] despite images: list[Image.Image].
            videos = result.images  # type: ignore[assignment]
        # OmniRequestOutput IS the RequestOutput now — images and
        # multimodal_output are checked directly on result.
        if videos is None:
            videos = result.multimodal_output.get("video")

        normalized = self._normalize_video_outputs(videos)
        if not normalized:
            raise HTTPException(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
                detail="No video outputs found in generation result.",
            )
        return normalized

    @staticmethod
    def _extract_audio_output(result: OmniRequestOutput) -> tuple[Any | None, int | None]:
        """Return the chunk's audio payload and sample rate, if the model streams audio."""
        multimodal_output = result.multimodal_output
        if not isinstance(multimodal_output, dict):
            return None, None
        audio = multimodal_output.get("audio")
        if audio is None:
            return None, None
        if isinstance(audio, list) and len(audio) == 1 and isinstance(audio[0], (np.ndarray, torch.Tensor)):
            audio = audio[0]
        metadata = multimodal_output.get("metadata")
        sample_rate = None
        if isinstance(metadata, dict):
            audio_metadata = metadata.get("audio")
            if isinstance(audio_metadata, dict):
                sample_rate = audio_metadata.get("sample_rate")
        return audio, _resolve_audio_sample_rate(audio, sample_rate) if sample_rate is not None else None

    @staticmethod
    def _num_audio_samples(audio: Any) -> int:
        if isinstance(audio, (np.ndarray, torch.Tensor)):
            if audio.ndim == 0:
                return 0
            if audio.ndim == 1:
                return int(audio.shape[0])
            return int(max(audio.shape[0], audio.shape[-1]))
        if isinstance(audio, list):
            return len(audio)
        return 0

    @staticmethod
    def _extract_stream_metadata(result: OmniRequestOutput) -> dict[str, Any]:
        multimodal_output = result.multimodal_output
        if not isinstance(multimodal_output, dict):
            return {}
        metadata = multimodal_output.get("metadata")
        if not isinstance(metadata, dict):
            return {}
        stream = metadata.get("stream")
        return dict(stream) if isinstance(stream, dict) else {}

    @staticmethod
    def _num_video_frames(video: DiffusionPayloadValue) -> int:
        if isinstance(video, (torch.Tensor, np.ndarray)) and len(video.shape) > 0:
            return int(video.shape[0])
        if isinstance(video, list):
            return len(video)
        return 0

    @staticmethod
    def _build_chunk_metadata(
        *,
        request_id: str,
        kind: str,
        byte_length: int,
        num_frames: int,
        stream_metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """Describe submitted media and emitted byte length, not a standalone fragment.

        Frame/sample counts and event IDs refer to the source generation chunk.
        Codec/muxer buffering can move its media into a later binary frame;
        a trailer reports zero submitted frames while flushing buffered media.
        """
        return {
            "type": "video.chunk_metadata",
            "request_id": request_id,
            "kind": kind,
            "num_frames": num_frames,
            "byte_length": byte_length,
            "generation_chunk_index": (stream_metadata.get("generation_chunk_index") if kind == "media" else None),
            "started_event_ids": stream_metadata.get("started_event_ids", []),
            "active_event_ids": stream_metadata.get("active_event_ids", []),
            "completed_event_ids": stream_metadata.get("completed_event_ids", []),
            **{key: stream_metadata[key] for key in ("pacing", "output_chunk_index") if key in stream_metadata},
            **{
                key: stream_metadata[key]
                for key in (
                    "frame_start",
                    "generated_raw_frames",
                    "generated_frames",
                    "withheld_frames",
                    "source_frame_start",
                    "source_frame_count",
                    "source_frames_consumed",
                )
                if key in stream_metadata
            },
            **(
                {"coalesced_event_ids": stream_metadata["coalesced_event_ids"]}
                if stream_metadata.get("coalesced_event_ids")
                else {}
            ),
            # Model-specific per-chunk facts (e.g. TaoMate-R1's LoRA bank), forwarded verbatim.
            **(
                {"model": dict(stream_metadata["model"])}
                if kind == "media" and isinstance(stream_metadata.get("model"), dict)
                else {}
            ),
        }

    @staticmethod
    async def _send_error(
        websocket: WebSocketTransport,
        message: str,
        code: int | str | None = None,
        *,
        request_id: str | None = None,
        event_id: str | None = None,
        send_lock: asyncio.Lock | None = None,
        response_queue: asyncio.Queue[dict[str, Any]] | None = None,
        perf: dict[str, Any] | None = None,
    ) -> None:
        try:
            payload: dict[str, Any] = {"type": "error", "message": message}
            if code is not None:
                payload["code"] = code
            if request_id is not None:
                payload["request_id"] = request_id
            if event_id is not None:
                payload["event_id"] = event_id
            if perf is not None:
                payload["perf"] = perf
            if response_queue is not None:
                response_queue.put_nowait(payload)
                return
            await asyncio.wait_for(
                OmniStreamingVideoOutputHandler._send_json(websocket, payload, send_lock), timeout=1.0
            )
        except asyncio.QueueFull:
            raise
        except Exception:
            pass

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
        {"type": "session.input.append", "event_id": "..."}  # live input; then one binary frame of media
        {"type": "session.input.commit" | "clear" | "cancel" | "reference" | "reset" | "finish", ...}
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
from collections.abc import AsyncGenerator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import aclosing, suppress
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

from vllm_omni.diffusion.data import is_diffusion_request_started_output
from vllm_omni.diffusion.interaction.live_input import LiveInput, LiveRollout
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
from vllm_omni.entrypoints.openai.utils import get_stage_type, is_video_generation_pipeline, parse_lora_requests
from vllm_omni.entrypoints.openai.video.live_input import (
    INPUT_MESSAGE_PREFIX,
    LIVE_INPUT_PARAM,
    apply_live_interaction,
    encode_png,
    handle_input_message,
    validate_live_start,
)
from vllm_omni.entrypoints.openai.video.proxy_ingress import ProxyIngress, live_diffusion_stage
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


class _SessionProgress:
    """Tracks last server-side progress for stall-timeout enforcement."""

    def __init__(self) -> None:
        self._last_at = time.monotonic()

    def touch(self) -> None:
        self._last_at = time.monotonic()

    def stalled_for(self, stall_timeout: float) -> bool:
        return time.monotonic() - self._last_at > stall_timeout


class OmniStreamingVideoOutputHandler:
    """Handles `/v1/realtime/video` sessions for generated video output."""

    def __init__(
        self,
        engine_client: AsyncOmni,
        model_name: str | None = None,
        stage_configs: list[Any] | None = None,
        stall_timeout: float = _DEFAULT_STALL_TIMEOUT,
        start_timeout: float = _DEFAULT_START_TIMEOUT,
        *,
        allowed_local_media_path: str = "",
        proxy_spec: ProxyStreamSpec | None = None,
        live_input_class: type[LiveInput] | None = None,
    ) -> None:
        self._engine_client = engine_client
        self._model_name = model_name
        self._stage_configs = stage_configs
        self._stall_timeout = stall_timeout
        self._start_timeout = start_timeout
        self._proxy_spec = proxy_spec
        self._live_input_class = live_input_class
        self._active_live_sessions = 0
        self._local_media_root = Path(allowed_local_media_path).resolve() if allowed_local_media_path else None

    def _max_live_sessions(self) -> int:
        if self._live_input_class is None:
            return 0
        stages = self._stage_configs or getattr(self._engine_client, "stage_configs", None) or ()
        diffusion_stage = next((s for s in stages if get_stage_type(s) == "diffusion"), None)
        try:
            num_replicas = max(1, int(getattr(diffusion_stage, "num_replicas", None) or 1))
        except (TypeError, ValueError):
            num_replicas = 1
        live_stage = live_diffusion_stage(self._engine_client, self._stage_configs)
        raw_max_seqs = live_stage.option("max_num_seqs")
        if raw_max_seqs is None and diffusion_stage is not None:
            raw_max_seqs = getattr(diffusion_stage, "max_num_seqs", None)
        try:
            max_seqs = max(1, int(raw_max_seqs if raw_max_seqs is not None else 1))
        except (TypeError, ValueError):
            max_seqs = 1
        return num_replicas * min(max_seqs, self._live_input_class.max_sessions_per_replica)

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
        active_request_id: list[str] = []
        live_session_admitted = False
        stop_event = asyncio.Event()
        send_lock = asyncio.Lock()
        chunk_gate = asyncio.Lock()
        control_task: asyncio.Task[None] | None = None
        interaction_delivery_task: asyncio.Task[None] | None = None
        response_task: asyncio.Task[None] | None = None
        response_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=_MAX_CONTROL_RESPONSE_QUEUE_SIZE)
        interaction_queue: asyncio.Queue[OmniInteractionPrompt] = asyncio.Queue(maxsize=_MAX_INTERACTION_QUEUE_SIZE)
        stopped = False
        chunks_sent = 0
        generation_done = False
        interaction_event_ids: set[str] = set()
        request: VideoGenerationRequest | None = None
        # Single-slot stamp shared with the control loop: when session.stop was
        # received, so session.done can report the cancellation response latency.
        stop_received_at: list[float] = []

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
            live = None
            if (request.extra_params or {}).get(LIVE_INPUT_PARAM):
                if self._live_input_class is None:
                    await self._send_error(transport, "This deployment does not support live_input")
                    return
                start_error = validate_live_start(request, self._live_input_class)
                if start_error is not None:
                    await self._send_error(transport, start_error)
                    return
                try:
                    start_images = await self._decode_image_reference(
                        request, max_images=self._live_input_class.max_references
                    )
                except HTTPException as exc:
                    await self._send_error(transport, exc.detail, code=exc.status_code)
                    return
                if self._active_live_sessions >= self._max_live_sessions():
                    await self._send_error(
                        transport,
                        "A live_input session is already active; wait for it to finish",
                        code="server_busy",
                    )
                    return
                self._active_live_sessions += 1
                live_session_admitted = True

                # Bounded by the control loop, which stops reading while too many replies wait.
                response_queue = asyncio.Queue()

                def report_failed_update(event_id: str, message: str) -> None:
                    interaction_event_ids.discard(event_id)
                    response_queue.put_nowait(
                        {
                            "type": "error",
                            "message": message,
                            "code": "interaction_failed",
                            "request_id": request_id,
                            "event_id": event_id,
                        }
                    )

                live = self._live_input_class(request.prompt, report_failure=report_failed_update)
                if start_images is not None:
                    images_list = start_images if isinstance(start_images, list) else [start_images]
                    try:
                        encoded_refs = [await asyncio.to_thread(encode_png, img) for img in images_list]
                        await live.open_with(encoded_refs)
                    except ValueError as exc:
                        await self._send_error(transport, str(exc))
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
            active_request_id.append(request_id)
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
                        **({"input": live.start_metadata()} if live is not None else {}),
                    },
                    send_lock,
                ),
                timeout=idle_timeout,
            )
            progress.touch()

            response_task = asyncio.create_task(
                self._control_response_loop(transport, response_queue, send_lock, stop_event, request_id, idle_timeout)
            )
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
                    proxy=proxy,
                    live=live,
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
                    proxy=proxy,
                    live=live,
                    active_request_id=active_request_id,
                    chunk_gate=chunk_gate,
                )
            )
            if proxy is not None:
                await proxy.wait_for_bootstrap(stop_event, self._stall_timeout)
            stream = self._stream_video_bytes(
                request,
                request_id,
                output_format,
                progress,
                stop_event=stop_event,
                proxy=proxy,
                live=live,
                active_request_id=active_request_id,
                chunk_gate=chunk_gate,
            )
            async with aclosing(stream) as chunks:
                async for chunk, metadata in chunks:
                    if stop_event.is_set():
                        stopped = True
                        break

                    async def send_chunk() -> None:
                        async with send_lock:
                            metadata["transport_chunk_index"] = chunks_sent
                            await transport.send_json(metadata)
                            await transport.send_bytes(chunk)

                    await asyncio.wait_for(send_chunk(), timeout=idle_timeout)
                    chunks_sent += 1
                    progress.touch()
                    if proxy is not None and "source_frames_consumed" in metadata:
                        if proxy.sequence.consume(metadata["source_frames_consumed"]):
                            response_queue.put_nowait(proxy.credit_message())

            if not stop_event.is_set():

                async def drain_controls() -> None:
                    await interaction_queue.join()
                    await response_queue.join()

                drain_task = asyncio.create_task(drain_controls())
                stop_task = asyncio.create_task(stop_event.wait())
                try:
                    done, _ = await asyncio.wait(
                        {drain_task, stop_task},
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
                    await asyncio.gather(drain_task, stop_task, return_exceptions=True)
            generation_done = True
            await asyncio.wait_for(
                self._send_json(
                    transport,
                    {
                        "type": "session.done",
                        "request_id": request_id,
                        "chunks": chunks_sent,
                        "stopped": stopped or stop_event.is_set(),
                        **({"stop_latency_s": time.monotonic() - stop_received_at[0]} if stop_received_at else {}),
                    },
                    send_lock,
                ),
                timeout=idle_timeout,
            )
        except WebSocketDisconnect:
            logger.info("Streaming video output: client disconnected")
        except Exception as e:
            if stop_event.is_set():
                try:
                    await asyncio.wait_for(
                        self._send_json(
                            transport,
                            {
                                "type": "session.done",
                                "request_id": request_id,
                                "chunks": chunks_sent,
                                "stopped": True,
                                **(
                                    {"stop_latency_s": time.monotonic() - stop_received_at[0]}
                                    if stop_received_at
                                    else {}
                                ),
                            },
                            send_lock,
                        ),
                        timeout=1.0,
                    )
                except Exception:
                    logger.debug("Failed to send stopped session.done", exc_info=True)
                return
            logger.exception("Streaming video output session error: %s", e)
            await self._send_error(transport, str(e))
        finally:
            # ASGI disconnect cancellation can arrive after session.done, while
            # we await a child. Finish reaping every task and aborting unfinished
            # generation before leaving the session's cancellation scope.
            with anyio.CancelScope(shield=True):
                stop_event.set()
                if control_task is not None:
                    control_task.cancel()
                    await asyncio.gather(control_task, return_exceptions=True)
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
                if request_id is not None and not generation_done:
                    await self._abort_request(active_request_id[0] if active_request_id else request_id)
                if live_session_admitted:
                    self._active_live_sessions = max(0, self._active_live_sessions - 1)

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
    ) -> None:
        try:
            while True:
                payload = await response_queue.get()
                try:
                    await asyncio.wait_for(self._send_json(websocket, payload, send_lock), timeout=timeout)
                finally:
                    response_queue.task_done()
        except Exception:
            stop_event.set()
            await self._abort_request(request_id)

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
        proxy: ProxyIngress | None = None,
        live: LiveInput | None = None,
        active_request_id: list[str] | None = None,
        chunk_gate: asyncio.Lock | None = None,
    ) -> None:
        def current_engine_request_id() -> str:
            return active_request_id[0] if active_request_id else request_id

        try:
            while not stop_event.is_set():
                if progress.stalled_for(self._stall_timeout):
                    stop_event.set()
                    await self._abort_request(current_engine_request_id())
                    await self._send_error(
                        websocket,
                        "Stall timeout: no generation progress",
                        send_lock=send_lock,
                        response_queue=response_queue,
                    )
                    return

                poll_timeout = min(_CONTROL_POLL_INTERVAL, self._stall_timeout)
                if live is not None and response_queue.qsize() >= _MAX_CONTROL_RESPONSE_QUEUE_SIZE:
                    # Every live input message has a reply, so a burst waits here for the client to take them.
                    with suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(response_queue.join(), timeout=poll_timeout)
                    continue
                try:
                    raw = await receive_text_with_timeout(websocket, poll_timeout)
                except (WebSocketDisconnect, KeyError) as exc:
                    if isinstance(exc, KeyError):
                        await self._send_error(websocket, "Expected a JSON control message", send_lock=send_lock)
                    stop_event.set()
                    await self._abort_request(current_engine_request_id())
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
                    await self._abort_request(current_engine_request_id())
                    stop_event.set()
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
                        await self._abort_request(current_engine_request_id())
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
                if live is not None and isinstance(msg_type, str) and msg_type.startswith(INPUT_MESSAGE_PREFIX):
                    try:
                        reply = await handle_input_message(
                            websocket,
                            msg,
                            live,
                            timeout=self._start_timeout,
                            interaction_event_ids=interaction_event_ids,
                            max_interaction_history=_MAX_INTERACTION_HISTORY_SIZE,
                            chunk_gate=chunk_gate,
                        )
                    except ValueError as exc:
                        event_id = msg.get("event_id")
                        await self._send_error(
                            websocket,
                            str(exc),
                            code="input_rejected",
                            request_id=request_id,
                            event_id=event_id if isinstance(event_id, str) else None,
                            send_lock=send_lock,
                            response_queue=response_queue,
                        )
                        continue
                    except (asyncio.TimeoutError, WebSocketDisconnect, KeyError):
                        stop_event.set()
                        await self._abort_request(current_engine_request_id())
                        return
                    response_queue.put_nowait({**reply, "request_id": request_id})
                    progress.touch()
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
                        await self._engine_client.update_streaming_playback(current_engine_request_id(), position)
                    except Exception:
                        logger.exception("Failed to update streaming playback for %s", request_id)
                        await self._send_error(
                            websocket, "Failed to update playback", send_lock=send_lock, response_queue=response_queue
                        )
                        stop_event.set()
                        await self._abort_request(current_engine_request_id())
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
                        live=live,
                        active_request_id=active_request_id,
                    )
                    continue
                await self._send_error(
                    websocket, f"Unknown message type: {msg_type}", send_lock=send_lock, response_queue=response_queue
                )

        except asyncio.QueueFull:
            if not stop_event.is_set():
                stop_event.set()
                await self._abort_request(current_engine_request_id())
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
        proxy: ProxyIngress | None = None,
        live: LiveInput | None = None,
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
                await self._abort_request(request_id)

        try:
            while True:
                interaction = await interaction_queue.get()
                try:
                    try:
                        if proxy is not None:
                            await proxy.engine_ready.wait()
                        if live is not None:
                            apply_live_interaction(live, interaction)
                        elif track_playback:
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
                            await self._abort_request(request_id)
                            return
                finally:
                    interaction_queue.task_done()

        except asyncio.QueueFull:
            stop_event.set()
            await self._abort_request(request_id)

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
        live: LiveInput | None = None,
        active_request_id: list[str] | None = None,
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
        if live is not None:
            try:
                apply_live_interaction(live, normalized)
            except ValueError as exc:
                await self._send_error(
                    websocket,
                    str(exc),
                    code="interaction_failed",
                    request_id=request_id,
                    event_id=event_id,
                    send_lock=send_lock,
                    response_queue=response_queue,
                )
                return
            interaction_event_ids.add(event_id)
            response_queue.put_nowait(
                {
                    "type": "session.interaction.queued",
                    "request_id": request_id,
                    "event_id": event_id,
                }
            )
            progress.touch()
            return
        interaction_event_ids.add(event_id)

        received_at: float | None = None
        reservation_attempted = False
        engine_request_id = active_request_id[0] if active_request_id else request_id
        try:
            if interaction_queue.full():
                raise asyncio.QueueFull
            if track_playback:
                reservation_attempted = True
                received_at = await self._engine_client.reserve_streaming_interaction(engine_request_id, event_id)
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
            await self._release_interaction_reservation(engine_request_id, event_id, reservation_attempted)
            stop_event.set()
            await self._abort_request(engine_request_id)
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
        proxy: ProxyIngress | None = None,
        live: LiveInput | None = None,
        stop_event: asyncio.Event | None = None,
        active_request_id: list[str] | None = None,
        chunk_gate: asyncio.Lock | None = None,
    ) -> AsyncGenerator[tuple[bytes, dict[str, Any]], None]:
        """Yield encoded video bytes from diffusion streaming outputs."""
        decode_references = live is None
        if stop_event is None:
            prompt, gen_params, vp = await self._build_prompt_and_sampling_params(
                request, decode_references=decode_references
            )
        else:
            if stop_event.is_set():
                return
            prep_task = asyncio.create_task(
                self._build_prompt_and_sampling_params(request, decode_references=decode_references)
            )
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
        if live is not None:
            gen_params.fps = gen_params.frame_rate = live.fps
            vp.fps = live.fps
        video_codec_options = {"preset": "ultrafast", "threads": "0", "tune": "zerolatency"}
        if isinstance(request.extra_params, dict) and "video_codec_options" in request.extra_params:
            video_codec_options = request.extra_params["video_codec_options"]

        output_fps = vp.fps or gen_params.resolved_frame_rate or 16
        encoder = create_streaming_video_encoder(
            output_format=output_format,
            fps=output_fps,
            video_codec_options=video_codec_options,
            **({"frag_duration_us": 20_000} if live is not None else {}),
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

        live_outputs: AsyncGenerator[tuple[OmniRequestOutput, LiveRollout], None] | None = None
        try:
            if live is None:
                async for result in self._iter_generation_outputs(prompt, gen_params, request_id, progress):
                    if result.error:
                        raise RuntimeError(str(result.error))
                    if proxy is not None:
                        proxy.engine_ready.set()
                    encoded_chunks = await loop.run_in_executor(
                        executor, lambda: list(self._encode_generation_result(result, request_id, encoder))
                    )
                    for chunk, metadata in encoded_chunks:
                        if max_output_bytes is not None and len(chunk) > max_output_bytes:
                            raise ValueError("encoded streaming chunk exceeds streaming_pacing.max_output_bytes")
                        yield (chunk, metadata)
            else:
                assert stop_event is not None
                gate = chunk_gate or asyncio.Lock()
                live_outputs = self._iter_live_outputs(
                    live, gen_params, request_id, progress, stop_event, active_request_id=active_request_id
                )
                async for result, rollout in live_outputs:
                    if result.error:
                        raise RuntimeError(str(result.error))
                    async with gate:
                        if stop_event.is_set() or not live.is_active_rollout(rollout):
                            continue
                        result_metadata = result.multimodal_output["metadata"]
                        # Releases the next unit before this chunk is encoded: the engine renders it meanwhile.
                        result_metadata["stream"] = {
                            **result_metadata.get("stream", {}),
                            **live.on_chunk(result_metadata),
                        }
                        encoded_chunks = await loop.run_in_executor(
                            executor, lambda: list(self._encode_generation_result(result, request_id, encoder))
                        )
                        for chunk, metadata in encoded_chunks:
                            if max_output_bytes is not None and len(chunk) > max_output_bytes:
                                raise ValueError("encoded streaming chunk exceeds streaming_pacing.max_output_bytes")
                            yield (chunk, metadata)

            close_future = executor.submit(close_encoder)
            # Shield the queued close: cancelling the session must not cancel
            # the cleanup operation before the encoder thread gets to it.
            close_waiter = asyncio.wrap_future(close_future)
            close_waiter.add_done_callback(lambda future: None if future.cancelled() else future.exception())
            final_chunk = await asyncio.shield(close_waiter)
            if max_output_bytes is not None and len(final_chunk or b"") > max_output_bytes:
                raise ValueError("encoded streaming trailer exceeds streaming_pacing.max_output_bytes")
            if final_chunk:
                yield (
                    final_chunk,
                    self._build_chunk_metadata(
                        request_id=request_id,
                        kind="trailer",
                        byte_length=len(final_chunk),
                        num_frames=0,
                        stream_metadata={},
                    ),
                )
        finally:
            if live_outputs is not None:
                await live_outputs.aclose()
            if close_future is None:
                executor.submit(close_encoder)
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
        *,
        decode_references: bool = True,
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
        max_images = self._validate_reference_limits(request)
        input_image = await self._decode_image_reference(request, max_images=max_images) if decode_references else None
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

        if (request.extra_params or {}).get(LIVE_INPUT_PARAM) and self._live_input_class is not None:
            if request.video_reference is not None or request.audio_reference is not None:
                raise HTTPException(
                    HTTPStatus.BAD_REQUEST.value, detail="live_input sessions support only image_reference."
                )
            limit = self._live_input_class.max_references
            if isinstance(request.image_reference, list) and not 1 <= len(request.image_reference) <= limit:
                raise HTTPException(
                    HTTPStatus.BAD_REQUEST.value,
                    detail=f"image_reference must list between 1 and {limit} images.",
                )
            return limit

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

        engine_outputs = self._engine_client.generate(
            prompt=prompt,
            request_id=request_id,
            sampling_params_list=sampling_params_list,
        )
        async with aclosing(engine_outputs):
            async for output in engine_outputs:
                progress.touch()
                yield output

    async def _iter_live_outputs(
        self,
        live: LiveInput,
        gen_params: OmniDiffusionSamplingParams,
        request_id: str,
        progress: _SessionProgress,
        stop_event: asyncio.Event,
        *,
        active_request_id: list[str] | None = None,
    ) -> AsyncGenerator[tuple[OmniRequestOutput, LiveRollout], None]:
        """Yield the rendered chunks of a live session, which runs one engine request per rollout."""
        stopped = asyncio.create_task(stop_event.wait())
        num_rollouts = 0
        try:
            while True:
                opening = asyncio.create_task(live.next_rollout())
                try:
                    await asyncio.wait({opening, stopped}, return_when=asyncio.FIRST_COMPLETED)
                    if stopped.done():
                        return
                    rollout = opening.result()
                finally:
                    opening.cancel()
                if rollout is None:
                    return
                rollout_id = f"{request_id}-{num_rollouts}" if num_rollouts else request_id
                if active_request_id is not None:
                    if active_request_id:
                        active_request_id[0] = rollout_id
                    else:
                        active_request_id.append(rollout_id)
                num_rollouts += 1
                rollout_outputs = self._iter_rollout_outputs(live, rollout, gen_params, rollout_id, progress, stopped)
                async with aclosing(rollout_outputs):
                    async for output in rollout_outputs:
                        yield (output, rollout)
                if not rollout.ended.is_set():
                    # The session was stopped, or the engine request was aborted from outside.
                    return
        finally:
            stopped.cancel()

    async def _iter_rollout_outputs(
        self,
        live: LiveInput,
        rollout: LiveRollout,
        gen_params: OmniDiffusionSamplingParams,
        request_id: str,
        progress: _SessionProgress,
        stopped: asyncio.Task[bool],
    ) -> AsyncGenerator[OmniRequestOutput, None]:
        """Yield the chunks of one rollout until it ends; leaving aborts its engine request."""
        rollout_params = gen_params.clone()
        rollout_params.emit_request_lifecycle = True
        outputs = self._iter_generation_outputs(
            cast(OmniTextPrompt, rollout.opening), rollout_params, request_id, progress
        )
        ended = asyncio.create_task(rollout.ended.wait())
        next_output: asyncio.Task[OmniRequestOutput | None] | None = None
        sender: asyncio.Task[None] | None = None
        try:
            while True:
                next_output = asyncio.create_task(anext(outputs, None))
                await asyncio.wait({next_output, ended, stopped}, return_when=asyncio.FIRST_COMPLETED)
                if stopped.done() or rollout.ended.is_set():
                    break
                output = next_output.result()
                if output is not None and output.error:
                    raise RuntimeError(str(output.error))
                # A live rollout has no last chunk: only an aborted request finishes.
                if output is None or output.finished:
                    break
                if sender is None:
                    sender = asyncio.create_task(self._send_live_units(rollout, request_id, progress))
                    live.on_started()
                if is_diffusion_request_started_output(output):
                    continue
                if live.on_control_output(output.custom_output or {}):
                    continue
                yield output
        finally:
            tasks = [task for task in (next_output, ended, sender) if task is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await outputs.aclose()
        if rollout.error is not None:
            raise RuntimeError(rollout.error)

    async def _send_live_units(self, rollout: LiveRollout, request_id: str, progress: _SessionProgress) -> None:
        """Send the units of a rollout in order. One that the engine does not take ends the session."""

        async def on_rejected(event_id: str, reason: str) -> None:
            logger.warning("Live input %s rejected for request %s: %s", event_id, request_id, reason)
            rollout.fail("The engine rejected the session input")

        while True:
            interaction = await rollout.outbox.get()
            try:
                await self._engine_client.submit_interaction_async(
                    request_id, interaction=interaction, on_error=on_rejected
                )
            except Exception:
                logger.exception("Failed to submit live input for request %s", request_id)
                rollout.fail("Failed to submit the session input")
                return
            progress.touch()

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
    ) -> None:
        try:
            payload: dict[str, Any] = {"type": "error", "message": message}
            if code is not None:
                payload["code"] = code
            if request_id is not None:
                payload["request_id"] = request_id
            if event_id is not None:
                payload["event_id"] = event_id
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

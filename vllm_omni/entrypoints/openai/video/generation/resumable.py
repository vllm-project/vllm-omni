# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import json
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import anyio
from fastapi import WebSocket, WebSocketDisconnect
from vllm.logger import init_logger

from vllm_omni.diffusion.models.hy_nomas.configuration_hy_nomas import HyNomasARConfig
from vllm_omni.entrypoints.openai.serving_video import _config_value, _stage_diffusion_model_class_name
from vllm_omni.experimental.ar_diffusion.session import (
    ARDiffusionSession,
    ARDiffusionSessionEvent,
    ARDiffusionWorkerLifecycle,
)
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionControlInput
from vllm_omni.outputs import OmniRequestOutput

RESUME_SUBPROTOCOL = "vllm.video.resume.v1"
logger = init_logger(__name__)


def validate_resumable_camera(trajectory: object) -> None:
    from vllm_omni.diffusion.models.hy_nomas.camera import camera_presets

    if trajectory is None or (
        isinstance(trajectory, str) and (trajectory.lstrip().startswith(("{", "[")) or trajectory in camera_presets())
    ):
        return
    raise ValueError("Use a built-in camera preset, inline trajectory JSON, or null.")


def resumable_stage(stages: list[Any]) -> tuple[int, HyNomasARConfig]:
    for stage_id, stage in enumerate(stages):
        if _stage_diffusion_model_class_name(stage) not in {"HyNomasPipeline", "HyNomasModularPipeline"}:
            continue
        config = _config_value(stage, "diffusion_config") or _config_value(stage, "engine_args")
        args = _config_value(config, "custom_pipeline_args") or {}
        ar = HyNomasARConfig.from_args(args)
        backend = _config_value(config, "engine_backend")
        if (
            backend in {"ar_diffusion", "vllm_omni.experimental.ar_diffusion.engine.ARDiffusionEngine"}
            and not _config_value(config, "step_execution", False)
            and not _config_value(config, "streaming_output", False)
            and ar.pause_max_sessions
        ):
            return stage_id, ar
    raise ValueError("Pause/resume requires an opted-in Hy-Nomas AR-Diffusion stage in request mode.")


@dataclass
class ResumableVideoSession:
    session: ARDiffusionSession[OmniRequestOutput]
    lifecycle: ARDiffusionWorkerLifecycle
    encode_segment: Callable[[OmniRequestOutput], tuple[int, int, bytes]]
    config: dict[str, Any]
    public_id: str
    frame_end: int = 0

    async def send(self, websocket: WebSocket, message_type: str, **fields: Any) -> None:
        await websocket.send_json({"type": message_type, "request_id": self.public_id, **fields})

    async def start(self, websocket: WebSocket, *, resumed: bool) -> None:
        await self.send(
            websocket,
            "video.start",
            format="m4s",
            fps=24,
            config=self.config,
            resumed=resumed,
            frame_start=self.frame_end,
            generation_chunk_index=self.session.chunk_index,
        )

    async def next_segment(self, websocket: WebSocket, message: dict[str, Any], *, close_session: bool = False) -> None:
        prompt = message.get("prompt")
        if message.keys() - {"type", "prompt", "camera_trajectory"} or (
            prompt is not None and (not isinstance(prompt, str) or not prompt.strip() or "|||" in prompt)
        ):
            await self.send(
                websocket,
                "error",
                code="invalid_command",
                message="session.next accepts one nonempty prompt and an optional camera trajectory.",
            )
            return
        controls: tuple[ARDiffusionControlInput, ...] = ()
        if "camera_trajectory" in message:
            trajectory = message["camera_trajectory"]
            try:
                validate_resumable_camera(trajectory)
            except ValueError as exc:
                await self.send(websocket, "error", code="invalid_command", message=str(exc))
                return
            controls = (
                ARDiffusionControlInput(
                    track="camera", schema="hy_nomas.camera.v1", data={"camera_trajectory": trajectory}
                ),
            )
        if prompt is not None or controls:
            await self.session.accept_event(
                ARDiffusionSessionEvent(event_id=self.session.chunk_index, prompt=prompt, controls=controls)
            )
        result = await self.session.next_chunk(close_session=close_session)
        start, count, media = await asyncio.to_thread(self.encode_segment, result)
        if start != self.frame_end or count < 0 or bool(count) != bool(media):
            raise RuntimeError("Resumable video segment does not match its committed timeline.")
        await self.send(
            websocket,
            "video.chunk_metadata",
            kind="media" if count else "pending",
            frame_start=start,
            num_frames=count,
            byte_length=len(media),
            generation_chunk_index=self.session.chunk_index - 1,
        )
        if media:
            await websocket.send_bytes(media)
        self.frame_end += count


@dataclass
class _PausedVideo:
    state: ResumableVideoSession
    deadline: float
    expiry: asyncio.Task[None]


class VideoResumeRegistry:
    """Own live and paused leases for one API process."""

    def __init__(self, *, active_limit: int, paused_limit: int, ttl_seconds: int) -> None:
        self._active_limit = active_limit
        self._paused_limit = paused_limit
        self.ttl_seconds = ttl_seconds
        self._active: dict[str, ResumableVideoSession] = {}
        self._paused: dict[str, _PausedVideo] = {}
        self._closing_active: set[asyncio.Task[None]] = set()
        self._closing_paused: set[asyncio.Task[None]] = set()
        self._lock = asyncio.Lock()

    async def admit(self, state: ResumableVideoSession) -> bool:
        async with self._lock:
            if len(self._active) + len(self._closing_active) >= self._active_limit:
                return False
            session_id = state.session.session_id
            try:
                if not await state.lifecycle.reserve_session(session_id):
                    return False
            except BaseException:
                self._start_close(state, self._closing_active)
                raise
            self._active[session_id] = state
            return True

    async def pause(self, state: ResumableVideoSession) -> str | None:
        async with self._lock:
            session_id = state.session.session_id
            if self._active.get(session_id) is not state or state.session.chunk_index == 0:
                return None
            if len(self._paused) + len(self._closing_paused) >= self._paused_limit:
                return None
            try:
                if not await state.lifecycle.pause_session(session_id):
                    return None
            except BaseException:
                del self._active[session_id]
                self._start_close(state, self._closing_active, self._closing_paused)
                raise
            token = secrets.token_urlsafe(32)
            deadline = time.monotonic() + self.ttl_seconds
            task = asyncio.create_task(self._expire(token, deadline))
            self._paused[token] = _PausedVideo(state, deadline, task)
            del self._active[session_id]
            return token

    async def resume(self, token: str) -> tuple[ResumableVideoSession | None, str | None]:
        async with self._lock:
            entry = self._paused.get(token)
            if entry is None or time.monotonic() >= entry.deadline:
                return None, "invalid_resume_token"
            if len(self._active) + len(self._closing_active) >= self._active_limit:
                return None, "resume_unavailable"
            state = entry.state
            try:
                if not await state.lifecycle.resume_session(state.session.session_id):
                    return None, "resume_unavailable"
            except BaseException:
                self._remove_paused(token)
                self._start_close(state, self._closing_active, self._closing_paused)
                raise
            self._remove_paused(token)
            self._active[state.session.session_id] = state
            return state, None

    async def cancel(self, token: str) -> bool:
        async with self._lock:
            entry = self._paused.get(token)
            if entry is None or time.monotonic() >= entry.deadline:
                return False
            self._remove_paused(token)
            closed = self._start_close(entry.state, self._closing_paused)
        if not await asyncio.shield(closed):
            raise RuntimeError("Worker session cleanup will be retried.")
        return True

    async def discard(self, token: str) -> None:
        async with self._lock:
            entry = self._remove_paused(token)
            if entry is not None:
                self._start_close(entry.state, self._closing_paused)

    async def close_active(self, state: ResumableVideoSession) -> bool:
        async with self._lock:
            session_id = state.session.session_id
            if self._active.get(session_id) is not state:
                return True
            del self._active[session_id]
            closed = self._start_close(state, self._closing_active)
        return await asyncio.shield(closed)

    def _remove_paused(self, token: str) -> _PausedVideo | None:
        entry = self._paused.pop(token, None)
        if entry is not None and entry.expiry is not asyncio.current_task():
            entry.expiry.cancel()
        return entry

    async def _expire(self, token: str, deadline: float) -> None:
        await asyncio.sleep(max(0.0, deadline - time.monotonic()))
        with anyio.CancelScope(shield=True):
            await self.discard(token)

    @staticmethod
    def _start_close(state: ResumableVideoSession, *closing_groups: set[asyncio.Task[None]]) -> asyncio.Future[bool]:
        first_attempt = asyncio.get_running_loop().create_future()

        async def retry_close() -> None:
            delay = 0.25
            try:
                while True:
                    try:
                        await state.session.close()
                    except Exception:
                        if not first_attempt.done():
                            logger.warning(
                                "Could not close a resumable video session. Retrying cleanup.", exc_info=True
                            )
                            first_attempt.set_result(False)
                        await asyncio.sleep(delay)
                        delay = min(delay * 2, 10.0)
                    else:
                        if not first_attempt.done():
                            first_attempt.set_result(True)
                        return
            finally:
                if not first_attempt.done():
                    first_attempt.cancel()

        task = asyncio.create_task(retry_close())
        for closing in closing_groups:
            closing.add(task)
            task.add_done_callback(closing.discard)
        return first_attempt


async def receive_resume_message(websocket: WebSocket, *, timeout: float, max_size: int) -> dict[str, Any]:
    packet = await asyncio.wait_for(websocket.receive(), timeout=timeout)
    return _parse_resume_message(packet, max_size=max_size)


def _parse_resume_message(packet: dict[str, Any], *, max_size: int) -> dict[str, Any]:
    if packet["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(packet.get("code", 1000))
    text = packet.get("text")
    if not isinstance(text, str) or len(text) > max_size:
        raise ValueError("Expected a bounded text command.")
    try:
        message = json.loads(text)
    except json.JSONDecodeError:
        message = None
    if not isinstance(message, dict):
        raise ValueError("Expected a JSON object.")
    return message


async def run_resumable_video(
    websocket: WebSocket,
    registry: VideoResumeRegistry,
    state: ResumableVideoSession,
    *,
    resumed: bool,
    timeout: float,
    max_command_size: int,
) -> None:
    packets: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1)
    detached = False
    receive_ended = False

    async def receive_packets() -> None:
        nonlocal receive_ended
        try:
            while True:
                packet = await websocket.receive()
                if packet["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect(packet.get("code", 1000))
                try:
                    packets.put_nowait(packet)
                except asyncio.QueueFull as exc:
                    raise ValueError("Wait for the current video reply before sending another command.") from exc
        finally:
            receive_ended = True

    async def run_commands() -> None:
        nonlocal detached
        await asyncio.wait_for(state.start(websocket, resumed=resumed), timeout)
        while not receive_ended:
            packet = await asyncio.wait_for(packets.get(), timeout)
            if receive_ended:
                return
            try:
                message = _parse_resume_message(packet, max_size=max_command_size)
            except ValueError as exc:
                await state.send(websocket, "error", code="invalid_command", message=str(exc))
                continue
            command = message.get("type")
            if command == "session.next":
                await asyncio.wait_for(state.next_segment(websocket, message), timeout)
            elif command == "session.finish" and message.keys() == {"type"}:
                await asyncio.wait_for(
                    state.next_segment(websocket, {"type": "session.next"}, close_session=True), timeout
                )
                await state.send(websocket, "session.done", stopped=False, num_frames=state.frame_end)
                return
            elif command in ("session.pause", "session.stop", "session.ping") and message.keys() == {"type"}:
                if command == "session.ping":
                    await state.send(websocket, "session.pong")
                    continue
                if command == "session.stop":
                    if not await registry.close_active(state):
                        raise RuntimeError("Worker session cleanup will be retried.")
                    await state.send(websocket, "session.done", stopped=True, num_frames=state.frame_end)
                    return
                token = await registry.pause(state)
                if token is None:
                    await state.send(
                        websocket, "error", code="pause_unavailable", message="Pause is unavailable for this session."
                    )
                    continue
                detached = True
                try:
                    with anyio.fail_after(timeout):
                        await state.send(
                            websocket,
                            "session.paused",
                            resume_token=token,
                            expires_in=registry.ttl_seconds,
                            frame_start=state.frame_end,
                            generation_chunk_index=state.session.chunk_index,
                        )
                except BaseException:
                    with anyio.CancelScope(shield=True):
                        await registry.discard(token)
                    raise
                return
            else:
                await state.send(websocket, "error", code="invalid_command", message="Unrecognized session command.")

    reader = asyncio.create_task(receive_packets())
    commands = asyncio.create_task(run_commands())
    try:
        done, _ = await asyncio.wait({reader, commands}, return_when=asyncio.FIRST_COMPLETED)
        await (reader if reader in done else commands)
    finally:
        with anyio.CancelScope(shield=True):
            for task in (reader, commands):
                if not task.done():
                    task.cancel()
            await asyncio.gather(reader, commands, return_exceptions=True)
            if not detached:
                await registry.close_active(state)

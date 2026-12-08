# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Negotiated, stop-and-wait transport for undoable Hy-Nomas segments."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import anyio
from fastapi import WebSocket, WebSocketDisconnect

from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.models.hy_nomas.configuration_hy_nomas import HyNomasARConfig
from vllm_omni.entrypoints.openai.serving_video import _config_value, _stage_diffusion_model_class_name
from vllm_omni.experimental.ar_diffusion.engine import ARDiffusionEngine
from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner
from vllm_omni.experimental.ar_diffusion.session import ARDiffusionSession, ARDiffusionSessionEvent
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionControlInput
from vllm_omni.outputs import OmniRequestOutput


def timeline_stage(stages: list[Any]) -> tuple[int, HyNomasARConfig]:
    for stage_id, stage in enumerate(stages):
        if _stage_diffusion_model_class_name(stage) not in {"HyNomasPipeline", "HyNomasModularPipeline"}:
            continue
        config = _config_value(stage, "diffusion_config") or _config_value(stage, "engine_args")
        custom = _config_value(config, "custom_pipeline_args") or {}
        backend = _config_value(config, "engine_backend")
        routing = SimpleNamespace(
            engine_backend=ARDiffusionEngine if backend == "ar_diffusion" else backend,
            diffusion_model_runner_cls=_config_value(config, "diffusion_model_runner_cls"),
        )
        runner_cls = DiffusionEngine.resolve_model_runner_class(routing)
        if not issubclass(runner_cls, ARDiffusionModelRunner):
            raise ValueError("Timeline sessions require an AR-Diffusion stage.")
        if _config_value(config, "step_execution", False) or _config_value(config, "streaming_output", False):
            raise ValueError("Timeline sessions require step_execution=false and streaming_output=false.")
        ar = HyNomasARConfig.from_args(custom)
        if not ar.enable_undo:
            raise ValueError("Timeline sessions require ar_enable_undo=true on the served Hy-Nomas stage.")
        return stage_id, ar
    raise ValueError("Timeline sessions require a Hy-Nomas video deployment.")


class TimelineSession:
    def __init__(
        self,
        websocket: WebSocket,
        session: ARDiffusionSession[OmniRequestOutput],
        encode_segment: Callable[[OmniRequestOutput], tuple[int, int, bytes]],
        *,
        max_command_size: int,
        timeout: float,
    ):
        self.websocket = websocket
        self.session = session
        self.encode_segment = encode_segment
        self.max_command_size = max_command_size
        self.timeout = timeout
        self.revision = 0
        self.frame_end = 0
        self.last_frame_start: int | None = None

    async def send(self, message_type: str, **fields: Any) -> None:
        await asyncio.wait_for(
            self.websocket.send_json(
                {
                    "type": message_type,
                    "request_id": self.session.session_id,
                    "timeline_revision": self.revision,
                    **fields,
                }
            ),
            timeout=self.timeout,
        )

    async def run(self, config: dict[str, Any]) -> None:
        await self.send("video.start", format="m4s", fps=24, config=config)

        packets: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1)
        reader = asyncio.create_task(self.receive_packets(packets))
        commands = asyncio.create_task(self.run_commands(packets))
        try:
            done, _ = await asyncio.wait({reader, commands}, return_when=asyncio.FIRST_COMPLETED)
            if reader in done:
                await reader
            else:
                await commands
        finally:
            with anyio.CancelScope(shield=True):
                for task in (reader, commands):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(reader, commands, return_exceptions=True)

    async def receive_packets(self, packets: asyncio.Queue[dict[str, Any]]) -> None:
        while True:
            packet = await self.websocket.receive()
            if packet["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(packet["code"])
            try:
                packets.put_nowait(packet)
            except asyncio.QueueFull as exc:
                raise ValueError("Wait for the current timeline reply before sending another command.") from exc

    async def run_commands(self, packets: asyncio.Queue[dict[str, Any]]) -> None:
        while True:
            packet = await asyncio.wait_for(packets.get(), timeout=self.timeout)
            raw = packet.get("text")
            if raw is None or len(raw) > self.max_command_size:
                await self.send("error", code="invalid_command", message="Expected a bounded text command.")
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                msg = None
            if not isinstance(msg, dict):
                await self.send("error", code="invalid_command", message="Expected a JSON object.")
            elif msg.get("type") == "session.stop":
                return
            elif msg.get("type") == "session.undo":
                await asyncio.wait_for(self.undo(msg.get("timeline_revision")), timeout=self.timeout)
            elif msg.get("type") == "session.next":
                await asyncio.wait_for(self.next_segment(msg), timeout=self.timeout)
            else:
                await self.send("error", code="invalid_command", message="Unrecognized timeline command.")

    async def next_segment(self, msg: dict[str, Any]) -> None:
        prompt = msg.get("prompt")
        if msg.keys() - {"type", "prompt", "camera_trajectory"}:
            await self.send("error", code="invalid_command", message="Unexpected session.next fields.")
            return
        if prompt is not None and (not isinstance(prompt, str) or not prompt.strip() or "|||" in prompt):
            await self.send("error", code="invalid_command", message="Each session.next accepts one nonempty prompt.")
            return
        controls: tuple[ARDiffusionControlInput, ...] = ()
        if "camera_trajectory" in msg:
            trajectory = msg["camera_trajectory"]
            if trajectory is not None and (not isinstance(trajectory, str) or not trajectory.strip()):
                await self.send("error", code="invalid_command", message="camera_trajectory must be a string or null.")
                return
            controls = (
                ARDiffusionControlInput(
                    track="camera", schema="hy_nomas.camera.v1", data={"camera_trajectory": trajectory}
                ),
            )
        if prompt is not None or controls:
            await self.session.accept_event(
                ARDiffusionSessionEvent(event_id=self.revision + 1, prompt=prompt, controls=controls)
            )
        result = await self.session.next_chunk()
        frame_start, num_frames, media = await asyncio.to_thread(self.encode_segment, result)
        if frame_start != self.frame_end:
            raise RuntimeError("The Hy-Nomas worker returned a discontinuous timeline.")
        self.revision += 1
        self.last_frame_start = frame_start
        self.frame_end = frame_start + num_frames
        await self.send(
            "video.chunk_metadata",
            kind="media",
            frame_start=frame_start,
            num_frames=num_frames,
            byte_length=len(media),
            generation_chunk_index=self.session.chunk_index - 1,
        )
        await self.websocket.send_bytes(media)

    async def undo(self, expected_revision: object) -> None:
        if type(expected_revision) is not int or expected_revision != self.revision:
            await self.send(
                "error", code="stale_revision", message="Undo requires the current integer timeline_revision."
            )
            return
        if self.last_frame_start is None:
            frame_start = None
        else:
            frame_start = await self.session.undo_last_segment()
        if frame_start is None:
            await self.send("error", code="undo_unavailable", message="The last segment has no retained undo state.")
            return
        if frame_start != self.last_frame_start:
            raise RuntimeError("The Hy-Nomas worker restored a different media boundary.")
        self.revision += 1
        self.frame_end = frame_start
        self.last_frame_start = None
        await self.send("video.timeline_replace", frame_start=frame_start)

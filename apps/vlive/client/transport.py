# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Only integration point with the upstream WebSocket client."""

import asyncio
import base64
import json
from dataclasses import dataclass
from pathlib import Path

from websockets.asyncio.client import connect

from apps.vlive.core.audio.pcm import PACKET_MS, UNIT_MS
from apps.vlive.core.audio.speech import CLIENT_VAD
from apps.vlive.core.desktop import actions
from apps.vlive.core.desktop.actions import INSTRUCTIONS, require
from vllm_omni.clients.duplex import DuplexClient, SessionConfig


@dataclass(frozen=True)
class Endpoint:
    label: str
    port: int
    gateway: bool
    observe_only: bool = False

    def __post_init__(self):
        require(not self.observe_only or not self.gateway)
        require(0 < self.port < 65536)

    @property
    def tools(self):
        return actions

    def validate(self, caps, *, control=True):
        require(not (control and self.observe_only))
        require(caps["implementation_level"] == ("vlive_prefix" if self.gateway else "model_native_duplex"))
        require(
            {"audio", "video"} <= set(caps["optional_input_modalities"])
            and "text" in caps["supported_output_modalities"]
        )
        require(caps["supports_independent_io_streams"] is True)
        if control or self.gateway:
            require(caps["tool_mode"] == "declared")
        elif self.observe_only or caps.get("tool_mode") != "declared":
            require(
                caps.get("supports_model_native_turn_policy") is True and caps.get("requires_model_runner_kv") is True
            )
        period = caps["chunk_period_ms"]
        require(type(period) is int and period > 0 and period % PACKET_MS == 0)
        if self.gateway:
            require(caps.get("vlive_vad") == CLIENT_VAD)
            require(period == UNIT_MS and caps["function_call_output_continuation"] == "automatic")
        return period // PACKET_MS


class Options(SessionConfig):
    def __init__(self, endpoint, control, records):
        require(not (control and endpoint.observe_only))
        super().__init__(modalities=("text",))
        self.options = json.loads((Path(__file__).parents[1] / "contract.json").read_text())["session"]
        if endpoint.gateway:
            self.options["vlive_vad"] = CLIENT_VAD
            self.options["context_resume"] = True
            if control or records.log:
                self.options["input_audio_transcription"] = dict(model="vlive-solo")
            if control:
                self.options["task_memory"] = records.history if records.path else []
        if control:
            tools = actions.declarations(semantic=True)
            self.options.update(
                instructions=INSTRUCTIONS,
                tools=[
                    dict(type="function", **f) for f in tools if not (endpoint.gateway and f["name"] == "inspect_ui")
                ],
            )

    def to_session_payload(self, *, model):
        return self.options.copy()


@dataclass
class Ticket:
    session: str
    token: str
    generation: int
    audio: int = 0
    video: int = 0


async def local_socket(url):
    return await connect(url, proxy=None, max_size=16 << 20, open_timeout=10, close_timeout=2)


class LiveClient(DuplexClient):
    """Suspend only inert context. Never replay old device proposals."""

    def __init__(self, endpoint, control, records, previous):
        super().__init__(
            f"ws://127.0.0.1:{endpoint.port}/v1/realtime?duplex=1",
            model="",
            config=Options(endpoint, control, records),
            connect=local_socket,
            reconnect=None,
            heartbeat_interval_s=None,
            handshake_timeout_s=10,
        )
        self.previous = previous
        self.ticket = None

    async def audio_packet(self, index, pcm, frame, marks=None):
        fields = {"event_id": f"a{index}"}
        if marks is not None:
            fields["vlive_vad"] = marks
        images = None
        if frame:
            fields.update(frame_id=frame.id, max_slice_nums=1)
            images = [base64.b64encode(frame.jpeg).decode()]
            if frame.after_action is not None:
                fields["vlive_after_action"] = frame.after_action
            if frame.ui:
                fields["desktop_state"] = frame.ui
        await self.append_audio(pcm, video_frames=images, extra_fields=fields)

    async def video_packet(self, frame):
        await self.send(
            dict(
                type="input_audio_buffer.append",
                event_id=frame.id,
                video_frames=[base64.b64encode(frame.jpeg).decode()],
                max_slice_nums=1,
            )
        )

    async def __aenter__(self):
        old = self.previous
        if old:
            await self.resume_context(old.session, old.token)
        else:
            await super().__aenter__()
        try:
            if self.session_info.get("capabilities", {}).get("context_resume"):
                generation = self.attachment_generation
                require(self.resume_token and self.session_id and generation and generation > 0)
                if old:
                    require(generation > old.generation and self.resume_token != old.token)
                self.ticket = Ticket(
                    self.session_id, self.resume_token, generation, old.audio if old else 0, old.video if old else 0
                )
            return self
        except BaseException:
            await self.detach()
            raise

    async def shutdown(self):
        try:
            async with asyncio.timeout(4):
                await self.close(timeout_s=3)
        finally:
            await self.detach()

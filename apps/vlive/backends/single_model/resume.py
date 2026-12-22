# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resume only detached context. Never journal or replay computer actions."""

import asyncio
from dataclasses import dataclass

from aiohttp import web

from vllm_omni.entrypoints.duplex.realtime_input import parse_resume_request
from vllm_omni.entrypoints.duplex.session_attachment import DuplexSessionAttachmentRegistry, InvalidResumeTokenError
from vllm_omni.protocol.duplex import RealtimeProtocolError
from vllm_omni.protocol.duplex.events import SessionResumed

from .omni_memory import OmniTaskContext


@dataclass
class Checkpoint:
    info: dict
    tools: list
    transcribe: bool
    memory: OmniTaskContext | None
    packet: int = 0
    frame_index: int = 0


class ResumeStore:
    def __init__(self, grace: float = 30, limit: int = 16):
        if limit < 1:
            raise ValueError("Expected positive session capacity")
        self.registry = DuplexSessionAttachmentRegistry(replay_ttl_s=grace, replay_max_bytes_per_session=4096)
        self.grace = grace
        self.limit = limit
        self.pending: dict[str, tuple[Checkpoint, asyncio.TimerHandle]] = {}

    async def expire(self, sid: str, expiry: asyncio.TimerHandle) -> None:
        if sid in self.pending and self.pending[sid][1] is expiry:
            del self.pending[sid]
            await self.registry.close(sid)

    async def detach(self, state: Checkpoint, generation: int) -> None:
        sid = state.info["id"]
        if not await self.registry.detach(sid, attachment_generation=generation):
            return
        if len(self.pending) >= self.limit:
            oldest = next(iter(self.pending))
            self.pending.pop(oldest)[1].cancel()
            await self.registry.close(oldest)
        expiry = asyncio.get_running_loop().call_later(
            self.grace, lambda: asyncio.create_task(self.expire(sid, expiry))
        )
        self.pending[sid] = state, expiry

    async def resume(self, update: dict, ws: web.WebSocketResponse):
        req = parse_resume_request(update)
        if not req or req.last_received_server_event_seq != 0 or isinstance(req.last_received_server_event_seq, bool):
            raise RealtimeProtocolError("Expected a context-only resume", code="invalid_resume")
        sid = req.session_id

        entry = self.pending.pop(sid, None)
        if not entry:
            raise RealtimeProtocolError("Session unavailable", code="resume_unavailable")
        state, expiry = entry

        if expiry.when() <= asyncio.get_running_loop().time():
            expiry.cancel()
            await self.registry.close(sid)
            raise RealtimeProtocolError("Session unavailable", code="resume_unavailable")

        def activate(token, generation):
            return SessionResumed(
                session_id=sid, session=state.info, resume_token=token.plaintext, attachment_generation=generation
            ).to_realtime()

        try:
            async with asyncio.timeout(5):
                attached = await self.registry.resume(
                    sid,
                    resume_token=req.resume_token,
                    last_received_server_event_seq=0,
                    send=ws.send_json,
                    close=lambda _: ws.close(),
                    activation_payload_factory=activate,
                )
        except (Exception, asyncio.CancelledError) as exc:
            self.pending[sid] = entry
            if expiry.when() <= asyncio.get_running_loop().time():
                await self.expire(sid, expiry)
            if isinstance(exc, InvalidResumeTokenError):
                raise RealtimeProtocolError("Session unavailable", code="resume_unavailable") from None
            raise
        expiry.cancel()
        return state, attached.attachment_generation

    async def shutdown(self, app: web.Application) -> None:
        while self.pending:
            sid, (_, expiry) = self.pending.popitem()
            expiry.cancel()
            await self.registry.close(sid)


STORE = web.AppKey("vlive_resume", ResumeStore)

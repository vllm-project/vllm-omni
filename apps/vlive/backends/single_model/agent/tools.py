# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""In-process Duplex transport between the single-model session and the Mac."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from time import monotonic

from vllm_omni.clients.duplex import DuplexClientBase, wrap_event
from vllm_omni.clients.tool_calls import DuplexToolRunner
from vllm_omni.engine.duplex.session.tool_calls import (
    ToolCallAcceptance,
    ToolCallLedger,
    ToolCallOrigin,
    ToolCallRegistrationError,
)
from vllm_omni.protocol.duplex.events import OutputItemDone, SessionClosed, SessionCreated

Deliver = Callable[[dict], Awaitable[None]]


@dataclass
class PendingCall:
    call_id: str
    event: dict
    deliver: Deliver
    receipt: asyncio.Future[str]
    settled: asyncio.Event = field(default_factory=asyncio.Event)
    sent: bool = False


class DesktopTools(DuplexClientBase):
    """One outstanding desktop action per session. Only the runner sends it to Mac."""

    def __init__(self, tools: list[dict], send: Deliver, timeout: float = 10) -> None:
        super().__init__(model="vlive-solo")
        self.ledger = ToolCallLedger(max_calls=4096, clock=monotonic)
        self.to_mac = send
        self.timeout = timeout
        self.pending: PendingCall | None = None
        self.runner = DuplexToolRunner(self, {t["function"]["name"]: self.execute for t in tools})

    async def _open(self) -> None:
        self.worker = asyncio.create_task(self.runner.run())

    async def _teardown(self) -> None:
        self.interrupt()
        await self.worker
        self.ledger.close()

    async def _send_command(self, payload: dict) -> None:
        kind = payload["type"]
        if kind == "session.update":
            info = dict(id=self.session_id or "local", capabilities=dict(function_call_output_continuation="automatic"))
            await self._dispatch(SessionCreated(session_id=info["id"], session=info).to_realtime())
        elif kind == "session.close":
            await self._dispatch(SessionClosed(session_id=self.session_id or "local").to_realtime())
        elif kind in ("function_call.cancel", "conversation.item.create"):
            pending = self.pending
            item = payload if kind == "function_call.cancel" else payload["item"]
            if pending and item["call_id"] == pending.call_id:
                self.pending = None
                try:
                    await pending.deliver(payload)
                finally:
                    pending.settled.set()

    def register(self, call_id: str, epoch: int, packet: int, response_id: str) -> bool:
        try:
            self.ledger.register(
                ToolCallOrigin(call_id=call_id, epoch=epoch, turn_id=packet, response_id=response_id, item_id=call_id)
            )
        except ToolCallRegistrationError:
            return False
        return True

    def settle(self, call_id: str, epoch: int) -> bool:
        candidate = self.ledger.begin_accept(call_id)
        return isinstance(candidate, ToolCallAcceptance) and self.ledger.commit_accept(candidate, epoch=epoch)

    def submit(self, event: dict, deliver: Deliver) -> None:
        """Register synchronously so immediate interruption can settle the call."""
        if self.pending is not None:
            raise RuntimeError("a desktop call is already pending")
        response = event["response"]
        item = response["output"][0]
        self.pending = PendingCall(item["call_id"], event, deliver, asyncio.get_running_loop().create_future())
        self.runner.handle_event(wrap_event(OutputItemDone(response_id=response["id"], item=item).to_realtime()))

    async def execute(self, arguments: dict) -> str:
        pending = self.pending
        if pending is None:
            raise asyncio.CancelledError

        async with asyncio.timeout(self.timeout):
            pending.sent = True
            await self.to_mac(pending.event)
            return await pending.receipt

    def interrupt(self) -> None:
        pending, self.pending = self.pending, None
        if pending:
            pending.receipt.cancel()
            pending.settled.set()
            self.runner.handle_event(
                wrap_event(
                    dict(type="duplex.function_call.settled", event=dict(call_id=pending.call_id, state="cancelled"))
                )
            )

    async def receive(self, event: dict) -> None:
        item = event["item"]
        pending = self.pending
        if (
            pending is None
            or not pending.sent
            or pending.receipt.done()
            or item.get("type") != "function_call_output"
            or item.get("call_id") != pending.call_id
        ):
            return
        output = item.get("output")
        if isinstance(output, str):
            pending.receipt.set_result(output)
        else:
            pending.receipt.set_exception(ValueError("invalid desktop receipt"))

        async with asyncio.timeout(self.timeout):
            await pending.settled.wait()

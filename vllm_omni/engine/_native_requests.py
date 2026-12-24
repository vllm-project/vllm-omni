# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-queue port of the orchestrator hosts selected by ``OMNI_CONTROL_BACKEND=rust``.

``_omni_control.RequestDriver`` decides how each request-queue message is
handled. The Rust driver awaits the queue and the host effects on the
running asyncio loop. Import this module only after
``vllm_omni.engine.orchestrator`` has loaded.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from vllm_omni.engine.messages import (
    AddCompanionRequestMessage,
    EngineQueueMessage,
    NextStageInputMessage,
    RegisterRemoteReplicaMessage,
    ShutdownRequestMessage,
    UnregisterRemoteReplicaMessage,
)

if TYPE_CHECKING:
    from vllm_omni.engine.shared_request_queue import SharedRequestQueue


class NativeRequestPort:
    """Request-queue entry points of an orchestrator host driven by ``RequestDriver``.

    The host provides the existing request handlers, plus
    ``_handle_append_text(msg)`` and ``_enqueue_interaction(msg)``, and sets
    ``_native_duplex`` when it is a duplex orchestrator. Place this class
    before the orchestrator base in the host's bases.
    """

    _native_request_classes: tuple[type[EngineQueueMessage], ...] = (
        NextStageInputMessage,
        AddCompanionRequestMessage,
        RegisterRemoteReplicaMessage,
        UnregisterRemoteReplicaMessage,
        ShutdownRequestMessage,
    )
    _native_control: Any
    _shared_requests: SharedRequestQueue | None
    _native_abort_latches: dict[str, list[asyncio.Future[None]]] | None
    request_async_queue: Any

    async def _drive_native(self, driver: Any) -> None:
        await self._native_control.drive(driver, self)

    async def _request_handler(self) -> None:
        """Handle request-queue messages until a shutdown message is received."""
        driver = self._native_control.RequestDriver()
        try:
            await self._drive_native(driver)
        finally:
            if driver.deferred:
                self._native_discard_deferred(driver.drain_deferred())

    async def _dispatch_message(self, msg: EngineQueueMessage) -> bool:
        """Handle a request message by the native routing; return True when consumed."""
        driver = self._native_control.RequestDriver.for_message(msg)
        await self._drive_native(driver)
        return bool(driver.consumed)

    async def _native_shared_submission(self, msg: AddCompanionRequestMessage) -> None:
        """Dispatch a companion while its parent holds the shared admission slot."""
        assert self._shared_requests is not None
        async with self._shared_requests.submission(msg.parent_id) as allowed:
            if allowed:
                await self._dispatch_message(msg)

    async def _native_receive_released(self, request_ids: list[str]) -> EngineQueueMessage | None:
        """Return the next request-queue message, or None once abort cleanup releases any of ``request_ids``.

        The queue read is cancelled when a release or a cancellation of this
        call comes first, which leaves its message on the queue.
        """
        latches = getattr(self, "_native_abort_latches", None) or {}
        held = {latch for request_id in request_ids for latch in latches.get(request_id, ())}
        if not held:
            return None
        receive = asyncio.ensure_future(self.request_async_queue.get())
        try:
            await asyncio.wait((receive, *held), return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            receive.cancel()
            raise
        if not receive.done():
            receive.cancel()
            await asyncio.wait((receive,))
        if receive.cancelled():
            return None
        return receive.result()

    def _native_discard_deferred(self, messages: Iterable[EngineQueueMessage]) -> None:
        """Release the frontend-owned artifacts of request messages dropped at shutdown."""
        from vllm_omni.engine.orchestrator import cleanup_request_artifact_dirs

        for message in messages:
            artifact_dirs = getattr(message, "request_artifact_dirs", None)
            if artifact_dirs:
                cleanup_request_artifact_dirs(artifact_dirs)

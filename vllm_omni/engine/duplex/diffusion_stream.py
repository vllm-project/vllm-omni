# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Duplex sessions on a step-execution diffusion stage.

The session's stage request is one streaming diffusion request. Its first
append opens it; every later append is an interaction on it, the same
``submit_interaction`` path the realtime video endpoint uses. The pipeline
holds the request at a chunk boundary (``ar_diffusion_step_wait``) while it has
no input, so the request lives until the session or its epoch ends.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, cast

from vllm.logger import init_logger

from vllm_omni.diffusion.data import (
    STREAM_UNIT_CONDITION_KEY,
    STREAM_UNIT_PREPARED_KEY,
    is_diffusion_request_started_output,
)
from vllm_omni.engine.duplex.contracts import DuplexStageSubmission
from vllm_omni.engine.orchestrator import OrchestratorRequestState, stamp_stage_submit
from vllm_omni.engine.stage_pool import StagePool
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniInteractionEvent, OmniInteractionPrompt

logger = init_logger(__name__)

MAX_PENDING_CONTROLS = 64
StreamErrorHandler = Callable[[int, str, Exception], Awaitable[None]]


@dataclass(slots=True)
class _Stream:
    """One open streaming request and the appends still on their way to it."""

    stage_id: int
    started: bool = False
    num_appends: int = 1
    pending_controls: int = 0
    pending: deque[tuple[bool, OmniInteractionPrompt]] = field(default_factory=deque)
    sender: asyncio.Task[None] | None = None


class DuplexDiffusionStreams:
    """Feed session appends to their streaming diffusion requests."""

    def __init__(self, stage_pools: list[StagePool], on_error: StreamErrorHandler) -> None:
        self._stage_pools = stage_pools
        self._on_error = on_error
        self._streams: dict[str, _Stream] = {}

    @property
    def open_request_ids(self) -> tuple[str, ...]:
        return tuple(self._streams)

    def controls_full(self, request_id: str) -> bool:
        stream = self._streams.get(request_id)
        return stream is not None and stream.pending_controls >= MAX_PENDING_CONTROLS

    async def submit(
        self,
        submission: DuplexStageSubmission,
        request_state: OrchestratorRequestState,
        *,
        pinned_replica_id: int | None,
    ) -> int:
        """Open the request with its first append, or queue a later one; return its replica."""
        context = submission.context
        request_id = context.request_id
        pool = self._stage_pools[context.stage_id]
        stream = self._streams.get(request_id)
        if stream is not None:
            replica_id = pool.get_bound_replica_id(request_id)
            if replica_id is None:
                raise RuntimeError(f"diffusion stream {request_id} lost its replica")
            stream.num_appends += 1
            stream.pending_controls += int(submission.condition_only)
            event = {key: submission.prompt[key] for key in ("prompt", "multi_modal_data") if key in submission.prompt}
            interaction = OmniInteractionPrompt(
                event_id=f"{request_id}-append{stream.num_appends}", event=cast(OmniInteractionEvent, event)
            )
            stream.pending.append((submission.condition_only, interaction))
            stamp_stage_submit(request_state, context.stage_id, refresh=True)
            self._send_pending(request_id, stream)
            return replica_id
        if submission.already_submitted:
            raise RuntimeError(f"diffusion stream {request_id} has already ended")

        params = OmniDiffusionSamplingParams.from_params(context.stage_sampling_params).clone()
        params.emit_request_lifecycle = True
        request_state.streaming.enabled = True
        self._streams[request_id] = _Stream(context.stage_id, pending_controls=int(submission.condition_only))
        stamp_stage_submit(request_state, context.stage_id, refresh=True)
        try:
            return await pool.submit_initial(
                request_id,
                request_state,
                dict(submission.prompt),
                params_override=params,
                pinned_replica_id=pinned_replica_id,
            )
        except BaseException:
            self._streams.pop(request_id, None)
            raise

    def claim_outputs(self, outputs: list[Any], on_condition: Callable[[str, dict], None] | None) -> list[Any]:
        """Route control receipts separately and mark rendered chunks as finished segments."""
        routed: list[Any] = []
        for output in outputs:
            request_id = getattr(output, "request_id", None)
            if not isinstance(request_id, str) or (stream := self._streams.get(request_id)) is None:
                routed.append(output)
                continue
            stream.started = True
            self._send_pending(request_id, stream)
            if is_diffusion_request_started_output(output):
                continue
            if getattr(output, "error", None) is None:
                custom = getattr(output, "custom_output", None)
                if isinstance(custom, dict):
                    result = custom.get(STREAM_UNIT_CONDITION_KEY)
                    if on_condition is not None and isinstance(result, dict):
                        on_condition(request_id, result)
                    if STREAM_UNIT_PREPARED_KEY in custom:
                        if custom[STREAM_UNIT_PREPARED_KEY] and stream.pending_controls:
                            stream.pending_controls -= 1
                        continue
                output.is_segment_finished = True
            routed.append(output)
        return routed

    def discard_pending_input(self, request_id: str) -> int:
        stream = self._streams.get(request_id)
        if stream is None:
            return 0
        count = len(stream.pending)
        stream.pending = deque(item for item in stream.pending if item[0])
        return count - len(stream.pending)

    def detach(self, request_ids: list[str]) -> list[str]:
        """Stop feeding the open streams among ``request_ids`` and return them; the caller aborts them."""
        detached = []
        for request_id in request_ids:
            stream = self._streams.pop(request_id, None)
            if stream is None:
                continue
            if stream.sender is not None and stream.sender is not asyncio.current_task():
                stream.sender.cancel()
            detached.append(request_id)
        return detached

    def _send_pending(self, request_id: str, stream: _Stream) -> None:
        if not stream.started or not stream.pending:
            return
        if stream.sender is None or stream.sender.done():
            stream.sender = asyncio.create_task(self._send(request_id, stream), name=f"duplex-diffusion-{request_id}")

    async def _send(self, request_id: str, stream: _Stream) -> None:
        pool = self._stage_pools[stream.stage_id]
        try:
            while stream.pending:
                _, interaction = stream.pending.popleft()
                await pool.submit_interaction(request_id, interaction)
        except Exception as exc:
            logger.warning("Append to diffusion stream %s failed: %s", request_id, exc)
            await self._on_error(stream.stage_id, request_id, exc)


__all__ = ["DuplexDiffusionStreams"]

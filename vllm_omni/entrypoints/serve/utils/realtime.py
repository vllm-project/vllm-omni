# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""WebSocket admission during Realtime startup."""

import asyncio

from fastapi import WebSocket
from vllm.logger import init_logger

logger = init_logger(__name__)

# First-request compiles (Triton mRoPE, vision pos-embed, Talker torch.compile,
# Code2Wav) landed ~30–40 s after the socket was already "ready" on a cold
# process, then the short reply still has to be spoken. Hold clients past that.
# The probe sends one commit and then only receives, so the throwaway session's
# idle timeout must cover this same wait or the server drops the socket first.
DUPLEX_WARMUP_CLIENT_WAIT_S = 180


async def wait_for_duplex_warmup(websocket: WebSocket) -> None:
    """Wait at most ``DUPLEX_WARMUP_CLIENT_WAIT_S`` (180 s) for startup warmup.

    Single-frontend probes mark their connection with ``vllm_omni_warmup=1``.
    Multiple frontends use local engine probes, so no connection bypasses the gate.
    """
    warmup_done = getattr(websocket.app.state, "duplex_warmup_done", None)
    if warmup_done is None or warmup_done.is_set():
        return
    # Multiple frontends use local probes that never enter through a websocket,
    # so only single-frontend probes may bypass the wait.
    if (
        int(getattr(websocket.app.state, "api_server_count", 1) or 1) == 1
        and websocket.query_params.get("vllm_omni_warmup") == "1"
    ):
        return
    try:
        await asyncio.wait_for(warmup_done.wait(), timeout=DUPLEX_WARMUP_CLIENT_WAIT_S)
    except (TimeoutError, asyncio.TimeoutError):
        logger.warning(
            "Duplex warmup still running after %d s; admitting the client anyway.",
            DUPLEX_WARMUP_CLIENT_WAIT_S,
        )

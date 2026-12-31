# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Drive one resumable AsyncOmni request with ordered 400 ms chunks."""

import asyncio
from collections.abc import AsyncIterable, AsyncIterator
from contextlib import aclosing

import numpy as np
from vllm.engine.protocol import StreamingInput
from vllm.sampling_params import RequestOutputKind, SamplingParams

from .protocol import MAX_OUTPUT, Decision
from .session import ThinkerSession


async def stream_thinker(
    engine, request_id: str, session: ThinkerSession, chunks: AsyncIterable[tuple[np.ndarray, str]]
) -> AsyncIterator[Decision]:
    """Consume (normalized mono PCM, feedback) pairs. One call owns one session."""
    from .self_spec import CheckpointThinker

    if isinstance(engine, CheckpointThinker):
        async with aclosing(engine.stream(session, chunks)) as decisions:
            async for decision in decisions:
                yield decision
        return
    ready = asyncio.Event()
    params = SamplingParams(
        temperature=0,
        max_tokens=MAX_OUTPUT,
        detokenize=False,
        stop_token_ids=[session.protocol.end],
        output_kind=RequestOutputKind.DELTA,
    )

    async def inputs():
        async for samples, feedback in chunks:
            session.append(samples, feedback)
            ready.clear()
            yield StreamingInput(prompt=session.streaming_prompt())
            # Never enqueue another append until the previous segment has
            # actually stopped and its full token history is available.
            await ready.wait()

    block: list[int] = []
    try:
        outputs = engine.generate(prompt=inputs(), request_id=request_id, sampling_params_list=[params])
        async with aclosing(outputs):
            async for response in outputs:
                for completion in response.outputs:
                    block.extend(completion.token_ids)
                    if block and block[-1] == session.protocol.end:
                        decision = session.commit(block)
                        block = []
                        yield decision
                        ready.set()
                    elif (
                        len(block) >= MAX_OUTPUT or completion.finish_reason is not None and session.pending is not None
                    ):
                        raise ValueError("Thinker stopped without im_end")
        if block or session.pending is not None:
            raise ValueError("Incomplete Thinker stream")
    finally:
        session.close()

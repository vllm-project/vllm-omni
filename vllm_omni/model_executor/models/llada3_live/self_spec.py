# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional single-session Thinker using the published bidirectional KDA backend."""

import asyncio
from contextlib import closing


class CheckpointThinker:
    """Keep the preview, causal verification and accepted-prefix commit on one backend."""

    def __init__(self, model, mode="self_spec"):
        if mode not in ("ar", "self_spec"):
            raise ValueError("Expected ar or self_spec")
        self.model = model
        self.mode = mode

    @classmethod
    def from_pretrained(cls, path, mode="self_spec"):
        # Require an explicit local installation of the official Thinker source.
        # Never execute code from a downloaded weight directory.
        from llada_live_thinker import LLaDA3LiveForConditionalGeneration

        model = LLaDA3LiveForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype="auto", device_map={"": 0}
        ).eval()
        return cls(model, mode)

    def open(self, tokenizer, capacity, system_prompt=None):
        return self.model.new_duplex_session(
            tokenizer, capacity=capacity, system_prompt=system_prompt, mode=self.mode, sampling="greedy"
        )

    async def stream(self, session, chunks):
        if session.closed or session.pending or session.audio:
            raise ValueError("Expected a fresh Thinker session")
        try:
            tokenizer = session.protocol.tokenizer
            with closing(self.open(tokenizer, session.capacity, session.system_prompt)) as backend:
                if backend.protocol.system_ids(backend.prompt["text"]) != session.tokens:
                    raise ValueError("Thinker system prefix mismatch")
                # The official backend already maintains the Left8 audio window.
                async for audio, feedback in chunks:
                    ids, _ = session.protocol.chunk(backend.audio.seen == 0, feedback)
                    step = asyncio.create_task(asyncio.to_thread(backend.step, audio, prefix=feedback))
                    try:
                        result = await asyncio.shield(step)
                    except asyncio.CancelledError:
                        # Cancelling a thread future doesn't stop in-flight cache writes.
                        await asyncio.gather(step, return_exceptions=True)
                        raise
                    output = result["token_ids"]
                    if result["cache_tokens"] != len(session.tokens) + len(ids) + len(output):
                        raise ValueError("Incorrect Thinker cache boundary")
                    decision = session.protocol.parse(output)
                    session.tokens.extend(ids)
                    session.tokens.extend(output)
                    yield decision
        finally:
            session.close()

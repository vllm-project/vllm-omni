# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression for the admission barrier used by the routed-experts GPU tests."""

import asyncio
from types import SimpleNamespace

import pytest

from tests.e2e.offline_inference.test_ar_routed_experts import _generate_batch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SPECS = [("short", [1], 1), ("long", [2], 3)]


class _Stage:
    """Model an ADD sent by the client before it is processed by the stage."""

    def __init__(self):
        self.engine = SimpleNamespace(stage_clients=[self])
        self.paused = False
        self.long_sent = asyncio.Event()
        self.admit_long = asyncio.Event()
        self.resumed = asyncio.Event()
        self.sent: asyncio.Queue[str] = asyncio.Queue()
        self.admitted: list[str] = []
        self.admitted_at_resume: list[str] | None = None
        self.request_states: dict[str, SimpleNamespace] = {}

    async def add_request_async(self, request):
        request_id = self.request_states[request.external_req_id].external_request_id
        self.sent.put_nowait(request_id)
        if request_id == "long":
            self.long_sent.set()

    async def is_scheduler_paused_async(self):
        request_id = self.sent.get_nowait()
        if request_id == "long":
            await self.admit_long.wait()
        self.admitted.append(request_id)
        return self.paused

    async def _engine_core_rpc(self, method, *, args=(), stage_ids, timeout):
        assert stage_ids == [0]
        if method == "pause_scheduler":
            assert args == ("keep", False)
            self.paused = True
        else:
            assert method == "resume_scheduler"
            self.admitted_at_resume = self.admitted.copy()
            self.paused = False
            self.resumed.set()

    async def generate(self, *, prompt, request_id, **kwargs):
        internal_id = f"{request_id}-1234abcd"
        self.request_states[internal_id] = SimpleNamespace(external_request_id=request_id)
        try:
            await self.add_request_async(SimpleNamespace(request_id=internal_id, external_req_id=internal_id))
            if self.paused:
                await self.resumed.wait()
            yield SimpleNamespace(
                request_id=request_id,
                finished=True,
                error=None,
                prompt_token_ids=prompt["prompt_token_ids"],
                outputs=[SimpleNamespace(finish_reason="length")],
            )
        finally:
            del self.request_states[internal_id]


async def test_batch_stays_paused_until_the_last_request_reaches_stage(monkeypatch):
    stage = _Stage()
    batch = asyncio.create_task(_generate_batch(stage, SPECS, monkeypatch))
    try:
        await asyncio.wait_for(stage.long_sent.wait(), timeout=2)
        assert stage.paused, "The stage started scheduling before the last ADD was processed"
        assert stage.admitted == ["short"]
        stage.admit_long.set()
        replies = await asyncio.wait_for(batch, timeout=2)
    finally:
        batch.cancel()
        await asyncio.gather(batch, return_exceptions=True)

    assert stage.admitted_at_resume == ["short", "long"]
    assert [reply.request_id for reply in replies] == ["short", "long"]


async def test_cancelled_batch_resumes_the_stage_and_cleans_up_submissions(monkeypatch):
    stage = _Stage()
    add_request = stage.add_request_async
    batch = asyncio.create_task(_generate_batch(stage, SPECS, monkeypatch))
    try:
        await asyncio.wait_for(stage.long_sent.wait(), timeout=2)
        batch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await batch
    finally:
        batch.cancel()
        await asyncio.gather(batch, return_exceptions=True)

    assert stage.resumed.is_set()
    assert not stage.request_states
    assert stage.add_request_async == add_request

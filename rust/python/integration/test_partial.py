# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Plugin partial stage forwards of ``DuplexOrchestrator`` under each control backend.

The orchestrator, stage pools and plugin come from the upstream duplex fixtures.
A failing forward goes through the real dead-stage failure and cleanup, and the
session may then register a fresh state under the same request id.
"""

import pytest

from tests.engine import test_duplex_orchestrator as duplex
from vllm_omni.engine.duplex.contracts import DuplexFence, DuplexStageRequestContext, duplex_resource_request_id
from vllm_omni.engine.duplex.plugin import PartialStageForward
from vllm_omni.engine.messages import ErrorMessage

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.parametrize("backend", ["python", "rust"]),
]

STAGES = 4
FENCE = DuplexFence(duplex.SESSION_ID, epoch=0)
REQUEST_ID = duplex_resource_request_id(FENCE, "stage0")
CONTEXT = DuplexStageRequestContext(
    request_id=REQUEST_ID,
    session_id=duplex.SESSION_ID,
    fence=FENCE,
    stage_id=0,
    final_stage_id=STAGES - 1,
    config_generation=0,
    sampling_params=[duplex._SamplingStub() for _ in range(STAGES)],
)


class Harness:
    """Upstream duplex orchestrator recording every inter-stage forward.

    A forward of an output whose text is in ``failing`` runs the real
    ``_forward_to_next_stage`` against a target stage without live replicas.
    With ``rebind``, the session then ensures the request again.
    """

    def __init__(self, monkeypatch, backend, *, failing=(), rebind=False):
        monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
        self.orchestrator, _, _, self.output_q = duplex._build(stages=STAGES, replicas=2)
        assert (self.orchestrator._native_duplex is not None) == (backend == "rust")
        self.forwards = []
        self.followups = 0
        self.failing = set(failing)
        self.rebind = rebind
        self.rebound = None
        self._real_forward = self.orchestrator._forward_to_next_stage
        self.orchestrator._forward_to_next_stage = self._forward
        self.orchestrator._intercept_stage_output = self._no_intercept
        self.orchestrator.async_chunk = True
        self.orchestrator._stage_receives_async_chunks = lambda stage_id: False

    @staticmethod
    async def _no_intercept(*args, **kwargs):
        del args, kwargs
        return False

    async def _forward(self, req_id, stage_id, output, req_state, **kwargs):
        self.forwards.append((stage_id, output.text, kwargs.get("is_final_update"), kwargs.get("src_replica_id")))
        if output.text not in self.failing:
            return
        target = self.orchestrator._resolve_next_stage_id(stage_id, kwargs.get("target_stage_id"))
        pool = self.orchestrator.stage_pools[target]
        pool.live_replica_ids = lambda: []
        try:
            await self._real_forward(req_id, stage_id, output, req_state, **kwargs)
        finally:
            del pool.live_replica_ids
        if self.rebind:
            self.orchestrator.ensure_request(CONTEXT)
            self.rebound = self.orchestrator.request_states[REQUEST_ID]
            self.rebound.finished_stage_ids.add(1)
            self.rebound.stage_submit_ts[2] = 1.0

    def plan(self, plan, followup):
        def followup_for(*args, **kwargs):
            del args, kwargs
            self.followups += 1
            return followup

        plugin = self.orchestrator.plugin
        plugin.plan_partial_stage_output = lambda *args, **kwargs: plan
        plugin.partial_stage_followup = followup_for

    def register(self):
        self.orchestrator.ensure_request(CONTEXT)
        return self.orchestrator.request_states[REQUEST_ID]

    def errors(self):
        messages = [self.output_q.get_nowait() for _ in range(self.output_q.qsize())]
        return [(m.request_id, m.stage_id) for m in messages if isinstance(m, ErrorMessage)]

    def assert_rebound_untouched(self, stale):
        if not self.rebind:
            assert REQUEST_ID not in self.orchestrator.request_states
            return
        current = self.orchestrator.request_states[REQUEST_ID]
        assert current is self.rebound and current is not stale
        assert current.finished_stage_ids == {1}
        assert current.stage_submit_ts == {2: 1.0}
        assert current.skip_legacy_stage_forward is False

    async def close(self):
        await self.orchestrator.session_manager.shutdown()


def _sentence(text, *, finished):
    return duplex._StageView(request_id=REQUEST_ID, finished=finished, text=text)


def _immediate_plan():
    sentence = _sentence("SENTENCE", finished=True)
    return PartialStageForward(output=sentence, is_final_update=True, queue_close_after=True)


def _deferred_plan():
    return PartialStageForward(output=_sentence("SENTENCE", finished=False), is_final_update=False, source_stage_id=0)


def _close(**kwargs):
    return PartialStageForward(output=_sentence("", finished=True), is_final_update=True, close_only=True, **kwargs)


async def test_immediate_partial_forward_submits_sentence_then_close(monkeypatch, backend):
    harness = Harness(monkeypatch, backend)
    try:
        state = harness.register()
        harness.orchestrator.stage_pools[1].bind_request_to_replica(REQUEST_ID, 1)
        harness.plan(_immediate_plan(), _close())

        await harness.orchestrator._route_output(1, 0, _sentence("FULL", finished=True), state, None)

        assert harness.forwards == [(1, "SENTENCE", False, 1), (1, "", True, 1)]
        assert harness.followups == 1
        assert harness.orchestrator.request_states[REQUEST_ID] is state
        assert state.skip_legacy_stage_forward is False
        assert harness.errors() == []
    finally:
        await harness.close()


@pytest.mark.parametrize("rebind", [False, True])
async def test_failed_immediate_partial_forward_skips_close_followup(monkeypatch, backend, rebind):
    harness = Harness(monkeypatch, backend, failing={"SENTENCE"}, rebind=rebind)
    try:
        state = harness.register()
        harness.plan(_immediate_plan(), _close())

        await harness.orchestrator._route_output(1, 0, _sentence("FULL", finished=True), state, None)

        assert harness.forwards == [(1, "SENTENCE", False, 0)]
        assert harness.followups == 0
        assert harness.errors() == [(REQUEST_ID, 2)]
        harness.assert_rebound_untouched(state)
    finally:
        await harness.close()


async def test_deferred_partial_forward_follows_legacy_routing(monkeypatch, backend):
    harness = Harness(monkeypatch, backend)
    try:
        state = harness.register()
        harness.orchestrator.stage_pools[0].bind_request_to_replica(REQUEST_ID, 0)
        harness.orchestrator.stage_pools[1].bind_request_to_replica(REQUEST_ID, 1)
        harness.plan(_deferred_plan(), _close(source_stage_id=0))

        await harness.orchestrator._route_output(1, 1, _sentence("FULL", finished=True), state, None)

        assert harness.forwards == [(1, "FULL", False, 1), (0, "SENTENCE", False, 0), (0, "", True, 0)]
        assert harness.followups == 1
        assert harness.orchestrator.request_states[REQUEST_ID] is state
        assert harness.errors() == []
    finally:
        await harness.close()


@pytest.mark.parametrize("rebind", [False, True])
async def test_failed_legacy_forward_drops_deferred_partial_forward(monkeypatch, backend, rebind):
    harness = Harness(monkeypatch, backend, failing={"FULL"}, rebind=rebind)
    try:
        state = harness.register()
        harness.plan(_deferred_plan(), _close(source_stage_id=0))

        await harness.orchestrator._route_output(1, 1, _sentence("FULL", finished=True), state, None)

        assert harness.forwards == [(1, "FULL", False, 1)]
        assert harness.followups == 0
        assert harness.errors() == [(REQUEST_ID, 2)]
        harness.assert_rebound_untouched(state)
    finally:
        await harness.close()


async def test_unregistered_state_keeps_every_partial_forward_step(monkeypatch, backend):
    harness = Harness(monkeypatch, backend)
    try:
        state = duplex.DuplexOrchestratorRequestState(
            request_id=REQUEST_ID,
            final_stage_id=STAGES - 1,
            session_owned=True,
            sampling_params_list=[duplex._SamplingStub() for _ in range(STAGES)],
        )
        harness.orchestrator.stage_pools[0].bind_request_to_replica(REQUEST_ID, 0)
        harness.orchestrator.stage_pools[1].bind_request_to_replica(REQUEST_ID, 1)
        harness.plan(_deferred_plan(), _close(source_stage_id=0))

        await harness.orchestrator._route_output(1, 1, _sentence("FULL", finished=True), state, None)

        assert harness.forwards == [(1, "FULL", False, 1), (0, "SENTENCE", False, 0), (0, "", True, 0)]
        assert harness.followups == 1
        assert REQUEST_ID not in harness.orchestrator.request_states
        assert harness.errors() == []
    finally:
        await harness.close()

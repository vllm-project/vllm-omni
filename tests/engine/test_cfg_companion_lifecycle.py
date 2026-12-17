# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Deterministic tests for the CFG-companion output lifecycle.

Regression suite for the companion-output race behind the nightly Bagel
failures: ``kv_ready`` used to mark a companion done before its processed
output was stashed, letting the parent dispatch to the diffusion stage with
0/N companion outputs (degraded CFG conditioning, and after an abort a TP
rank desync). The invariant under test: **dispatch to the diffusion stage
never happens with an incomplete companion bundle** — the parent is
re-deferred while outputs are pending and failed when the bundle can no
longer complete.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tests.helpers.stage_metadata import make_stage_metadata
from vllm_omni.engine.cfg_companion_tracker import CfgCompanionTracker
from vllm_omni.engine.messages import AbortRequestMessage, ErrorMessage, StageSubmissionMessage
from vllm_omni.engine.orchestrator import Orchestrator

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


# ───────── tracker-level ordering semantics ─────────


def test_companion_first_then_parent_is_not_deferred():
    tracker = CfgCompanionTracker()
    tracker.register_companion("p", "neg", "p__neg")
    tracker.set_companion_output("p__neg", {"o": 1})
    assert tracker.on_companion_completed("p__neg") is None  # parent not deferred yet
    # Parent arrives afterwards: bundle already complete, no defer needed.
    assert tracker.all_companions_done("p")
    assert tracker.get_companion_outputs("p") == [{"o": 1}]


def test_parent_first_deferred_then_companion_flushes():
    tracker = CfgCompanionTracker()
    tracker.register_companion("p", "neg", "p__neg")
    tracker.defer_parent("p", {"parent": True}, stage_id=0)
    tracker.set_companion_output("p__neg", {"o": 1})
    assert tracker.on_companion_completed("p__neg") == "p"
    deferred = tracker.pop_pending_parent("p")
    assert deferred is not None and deferred["engine_outputs"] == {"parent": True}


def test_duplicate_companion_completion_is_idempotent():
    tracker = CfgCompanionTracker()
    tracker.register_companion("p", "neg", "p__neg")
    tracker.defer_parent("p", {}, stage_id=0)
    tracker.set_companion_output("p__neg", {"o": 1})
    assert tracker.on_companion_completed("p__neg") == "p"
    assert tracker.on_companion_completed("p__neg") is None  # duplicate: no re-flush
    assert tracker.get_companion_outputs("p") == [{"o": 1}]


def test_bundle_survives_resubmission_until_cleanup():
    """get_companion_outputs is non-destructive: a streaming re-submission of
    the parent bundles the complete set again (never a partial/empty one).
    Only cleanup_parent releases the outputs."""
    tracker = CfgCompanionTracker()
    tracker.register_companion("p", "neg", "p__neg")
    tracker.set_companion_output("p__neg", {"o": 1})
    assert tracker.get_companion_outputs("p") == [{"o": 1}]
    assert tracker.get_companion_outputs("p") == [{"o": 1}]  # re-submit: full bundle again
    tracker.cleanup_parent("p")
    assert tracker.get_companion_outputs("p") == []


# ───────── orchestrator-method-level lifecycle ─────────


class _FakePool:
    """Minimal stage pool satisfying _forward_to_next_stage's preamble and cleanup."""

    def __init__(self, stage_type: str = "diffusion") -> None:
        self.stage_type = stage_type
        self.final_output = False
        self.stage_vllm_config = None
        self.stage_client = SimpleNamespace(requires_multimodal_data=False, custom_process_input_func=None)
        self.aborted: list[list[str]] = []
        self.submitted: list[str] = []

    def live_replica_ids(self) -> list[int]:
        # Single always-live replica: these tests cover CFG bundling, not
        # replica death, and the forward path fast-fails on an empty pool.
        return [0]

    async def abort_requests(self, request_ids):
        self.aborted.append(list(request_ids))

    async def submit_initial(self, request_id, *_args, **_kwargs):
        self.submitted.append(request_id)
        return 0

    def release_bindings(self, request_ids):
        pass

    def schedule_release_request_resources(self, request_ids):
        pass


def _make_orchestrator(num_stages: int = 2) -> Orchestrator:
    orch = Orchestrator.__new__(Orchestrator)
    orch._cfg_tracker = CfgCompanionTracker()
    orch.request_states = {}
    orch.stage_pools = [_FakePool("llm"), _FakePool("diffusion")][:num_stages]
    orch.stage_metadata = [
        make_stage_metadata(stage_id=stage_id, stage_type=pool.stage_type)
        for stage_id, pool in enumerate(orch.stage_pools)
    ]
    orch.output_async_queue = asyncio.Queue()
    orch.async_chunk = False
    orch.duplex_control_plane = None
    orch._pd_kv_params = {}
    orch._pd_pair = None
    orch._running_counter = None
    orch._transfer_emitter = None
    orch._cfg_companion_timeout_s = 1.0
    orch._shutdown_event = asyncio.Event()
    return orch


async def _drain_cfg_cleanup_tasks(orch: Orchestrator) -> None:
    tasks = tuple(getattr(orch, "_cfg_companion_cleanup_tasks", ()))
    if tasks:
        await asyncio.gather(*tasks)


def _req_state(final_stage_id: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        final_stage_id=final_stage_id,
        yield_stage_id=None,
        stage_submit_ts={},
        sampling_params_list=[SimpleNamespace(output_kind=None)] * (final_stage_id + 1),
        streaming=SimpleNamespace(enabled=False, segment_finished=False),
        running_counter_registered=False,
        prompt={"prompt": "x"},
        pipeline_timings={},
        trace=None,
    )


@pytest.mark.asyncio
async def test_parent_output_before_companion_message_is_not_forwarded(mocker):
    """A queued CFG companion must block its parent even when the parent
    finishes before the companion message is handled."""
    orch = _make_orchestrator()
    await orch._handle_add_request(
        StageSubmissionMessage(
            type="add_request",
            request_id="p",
            prompt=mocker.Mock(resumable=False, mm_features=None),
            original_prompt={"prompt": "x"},
            output_prompt_text=None,
            sampling_params_list=[object(), object()],
            final_stage_id=1,
            preprocess_ms=0,
            request_timestamp=0,
            enqueue_ts=0,
            cfg_companion_ids={"neg": "p__neg"},
        )
    )
    state = orch.request_states["p"]
    assert orch.stage_pools[0].submitted == ["p"]

    forward = mocker.patch.object(orch, "_forward_to_next_stage", new=mocker.AsyncMock())
    output = mocker.Mock(request_id="p", finished=True, kv_transfer_params=None)
    await orch._route_output(0, 0, output, state, None)

    forward.assert_not_awaited()


@pytest.mark.asyncio
async def test_kv_ready_does_not_mark_companion_done():
    """kv_ready alone must not count a companion as done — only the processed
    output (set_companion_output) may. Guards the original race."""
    orch = _make_orchestrator()
    orch._cfg_tracker.register_companion("p", "neg", "p__neg")
    orch.request_states["p__neg"] = _req_state()

    raw = SimpleNamespace(request_id="p__neg", kv_transfer_params={"kv_ready": True})
    await orch._handle_kv_ready_raw_outputs(0, SimpleNamespace(outputs=[raw]))

    assert not orch._cfg_tracker.all_companions_done("p")
    assert orch._cfg_tracker.pop_pending_parent("p") is None


@pytest.mark.asyncio
async def test_parent_kv_ready_defers_until_companion_outputs_stashed():
    """Parent kv_ready with an incomplete bundle defers; the companion's
    processed output later flushes it (companion-first vs parent-first order
    both funnel through the same defer/flush path)."""
    orch = _make_orchestrator()
    orch._cfg_tracker.register_companion("p", "neg", "p__neg")
    orch.request_states["p"] = _req_state()

    raw = SimpleNamespace(request_id="p", kv_transfer_params={"kv_ready": True})
    await orch._handle_kv_ready_raw_outputs(0, SimpleNamespace(outputs=[raw]))

    deferred = orch._cfg_tracker.pop_pending_parent("p")
    assert deferred is not None and deferred["stage_id"] == 0


@pytest.mark.asyncio
async def test_forward_re_defers_when_bundle_incomplete():
    """The forward gate re-defers (non-destructively) instead of dispatching
    with 0/N companion outputs."""
    orch = _make_orchestrator()
    orch._cfg_tracker.register_companion("p", "neg", "p__neg")
    orch._cfg_tracker.set_companion_output("p__neg", {"o": 1})  # stashed but NOT done-marked
    state = _req_state()
    orch.request_states["p"] = state

    await orch._forward_to_next_stage("p", 0, {"parent": True}, state)

    # Not dispatched: re-deferred with the stashed output left intact.
    deferred = orch._cfg_tracker.pop_pending_parent("p")
    assert deferred is not None
    assert orch._cfg_tracker.get_companion_outputs("p") == [{"o": 1}]
    assert orch.output_async_queue.empty()


@pytest.mark.asyncio
async def test_forward_fails_request_when_bundle_lost():
    """Companions done but outputs gone without a prior bundle: the request is
    failed (terminal ErrorMessage + abort) instead of dispatching degraded CFG."""
    orch = _make_orchestrator()
    orch._cfg_tracker.register_companion("p", "neg", "p__neg")
    orch._cfg_tracker.set_companion_output("p__neg", {"o": 1})
    orch._cfg_tracker.on_companion_completed("p__neg")
    orch._cfg_tracker._companion_outputs.pop("p__neg")  # simulate lost output (unreachable normally)
    state = _req_state()
    orch.request_states["p"] = state

    await orch._forward_to_next_stage("p", 0, {"parent": True}, state)

    msg = orch.output_async_queue.get_nowait()
    assert isinstance(msg, ErrorMessage)
    assert msg.request_id == "p"
    assert "incomplete" in msg.error
    assert "p" not in orch.request_states
    assert any("p" in batch for pool in orch.stage_pools for batch in pool.aborted)


@pytest.mark.asyncio
async def test_companion_abort_fails_deferred_parent():
    """A companion aborted directly (parent not in the batch) can never
    complete the bundle — the deferred parent is failed immediately."""
    orch = _make_orchestrator()
    orch._cfg_tracker.register_companion("p", "neg", "p__neg")
    orch._cfg_tracker.defer_parent("p", {"parent": True}, stage_id=0)
    orch.request_states["p"] = _req_state()

    await orch._handle_abort(AbortRequestMessage(request_ids=["p__neg"]))

    msg = orch.output_async_queue.get_nowait()
    assert isinstance(msg, ErrorMessage)
    assert msg.request_id == "p"
    assert "p__neg" in msg.error
    assert "p" not in orch.request_states
    assert not orch._cfg_tracker.is_companion("p__neg")
    # Idempotent: a repeated abort of the same companion is a no-op.
    await orch._handle_abort(AbortRequestMessage(request_ids=["p__neg"]))
    assert orch.output_async_queue.empty()


@pytest.mark.asyncio
async def test_companion_abort_after_completion_does_not_fail_parent():
    """A late/duplicate abort of a companion whose output is already stashed
    must not cancel the (possibly already dispatched) parent."""
    orch = _make_orchestrator()
    orch._cfg_tracker.register_companion("p", "neg", "p__neg")
    orch._cfg_tracker.set_companion_output("p__neg", {"o": 1})
    orch._cfg_tracker.on_companion_completed("p__neg")
    orch.request_states["p"] = _req_state()

    await orch._handle_abort(AbortRequestMessage(request_ids=["p__neg"]))

    assert orch.output_async_queue.empty()  # no parent failure emitted
    assert "p" in orch.request_states  # parent untouched
    assert orch._cfg_tracker.get_companion_outputs("p") == [{"o": 1}]  # bundle intact


class _CapturedDispatchError(Exception):
    """Sentinel raised by the capture hook to stop the forward after bundling."""


@pytest.mark.asyncio
async def test_repeated_forward_bundles_full_set_again():
    """A second forward of the same parent (streaming terminal update) must
    dispatch the complete [parent, *companions] bundle again — never [parent]
    alone. Captured at the diffusion input hook, i.e. actual dispatch content."""
    orch = _make_orchestrator()
    orch._cfg_tracker.register_companion("p", "neg", "p__neg")
    orch._cfg_tracker.set_companion_output("p__neg", {"o": 1})
    orch._cfg_tracker.on_companion_completed("p__neg")
    state = _req_state()
    orch.request_states["p"] = state

    captured: list[list] = []

    def _capture(source_outputs, prompt, requires_multimodal_data):
        captured.append(list(source_outputs))
        raise _CapturedDispatchError

    orch.stage_metadata[1].custom_process_input_func = _capture

    for _ in range(2):
        with pytest.raises(_CapturedDispatchError):
            await orch._forward_to_next_stage("p", 0, {"parent": True}, state)

    assert captured == [[{"parent": True}, {"o": 1}], [{"parent": True}, {"o": 1}]]


@pytest.mark.asyncio
async def test_replica_loss_cleanup_releases_parent_tracker_state():
    """Replica-loss/membership teardown calls _cleanup_request_ids directly
    (no cleanup_parent at the call site): the parent's tracker state must be
    released and its companions folded into the same cleanup batch."""
    orch = _make_orchestrator()
    orch._cfg_tracker.register_companion("p", "neg", "p__neg")
    orch._cfg_tracker.set_companion_output("p__neg", {"o": 1})
    orch._cfg_tracker.defer_parent("p", {"parent": True}, stage_id=0)
    orch.request_states["p"] = _req_state()

    await orch._cleanup_request_ids(["p"], abort=True)

    assert not orch._cfg_tracker.has_companions("p")
    assert not orch._cfg_tracker.is_companion("p__neg")
    assert orch._cfg_tracker.get_companion_outputs("p") == []
    assert orch._cfg_tracker.pop_pending_parent("p") is None
    aborted = {rid for pool in orch.stage_pools for b in pool.aborted for rid in b}
    assert {"p", "p__neg"} <= aborted


@pytest.mark.asyncio
async def test_replica_loss_of_companion_fails_deferred_parent():
    """A companion torn down by replica loss before its output arrived means
    the parent can never complete its bundle — the cleanup fails the parent."""
    orch = _make_orchestrator()
    orch._cfg_tracker.register_companion("p", "neg", "p__neg")
    orch._cfg_tracker.defer_parent("p", {"parent": True}, stage_id=0)
    orch.request_states["p"] = _req_state()

    await orch._cleanup_request_ids(["p__neg"])

    msg = orch.output_async_queue.get_nowait()
    assert isinstance(msg, ErrorMessage)
    assert msg.request_id == "p"
    assert "p__neg" in msg.error
    assert "p" not in orch.request_states
    assert not orch._cfg_tracker.has_companions("p")


@pytest.mark.asyncio
async def test_finished_companion_cleanup_preserves_parent_bundle():
    """The normal companion-finished cleanup (_route_output cleans just the
    companion id) must not disturb the parent's stashed bundle."""
    orch = _make_orchestrator()
    orch._cfg_tracker.register_companion("p", "neg", "p__neg")
    orch._cfg_tracker.set_companion_output("p__neg", {"o": 1})
    orch._cfg_tracker.on_companion_completed("p__neg")
    orch.request_states["p"] = _req_state()

    await orch._cleanup_request_ids(["p__neg"])

    assert orch.output_async_queue.empty()
    assert "p" in orch.request_states
    assert orch._cfg_tracker.get_companion_outputs("p") == [{"o": 1}]


@pytest.mark.asyncio
async def test_parent_abort_still_expands_to_companions():
    """Regression-guard the existing behavior: aborting the parent aborts its
    companions and clears tracker state, without emitting an error."""
    orch = _make_orchestrator()
    orch._cfg_tracker.register_companion("p", "neg", "p__neg")
    orch._cfg_tracker.defer_parent("p", {"parent": True}, stage_id=0)
    orch.request_states["p"] = _req_state()

    await orch._handle_abort(AbortRequestMessage(request_ids=["p"]))

    assert orch.output_async_queue.empty()
    assert "p" not in orch.request_states
    assert not orch._cfg_tracker.is_companion("p__neg")
    aborted = {rid for pool in orch.stage_pools for batch in pool.aborted for rid in batch}
    assert {"p", "p__neg"} <= aborted


@pytest.mark.asyncio
async def test_expired_parent_emits_one_timeout_and_cleans_bundle():
    now = [0.0]
    orch = _make_orchestrator()
    orch._cfg_tracker = CfgCompanionTracker(clock=lambda: now[0])
    orch._cfg_tracker.register_companion("p", "neg", "p__neg")
    orch._cfg_tracker.defer_parent("p", {"parent": True}, stage_id=0)
    orch.request_states["p"] = _req_state()
    orch.request_states["p__neg"] = _req_state(final_stage_id=0)

    await orch._reap_expired_cfg_parents(now=1.0)
    await _drain_cfg_cleanup_tasks(orch)

    msg = orch.output_async_queue.get_nowait()
    assert isinstance(msg, ErrorMessage)
    assert msg.request_id == "p"
    assert msg.status_code == 504
    assert msg.error_type == "GatewayTimeoutError"
    assert "p__neg" in msg.error
    assert orch.output_async_queue.empty()
    assert "p" not in orch.request_states
    assert not orch._cfg_tracker.has_companions("p")
    aborted = {rid for pool in orch.stage_pools for batch in pool.aborted for rid in batch}
    assert {"p", "p__neg"} <= aborted

    now[0] = 2.0
    await orch._reap_expired_cfg_parents()
    assert orch.output_async_queue.empty()


@pytest.mark.asyncio
async def test_expired_parent_abort_error_does_not_stop_reaper(monkeypatch):
    now = [0.0]
    orch = _make_orchestrator()
    orch._cfg_tracker = CfgCompanionTracker(clock=lambda: now[0])
    orch._cfg_tracker.register_companion("p", "neg", "p__neg")
    orch._cfg_tracker.defer_parent("p", {"parent": True}, stage_id=0)
    orch.request_states["p"] = _req_state()
    orch.request_states["p__neg"] = _req_state(final_stage_id=0)

    async def abort_fails(request_ids):
        raise RuntimeError("replica disappeared during abort")

    monkeypatch.setattr(orch.stage_pools[0], "abort_requests", abort_fails)
    await orch._reap_expired_cfg_parents(now=1.0)
    await _drain_cfg_cleanup_tasks(orch)

    msg = orch.output_async_queue.get_nowait()
    assert isinstance(msg, ErrorMessage)
    assert msg.request_id == "p"
    assert "p" not in orch.request_states
    assert "p__neg" not in orch.request_states
    assert not orch._cfg_tracker.is_terminal("p")


@pytest.mark.asyncio
async def test_terminal_cleanup_is_serialized(monkeypatch):
    now = [0.0]
    orch = _make_orchestrator()
    orch._cfg_tracker = CfgCompanionTracker(clock=lambda: now[0])
    orch._cfg_tracker.register_companion("p", "neg", "p__neg")
    orch._cfg_tracker.defer_parent("p", {"parent": True}, stage_id=0)
    orch.request_states["p"] = _req_state()
    orch.request_states["p__neg"] = _req_state(final_stage_id=0)

    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def blocking_abort(request_ids):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            await release.wait()
        orch.stage_pools[0].aborted.append(list(request_ids))

    monkeypatch.setattr(orch.stage_pools[0], "abort_requests", blocking_abort)
    timeout_task = asyncio.create_task(orch._reap_expired_cfg_parents(now=1.0))
    await entered.wait()

    abort_task = asyncio.create_task(orch._handle_abort(AbortRequestMessage(request_ids=["p"])))
    await asyncio.sleep(0)
    assert not abort_task.done()

    release.set()
    await asyncio.gather(timeout_task, abort_task)
    await _drain_cfg_cleanup_tasks(orch)
    assert "p" not in orch.request_states
    assert "p__neg" not in orch.request_states


@pytest.mark.asyncio
async def test_expired_parent_cleanup_does_not_block_later_timeout(monkeypatch):
    now = [0.0]
    orch = _make_orchestrator()
    orch._cfg_tracker = CfgCompanionTracker(clock=lambda: now[0])
    for parent_id in ("p1", "p2"):
        orch._cfg_tracker.register_companion(parent_id, "neg", f"{parent_id}__neg")
        orch._cfg_tracker.defer_parent(parent_id, {"parent": parent_id}, stage_id=0)
        orch.request_states[parent_id] = _req_state()
        orch.request_states[f"{parent_id}__neg"] = _req_state(final_stage_id=0)

    first_abort_started = asyncio.Event()
    release_first_abort = asyncio.Event()

    async def abort_requests(request_ids):
        if request_ids == ["p1", "p1__neg"]:
            first_abort_started.set()
            await release_first_abort.wait()
        orch.stage_pools[0].aborted.append(list(request_ids))

    monkeypatch.setattr(orch.stage_pools[0], "abort_requests", abort_requests)
    await orch._reap_expired_cfg_parents(now=1.0)
    await asyncio.wait_for(first_abort_started.wait(), timeout=1.0)

    messages = [orch.output_async_queue.get_nowait(), orch.output_async_queue.get_nowait()]
    assert {message.request_id for message in messages} == {"p1", "p2"}

    async def wait_for_p2_cleanup():
        while "p2" in orch.request_states:
            await asyncio.sleep(0)

    await asyncio.wait_for(wait_for_p2_cleanup(), timeout=1.0)
    assert "p1" in orch.request_states

    release_first_abort.set()
    await _drain_cfg_cleanup_tasks(orch)
    assert "p1" not in orch.request_states
    assert "p1__neg" not in orch.request_states


@pytest.mark.asyncio
async def test_cfg_reaper_loop_polls_until_shutdown(monkeypatch):
    orch = _make_orchestrator()
    orch._cfg_companion_reaper_interval_s = 0.001
    calls = 0

    async def reap_once():
        nonlocal calls
        calls += 1
        orch._shutdown_event.set()
        return 0

    monkeypatch.setattr(orch, "_reap_expired_cfg_parents", reap_once)
    await orch._cfg_companion_reaper_loop()

    assert calls == 1


@pytest.mark.asyncio
async def test_companion_error_maps_to_parent_once():
    orch = _make_orchestrator()
    orch._cfg_tracker.register_companion("p", "neg", "p__neg")
    orch.request_states["p"] = _req_state()
    orch.request_states["p__neg"] = _req_state(final_stage_id=0)
    companion_error = SimpleNamespace(
        request_id="p__neg",
        error="companion failed",
        error_status_code=503,
        error_type="ServiceUnavailableError",
    )

    await orch._handle_stage_error(0, companion_error)
    await orch._handle_stage_error(0, companion_error)

    msg = orch.output_async_queue.get_nowait()
    assert isinstance(msg, ErrorMessage)
    assert msg.request_id == "p"
    assert msg.error == "companion failed"
    assert orch.output_async_queue.empty()
    assert "p" not in orch.request_states
    assert "p__neg" not in orch.request_states

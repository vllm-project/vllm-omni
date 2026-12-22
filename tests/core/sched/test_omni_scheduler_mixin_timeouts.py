# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit coverage for the two stage-input timeout hooks.

``_process_pending_input_timeouts`` covers the full-payload transport;
``_process_pending_chunk_timeouts`` covers async-chunk. Both share
``VLLM_OMNI_INPUT_WAIT_TIMEOUT_S``.

Verifies scheduler cleanup and explicit client-facing ERROR outputs. Upstream
``finish_requests`` frees requests but does not emit their terminal output.
"""

from __future__ import annotations

import importlib
import logging
import math
import os
from types import SimpleNamespace

import pytest
from vllm import SamplingParams
from vllm.v1.engine import EngineCoreOutputs, FinishReason
from vllm.v1.request import Request

from vllm_omni.core.sched.omni_scheduler_mixin import OmniSchedulerMixin
from vllm_omni.outputs import OmniConnectorOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeCoordinator:
    def __init__(self, timed_out_ids):
        self._timed_out_ids = set(timed_out_ids)
        self.calls = []

    def collect_timed_out_request_ids(self, timeout_s):
        self.calls.append(timeout_s)
        return set(self._timed_out_ids)


class _FakeScheduler(OmniSchedulerMixin):
    def __init__(self, requests, coordinator):
        self.requests = requests
        self.input_coordinator = coordinator
        self.finish_calls = []
        self._outputs_awaiting_stage_payload = {}

    def finish_requests(self, req_ids, status):
        self.finish_calls.append((set(req_ids), status))


def test_process_pending_input_timeouts_delegates_to_finish_requests():
    """Timed-out request present in self.requests is forwarded to finish_requests."""
    req_id = "stuck-req"
    requests = {req_id: SimpleNamespace(request_id=req_id, client_index=0)}
    coord = _FakeCoordinator(timed_out_ids={req_id})
    scheduler = _FakeScheduler(requests, coord)

    scheduler._process_pending_input_timeouts()

    assert len(coord.calls) == 1, "coordinator should be polled once"
    assert coord.calls[0] > 0, "timeout must be positive when enabled"

    assert len(scheduler.finish_calls) == 1
    finished_ids, status = scheduler.finish_calls[0]
    assert finished_ids == {req_id}
    # RequestStatus is the upstream enum; the mixin imports it as
    # RequestStatus.FINISHED_ERROR.  Check by name to avoid hard import here.
    assert getattr(status, "name", str(status)).endswith("FINISHED_ERROR")


def test_process_pending_input_timeouts_skips_already_freed_request():
    """Timed-out id no longer in self.requests must not be forwarded."""
    coord = _FakeCoordinator(timed_out_ids={"already-freed"})
    scheduler = _FakeScheduler(requests={}, coordinator=coord)

    scheduler._process_pending_input_timeouts()

    assert coord.calls == [coord.calls[0]] and coord.calls[0] > 0
    assert scheduler.finish_calls == []


def test_process_pending_input_timeouts_noop_without_coordinator():
    """No coordinator => no finish_requests call, no crash."""

    class _NoCoord(OmniSchedulerMixin):
        def __init__(self):
            self.requests = {}
            self.input_coordinator = None
            self.finish_calls = []

        def finish_requests(self, req_ids, status):
            self.finish_calls.append((set(req_ids), status))

    scheduler = _NoCoord()
    scheduler._process_pending_input_timeouts()
    assert scheduler.finish_calls == []


def test_process_pending_input_timeouts_disabled_when_timeout_zero(monkeypatch):
    """Setting DEFAULT_INPUT_WAIT_TIMEOUT_S <= 0 disables the safety net."""
    from vllm_omni.core.sched import omni_scheduler_mixin

    monkeypatch.setattr(omni_scheduler_mixin, "DEFAULT_INPUT_WAIT_TIMEOUT_S", 0.0)

    coord = _FakeCoordinator(timed_out_ids={"r1"})
    scheduler = _FakeScheduler(requests={"r1": SimpleNamespace(request_id="r1")}, coordinator=coord)
    scheduler._process_pending_input_timeouts()
    assert coord.calls == [], "coordinator must not be polled when timeout is disabled"
    assert scheduler.finish_calls == []


@pytest.mark.parametrize("synthesize_abort_outputs", [False, True])
def test_timeout_emits_error_once_even_without_model_outputs(synthesize_abort_outputs):
    from vllm.v1.engine import FinishReason

    request = Request(
        request_id="stuck",
        prompt_token_ids=[1],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        client_index=3,
    )
    scheduler = _FakeScheduler({"stuck": request}, _FakeCoordinator({"stuck"}))
    scheduler._process_pending_input_timeouts()
    # Model upstream's finish_requests cleanup. Generation must still emit
    # ERROR, and AR's synthetic ABORT must not replace or duplicate it.
    scheduler.requests.clear()
    scheduler.finished_req_ids_dict = {3: {"stuck"}}
    outputs: dict[int, EngineCoreOutputs] = {}
    scheduler._attach_finished_request_sets(outputs, synthesize_abort_outputs=synthesize_abort_outputs)

    [error] = outputs[3].outputs
    assert error.request_id == "stuck"
    assert error.finish_reason == FinishReason.ERROR
    assert "connector input" in error.stop_reason
    assert outputs[3].finished_requests == {"stuck"}
    outputs = {}
    scheduler._attach_finished_request_sets(outputs, synthesize_abort_outputs=synthesize_abort_outputs)
    assert outputs == {}


# --- R1.4: VLLM_OMNI_INPUT_WAIT_TIMEOUT_S is parsed at import time, so each of
# these reloads the module under a different environment. One knob now gates the
# deadline on both transports, which is why a silent 0 matters more than it did
# when only the full-payload path used it.


@pytest.fixture
def reload_with(monkeypatch):
    """Reload the mixin module under a given env value, then put it back.

    ``importlib.reload`` re-executes into the live module dict, so whatever the
    last test parsed is what every later test in the session sees -- ``-k
    zero_warns`` alone would leave ``DEFAULT_INPUT_WAIT_TIMEOUT_S = 0.0`` and
    silently disable both deadlines. The rejection cases are worse: the
    ValueError fires *after* the rebind, so ``nan`` lingers in the module.
    ``monkeypatch`` restores the environment but not the module, so reload once
    more on the way out.
    """
    import vllm_omni.core.sched.omni_scheduler_mixin as mod

    def _reload(raw):
        if raw is None:
            monkeypatch.delenv("VLLM_OMNI_INPUT_WAIT_TIMEOUT_S", raising=False)
        else:
            monkeypatch.setenv("VLLM_OMNI_INPUT_WAIT_TIMEOUT_S", raw)
        return importlib.reload(mod)

    yield _reload

    monkeypatch.undo()
    importlib.reload(mod)


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, 600.0),
        ("30", 30.0),
        ("0.5", 0.5),
        ("0", 0.0),  # explicit opt-out is still honoured
    ],
)
def test_timeout_accepts_valid_values(reload_with, raw, expected):
    mod = reload_with(raw)
    assert mod.DEFAULT_INPUT_WAIT_TIMEOUT_S == expected


@pytest.mark.parametrize("raw", ["-1", "-600", "-0.5"])
def test_negative_timeout_is_rejected(reload_with, raw):
    """`-1` is a common "no limit" idiom; substituting 600 would give an operator
    who meant "never time out" mysterious failures ten minutes in. Fail loudly."""
    with pytest.raises(ValueError, match="negative"):
        reload_with(raw)


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "1e999"])
def test_non_finite_timeout_is_rejected(reload_with, raw):
    """nan compares false against every deadline check and inf is unreachable;
    both disable the net while looking like a number."""
    with pytest.raises(ValueError, match="not finite"):
        reload_with(raw)


def test_zero_warns_and_names_both_transports(reload_with, caplog):
    with caplog.at_level(logging.WARNING):
        mod = reload_with("0")
    assert mod.DEFAULT_INPUT_WAIT_TIMEOUT_S == 0.0
    text = caplog.text
    assert "DISABLED" in text
    assert "WAITING_FOR_INPUT" in text and "WAITING_FOR_CHUNK" in text


def test_unparsable_timeout_falls_back(reload_with):
    mod = reload_with("not-a-number")
    assert mod.DEFAULT_INPUT_WAIT_TIMEOUT_S == 600.0


def test_a_rejected_value_does_not_outlive_its_test(monkeypatch):
    """The reason ``reload_with`` reloads on the way out, done here by hand.

    ``nan`` is bound before the ValueError fires, so the reload that rejects it
    still leaves it in the module -- and nan compares false against every
    deadline check, which is exactly the silent-disable this item exists to
    stop. Restoring the environment is not enough; the module has to be reloaded
    too.
    """
    import vllm_omni.core.sched.omni_scheduler_mixin as mod

    ambient = float(os.environ.get("VLLM_OMNI_INPUT_WAIT_TIMEOUT_S", "600"))

    monkeypatch.setenv("VLLM_OMNI_INPUT_WAIT_TIMEOUT_S", "nan")
    with pytest.raises(ValueError, match="not finite"):
        importlib.reload(mod)
    assert math.isnan(mod.DEFAULT_INPUT_WAIT_TIMEOUT_S)

    monkeypatch.undo()
    importlib.reload(mod)
    assert mod.DEFAULT_INPUT_WAIT_TIMEOUT_S == ambient


class _PermanentSendScheduler(OmniSchedulerMixin):
    def __init__(self, requests):
        self.requests = requests
        self.input_coordinator = None
        self._outputs_awaiting_stage_payload = {}
        self._latest_omni_connector_output = None
        self.finished_req_ids_dict = {}
        self.finish_calls = []

    def finish_requests(self, req_ids, status):
        self.finish_calls.append((set(req_ids), status))
        for req_id in req_ids:
            self.requests.pop(req_id, None)


def test_permanent_send_failure_emits_error_after_request_left_scheduler():
    """A full-payload give-up still fails the request after the producer finished."""
    reason = "Stage-1 connector send failed permanently for request 'req-gone'"
    scheduler = _PermanentSendScheduler({})
    scheduler._latest_omni_connector_output = OmniConnectorOutput(
        permanent_send_failures={"req-gone": (3, reason)},
    )

    scheduler._process_pending_omni_inputs("ar")

    assert scheduler.finish_calls == []
    outputs: dict[int, EngineCoreOutputs] = {}
    scheduler._attach_finished_request_sets(outputs, synthesize_abort_outputs=False)
    assert list(outputs) == [3]
    eco = outputs[3].outputs[0]
    assert eco.request_id == "req-gone"
    assert eco.finish_reason == FinishReason.ERROR
    assert eco.stop_reason.startswith("Stage-1")


def test_permanent_recv_failure_emits_error_for_waiting_request():
    reason = "Stage-2 connector receive failed for request 'req-wait'"
    request = SimpleNamespace(request_id="req-wait", client_index=5, stop_reason=None)
    scheduler = _PermanentSendScheduler({"req-wait": request})
    scheduler._latest_omni_connector_output = OmniConnectorOutput(
        permanent_recv_failures={"req-wait": (5, reason)},
    )

    scheduler._process_pending_omni_inputs("ar")

    assert scheduler.finish_calls
    outputs: dict[int, EngineCoreOutputs] = {}
    scheduler._attach_finished_request_sets(outputs, synthesize_abort_outputs=False)
    eco = outputs[5].outputs[0]
    assert eco.finish_reason == FinishReason.ERROR
    assert eco.stop_reason.startswith("Stage-2")


def test_permanent_send_failure_finishes_request_still_scheduled():
    request = SimpleNamespace(request_id="req-live", client_index=2, stop_reason=None)
    scheduler = _PermanentSendScheduler({"req-live": request})
    scheduler._latest_omni_connector_output = OmniConnectorOutput(
        permanent_send_failures={"req-live": (9, "Stage-0 connector send failed")},
    )

    scheduler._process_pending_omni_inputs("ar")

    assert len(scheduler.finish_calls) == 1
    finished_ids, status = scheduler.finish_calls[0]
    assert finished_ids == {"req-live"}
    assert getattr(status, "name", str(status)).endswith("FINISHED_ERROR")
    outputs: dict[int, EngineCoreOutputs] = {}
    scheduler._attach_finished_request_sets(outputs, synthesize_abort_outputs=False)
    eco = outputs[2].outputs[0]
    assert eco.request_id == "req-live"
    assert eco.finish_reason == FinishReason.ERROR
    assert "Stage-0" in eco.stop_reason


def test_idle_producer_stays_runnable_until_send_failure_is_emitted():
    """A give-up stashed on the last runner output must still reach the client."""
    reason = "Stage-0 connector send failed permanently for request 'req-idle'"
    scheduler = _PermanentSendScheduler({})
    scheduler._latest_omni_connector_output = OmniConnectorOutput(
        permanent_send_failures={"req-idle": (7, reason)},
    )

    assert scheduler.has_requests() is True
    scheduler._process_pending_omni_inputs("ar")
    # The ERROR stays in _pending_input_timeout_outputs until attach emits it.
    assert scheduler.has_requests() is True
    outputs: dict[int, EngineCoreOutputs] = {}
    scheduler._attach_finished_request_sets(outputs, synthesize_abort_outputs=False)
    assert scheduler.has_requests() is False
    eco = outputs[7].outputs[0]
    assert eco.finish_reason == FinishReason.ERROR
    assert eco.stop_reason == reason


def test_give_up_enqueued_from_the_runner_keeps_idle_producer_runnable():
    """The runner thread can fail a send after the producer request has left."""
    scheduler = _PermanentSendScheduler({})
    scheduler._init_omni_connector_output_inbox()
    reason = "Stage-0 connector send failed permanently for request 'req-late'"
    assert scheduler.has_requests() is False
    scheduler.enqueue_omni_connector_output(OmniConnectorOutput(permanent_send_failures={"req-late": (4, reason)}))
    assert scheduler.has_requests() is True
    scheduler._process_pending_omni_inputs("ar")
    assert scheduler.has_requests() is True
    outputs: dict[int, EngineCoreOutputs] = {}
    scheduler._attach_finished_request_sets(outputs, synthesize_abort_outputs=False)
    assert scheduler.has_requests() is False
    assert outputs[4].outputs[0].stop_reason == reason


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

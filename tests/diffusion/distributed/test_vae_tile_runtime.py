# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Worker preparation window and weight lifecycle.

Exercises exclusion of competing submissions, drain-before-invalidation and
budget handoff with a controlled backend (no device).
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from tests.helpers.vae_tile_controlled_backend import ControlledBackend
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_admission import SignatureCost, VaeTileAdmissionError, VaeTileBudget
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.diffusion.vae_tile_runtime import (
    DeviceSubmissionGate,
    VaeTileDrainTimeoutError,
    VaeTileGateClosedError,
    VaeTileRuntime,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _contract() -> VaeTileContract:
    return VaeTileContract(
        operation="decode",
        batching_safe=True,
        capture_safe=False,
        mutable_state="none",
        resident_weights=True,
        weight_generation=0,
    )


def _tiles(count=4, shape=(1, 2, 1, 4, 4)):
    return [TileTask(i, (i,), torch.full(shape, float(i + 1))) for i in range(count)]


def _runner(backend, execute_fn=None, identity="rt") -> VaeTileRunner:
    return VaeTileRunner(
        runner_id=identity,
        device="cpu",
        execute_fn=execute_fn or (lambda x: x * 2 + 1),
        contract=_contract(),
        limits=VaeTileLimits(batch_size=1),
        backend=backend,
    )


def _wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def test_window_blocks_new_submitters_before_in_flight_work_drains():
    gate = DeviceSubmissionGate()
    release = threading.Event()
    holding = threading.Event()
    entered = threading.Event()
    log: list[str] = []

    def in_flight_submitter():
        with gate.lease():
            holding.set()
            release.wait(5)
            log.append("in_flight_done")

    def preparer():
        with gate.authorize_capture("prepare") as auth:
            log.append("window_open")
            assert auth.active
            entered.set()

    t1 = threading.Thread(target=in_flight_submitter)
    t1.start()
    assert holding.wait(5)
    t2 = threading.Thread(target=preparer)
    t2.start()

    assert _wait_until(lambda: gate.closed_reason == "prepare")
    with pytest.raises(VaeTileGateClosedError):
        with gate.lease():
            pass
    assert not entered.is_set()

    release.set()
    t1.join(5)
    t2.join(5)
    assert entered.is_set()
    assert log == ["in_flight_done", "window_open"]
    assert gate.closed_reason is None
    with gate.lease():
        pass


def test_no_submitter_enters_during_the_authorized_window_and_token_is_revoked_after():
    gate = DeviceSubmissionGate()
    with gate.authorize_capture("prepare") as auth:
        with pytest.raises(VaeTileGateClosedError):
            with gate.lease():
                pass
        auth.require_active()
    assert not auth.active
    with pytest.raises(RuntimeError, match="serving-time capture"):
        auth.require_active()
    with gate.lease():
        pass


def test_authorization_is_bound_to_the_window_thread():
    gate = DeviceSubmissionGate()
    errors: list[BaseException] = []
    with gate.authorize_capture("prepare") as auth:

        def other():
            try:
                auth.require_active()
            except RuntimeError as exc:
                errors.append(exc)

        t = threading.Thread(target=other)
        t.start()
        t.join(5)
    assert errors and "bound to the thread" in str(errors[0])


def test_drain_timeout_reopens_the_gate():
    gate = DeviceSubmissionGate()
    release = threading.Event()
    holding = threading.Event()

    def hold():
        with gate.lease():
            holding.set()
            release.wait(5)

    t = threading.Thread(target=hold)
    t.start()
    assert holding.wait(5)
    with pytest.raises(VaeTileDrainTimeoutError):
        with gate.authorize_capture("prepare", timeout=0.05):
            raise AssertionError("must not open the window")
    assert gate.closed_reason is None
    release.set()
    t.join(5)


def test_nested_lease_is_allowed_while_draining():
    gate = DeviceSubmissionGate()
    started = threading.Event()
    proceed = threading.Event()
    result: list[str] = []

    def execute_model():
        with gate.lease():
            started.set()
            proceed.wait(5)
            with gate.lease():
                result.append("nested_ok")

    def closer_fn():
        with gate.closed("w"):
            result.append("window_after_drain")

    t = threading.Thread(target=execute_model)
    t.start()
    assert started.wait(5)
    closer = threading.Thread(target=closer_fn)
    closer.start()
    assert _wait_until(lambda: gate.closed_reason == "w")
    proceed.set()
    t.join(5)
    closer.join(5)
    assert result == ["nested_ok", "window_after_drain"]


def test_drain_hooks_run_after_leases_and_before_authorization():
    gate = DeviceSubmissionGate()
    order: list[str] = []
    with gate.authorize_capture("prepare", drain_hooks=[lambda remaining: order.append("d2h_drained")]) as auth:
        order.append("authorized")
        assert auth.active
    assert order == ["d2h_drained", "authorized"]


def test_closure_cannot_overlap():
    gate = DeviceSubmissionGate()
    with gate.closed("a"):
        with pytest.raises(RuntimeError, match="already closed"):
            gate.close("b")


def test_prepare_requires_a_runtime_assigned_budget():
    runtime = VaeTileRuntime()
    with pytest.raises(RuntimeError, match="budget"):
        runtime.prepare()


def test_prepare_measures_only_inside_the_exclusive_authorized_window():
    seen: dict[str, object] = {}
    runtime = VaeTileRuntime()

    def on_measure(auth):
        seen["gate"] = runtime.gate.closed_reason
        seen["active"] = auth.active
        try:
            with runtime.submission():
                seen["competing_entered"] = True
        except VaeTileGateClosedError:
            seen["competing_entered"] = False

    backend = ControlledBackend(on_measure=on_measure)
    runner = _runner(backend)
    runtime.register(runner, lambda: [_tiles(4)])
    runtime.set_budget(VaeTileBudget(10**9))

    report = runtime.prepare()
    assert seen == {"gate": "vae_tile_prepare", "active": True, "competing_entered": False}
    assert report["prepared"]["rt"]["batch_sizes"]
    assert report["failed"] == {}
    assert runtime.gate.closed_reason is None
    with runtime.submission():
        runner.run(_tiles(4))
    assert backend.measure_calls == 1


def test_prepare_reports_unadmittable_runner_without_blocking_others(mocker):
    runtime = VaeTileRuntime(margin_ratio=0.0, margin_bytes=0)
    ok = _runner(ControlledBackend(), identity="ok")
    tight = _runner(ControlledBackend(cost=lambda x: SignatureCost(1400, 0)), identity="tight")
    runtime.register(tight, lambda: [_tiles(2)])
    runtime.register(ok, lambda: [_tiles(2)])
    runtime.set_budget(VaeTileBudget(1000))
    report = runtime.prepare()
    assert set(report["prepared"]) == {"ok"}
    assert set(report["failed"]) == {"tight"}
    assert report["failed"]["tight"]["report"]["limited_by"] == "memory"
    assert tight.prepared_report is None
    forward = mocker.spy(tight, "execute_fn")
    with pytest.raises(VaeTileAdmissionError, match="successful admission"):
        tight.run(_tiles(2))
    forward.assert_not_called()
    runtime.set_budget(VaeTileBudget(10000))
    runtime.prepare()
    assert len(tight.run(_tiles(2))) == 2
    assert runtime.gate.closed_reason is None


def test_registration_requires_admission_before_first_run(mocker):
    runtime = VaeTileRuntime()
    runner = _runner(ControlledBackend())
    pack = mocker.spy(runner, "pack")
    forward = mocker.spy(runner, "execute_fn")
    runtime.register(runner, lambda: [_tiles(1)])
    runtime.set_budget(VaeTileBudget(10**9))

    with pytest.raises(VaeTileAdmissionError, match="successful admission"):
        runner.run(_tiles(1))
    pack.assert_not_called()
    forward.assert_not_called()

    runtime.prepare()
    assert len(runner.run(_tiles(1))) == 1


def test_registration_rejects_standalone_admission_without_taking_ownership(mocker):
    runner = _runner(ControlledBackend(cost=lambda x: SignatureCost(1400, 0)))
    tasks = _tiles(1)
    with DeviceSubmissionGate().authorize_capture("standalone") as auth:
        report = runner.prepare([tasks], VaeTileBudget(2000), auth, margin_ratio=0, margin_bytes=0)
    assert report.budget_charge_bytes == 1400
    pack = mocker.spy(runner, "pack")
    forward = mocker.spy(runner, "execute_fn")
    replay = mocker.spy(runner.backend, "replay")

    runtime = VaeTileRuntime(margin_ratio=0, margin_bytes=0)
    runtime.set_budget(VaeTileBudget(1000))
    with pytest.raises(ValueError, match="prepared runner"):
        runtime.register(runner, lambda: [tasks])

    assert not runtime.has_runners
    assert runner.prepared_report is report
    pack.assert_not_called()
    forward.assert_not_called()
    replay.assert_not_called()
    with runtime.gate.closed("reload"):
        assert len(runner.run(tasks)) == 1


def test_registration_cannot_replace_another_runtime_gate():
    owner = VaeTileRuntime()
    other = VaeTileRuntime()
    runner = _runner(ControlledBackend())
    owner.register(runner, lambda: [_tiles(1)])
    with pytest.raises(ValueError, match="already registered"):
        other.register(runner, lambda: [_tiles(1)])

    assert not other.has_runners
    with owner.gate.closed("reload"), pytest.raises(VaeTileGateClosedError):
        runner.run(_tiles(1))


def test_registration_cannot_interrupt_standalone_authorization(monkeypatch):
    runtime = VaeTileRuntime()
    runner = _runner(ControlledBackend())
    with DeviceSubmissionGate().authorize_capture("standalone") as auth:
        require_active = auth.require_active

        def check_then_register(gate=None):
            require_active(gate)
            with pytest.raises(RuntimeError, match="already executing"):
                runtime.register(runner, lambda: [_tiles(1)])

        monkeypatch.setattr(auth, "require_active", check_then_register)
        runner.prepare([_tiles(1)], VaeTileBudget(10**9), auth)
    assert not runtime.has_runners


def test_standalone_run_cannot_skip_a_new_runtime_gate(monkeypatch):
    runtime = VaeTileRuntime()
    runtime.set_budget(VaeTileBudget(10**9))
    runner = _runner(ControlledBackend())
    exclusive = runner._exclusive

    def register_and_prepare_before_run_locks():
        monkeypatch.setattr(runner, "_exclusive", exclusive)
        runtime.register(runner, lambda: [_tiles(1)])
        runtime.prepare()
        return exclusive()

    monkeypatch.setattr(runner, "_exclusive", register_and_prepare_before_run_locks)
    with pytest.raises(VaeTileAdmissionError, match="gate"):
        runner.run(_tiles(1))
    assert len(runner.run(_tiles(1))) == 1


def test_registration_rejects_generation_change_before_binding(monkeypatch):
    runtime = VaeTileRuntime()
    runner = _runner(ControlledBackend())
    attach_gate = runner.attach_gate

    def invalidate_before_binding(*args, **kwargs):
        runner.invalidate("reload")
        attach_gate(*args, **kwargs)

    monkeypatch.setattr(runner, "attach_gate", invalidate_before_binding)
    with pytest.raises(ValueError, match="generation"):
        runtime.register(runner, lambda: [_tiles(1)])
    assert not runtime.has_runners
    current = VaeTileRuntime(generation=runner.generation)
    monkeypatch.setattr(runner, "attach_gate", attach_gate)
    current.register(runner, lambda: [_tiles(1)])
    assert current.has_runners


def test_register_validates_generation_and_uniqueness():
    runtime = VaeTileRuntime()
    runner = _runner(ControlledBackend())
    runtime.register(runner, lambda: [_tiles(1)])
    with pytest.raises(ValueError, match="already registered"):
        runtime.register(runner, lambda: [_tiles(1)])
    advanced = VaeTileRuntime(generation=3)
    with pytest.raises(ValueError, match="generation"):
        advanced.register(_runner(ControlledBackend(), identity="other"), lambda: [_tiles(1)])


def test_weight_mutation_drains_active_run_before_invalidating():
    backend = ControlledBackend()
    started = threading.Event()
    proceed = threading.Event()

    def slow_decode(x):
        started.set()
        proceed.wait(5)
        return x * 2 + 1

    runtime = VaeTileRuntime()
    runner = _runner(backend, execute_fn=slow_decode)
    runtime.register(runner, lambda: [_tiles(1)])
    runtime.set_budget(VaeTileBudget(10**9))
    runtime.prepare()
    backend.events.clear()

    outputs: list = []
    run_thread = threading.Thread(target=lambda: outputs.extend(runner.run(_tiles(1))))
    run_thread.start()
    assert started.wait(5)

    mutation_done = threading.Event()

    def mutate():
        with runtime.weight_mutation("weight_update"):
            backend.events.append("weights_written")
        mutation_done.set()

    mutate_thread = threading.Thread(target=mutate)
    mutate_thread.start()
    assert _wait_until(lambda: runtime.gate.closed_reason == "weight_update")
    with pytest.raises(VaeTileGateClosedError):
        runner.run(_tiles(1))
    time.sleep(0.05)
    assert not mutation_done.is_set()
    assert runtime.generation == 0
    assert runner.generation == 0
    assert "release:weight_update" not in backend.events

    proceed.set()
    run_thread.join(5)
    mutate_thread.join(5)
    assert mutation_done.is_set()
    assert len(outputs) == 1

    finish = backend.events.index("sync")
    written = backend.events.index("weights_written")
    released = backend.events.index("release:weight_update")
    assert finish < written < released
    assert runtime.generation == 1
    assert runner.generation == 1
    assert runner.prepared_report is None
    assert runtime.gate.closed_reason is None


def test_weight_mutation_timeout_does_not_advance_generation():
    runtime = VaeTileRuntime()
    runner = _runner(ControlledBackend())
    runtime.register(runner, lambda: [_tiles(1)])
    release = threading.Event()
    holding = threading.Event()

    def hold():
        with runtime.submission():
            holding.set()
            release.wait(5)

    t = threading.Thread(target=hold)
    t.start()
    assert holding.wait(5)
    with pytest.raises(VaeTileDrainTimeoutError):
        runtime.begin_weight_mutation("sleep", timeout=0.05)
    assert runtime.generation == 0
    assert runner.generation == 0
    assert not runtime.mutation_open
    assert runtime.gate.closed_reason is None
    release.set()
    t.join(5)


def test_mutation_across_calls_advances_even_if_the_write_failed():
    runtime = VaeTileRuntime()
    runner = _runner(ControlledBackend())
    runtime.register(runner, lambda: [_tiles(2)])
    closure = runtime.begin_weight_mutation("weight_update")
    assert runtime.mutation_open
    with pytest.raises(VaeTileGateClosedError):
        runner.run(_tiles(2))
    with pytest.raises(RuntimeError, match="already open"):
        runtime.begin_weight_mutation("other")
    assert runtime.end_weight_mutation(closure) == 1
    assert runner.generation == 1
    assert not runtime.mutation_open
    with pytest.raises(VaeTileAdmissionError):
        runner.run(_tiles(2))
    runtime.set_budget(VaeTileBudget(10**9))
    runtime.prepare()
    assert len(runner.run(_tiles(2))) == 2


def test_context_manager_advances_generation_when_body_raises():
    runtime = VaeTileRuntime()
    runner = _runner(ControlledBackend())
    runtime.register(runner, lambda: [_tiles(1)])
    with pytest.raises(ValueError, match="boom"):
        with runtime.weight_mutation("replace"):
            raise ValueError("boom")
    assert runtime.generation == 1
    assert runner.generation == 1
    assert runtime.gate.closed_reason is None


def test_reprepare_after_generation_change_needs_a_new_authorized_window(mocker):
    runtime = VaeTileRuntime()
    backend = ControlledBackend()
    runner = _runner(backend)
    runtime.register(runner, lambda: [_tiles(4)])
    runtime.set_budget(VaeTileBudget(10**9))
    runtime.prepare()
    assert runner.prepared_report is not None
    pack = mocker.spy(runner, "pack")
    with pytest.raises(VaeTileAdmissionError):
        runner.run(_tiles(5))
    with runtime.weight_mutation("wake_up"):
        pass
    assert runner.prepared_report is None
    with pytest.raises(VaeTileAdmissionError):
        runner.run(_tiles(5))
    with pytest.raises(VaeTileAdmissionError):
        runner.run(_tiles(4))
    pack.assert_not_called()
    assert backend.measure_calls == 1
    runtime.prepare()
    assert runner.prepared_report is not None
    assert backend.measure_calls == 2
    assert len(runner.run(_tiles(4))) == 4


def test_unregister_closes_the_runner():
    runtime = VaeTileRuntime()
    backend = ControlledBackend()
    runner = _runner(backend)
    runtime.register(runner, lambda: [_tiles(1)])
    runtime.unregister_many({"rt"})
    assert not runtime.has_runners
    assert backend.releases[-1] == "close"
    with pytest.raises(RuntimeError, match="closed"):
        runner.run(_tiles(1))


@pytest.mark.parametrize("budget", [VaeTileBudget(1000), VaeTileBudget(2000, 900)])
def test_tighter_budget_blocks_stale_runs_even_if_drain_times_out(mocker, budget):
    runtime = VaeTileRuntime(margin_ratio=0, margin_bytes=0)
    backend = ControlledBackend(cost=lambda x: SignatureCost(1400, 0))
    runner = _runner(backend)
    runtime.register(runner, lambda: [_tiles(1)])
    runtime.set_budget(VaeTileBudget(2000))
    runtime.prepare()
    report = runner.prepared_report
    assert report is not None and report.budget_charge_bytes == 1400
    pack = mocker.spy(runner, "pack")
    forward = mocker.spy(runner, "execute_fn")
    replay = mocker.spy(backend, "replay")
    release = mocker.spy(backend, "release")

    with ThreadPoolExecutor(max_workers=1) as pool, runtime.submission():
        runtime.set_budget(budget)
        with pytest.raises(VaeTileAdmissionError):
            runner.run(_tiles(1))
        with pytest.raises(VaeTileDrainTimeoutError):
            pool.submit(runtime.prepare, timeout=0).result(timeout=5)

    assert runner.prepared_report is report
    with pytest.raises(VaeTileAdmissionError):
        runner.run(_tiles(1))
    pack.assert_not_called()
    forward.assert_not_called()
    replay.assert_not_called()
    release.assert_not_called()

    assert "rt" in runtime.prepare()["failed"]
    runtime.set_budget(VaeTileBudget(2000))
    assert "rt" in runtime.prepare()["prepared"]
    assert len(runner.run(_tiles(1))) == 1


def test_relaxing_budget_does_not_interrupt_admitted_runner():
    runtime = VaeTileRuntime(margin_ratio=0, margin_bytes=0)
    runner = _runner(ControlledBackend())
    runtime.register(runner, lambda: [_tiles(1)])
    runtime.set_budget(VaeTileBudget(1000, 100))
    runtime.prepare()
    for budget in (VaeTileBudget(1000, 100), VaeTileBudget(2000, 50)):
        runtime.set_budget(budget)
        assert len(runner.run(_tiles(1))) == 1


@pytest.mark.parametrize("admitted", [False, True])
def test_same_gate_cannot_override_runtime_allocation(mocker, admitted):
    runtime = VaeTileRuntime(margin_ratio=0, margin_bytes=0)
    backend = ControlledBackend(cost=lambda x: SignatureCost(1400, 0))
    runner = _runner(backend)
    runtime.register(runner, lambda: [_tiles(1)])
    runtime.set_budget(VaeTileBudget(2000 if admitted else 1000))
    runtime.prepare()
    report = runner.prepared_report
    release = mocker.spy(backend, "release")
    pack = mocker.spy(runner, "pack")
    with runtime.gate.authorize_capture("vae_tile_prepare") as auth:
        with pytest.raises(RuntimeError, match="runtime allocation"):
            runner.prepare([_tiles(1)], VaeTileBudget(3000), auth, margin_ratio=0, margin_bytes=0)
    release.assert_not_called()
    pack.assert_not_called()
    assert runner.prepared_report is report
    if admitted:
        assert len(runner.run(_tiles(1))) == 1
    else:
        with pytest.raises(VaeTileAdmissionError):
            runner.run(_tiles(1))


def test_prepare_authorization_does_not_cover_a_sibling_runner():
    runtime = VaeTileRuntime(margin_ratio=0, margin_bytes=0)
    sibling = _runner(ControlledBackend(), identity="sibling")

    def try_sibling(auth):
        with pytest.raises(RuntimeError, match="runtime allocation"):
            sibling.prepare([_tiles(1)], VaeTileBudget(10**9), auth)

    runtime.register(_runner(ControlledBackend(on_measure=try_sibling)), lambda: [_tiles(1)])
    runtime.register(sibling, lambda: [_tiles(1)])
    runtime.set_budget(VaeTileBudget(150))
    result = runtime.prepare()
    assert set(result["prepared"]) == {"rt"}
    assert result["failed"]["sibling"]["report"]["limit_bytes"] == 50


def test_budget_cannot_change_during_authorized_preparation():
    runtime = VaeTileRuntime(margin_ratio=0, margin_bytes=0)
    budget = VaeTileBudget(150)
    runtime.set_budget(budget)

    def change_budget(auth):
        with pytest.raises(VaeTileGateClosedError):
            runtime.set_budget(VaeTileBudget(1))

    runtime.register(_runner(ControlledBackend(on_measure=change_budget)), lambda: [_tiles(1)])
    assert "rt" in runtime.prepare()["prepared"]
    assert runtime.budget == budget


def test_live_runners_share_one_budget_across_repeated_preparation():
    runtime = VaeTileRuntime(margin_ratio=0.0, margin_bytes=0)
    for name in ("first", "second"):
        backend = ControlledBackend(cost=lambda x: SignatureCost(700, 0))
        runtime.register(_runner(backend, identity=name), lambda: [_tiles(1)])
    runtime.set_budget(VaeTileBudget(1000))
    for _ in range(2):
        report = runtime.prepare()
        assert set(report["prepared"]) == {"first"}
        assert report["failed"]["second"]["report"]["limit_bytes"] == 300
    runtime.set_budget(VaeTileBudget(1500))
    assert set(runtime.prepare()["prepared"]) == {"first", "second"}
    runtime.set_budget(VaeTileBudget(1000))
    report = runtime.prepare()
    assert set(report["prepared"]) == {"second"}
    assert report["failed"]["first"]["report"]["limit_bytes"] == 300


@pytest.mark.parametrize("method", ["synchronize", "release"])
def test_failed_invalidation_permanently_rejects_stale_work(monkeypatch, method):
    runtime = VaeTileRuntime(margin_ratio=0.0, margin_bytes=0)
    first_backend = ControlledBackend(cost=lambda x: SignatureCost(300, 0))
    first = _runner(first_backend, identity="first")
    backend = ControlledBackend(cost=lambda x: SignatureCost(700, 0))
    runner = _runner(backend)
    runtime.register(first, lambda: [_tiles(1)])
    runtime.register(runner, lambda: [_tiles(1)])
    runtime.set_budget(VaeTileBudget(1000))
    assert len(runtime.prepare()["prepared"]) == 2

    def fail(*args):
        raise RuntimeError("device cleanup failed")

    monkeypatch.setattr(backend, method, fail)
    with pytest.raises(RuntimeError, match="device cleanup failed"):
        with runtime.weight_mutation("replace"):
            pass
    assert runner.prepared_report is None
    assert runner.generation == runtime.generation
    with pytest.raises(RuntimeError, match="unavailable"):
        runner.run(_tiles(1))
    first_backend.cost = lambda x: SignatureCost(800, 0)
    with pytest.raises(RuntimeError, match="unavailable"):
        runtime.prepare()
    assert first_backend.measure_calls == 1
    with pytest.raises(VaeTileAdmissionError):
        first.run(_tiles(1))


@pytest.mark.parametrize("close_all", [False, True])
def test_retirement_drains_decode_and_prevents_new_submissions(close_all):
    runtime = VaeTileRuntime()
    started = threading.Event()
    finish = threading.Event()

    def decode(x):
        started.set()
        assert finish.wait(5)
        return x

    runner = _runner(ControlledBackend(), execute_fn=decode)
    runtime.register(runner, lambda: [_tiles(1)])
    runtime.set_budget(VaeTileBudget(10**9))
    runtime.prepare()
    with ThreadPoolExecutor(max_workers=2) as pool:
        active = pool.submit(runner.run, _tiles(1))
        try:
            assert started.wait(5)
            retire = pool.submit(runtime.close) if close_all else pool.submit(runtime.unregister_many, {"rt"})
            assert _wait_until(lambda: runtime.gate.closed_reason is not None)
            assert runtime.has_runners
            assert not retire.done()
            with pytest.raises(VaeTileGateClosedError):
                runner.run(_tiles(1))
        finally:
            finish.set()
        assert len(active.result(timeout=5)) == 1
        retire.result(timeout=5)
    assert not runtime.has_runners
    assert runtime.gate.closed_reason is None
    with pytest.raises(RuntimeError, match="closed"):
        runner.run(_tiles(1))


@pytest.mark.parametrize("close_all", [False, True])
def test_failed_retirement_preserves_reservation_and_allows_retry(monkeypatch, close_all):
    runtime = VaeTileRuntime(margin_ratio=0.0, margin_bytes=0)
    backend = ControlledBackend()
    failed = _runner(backend, identity="failed")
    other = _runner(ControlledBackend(), identity="other")
    for runner in (failed, other):
        runtime.register(runner, lambda: [_tiles(1)])
    runtime.set_budget(VaeTileBudget(1000))
    runtime.prepare()
    reservation = failed.prepared_report
    assert reservation is not None

    def fail_release(reason):
        raise RuntimeError("cleanup failed")

    with monkeypatch.context() as patch:
        patch.setattr(backend, "release", fail_release)
        with pytest.raises(RuntimeError, match="cleanup failed"):
            if close_all:
                runtime.close()
            else:
                runtime.unregister_many({"failed"})

    assert runtime.has_runners
    assert failed.prepared_report is reservation
    assert runtime.gate.closed_reason is None
    with pytest.raises(RuntimeError, match="unavailable"):
        failed.run(_tiles(1))
    if close_all:
        with pytest.raises(RuntimeError, match="closed"):
            other.run(_tiles(1))
    else:
        assert len(other.run(_tiles(1))) == 1
        runtime.unregister_many({"other"})
    runtime.unregister_many({"failed"})
    assert backend.releases[-1] == "close"
    assert not runtime.has_runners


def test_exhausted_budget_skips_next_example_and_probe():
    runtime = VaeTileRuntime(margin_ratio=0, margin_bytes=0)
    second = ControlledBackend()
    runtime.register(_runner(ControlledBackend(), identity="first"), lambda: [_tiles(1)])
    runtime.register(_runner(second, identity="second"), lambda: pytest.fail("allocated calibration input"))
    runtime.set_budget(VaeTileBudget(100))
    report = runtime.prepare()
    assert report["failed"]["second"]["report"]["limit_bytes"] == 0
    assert second.measure_calls == 0


def test_stale_closure_cannot_end_same_reason_mutation():
    runtime = VaeTileRuntime()
    stale = runtime.begin_weight_mutation("reload")
    runtime.end_weight_mutation(stale)
    current = runtime.begin_weight_mutation("reload")
    runtime.gate.reopen(stale)
    with pytest.raises(RuntimeError, match="does not match"):
        runtime.end_weight_mutation(stale)
    with pytest.raises(VaeTileGateClosedError), runtime.submission():
        pytest.fail("stale handle reopened the gate")
    assert runtime.end_weight_mutation(current) == 2


def test_close_inside_nested_submission_does_not_wait_for_itself():
    gate = DeviceSubmissionGate()
    with gate.lease(), gate.lease():
        with gate.closed("reload", timeout=0):
            assert gate.closed_reason == "reload"
    with gate.closed("next", timeout=0):
        with pytest.raises(VaeTileGateClosedError), gate.lease():
            pytest.fail("outer lease leaked")


def test_nested_submission_cannot_run_during_mutation(mocker):
    runtime = VaeTileRuntime()
    runner = _runner(ControlledBackend())
    runtime.register(runner, lambda: [_tiles()])
    runtime.set_budget(VaeTileBudget(10**9))
    runtime.prepare()
    forward = mocker.spy(runner, "execute_fn")
    replay = mocker.spy(runner.backend, "replay")
    with runtime.submission(), runtime.weight_mutation("reload"), pytest.raises(VaeTileGateClosedError):
        runner.run(_tiles())
    forward.assert_not_called()
    replay.assert_not_called()


def test_foreign_gate_cannot_prepare_during_weight_mutation():
    runtime = VaeTileRuntime()
    backend = ControlledBackend()
    runner = _runner(backend)
    runtime.register(runner, lambda: [_tiles()])
    with runtime.weight_mutation("reload"), DeviceSubmissionGate().authorize_capture("other") as auth:
        with pytest.raises(RuntimeError, match="different gate"):
            runner.prepare([_tiles()], VaeTileBudget(10**9), auth)
    assert backend.measure_calls == 0
    assert backend.releases == ["reload"]

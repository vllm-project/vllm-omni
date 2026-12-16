# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prepared N, admission and generation lifecycle of the runner (RFC #10537 PR2).

Uses a controlled backend: costs and slot occupancy are scripted, so selection,
rejection and ordering are asserted without a device or induced OOM.
"""

from __future__ import annotations

import pytest
import torch

from tests.helpers.vae_tile_controlled_backend import ControlledBackend
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_admission import SignatureCost, VaeTileAdmissionError, VaeTileBudget
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.diffusion.vae_tile_runtime import DeviceSubmissionGate

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

MIB = 1024 * 1024
NO_MARGIN = dict(margin_ratio=0.0, margin_bytes=0)


def _contract(**kwargs) -> VaeTileContract:
    values = dict(
        operation="decode",
        batching_safe=True,
        concurrent_safe=True,
        capture_safe=False,
        mutable_state="none",
        resident_weights=True,
        weight_generation=0,
    )
    values.update(kwargs)
    return VaeTileContract(**values)


def _runner(backend, *, k=1, **contract_kwargs) -> VaeTileRunner:
    return VaeTileRunner(
        runner_id="streams",
        device="cpu",
        execute_fn=lambda x: x * 2 + 1,
        contract=_contract(**contract_kwargs),
        limits=VaeTileLimits(batch_size=k),
        backend=backend,
    )


def _tiles(count, shape=(1, 2, 1, 4, 4), start=0):
    return [TileTask(i, (i,), torch.full(shape, float(i + 1))) for i in range(start, start + count)]


def _authorized(gate=None):
    gate = gate or DeviceSubmissionGate()
    return gate, gate.authorize_capture("test")


def _prepare(runner, examples, limit, *, headroom=0):
    gate, window = _authorized()
    with window as auth:
        return runner.prepare(examples, VaeTileBudget(limit, headroom), auth, **NO_MARGIN)


def _assert_outputs(tasks, outputs):
    assert [tid for tid, _ in outputs] == [t.tile_id for t in tasks]
    for task, (_, value) in zip(tasks, outputs):
        assert torch.equal(value, task.tensor * 2 + 1)
        assert value.data_ptr() != task.tensor.data_ptr()


def test_unprepared_runner_is_serial_and_never_profiles_while_serving():
    backend = ControlledBackend(max_streams=4)
    runner = _runner(backend)
    tasks = _tiles(6)
    outputs = runner.run(tasks)
    _assert_outputs(tasks, outputs)
    assert runner.last_run["active_slots"] == 1
    assert runner.last_run["fallback_reason"] == "unprepared"
    assert backend.max_in_flight == 1
    assert backend.measure_calls == 0


def test_prepare_derives_n_from_budget_and_run_uses_it():
    backend = ControlledBackend(max_streams=4, shared_bytes=1000, replica_cost=lambda sig: SignatureCost(100, 100))
    runner = _runner(backend, k=2)
    tasks = _tiles(7)
    report = _prepare(runner, [tasks], limit=1350)
    assert report.selected_n == 2
    assert report.limited_by == "memory"
    assert backend.open_streams == [2]
    assert runner.selected_n == 2

    outputs = runner.run(tasks)
    _assert_outputs(tasks, outputs)
    assert runner.last_run["selected_n"] == 2
    assert runner.last_run["active_slots"] == 2
    assert runner.last_run["streams_used"] == 2
    assert backend.max_in_flight == 2
    assert runner.last_run["full_batches"] == 3
    assert runner.last_run["tail_batches"] == 1
    assert runner.last_run["fallback_reason"] is None


def test_work_cap_limits_active_slots_below_selected_n():
    backend = ControlledBackend(max_streams=4)
    runner = _runner(backend)
    examples = [_tiles(4)]
    assert _prepare(runner, examples, limit=10**9).selected_n == 4
    runner.run(_tiles(2))
    assert runner.last_run["selected_n"] == 4
    assert runner.last_run["active_slots"] == 2
    assert backend.max_in_flight == 2


def test_per_signature_replica_cap_bounds_in_flight_units():
    backend = ControlledBackend(max_streams=4, replica_cost=lambda sig: SignatureCost(500, 500))
    runner = _runner(backend)
    tasks = _tiles(4)
    report = _prepare(runner, [tasks], limit=1000)
    assert report.selected_n == 2
    runner.run(tasks)
    assert backend.max_in_flight == 2


@pytest.mark.parametrize("streams", [1, 4])
def test_signature_miss_selects_serial_validated_path(streams):
    backend = ControlledBackend(max_streams=4)
    runner = _runner(backend)
    assert _prepare(runner, [_tiles(streams)], limit=10**9).selected_n == streams
    other = _tiles(4, shape=(1, 2, 1, 5, 3))
    _assert_outputs(other, runner.run(other))
    assert runner.last_run["fallback_reason"] == "signature_miss"
    assert runner.last_run["active_slots"] == 1
    assert backend.max_in_flight == 1


def test_admission_failure_leaves_runner_unprepared_and_releases():
    backend = ControlledBackend(max_streams=4, shared_bytes=1000, replica_cost=lambda sig: SignatureCost(500, 500))
    runner = _runner(backend)
    with pytest.raises(VaeTileAdmissionError):
        _prepare(runner, [_tiles(4)], limit=1400)
    assert runner.selected_n == 1
    assert runner.prepared_report is None
    assert backend.releases[-1] == "prepare_failed"
    runner.run(_tiles(3))
    assert runner.last_run["fallback_reason"] == "unprepared"


def test_unqualified_concurrency_stays_single_stream_after_prepare():
    backend = ControlledBackend(max_streams=4)
    runner = _runner(backend, concurrent_safe=False)
    report = _prepare(runner, [_tiles(4)], limit=10**9)
    assert report.selected_n == 1
    assert "concurrent_safe" in (report.fallback_reason or "")
    runner.run(_tiles(4))
    assert backend.max_in_flight == 1


def test_prepare_requires_active_authorization():
    backend = ControlledBackend()
    runner = _runner(backend)
    gate = DeviceSubmissionGate()
    with gate.authorize_capture("window") as auth:
        pass
    with pytest.raises(RuntimeError, match="revoked"):
        runner.prepare([_tiles(2)], VaeTileBudget(10**9), auth)
    assert backend.measure_calls == 0


def test_failure_mid_run_discards_in_flight_and_runner_stays_usable():
    backend = ControlledBackend(max_streams=4, fail_submit_at=3)
    runner = _runner(backend)
    tasks = _tiles(4)
    assert _prepare(runner, [tasks], limit=10**9).selected_n == 4
    with pytest.raises(RuntimeError, match="controlled submit failure"):
        runner.run(tasks)
    assert backend.discarded == 2
    assert backend.synchronizations >= 1
    assert backend._in_flight == {}
    _assert_outputs(tasks, runner.run(tasks))


def test_invalidate_drops_prepared_state_until_reauthorized():
    backend = ControlledBackend(max_streams=4)
    runner = _runner(backend)
    tasks = _tiles(4)
    _prepare(runner, [tasks], limit=10**9)
    runner.invalidate("weight_update", 5)
    assert runner.generation == 5
    assert runner.prepared_report is None
    assert backend.releases[-1] == "weight_update"
    _assert_outputs(tasks, runner.run(tasks))
    assert runner.last_run["fallback_reason"] == "unprepared"
    assert runner.last_run["generation"] == 5
    with pytest.raises(ValueError, match="advance"):
        runner.invalidate("stale", 5)
    assert _prepare(runner, [tasks], limit=10**9).selected_n == 4


def test_invalidate_rejects_a_runner_that_is_still_executing():
    runner = _runner(ControlledBackend())
    with runner._exclusive():
        with pytest.raises(RuntimeError, match="already executing"):
            runner.invalidate("bypassed drain")


def test_concurrent_safe_requires_a_multi_stream_backend():
    with pytest.raises(ValueError, match="max_streams"):
        _runner(ControlledBackend(max_streams=1))


def test_default_eager_backend_is_single_stream_even_if_prepared():
    runner = VaeTileRunner(
        runner_id="eager",
        device="cpu",
        execute_fn=lambda x: x * 2 + 1,
        contract=_contract(concurrent_safe=False),
    )
    report = _prepare(runner, [_tiles(4)], limit=0)
    assert report.selected_n == 1
    tasks = _tiles(4)
    _assert_outputs(tasks, runner.run(tasks))


def test_measured_capture_peak_must_leave_worker_headroom(monkeypatch):
    backend = ControlledBackend(max_streams=2, shared_bytes=10, replica_cost=lambda _: SignatureCost(10, 10))
    monkeypatch.setattr(backend, "enable_graph", True, raising=False)
    monkeypatch.setattr(backend, "capture_replicas", lambda *args, **kwargs: {"capture_peak_bytes": 70}, raising=False)
    runner = _runner(backend, capture_safe=True)
    tasks = _tiles(2)
    assert _prepare(runner, [tasks], limit=100, headroom=20).selected_n == 2
    with pytest.raises(VaeTileAdmissionError, match="Measured graph peak"):
        _prepare(runner, [tasks], limit=99, headroom=20)
    assert backend.releases[-1] == "prepare_failed"
    assert runner.prepared_report is None
    assert runner.last_prepare_capture == {}
    _assert_outputs(tasks, runner.run(tasks))
    assert runner.last_run["fallback_reason"] == "unprepared"


def test_reserve_all_completed_outputs_before_selecting_streams():
    tasks = _tiles(32)
    output = tasks[0].tensor.nbytes
    backend = ControlledBackend(max_streams=2, replica_cost=lambda _: SignatureCost(512, 512, output_bytes=output))
    runner = _runner(backend)
    limit = 32 * output + 512
    with pytest.raises(VaeTileAdmissionError, match="N=1"):
        _prepare(runner, [tasks], limit=limit - 1)
    report = _prepare(runner, [tasks], limit=limit)
    assert report.selected_n == 1 and report.predicted_peak_bytes == limit
    _assert_outputs(tasks, runner.run(tasks))


def test_replay_charges_transient_copies_and_retained_tiles(monkeypatch):
    tasks = _tiles(32)
    output = tasks[0].tensor.nbytes
    cost = SignatureCost(512, 512, output_bytes=output, replay_staging_bytes=2 * output)
    backend = ControlledBackend(max_streams=2, replica_cost=lambda _: cost)
    monkeypatch.setattr(backend, "enable_graph", True, raising=False)
    monkeypatch.setattr(
        backend, "capture_replicas", lambda *args, **kwargs: {"capture_peak_bytes": 2048}, raising=False
    )
    runner = _runner(backend, capture_safe=True)
    limit = 2048 + 32 * output + 2 * (2 * output)
    with pytest.raises(VaeTileAdmissionError, match="Measured graph peak"):
        _prepare(runner, [tasks], limit=limit - 1)
    assert backend.releases[-1] == "prepare_failed"
    report = _prepare(runner, [tasks], limit=limit)
    assert report.selected_n == 2 and report.budget_charge_bytes == limit


@pytest.mark.parametrize("batch_size", [1, 2])
def test_only_owned_single_outputs_can_transfer_storage(batch_size):
    backend = ControlledBackend()
    runner = _runner(backend, k=batch_size)
    packed = runner._pack(_tiles(batch_size))
    output = packed.tensor.clone()
    borrowed = runner._unpack(output, packed)
    assert all(tile.data_ptr() != output.data_ptr() for tile in borrowed)
    backend.owns_output = True
    values = runner._unpack(output, packed)
    assert (values[0].data_ptr() == output.data_ptr()) == (batch_size == 1)
    with torch.inference_mode():
        inference = output.clone()
    writable = runner._unpack(inference, packed)
    assert all(not tile.is_inference() for tile in writable)
    writable[0].zero_()
    assert torch.equal(inference, output)


def test_predicted_signatures_match_packed_full_and_tail_batches():
    from vllm_omni.diffusion.vae_tile_runner import packed_signature

    runner = _runner(ControlledBackend(), k=2)
    units = runner._plan(_tiles(3))
    assert len(units) == 2
    assert units[0].signature != units[1].signature
    for unit in units:
        packed = runner._pack(unit.tasks).tensor
        assert unit.signature == packed_signature(packed.shape, packed.dtype, packed.device)

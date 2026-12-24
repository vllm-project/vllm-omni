# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single stream tile planning and graph lifecycle."""

import pytest
import torch

from tests.helpers.vae_tile_controlled_backend import ControlledBackend
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_admission import SignatureCost, VaeTileAdmissionError, VaeTileBudget
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.diffusion.vae_tile_runtime import DeviceSubmissionGate

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def tiles(count=9):
    return [TileTask(i, (i,), torch.full((1, 2, 1, 4, 4), float(i))) for i in range(count)]


def make(graph=False, k="auto"):
    backend = ControlledBackend()
    backend.enable_graph = graph
    return VaeTileRunner(
        runner_id="test",
        device="cpu",
        execute_fn=lambda x: x * 2,
        contract=VaeTileContract("decode", True, graph, "none", True, 0),
        limits=VaeTileLimits(k),
        backend=backend,
    )


def prepare(runner, tasks, limit=10000):
    with DeviceSubmissionGate().authorize_capture("test") as auth:
        return runner.prepare([tasks], VaeTileBudget(limit), auth, margin_ratio=0, margin_bytes=0)


@pytest.mark.parametrize("k", [1, 3, 8, 9])
def test_auto_uses_largest_feasible_batch(k):
    runner = make()
    tasks = tiles()
    report = prepare(runner, tasks, k * 100)
    assert list(report.batch_sizes.values()) == [k]
    results = runner.run(tasks)
    assert runner.last_run["units"] == (9 + k - 1) // k
    assert all(torch.equal(value, tasks[i].tensor * 2) for i, value in results)


def test_two_shapes_have_independent_limits_and_unseen_groups_are_rejected():
    runner = make()
    tasks = tiles()
    tasks += [TileTask(i, (i,), torch.ones(1, 2, 1, 3, 4)) for i in range(9, 12)]
    assert sorted(prepare(runner, tasks, 500).batch_sizes.values()) == [3, 5]
    with pytest.raises(VaeTileAdmissionError):
        runner.run([TileTask(i, (i,), torch.ones(1, 2, 1, 2, 4)) for i in range(3)])


def test_reject_entire_request_before_packing(mocker):
    runner = make(True, 4)
    tasks = tiles(2)
    with pytest.raises(VaeTileAdmissionError):
        runner.run(tasks)
    prepare(runner, tasks)
    pack = mocker.spy(runner, "pack")
    for request in (tiles(4), tasks[:1], tasks + [TileTask(2, (2,), torch.ones(1, 2, 1, 2, 4))]):
        with pytest.raises(VaeTileAdmissionError):
            runner.run(request)
    pack.assert_not_called()
    assert len(runner.run(tasks)) == 2


def test_no_probe_without_headroom():
    runner = make()
    with pytest.raises(VaeTileAdmissionError):
        prepare(runner, tiles(), 0)
    assert runner.backend.measure_calls == 0


@pytest.mark.parametrize("count", [9, 10])
def test_replay_full_and_run_tail_eager_then_invalidate(count, mocker):
    runner = make(True, 4)
    tasks = tiles(count)
    pack = mocker.spy(runner, "pack")
    prepare(runner, tasks)
    assert pack.call_count == runner.backend.measure_calls + 1
    assert len(runner.backend.graphs) == 1
    first = runner.run(tasks)
    assert runner.last_run["graph_batches"] == 2
    assert runner.last_run["eager_batches"] == runner.last_run["tail_batches"] == 1
    assert runner.last_run["mode"] == "mixed"
    with pytest.raises(VaeTileAdmissionError):
        runner.run(tasks[:3])
    runner.invalidate()
    assert not runner.backend.graphs
    assert torch.equal(first[-1][1], tasks[-1].tensor * 2)
    with pytest.raises(VaeTileAdmissionError):
        runner.run(tasks)


def test_no_fit_and_actual_capture_overflow(monkeypatch):
    runner = make(True)
    with pytest.raises(VaeTileAdmissionError):
        prepare(runner, tiles(), 99)
    monkeypatch.setattr(runner.backend, "capture", lambda *args: 10001)
    with pytest.raises(VaeTileAdmissionError):
        prepare(runner, tiles())
    assert runner.prepared_report is None


@pytest.mark.parametrize("value", [0, -1, True, 1.2, "bad", "4"])
def test_invalid_k(value):
    with pytest.raises(ValueError):
        VaeTileLimits(value)


def test_fixed_batch_does_not_silently_shrink():
    runner = make(k=4)
    with pytest.raises(VaeTileAdmissionError):
        prepare(runner, tiles(), 300)
    assert runner.backend.measure_calls == 1


def test_auto_reduces_k_on_nonlinear_cost_and_dispatches_tensors(monkeypatch):
    runner = make()
    runner.backend.cost = lambda x: SignatureCost(999 if len(x) > 3 else 100 * len(x), 0)
    tasks = tiles(7)
    assert list(prepare(runner, tasks, 700).batch_sizes.values()) == [3]
    sizes = []
    original = runner.exec_many

    def execute(x):
        assert isinstance(x, torch.Tensor)
        sizes.append(len(x))
        return original(x)

    monkeypatch.setattr(runner, "exec_many", execute)
    runner.run(tasks)
    assert sizes == [3, 3, 1]


def test_tail_reuses_another_groups_full_graph_and_keeps_original_batch():
    runner = make(True, 4)
    tasks = tiles(6) + [TileTask(6, (6,), torch.ones(2, 2, 1, 4, 4))]
    report = prepare(runner, tasks, limit=600)
    assert report.predicted_peak_bytes == 600
    assert len(runner.backend.graphs) == 2
    results = runner.run(tasks)
    assert runner.last_run["tail_batches"] == 1
    assert runner.last_run["graph_batches"] == 3
    assert all(torch.equal(value, tasks[i].tensor * 2) for i, value in results)


def test_eager_tails_share_workspace_while_graph_is_resident(monkeypatch):
    runner = make(True, 4)
    with DeviceSubmissionGate().authorize_capture("test") as auth:
        report = runner.prepare([tiles(9), tiles(10)], VaeTileBudget(600), auth, margin_ratio=0, margin_bytes=0)
    assert report.predicted_peak_bytes == 400 + 200
    assert runner.backend.measure_calls == 3
    assert len(runner.backend.graphs) == 1
    monkeypatch.setattr(runner.backend, "capture", lambda *args: 401)
    with pytest.raises(VaeTileAdmissionError, match="Captured"):
        prepare(runner, tiles(10), 600)
    assert not runner.backend.graphs


@pytest.mark.parametrize(("count", "initial"), [(24, 8), (14, 7)])
def test_auto_screens_then_recovers_from_probe_oom_and_refines(count, initial):
    runner = make(True)
    probes = []

    def cost(x):
        probes.append(len(x))
        if len(x) > 6:
            runner.backend.events.append("oom")
            raise torch.OutOfMemoryError("simulated")
        return SignatureCost(100 * len(x), 0)

    runner.backend.cost = cost
    report = prepare(runner, tiles(count), 800)
    assert list(report.batch_sizes.values()) == [6]
    assert probes[:3] == [1, initial, initial // 2]
    assert max(probes) == initial
    assert runner.backend.events[-2:] == ["oom", "sync"]
    assert len(runner.backend.graphs) == 1


def test_pack_oom_cleanup_failure_stops_search(mocker):
    runner = make()
    pack = mocker.patch.object(runner, "pack", side_effect=torch.OutOfMemoryError())
    mocker.patch.object(runner.backend, "synchronize", side_effect=[None, RuntimeError("sync failed"), None])
    with pytest.raises(RuntimeError, match="sync failed"):
        prepare(runner, tiles())
    pack.assert_called_once()
    assert runner.backend.releases == ["prepare", "prepare_failed"]


@pytest.mark.parametrize("size", ["auto", 4])
def test_no_retry_below_one_or_below_fixed_batch(size):
    runner = make(k=size)

    def cost(x):
        if size == "auto" or len(x) == size:
            raise torch.OutOfMemoryError("simulated")
        return SignatureCost(100, 0)

    runner.backend.cost = cost
    with pytest.raises(VaeTileAdmissionError):
        prepare(runner, tiles())
    assert runner.backend.measure_calls == (1 if size == "auto" else 2)
    assert runner.prepared_report is None


def test_non_oom_errors_and_capture_failures_are_not_retried(mocker):
    runner = make(True)
    runner.backend.cost = mocker.Mock(side_effect=RuntimeError("bad kernel"))
    with pytest.raises(RuntimeError, match="bad kernel"):
        prepare(runner, tiles())
    runner.backend.cost.assert_called_once()
    runner = make(True)
    capture = mocker.patch.object(runner.backend, "capture", side_effect=torch.OutOfMemoryError())
    with pytest.raises(torch.OutOfMemoryError):
        prepare(runner, tiles())
    capture.assert_called_once()
    assert runner.prepared_report is None


@pytest.mark.parametrize("ratio,margin", [(-0.5, 0), (0, -1), (float("inf"), 0), (float("nan"), 0)])
def test_reject_invalid_margins_before_examples(ratio, margin):
    runner = make()
    with DeviceSubmissionGate().authorize_capture("test") as auth, pytest.raises(ValueError, match="margins"):
        runner.prepare(
            lambda: pytest.fail("built examples"), VaeTileBudget(100), auth, margin_ratio=ratio, margin_bytes=margin
        )
    assert runner.backend.measure_calls == 0

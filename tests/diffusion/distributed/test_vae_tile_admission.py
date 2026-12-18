# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single stream tile planning and graph lifecycle."""

import pytest
import torch

from tests.helpers.vae_tile_controlled_backend import ControlledBackend
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_admission import VaeTileAdmissionError, VaeTileBudget, parse_batch_size, select_k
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


def test_replay_full_and_tail_then_invalidate():
    runner = make(True, 4)
    tasks = tiles()
    prepare(runner, tasks)
    assert len(runner.backend.graphs) == 2
    first = runner.run(tasks)
    assert runner.last_run["graph_batches"] == 3
    with pytest.raises(VaeTileAdmissionError):
        runner.run(tasks[:2])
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


@pytest.mark.parametrize("value", [0, -1, True, 1.2, "bad"])
def test_invalid_k(value):
    with pytest.raises(ValueError):
        parse_batch_size(value)


def test_fixed_batch_does_not_silently_shrink():
    assert select_k(9, budget=3, estimate=lambda k: k, requested=4) == 0


def test_auto_reduces_k_on_nonlinear_cost_and_dispatches_tensors(monkeypatch):
    from vllm_omni.diffusion.vae_tile_admission import SignatureCost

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
    assert sizes == [3, 3]

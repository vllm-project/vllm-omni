# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Grouping and batch execution for image VAE tiles."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.vae_tile_controlled_backend import ControlledBackend, prepare_tiles
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_admission import VaeTileAdmissionError
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner


def _contract(**kwargs) -> VaeTileContract:
    values = dict(
        operation="decode",
        batching_safe=True,
        capture_safe=False,
        mutable_state="none",
        resident_weights=True,
        weight_generation=0,
    )
    values.update(kwargs)
    return VaeTileContract(**values)


def _runner(*, batch_size: int = 1, device: str = "cpu", execute_fn=None, **contract_kwargs) -> VaeTileRunner:
    backend = ControlledBackend()
    backend.enable_graph = contract_kwargs.get("capture_safe", False)
    return VaeTileRunner(
        runner_id="unit-test",
        backend=backend,
        device=torch.device(device),
        execute_fn=execute_fn or (lambda x: x * 2 + 1),
        contract=_contract(**contract_kwargs),
        limits=VaeTileLimits(batch_size=batch_size),
    )


def _tiles(count: int = 5, shape=(1, 2, 1, 4, 4), device="cpu", start=0) -> list[TileTask]:
    return [TileTask(i, (i,), torch.full(shape, float(i + 1), device=device)) for i in range(start, start + count)]


@pytest.mark.core_model
@pytest.mark.cpu
def test_limits_reject_invalid_values():
    with pytest.raises(ValueError, match="positive"):
        VaeTileLimits(batch_size=0)


@pytest.mark.core_model
@pytest.mark.cpu
def test_k1_preserves_tile_ids_and_owned_outputs():
    runner = _runner(batch_size=1)
    tasks = _tiles(3)
    outputs = runner.run(tasks)
    assert [tile_id for tile_id, _ in outputs] == [task.tile_id for task in tasks]
    for task, (_, value) in zip(tasks, outputs):
        assert torch.equal(value, task.tensor * 2 + 1)
        assert value.data_ptr() != task.tensor.data_ptr()
    assert runner.last_run["eager_batches"] == 3
    assert runner.last_run["full_batches"] == 3
    assert runner.last_run["tail_batches"] == 0


@pytest.mark.core_model
@pytest.mark.cpu
def test_pack_only_on_dispatch(monkeypatch):
    events = []

    def decode(x):
        events.append(("decode", len(x)))
        return x

    runner = _runner(batch_size=2, execute_fn=decode)
    prepare_tiles(runner, _tiles(5))
    pack = runner.pack

    def track(tasks):
        events.append(("pack", len(tasks)))
        return pack(tasks)

    monkeypatch.setattr(runner, "pack", track)
    runner.run(_tiles(5))
    assert events == [(step, size) for size in (2, 2, 1) for step in ("pack", "decode")]


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("shape", [(1, 2, 1, 4, 4), (2, 2, 4, 4)])
def test_full_and_tail_batches_preserve_order_and_extents(shape):
    seen: list[tuple[int, ...]] = []

    def execute_fn(x: torch.Tensor) -> torch.Tensor:
        seen.append(tuple(x.shape))
        return x * 3

    runner = _runner(batch_size=4, execute_fn=execute_fn)
    tasks = _tiles(10, shape=shape)
    prepare_tiles(runner, tasks)
    outputs = runner.run(tasks)
    assert seen == [(n * shape[0], *shape[1:]) for n in (4, 4, 2)]
    assert [tile_id for tile_id, _ in outputs] == list(range(10))
    for task, (_, value) in zip(tasks, outputs):
        assert value.shape == task.tensor.shape
        assert torch.equal(value, task.tensor * 3)
    assert runner.last_run["full_batches"] == 2
    assert runner.last_run["tail_batches"] == 1


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("shape", [(1, 2, 4), (1, 2, 3, 4, 4), (1, 2, 1, 1, 4, 4)])
def test_reject_non_image_tiles(shape):
    with pytest.raises(ValueError, match="image tiles"):
        _runner().run(_tiles(1, shape=shape))


@pytest.mark.core_model
@pytest.mark.cpu
def test_image_layouts_use_separate_graphs():
    runner = _runner(batch_size=2, capture_safe=True)
    tasks = _tiles(2, shape=(1, 2, 4, 4)) + _tiles(2, start=2)
    prepare_tiles(runner, tasks)
    assert len(runner.backend.graphs) == 2
    for tile_id, output in runner.run(tasks):
        torch.testing.assert_close(output, tasks[tile_id].tensor * 2 + 1)
    assert runner.last_run["graph_batches"] == 2


@pytest.mark.core_model
@pytest.mark.cpu
def test_mixed_shapes_group_independently():
    seen: list[tuple[int, ...]] = []

    def execute_fn(x: torch.Tensor) -> torch.Tensor:
        seen.append(tuple(x.shape))
        return x + 1

    runner = _runner(batch_size=4, execute_fn=execute_fn)
    tasks = _tiles(3, shape=(1, 2, 1, 4, 4)) + _tiles(2, shape=(1, 2, 1, 3, 5), start=100)
    prepare_tiles(runner, tasks)
    outputs = dict(runner.run(tasks))
    assert seen == [(3, 2, 1, 4, 4), (2, 2, 1, 3, 5)]
    assert set(outputs) == {0, 1, 2, 100, 101}
    assert outputs[0].shape == (1, 2, 1, 4, 4)
    assert outputs[100].shape == (1, 2, 1, 3, 5)


@pytest.mark.core_model
@pytest.mark.cpu
def test_k_gt_1_requires_batching_safe():
    with pytest.raises(ValueError, match="batching_safe"):
        _runner(batch_size=2, batching_safe=False)


@pytest.mark.core_model
@pytest.mark.cpu
def test_duplicate_ids_reentry_invalidation_and_close():
    runner = _runner(batch_size=2)
    tasks = _tiles(2)
    with pytest.raises(ValueError, match="Duplicate"):
        runner.run([tasks[0], tasks[0]])
    with runner._exclusive():
        with pytest.raises(RuntimeError, match="already executing"):
            runner.run(tasks)
    prepare_tiles(runner, tasks)
    assert len(runner.run(tasks)) == 2
    runner.invalidate("test")
    assert runner.generation == 1
    with pytest.raises(VaeTileAdmissionError):
        runner.run(tasks)
    runner.close()
    with pytest.raises(RuntimeError, match="closed"):
        runner.run(tasks)


@pytest.mark.core_model
@pytest.mark.cpu
def test_exec_many_hook_matches_per_tile_loop():
    from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
        DistributedOperator,
        dispatch_tiles,
    )

    runner = _runner(batch_size=3)
    tasks = _tiles(5)
    operator = DistributedOperator(
        split=lambda z: ([], None),
        exec=lambda task: task.tensor * 2 + 1,
        merge=lambda *_: None,
        runner=runner,
    )
    prepare_tiles(runner, tasks)
    via_hook = dispatch_tiles(tasks, operator.exec, operator.runner)
    via_loop = [(task.tile_id, operator.exec(task)) for task in tasks]
    assert [tile_id for tile_id, _ in via_hook] == [tile_id for tile_id, _ in via_loop]
    for (_, left), (_, right) in zip(via_hook, via_loop):
        assert torch.equal(left, right)


@pytest.mark.core_model
@pytest.mark.cpu
def test_run_completes_owned_copies_before_return(monkeypatch):
    runner = _runner(batch_size=2)
    events = []
    prepare_tiles(runner, _tiles(3))
    unpack = runner.unpack

    def unpack_and_record(raw, packed):
        values = unpack(raw, packed)
        events.append("copy")
        return values

    monkeypatch.setattr(runner, "unpack", unpack_and_record)
    monkeypatch.setattr(runner.backend, "synchronize", lambda: events.append("sync"))
    with torch.inference_mode():
        outputs = runner.run(_tiles(3))
    assert events[-1] == "sync"
    assert events.count("copy") == 2
    for _, tile in outputs:
        assert not tile.is_inference()


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("oversized", [False, True])
def test_profile_miss_rejects_unbudgeted_fallback(monkeypatch, oversized):
    from vllm_omni.diffusion.vae_tile_admission import VaeTileAdmissionError

    runner = _runner(batch_size=2)
    tasks = _tiles(3)
    prepare_tiles(runner, tasks)
    if oversized:
        tasks = _tiles(4)
    else:
        tasks[-1].tensor = tasks[-1].tensor[..., :1]
    monkeypatch.setattr(runner, "execute_fn", lambda _: pytest.fail("unbudgeted execution"))
    with pytest.raises(VaeTileAdmissionError):
        runner.run(tasks)


@pytest.mark.core_model
@pytest.mark.cpu
def test_idle_rank_skips_unprepared_runner(monkeypatch):
    from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import dispatch_tiles

    runner = _runner(batch_size=4)
    monkeypatch.setattr(runner, "run", lambda _: pytest.fail("idle runner invoked"))
    assert dispatch_tiles([], lambda _: pytest.fail("unexpected tile"), runner) == []


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("dtype", [None, torch.bfloat16])
def test_graph_and_eager_tail_share_autocast_policy(dtype):
    weight = torch.randn(4, 4)
    runner = _runner(batch_size=2, capture_safe=True, autocast_dtype=dtype, execute_fn=lambda x: x @ weight)
    tasks = _tiles(3)
    prepare_tiles(runner, tasks)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype is None):
        outputs = runner.run(tasks)
    assert runner.last_run["mode"] == "mixed"
    with torch.autocast("cpu", dtype=dtype, enabled=dtype is not None):
        for i, output in outputs:
            torch.testing.assert_close(output, tasks[i].tensor @ weight)

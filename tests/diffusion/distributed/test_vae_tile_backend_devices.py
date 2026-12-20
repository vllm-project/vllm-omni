# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-stream graph replay on accelerator backends."""

import os

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_admission import VaeTileAdmissionError, VaeTileBudget
from vllm_omni.diffusion.vae_tile_backend import create_vae_tile_backend
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.diffusion.vae_tile_runtime import DeviceSubmissionGate
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_GRAPH_NAMES = {"cuda": "CUDAGraph", "npu": "NPUGraph", "xpu": "XPUGraph"}
_HARDWARE = {"cuda": "L4", "npu": "A2", "xpu": "B60"}


def _torch_graph_apis_present(device_type: str) -> bool:
    graph_name = _GRAPH_NAMES.get(device_type)
    if graph_name is None:
        return False
    api = getattr(torch, device_type, None)
    graph = getattr(api, graph_name, None)
    return (
        callable(graph)
        and callable(getattr(graph, "pool", None))
        and all(callable(getattr(api, name, None)) for name in ("graph", "Stream", "memory_snapshot"))
    )


def independent_graph_runtime(device: torch.device) -> tuple[bool, str]:
    """Return whether this runtime can qualify graphs, without consulting the factory or capture_safe."""
    if device.type == "cuda":
        if torch.version.hip is not None:
            return False, "HIP runtime is not a CUDA VAE tile graph target"
        if torch.version.cuda is None:
            return False, "CUDA runtime is unavailable"
        if not _torch_graph_apis_present("cuda"):
            return False, "CUDA graph APIs unavailable"
        try:
            allocator = torch.cuda.memory.get_allocator_backend()
        except (AttributeError, RuntimeError) as exc:
            return False, f"CUDA allocator backend unavailable: {exc}"
        if allocator != "native":
            return False, f"CUDA allocator {allocator!r} does not support graph pool accounting"
        return True, f"cuda native allocator torch={torch.__version__} cuda={torch.version.cuda}"
    if device.type == "npu":
        if not _torch_graph_apis_present("npu"):
            return False, "NPU graph APIs unavailable"
        get_queue = getattr(torch.npu, "get_task_queue_enable", None)
        try:
            queue = get_queue() if callable(get_queue) else int(os.getenv("TASK_QUEUE_ENABLE", "1"))
        except (RuntimeError, ValueError) as exc:
            return False, f"NPU task queue mode unavailable: {exc}"
        if queue == 2:
            return False, "NPUGraph capture does not support TASK_QUEUE_ENABLE=2"
        config = os.getenv("PYTORCH_NPU_ALLOC_CONF", "") or os.getenv("PYTORCH_ALLOC_CONF", "")
        for item in config.split(","):
            key, _, value = item.partition(":")
            if key.strip() == "pin_memory_expandable_segments" and value.strip() == "True":
                return False, "NPUGraph capture does not support expandable pinned memory"
        return True, f"npu graph APIs torch={torch.__version__} queue={queue}"
    if device.type == "xpu":
        from vllm_omni.platforms.interface import supports_xpu_graph

        if not supports_xpu_graph():
            return False, "XPU graphs require torch>=2.11"
        if not _torch_graph_apis_present("xpu"):
            return False, "XPU graph APIs unavailable"
        return True, f"xpu graph APIs torch={torch.__version__}"
    return False, f"no VAE tile graph runtime for {device.type}"


def _runtime_record(device: torch.device, runtime: str, stats: dict | None = None) -> str:
    parts = [
        f"device={device}",
        f"device_type={device.type}",
        f"runtime={runtime}",
        f"torch={torch.__version__}",
    ]
    if stats is not None:
        parts.extend(
            [
                f"mode={stats.get('mode')}",
                f"graph_batches={stats.get('graph_batches')}",
                f"eager_batches={stats.get('eager_batches')}",
                f"tail_batches={stats.get('tail_batches')}",
                f"full_batches={stats.get('full_batches')}",
            ]
        )
    return " ".join(parts)


def _build_runner(device, graph, k, shape):
    backend = create_vae_tile_backend(device, enable_graph=graph)
    tasks = [TileTask(i, (i,), torch.randn(shape, device=device)) for i in range(7)]
    weight = 2 * torch.eye(shape[-1], device=device)
    runner = VaeTileRunner(
        runner_id="single",
        device=device,
        execute_fn=lambda x: x @ weight + 1,
        contract=VaeTileContract("decode", True, graph, "none", True, 0),
        backend=backend,
        limits=VaeTileLimits(k),
    )
    return backend, tasks, runner


def _prepare(runner, tasks):
    with DeviceSubmissionGate().authorize_capture("prepare") as auth:
        return runner.prepare([tasks], VaeTileBudget(1024**3), auth)


def _assert_fresh_side_stream_outputs(runner, device, tasks):
    api = torch.get_device_module(device)
    stream = api.Stream(device=device)
    stream.wait_stream(api.current_stream(device))
    with api.stream(stream):
        fresh = [TileTask(t.tile_id, (t.tile_id,), t.tensor + 10) for t in reversed(tasks)]
        second = runner.run(fresh)
    stream.synchronize()
    assert sorted(i for i, _ in second) == list(range(len(tasks)))
    for i, out in second:
        torch.testing.assert_close(out, (tasks[i].tensor + 10) * 2 + 1)
    return second


def _captured_graph_count(backend) -> int:
    graphs = getattr(backend, "_graphs", None)
    return 0 if not graphs else len(graphs)


@pytest.mark.cpu
def test_independent_graph_runtime_cpu_is_unsupported():
    supported, reason = independent_graph_runtime(torch.device("cpu"))
    assert not supported
    assert "cpu" in reason


@hardware_test(res=_HARDWARE, num_cards=1)
@pytest.mark.parametrize("graph,k", [(False, "auto"), (True, 1), (True, 3), (True, "auto")])
@pytest.mark.parametrize("shape", [(1, 2, 4, 4), (1, 2, 1, 4, 4)])
def test_single_stream_replay_and_ownership(graph, k, shape):
    device = current_omni_platform.get_torch_device(0)
    supported, runtime = independent_graph_runtime(device)
    require_graph = bool(graph and supported)
    backend, tasks, runner = _build_runner(device, graph, k, shape)
    if k == 3:
        other = (1, 2, 1, 4, 4) if len(shape) == 4 else (1, 2, 4, 4)
        tasks.extend(TileTask(i, (i,), torch.randn(other, device=device)) for i in range(7, 14))
    try:
        report = _prepare(runner, tasks)
        assert runner.contract.capture_safe == require_graph
        if require_graph:
            assert backend.enable_graph
            assert _captured_graph_count(backend) == (2 if k == 3 else 1)
            if k == 3:
                assert len({tuple(entry.graph.pool()) for entry in backend._graphs.values()}) == 2
        if k == "auto":
            assert list(report.batch_sizes.values()) == [7]
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            first = runner.run(tasks)
        stats = runner.last_run
        print(_runtime_record(device, runtime, stats))
        if require_graph:
            assert stats["graph_batches"] == stats["full_batches"]
            assert stats["mode"] != "eager"
            if k == 3:
                assert stats["mode"] == "mixed"
                assert stats["graph_batches"] == 4
                assert stats["tail_batches"] == stats["eager_batches"] == 2
        else:
            assert stats["graph_batches"] == 0
            assert stats["mode"] == "eager"
        _assert_fresh_side_stream_outputs(runner, device, tasks)
        assert sorted(i for i, _ in first) == list(range(len(tasks)))
        for i, out in first:
            torch.testing.assert_close(out, tasks[i].tensor * 2 + 1)
        runner.invalidate()
        assert _captured_graph_count(backend) == 0
        with pytest.raises(VaeTileAdmissionError):
            runner.run(tasks)
    finally:
        runner.close()


@hardware_test(res=_HARDWARE, num_cards=1)
@pytest.mark.parametrize("shape", [(1, 2, 4, 4), (1, 2, 1, 4, 4)])
def test_graph_required_k3_replay(shape):
    """Qualify graph capture/replay. Eager-only fallback is not a graph pass."""
    device = current_omni_platform.get_torch_device(0)
    supported, runtime = independent_graph_runtime(device)
    if not supported:
        pytest.skip(f"VAE tile graph qualification unsupported: {_runtime_record(device, runtime)}")
    backend, tasks, runner = _build_runner(device, True, 3, shape)
    try:
        _prepare(runner, tasks)
        assert backend.enable_graph
        assert _captured_graph_count(backend) > 0
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            first = runner.run(tasks)
        stats = runner.last_run
        print(_runtime_record(device, runtime, stats))
        assert stats["mode"] == "mixed"
        assert stats["graph_batches"] == 2
        assert stats["tail_batches"] == stats["eager_batches"] == 1
        _assert_fresh_side_stream_outputs(runner, device, tasks)
        for i, out in first:
            torch.testing.assert_close(out, tasks[i].tensor * 2 + 1)
        runner.invalidate()
        with pytest.raises(VaeTileAdmissionError):
            runner.run(tasks)
    finally:
        runner.close()

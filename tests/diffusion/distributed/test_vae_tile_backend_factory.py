# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Capability checks do not require accelerator initialization."""

import pytest

from vllm_omni.diffusion.vae_tile_backend import EagerTileBackend, create_vae_tile_backend

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_device_mismatch_falls_back_to_eager(mocker):
    platform = mocker.patch("vllm_omni.diffusion.vae_tile_backend.current_omni_platform")
    platform.device_type = "npu"
    backend = create_vae_tile_backend("cpu", enable_graph=True)
    assert isinstance(backend, EagerTileBackend)
    assert not backend.enable_graph
    platform.get_vae_tile_backend_cls.assert_not_called()


@pytest.fixture
def npu_backend(mocker, monkeypatch):
    import torch

    from vllm_omni.platforms.npu.vae_tile_backend import NpuVaeTileBackend

    class NpuBackend(NpuVaeTileBackend):
        device_type = "cpu"

    for name in ("NPUGraph", "graph", "memory_snapshot"):
        mocker.patch.object(torch.cpu, name, create=True)
    monkeypatch.delenv("PYTORCH_NPU_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    return NpuBackend


def test_npu_effective_queue_overrides_environment(mocker, monkeypatch, npu_backend):
    import torch

    monkeypatch.setenv("TASK_QUEUE_ENABLE", "2")
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True,pin_memory_expandable_segments:False")
    mocker.patch.object(torch.cpu, "get_task_queue_enable", return_value=1, create=True)
    assert npu_backend.graph_supported()


@pytest.mark.parametrize("reason", ["npu_queue", "npu_env", "npu_pin", "generic_pin"])
def test_unsupported_npu_graph_keeps_eager_batching(mocker, monkeypatch, npu_backend, reason):
    import torch

    monkeypatch.setenv("TASK_QUEUE_ENABLE", "2" if reason == "npu_env" else "1")
    if reason == "npu_queue":
        mocker.patch.object(torch.cpu, "get_task_queue_enable", return_value=2, create=True)
    if reason in ("npu_pin", "generic_pin"):
        key = "PYTORCH_NPU_ALLOC_CONF" if reason == "npu_pin" else "PYTORCH_ALLOC_CONF"
        monkeypatch.setenv(key, "expandable_segments:True, pin_memory_expandable_segments: True")
    _assert_eager_batching(mocker, npu_backend)


@pytest.mark.parametrize("async_allocator", [False, True])
def test_unsupported_graph_keeps_eager_batching(mocker, async_allocator):
    import torch

    from vllm_omni.platforms.vae_tile_backend import TorchVaeTileBackend

    class NoGraphBackend(TorchVaeTileBackend):
        device_type = "cpu"
        graph_name = "UnavailableGraph"

    if async_allocator:
        pytest.importorskip("vllm.platforms.cuda", exc_type=ImportError)
        from vllm_omni.platforms.cuda.vae_tile_backend import CudaVaeTileBackend

        class AsyncBackend(CudaVaeTileBackend):
            device_type = "cpu"

        for name in ("CUDAGraph", "graph", "memory_snapshot", "memory", "device"):
            mocker.patch.object(torch.cpu, name, create=True)
        torch.cpu.memory.get_allocator_backend.return_value = "cudaMallocAsync"
        _assert_eager_batching(mocker, AsyncBackend)
        torch.cpu.memory.get_allocator_backend.assert_called_once()
        torch.cpu.memory_snapshot.assert_not_called()
    else:
        _assert_eager_batching(mocker, NoGraphBackend)


def _assert_eager_batching(mocker, backend_cls):
    import torch

    from tests.helpers.vae_tile_controlled_backend import prepare_tiles
    from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
    from vllm_omni.diffusion.vae_tile_admission import SignatureCost
    from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner

    platform = mocker.patch("vllm_omni.diffusion.vae_tile_backend.current_omni_platform")
    platform.device_type = "cpu"
    platform.get_vae_tile_backend_cls.return_value = backend_cls
    backend = create_vae_tile_backend("cpu", enable_graph=True)
    capture = mocker.spy(backend, "capture")
    mocker.patch.object(backend, "measure", return_value=SignatureCost(128, 16))
    forward = mocker.Mock(side_effect=lambda x: x + 1)
    runner = VaeTileRunner(
        runner_id="missing-graph",
        device="cpu",
        execute_fn=forward,
        contract=VaeTileContract("decode", True, True, "none", True, 0),
        limits=VaeTileLimits("auto"),
        backend=backend,
    )
    tasks = [TileTask(i, (i,), torch.full((1, 1, 1, 2, 2), float(i))) for i in range(3)]
    prepare_tiles(runner, tasks)
    results = runner.run(tasks)
    capture.assert_not_called()
    assert not backend.enable_graph and not runner.contract.capture_safe
    forward.assert_called_once()
    assert forward.call_args.args[0].shape[0] == 3
    assert runner.last_run["mode"] == "eager"
    for tile_id, output in results:
        torch.testing.assert_close(output, tasks[tile_id].tensor + 1)


def test_requested_graph_can_execute_on_eager_backend(mocker):
    import torch

    from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
    from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileRunner

    platform = mocker.patch("vllm_omni.diffusion.vae_tile_backend.current_omni_platform")
    platform.device_type = "cpu"
    platform.get_vae_tile_backend_cls.return_value = None
    runner = VaeTileRunner(
        runner_id="fallback",
        device="cpu",
        execute_fn=lambda x: x + 1,
        contract=VaeTileContract("decode", True, True, "none", True, 0),
        backend=create_vae_tile_backend("cpu", enable_graph=True),
    )
    assert not runner.contract.capture_safe
    task = TileTask(0, (0,), torch.zeros(1, 1, 1, 2, 2))
    torch.testing.assert_close(runner.run([task])[0][1], torch.ones_like(task.tensor))


def test_release_retries_only_failed_graphs(mocker):
    from vllm_omni.platforms.vae_tile_backend import TorchVaeTileBackend

    class Backend(TorchVaeTileBackend):
        device_type = "cpu"

    backend = Backend("cpu")
    first, second = mocker.Mock(), mocker.Mock()
    first.graph.reset.side_effect = [RuntimeError("reset failed"), None]
    backend._graphs.update({1: first, 2: second})
    with pytest.raises(RuntimeError, match="reset failed"):
        backend.release("reload")
    assert list(backend._graphs) == [1]
    backend.release("retry")
    assert not backend._graphs
    assert first.graph.reset.call_count == 2
    second.graph.reset.assert_called_once_with()


def test_private_pools_exceed_budget_even_with_flat_allocator_peaks(mocker):
    import torch

    from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
    from vllm_omni.diffusion.vae_tile_admission import SignatureCost, VaeTileAdmissionError, VaeTileBudget
    from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileRunner
    from vllm_omni.diffusion.vae_tile_runtime import DeviceSubmissionGate
    from vllm_omni.platforms.vae_tile_backend import TorchVaeTileBackend, _Graph

    class Backend(TorchVaeTileBackend):
        device_type = "cpu"

    backend = Backend("cpu")
    backend.enable_graph = True
    backend.api = mocker.Mock()
    for name in ("memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
        getattr(backend.api, name).return_value = 1024
    mocker.patch.object(backend, "measure", return_value=SignatureCost(100, 4))
    tasks = [TileTask(i, (i,), torch.zeros(1, 1, 2, 2 + i)) for i in range(2)]
    graphs, segments = [], []
    for i, task in enumerate(tasks):
        graph = mocker.Mock()
        graph.pool.return_value = (1, i)
        graphs.append(_Graph(graph, task.tensor, task.tensor))
        segments.append(dict(segment_pool_id=(1, i), address=4096 * (i + 1), total_size=384))
    backend.api.memory_snapshot.return_value = segments
    mocker.patch.object(backend, "_capture_one", side_effect=graphs)
    runner = VaeTileRunner(
        runner_id="pools",
        device="cpu",
        execute_fn=lambda x: x,
        contract=VaeTileContract("decode", True, True, "none", True, 0),
        backend=backend,
    )
    with (
        DeviceSubmissionGate().authorize_capture("prepare") as auth,
        pytest.raises(VaeTileAdmissionError, match="Captured VAE graphs exceed budget"),
    ):
        runner.prepare([tasks], VaeTileBudget(700), auth, margin_ratio=0, margin_bytes=0)
    for entry in graphs:
        entry.graph.reset.assert_called_once()
    assert not backend._graphs

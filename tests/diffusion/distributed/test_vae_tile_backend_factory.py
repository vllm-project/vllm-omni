# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Capability checks do not require accelerator initialization."""

import pytest

from vllm_omni.diffusion.vae_tile_backend import create_vae_tile_backend
from vllm_omni.diffusion.vae_tile_runner import EagerTileBackend

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_device_mismatch_falls_back_to_eager(mocker):
    platform = mocker.patch("vllm_omni.diffusion.vae_tile_backend.current_omni_platform")
    platform.device_type = "npu"
    backend = create_vae_tile_backend("cpu", enable_graph=True)
    assert isinstance(backend, EagerTileBackend)
    assert not backend.enable_graph
    platform.get_vae_tile_backend_cls.assert_not_called()


def test_missing_graph_api_does_not_disable_eager_batching(mocker):
    import torch

    from tests.helpers.vae_tile_controlled_backend import prepare_tiles
    from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
    from vllm_omni.diffusion.vae_tile_admission import SignatureCost
    from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
    from vllm_omni.platforms.vae_tile_backend import TorchVaeTileBackend

    class NoGraphBackend(TorchVaeTileBackend):
        device_type = "cpu"
        graph_name = "UnavailableGraph"

    platform = mocker.patch("vllm_omni.diffusion.vae_tile_backend.current_omni_platform")
    platform.device_type = "cpu"
    platform.get_vae_tile_backend_cls.return_value = NoGraphBackend
    backend = create_vae_tile_backend("cpu", enable_graph=True)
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

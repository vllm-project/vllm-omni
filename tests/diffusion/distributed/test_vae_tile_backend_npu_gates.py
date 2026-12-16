# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU backend import/gates that do not require an Ascend device (RFC #10537 PR3)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from pytest_mock import MockerFixture

from tests.helpers.vae_tile_controlled_backend import ControlledBackend
from vllm_omni.diffusion.vae_tile_backend import create_vae_tile_backend
from vllm_omni.diffusion.vae_tile_runner import (
    EagerTileBackend,
    VaeTileContract,
    VaeTileLimits,
    VaeTileRunner,
    supports_concurrency,
)
from vllm_omni.platforms.npu.vae_tile_backend import NpuVaeTileBackend, npu_graph_supported

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_factory_falls_back_to_eager_on_cpu():
    backend = create_vae_tile_backend("cpu")
    assert backend.max_streams == 1


def test_npu_rejects_unqualified_k_and_n_combination():
    backend = NpuVaeTileBackend.__new__(NpuVaeTileBackend)
    backend.allow_batch_and_streams = False
    backend.max_streams = 4
    assert supports_concurrency(backend, 1)
    assert not supports_concurrency(backend, 2)
    backend.allow_batch_and_streams = True
    assert supports_concurrency(backend, 2)


def test_runner_accepts_encode_operation_without_capture():
    runner = VaeTileRunner(
        runner_id="encode-ok",
        device="cpu",
        execute_fn=lambda x: x,
        contract=VaeTileContract(
            operation="encode",
            batching_safe=True,
            concurrent_safe=False,
            capture_safe=False,
            mutable_state="none",
            resident_weights=True,
            weight_generation=0,
        ),
        limits=VaeTileLimits(batch_size=1),
    )
    assert runner.contract.operation == "encode"


def test_capture_safe_requires_graph_capable_backend():
    with pytest.raises(ValueError, match="capture_replicas|enable_graph"):
        VaeTileRunner(
            runner_id="bad-capture",
            device="cpu",
            execute_fn=lambda x: x,
            contract=VaeTileContract(
                operation="decode",
                batching_safe=True,
                concurrent_safe=False,
                capture_safe=True,
                mutable_state="none",
                resident_weights=True,
                weight_generation=0,
            ),
        )


def test_npu_graph_supported_is_bool():
    assert isinstance(npu_graph_supported(), bool)


def test_rocm_cuda_device_uses_serial_backend(monkeypatch):
    from vllm_omni.diffusion.vae_tile_backend import create_vae_tile_backend

    monkeypatch.setattr(torch.version, "hip", "6.0")
    assert isinstance(create_vae_tile_backend("cuda", enable_graph=True), EagerTileBackend)


@pytest.mark.parametrize("graph_available", [False, True])
def test_xpu_backend_uses_platform_graph_capability(mocker: MockerFixture, graph_available: bool):
    from vllm_omni.platforms.xpu.vae_tile_backend import XpuVaeTileBackend

    platform = SimpleNamespace(device_type="xpu", get_vae_tile_backend_cls=lambda: XpuVaeTileBackend)
    mocker.patch("vllm_omni.diffusion.vae_tile_backend.current_omni_platform", platform)
    mocker.patch.object(XpuVaeTileBackend, "graph_supported", return_value=graph_available)
    mocker.patch("torch.get_device_module", return_value=SimpleNamespace())
    backend = create_vae_tile_backend("xpu:0", enable_graph=True, max_streams=3)
    assert isinstance(backend, XpuVaeTileBackend)
    assert backend.enable_graph is graph_available
    assert backend.max_streams == 3
    assert not backend.allow_batch_and_streams
    assert isinstance(create_vae_tile_backend("cpu"), EagerTileBackend)


def test_platform_can_supply_its_own_backend(mocker: MockerFixture):
    factory = mocker.Mock(return_value=ControlledBackend(max_streams=2))
    platform = SimpleNamespace(device_type="privateuseone", get_vae_tile_backend_cls=lambda: factory)
    mocker.patch("vllm_omni.diffusion.vae_tile_backend.current_omni_platform", platform)
    assert create_vae_tile_backend("privateuseone:0", max_streams=2) is factory.return_value
    factory.assert_called_once_with(torch.device("privateuseone:0"), max_streams=2, enable_graph=False)

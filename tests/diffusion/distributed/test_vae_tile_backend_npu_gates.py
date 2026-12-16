# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU backend import/gates that do not require an Ascend device (RFC #10537 PR3)."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.vae_tile_backend import create_vae_tile_backend
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.platforms.npu.vae_tile_backend import NpuVaeTileBackend, npu_graph_supported

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_factory_falls_back_to_eager_on_cpu():
    backend = create_vae_tile_backend("cpu")
    assert backend.max_streams == 1


def test_npu_rejects_unqualified_k_and_n_combination():
    backend = NpuVaeTileBackend.__new__(NpuVaeTileBackend)
    backend.allow_batch_and_streams = False
    backend.max_streams = 4
    with pytest.raises(RuntimeError, match="combination-qualified"):
        backend.check_combination(batch_size=2, streams=2)
    backend.allow_batch_and_streams = True
    backend.check_combination(batch_size=2, streams=2)


def test_runner_accepts_encode_operation_without_capture():
    runner = VaeTileRunner(
        decoder_identity="encode-ok",
        device="cpu",
        decode_fn=lambda x: x,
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
            decoder_identity="bad-capture",
            device="cpu",
            decode_fn=lambda x: x,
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
    from vllm_omni.diffusion.vae_tile_runner import EagerTileBackend

    monkeypatch.setattr(torch.version, "hip", "6.0")
    assert isinstance(create_vae_tile_backend("cuda", enable_graph=True), EagerTileBackend)

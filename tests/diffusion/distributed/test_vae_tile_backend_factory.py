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
    platform = mocker.patch("vllm_omni.diffusion.vae_tile_backend.current_omni_platform")
    platform.device_type = "cpu"
    cls = platform.get_vae_tile_backend_cls.return_value
    cls.graph_supported.return_value = False
    create_vae_tile_backend("cpu", enable_graph=True)
    assert cls.call_args.kwargs["enable_graph"] is False

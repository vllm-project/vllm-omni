# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend VAE tile execution."""

from vllm_omni.platforms.vae_tile_backend import TorchVaeTileBackend


class NpuVaeTileBackend(TorchVaeTileBackend):
    device_type = "npu"
    graph_name = "NPUGraph"


def npu_graph_supported() -> bool:
    return NpuVaeTileBackend.graph_supported()

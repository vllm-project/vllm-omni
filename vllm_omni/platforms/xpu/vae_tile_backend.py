# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Intel XPU VAE tile execution using native XPU streams, events and private graph pools."""

from vllm_omni.platforms.interface import supports_xpu_graph
from vllm_omni.platforms.vae_tile_backend import TorchVaeTileBackend


class XpuVaeTileBackend(TorchVaeTileBackend):
    device_type = "xpu"
    graph_name = "XPUGraph"

    @classmethod
    def graph_supported(cls) -> bool:
        return supports_xpu_graph() and super().graph_supported()

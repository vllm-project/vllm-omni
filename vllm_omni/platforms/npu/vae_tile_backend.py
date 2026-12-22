# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend VAE tile execution."""

import os

import torch

from vllm_omni.platforms.vae_tile_backend import TorchVaeTileBackend


class NpuVaeTileBackend(TorchVaeTileBackend):
    device_type = "npu"
    graph_name = "NPUGraph"

    @classmethod
    def graph_supported(cls) -> bool:
        if not super().graph_supported():
            return False
        get_queue = getattr(torch.get_device_module(cls.device_type), "get_task_queue_enable", None)
        try:
            queue = get_queue() if callable(get_queue) else int(os.getenv("TASK_QUEUE_ENABLE", "1"))
        except (RuntimeError, ValueError):
            return False
        config = os.getenv("PYTORCH_NPU_ALLOC_CONF", "") or os.getenv("PYTORCH_ALLOC_CONF", "")
        return queue != 2 and "pin_memory_expandable_segments:True" not in "".join(config.split()).split(",")

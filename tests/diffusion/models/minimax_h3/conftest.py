# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from tests.diffusion.offloader.helpers import patch_offload_runtime
from vllm_omni.platforms import current_omni_platform


@pytest.fixture(autouse=True)
def _cpu_runtime_without_accelerator(request, monkeypatch):
    if request.node.get_closest_marker("cpu") is None:
        return
    monkeypatch.setattr("vllm.lora.lora_model.PIN_MEMORY", False)
    if not callable(current_omni_platform.empty_cache):
        patch_offload_runtime(monkeypatch, current_omni_platform, synchronize=True)
        monkeypatch.setattr(
            "vllm_omni.diffusion.models.minimax_h3.vae.MiniMaxH3VideoVAE._pin_memory", False, raising=False
        )

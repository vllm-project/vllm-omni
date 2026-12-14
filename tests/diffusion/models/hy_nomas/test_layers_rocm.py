# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ROCm coverage for the host-built timestep frequencies of ``TimestepEmbedder``."""

import math

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.hy_nomas.layers import TimestepEmbedder
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="CUDA builds the frequencies on the device")
@torch.no_grad()
def test_timestep_frequencies_match_cpu_exp():
    """ROCm must use the CPU frequencies of the reference, built once per device."""
    embedder = TimestepEmbedder(32, device="cuda")
    t = torch.tensor([0.0, 206.897, 1000.0], device="cuda")

    embedder(t)
    freqs = embedder._freqs[t.device]
    embedder(t)

    expected = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32) / 128)
    torch.testing.assert_close(freqs.cpu(), expected, rtol=0, atol=0)
    assert embedder._freqs[t.device] is freqs

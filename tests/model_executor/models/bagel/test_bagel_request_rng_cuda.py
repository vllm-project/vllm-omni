# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Seeded BAGEL img2img VAE sampling on CUDA in the serving dtype.

The draw plan uses the VAE weight's dtype and the resolved device; the encoder
checks the actual posterior against it. A device alias or dtype mismatch would
reject every seeded request, so the plan is checked against a real CUDA encode.
"""

from __future__ import annotations

import pytest
import torch

from tests.helpers.mark import hardware_marks
from tests.model_executor.models.bagel import test_bagel_request_rng as cpu_cases

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "L4"})]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_seeded_cuda_latent_is_reproducible_and_matches_the_plan(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = cpu_cases._model()
    model.vae.to(device="cuda", dtype=dtype)
    pixels = (torch.rand(3, 64, 96) * 2 - 1).to(device="cuda", dtype=dtype)

    torch.manual_seed(1)  # also seeds the CUDA default generator
    first = cpu_cases._seeded_latent(model, pixels, 42, "a")
    torch.manual_seed(2)
    torch.randn(1000, device="cuda")
    second = cpu_cases._seeded_latent(model, pixels, 42, "b")
    other = cpu_cases._seeded_latent(model, pixels, 7, "c")

    assert first.dtype == dtype and first.device.type == "cuda"
    assert torch.equal(first, second)
    assert not torch.equal(first, other)

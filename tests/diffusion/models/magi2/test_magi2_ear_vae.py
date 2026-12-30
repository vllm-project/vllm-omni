# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression coverage for the audio codec staged on the MAGI-2 output rank."""

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.magi2.ear_vae import WNConv1d, WNConvTranspose1d

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.mark.parametrize(("conv", "factory"), [(nn.Conv1d, WNConv1d), (nn.ConvTranspose1d, WNConvTranspose1d)])
def test_ear_vae_legacy_weights_do_not_keep_a_materialized_copy(conv, factory):
    reference = nn.Sequential(nn.utils.weight_norm(conv(3, 5, 3)))
    candidate = nn.Sequential(factory(3, 5, 3))
    candidate.load_state_dict(reference.state_dict(), strict=True)

    with torch.inference_mode():
        for length in (17, 31):
            inputs = torch.arange(3 * length, dtype=torch.float32).reshape(1, 3, length)
            torch.testing.assert_close(candidate(inputs), reference(inputs), rtol=0, atol=0)
            assert not isinstance(vars(candidate[0]).get("weight"), torch.Tensor)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_native_cudagraph_pool_selection_accepts_diffusion_config(tmp_path):
    config = create_diffusion_vllm_config(torch.device("cpu"), OmniDiffusionConfig(model=str(tmp_path)))

    # Native attention initialization reads this property even when sleep is disabled.
    assert config.use_cumem_cudagraph_pool is False


@pytest.mark.parametrize(("params", "expected"), [({}, 0), ({"num_experts": 64}, 64), ({"num_experts": [8, 8]}, 8)])
def test_diffusion_config_exposes_global_expert_count(tmp_path, params, expected):
    od_config = OmniDiffusionConfig(model=str(tmp_path), tf_model_config=TransformerConfig.from_dict(params))
    config = create_diffusion_vllm_config(torch.device("cpu"), od_config)
    assert config.model_config.get_num_experts() == expected

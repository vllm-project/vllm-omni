# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Selected-block specs cannot qualify for complete-SDK automatic CPU binding."""

import pytest

from vllm_omni.diffusion.data import AttentionConfig, BlockSparseAttentionSpec, OmniDiffusionConfig

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("placement", ["default", "per_role"])
def test_shared_sparse_spec_does_not_raise_during_auto_binding(placement):
    spec = BlockSparseAttentionSpec(name="block_sparse", config={"backend": {"require": "RAINFUSION_ATTN"}})
    attention = AttentionConfig(default=spec) if placement == "default" else AttentionConfig(per_role={"self": spec})
    config = OmniDiffusionConfig(
        model="test",
        enable_layerwise_offload=True,
        enable_adaln_cache=True,
        parallel_config={"ulysses_degree": 8, "allgather_degree": 2},
        diffusion_attention_config=attention,
    )
    assert config.default_npu_cpu_binding is False

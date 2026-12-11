# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3.npu.sp_input_exchange import rank_head_slice, supports_input_exchange
from vllm_omni.diffusion.offloader.config import resolve_offload

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("size", [2, 4])
def test_head_shard_preserves_projection_and_scales(size):
    heads, width = 8, 4
    generator = torch.Generator().manual_seed(11925)
    weight = torch.randint(-16, 16, (16, 3 * heads * width), generator=generator).float()
    scale = torch.rand(3 * heads * width, generator=generator)
    tokens = torch.randint(-8, 8, (32, 16), generator=generator).float()
    reference = (tokens @ weight * scale).reshape(len(tokens), 3, heads, width)
    for rank in range(size):
        local = rank_head_slice(weight, heads, rank, size, width)
        local_scale = rank_head_slice(scale, heads, rank, size, width)
        result = (tokens @ local * local_scale).reshape(len(tokens), 3, heads // size, width)
        torch.testing.assert_close(result, reference.chunk(size, dim=2)[rank], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, True),
        ({"ulysses_degree": 4}, True),
        ({"ulysses_degree": 8}, False),
        ({"ulysses_degree": 1}, False),
        ({"ring_degree": 2}, False),
        ({"allgather_degree": 2}, False),
        ({"tensor_parallel_size": 2}, True),
        ({"tensor_parallel_size": 4}, False),
        ({"ulysses_mode": "advanced_uaa"}, False),
        ({"use_hsdp": True}, False),
    ],
)
@pytest.mark.parametrize("components", [["text_encoder"], ["dit", "text_encoder"]])
def test_strict_ulysses_policy(change, expected, components, tmp_path):
    config = OmniDiffusionConfig(
        model=str(tmp_path),
        model_class_name="MiniMaxH3Pipeline",
        enforce_eager=True,
        parallel_config=DiffusionParallelConfig(ulysses_degree=2),
        diffusion_offload_config={"mode": "layer", "components": components},
    )
    for name, value in change.items():
        setattr(config.parallel_config, name, value)
    assert supports_input_exchange(config, resolve_offload(config)) is (expected and "dit" not in components)

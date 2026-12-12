# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.distributed as dist

from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3.npu.sp_input_exchange import (
    InputExchange,
    _gather_rows,
    rank_head_slice,
    supports_input_exchange,
)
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
        ({"tensor_parallel_size": 2, "ulysses_degree": 4}, False),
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
    assert supports_input_exchange(config, resolve_offload(config), "int8", "Ascend910_9392") is (
        expected and "dit" not in components
    )


@pytest.mark.parametrize(
    ("options", "quant", "soc"),
    [
        ({}, None, "Ascend910_9392"),
        ({}, "fp8", "Ascend910_9392"),
        ({}, "int8", "Ascend910B4"),
        ({"model_class_name": "MiniMaxH3ImagePipeline"}, "int8", "Ascend910_9392"),
        ({"enforce_eager": False}, "int8", "Ascend910_9392"),
        ({"lora_path": "adapter"}, "int8", "Ascend910_9392"),
        ({"additional_config": {"minimax_h3_sp_input_exchange": False}}, "int8", "Ascend910_9392"),
        ({"additional_config": {"minimax_h3_file_backed_offload": True}}, "int8", "Ascend910_9392"),
        (
            {
                "diffusion_offload_config": {
                    "mode": "layer",
                    "components": ["dit"],
                    "layer_options": {"dit": {"weight_transfer": "allgather"}},
                }
            },
            "int8",
            "Ascend910_9392",
        ),
    ],
)
def test_model_policy_falls_back(options, quant, soc, tmp_path):
    config = OmniDiffusionConfig(
        model=str(tmp_path),
        parallel_config=DiffusionParallelConfig(ulysses_degree=2),
        **({"model_class_name": "MiniMaxH3Pipeline", "enforce_eager": True} | options),
    )
    assert not supports_input_exchange(config, resolve_offload(config), quant, soc)


def _check_sp_exchange(rank, init_method):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2)
    try:
        group = dist.group.WORLD
        rows = torch.arange(24, dtype=torch.int8).reshape(8, 3) - 12
        token_scale = torch.arange(1, 9, dtype=torch.float32) / 8
        weights = torch.arange(36).reshape(3, 12).float() - 18
        local_rows = rows.chunk(2)[rank]
        local_scales = token_scale.chunk(2)[rank]
        full = _gather_rows(local_rows, group).float()
        scales = _gather_rows(local_scales, group)
        local_heads = rank_head_slice(weights, 4, rank, 2, 1)
        projected = (full @ local_heads * scales[:, None]).reshape(8, 3, 2, 1)
        reference = (local_rows.float() @ weights * local_scales[:, None]).reshape(4, 3, 4, 1)
        for slot in range(3):
            restored = InputExchange.restore(projected[:, slot], group)
            torch.testing.assert_close(restored, reference[:, slot], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the Gloo CPU backend")
def test_token_scales_and_inverse_exchange_across_two_ranks(tmp_path):
    torch.multiprocessing.spawn(_check_sp_exchange, ((tmp_path / "init").as_uri(),), nprocs=2)


@pytest.mark.parametrize(
    ("overrides", "enabled"),
    [
        ({"packed_total": 4095}, False),
        ({"packed_total": 4096}, True),
        ({"packed_total": 37760}, True),
        ({"packed_total": 37761}, False),
        ({"num_requests": 2}, False),
        ({"has_reference": True}, False),
        ({"has_control": True}, False),
        ({"has_vdn": True}, False),
        ({"rope": None}, False),
    ],
)
def test_request_dispatch_boundaries(overrides, enabled):
    options = dict(
        rope=torch.empty(1),
        packed_total=8192,
        num_requests=1,
        has_reference=False,
        has_control=False,
        has_vdn=False,
    )
    exchange = InputExchange.for_request(**(options | overrides))
    assert (exchange is not None) is enabled

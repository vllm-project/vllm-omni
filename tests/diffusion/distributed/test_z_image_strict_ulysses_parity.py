# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Z-Image under strict Ulysses on two real ranks, with a head count the degree does not divide.

A small random-weight ``ZImageTransformer2DModel`` with 3 attention heads runs once on one
rank and once at Ulysses=2 in strict mode through its ``_sp_plan`` hooks. The SP attention
calls pad the heads to 4, the refiner layers outside the sharded region do not pad, and the
output must match the single-rank run.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, DiffusionParallelConfig, OmniDiffusionConfig

_TWO_CARD = hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=2)

_N_LAYERS = 2
_N_REFINER_LAYERS = 1
_N_HEADS = 3
_AXES_DIMS = [4, 6, 6]
_CONFIG = dict(
    in_channels=4,
    dim=_N_HEADS * sum(_AXES_DIMS),
    n_layers=_N_LAYERS,
    n_refiner_layers=_N_REFINER_LAYERS,
    n_heads=_N_HEADS,
    n_kv_heads=_N_HEADS,
    cap_feat_dim=16,
    axes_dims=_AXES_DIMS,
    axes_lens=[64, 32, 32],
)


def _make_inputs(device: torch.device) -> tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor]]:
    torch.manual_seed(1234)
    image = torch.randn(_CONFIG["in_channels"], 1, 8, 8, device=device)
    timestep = torch.tensor([0.5], device=device)
    caption = torch.randn(10, _CONFIG["cap_feat_dim"], device=device)
    return [image], timestep, [caption]


def _worker(rank: int, world_size: int, init_method: str, queue) -> None:
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig
    from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context
    from vllm_omni.diffusion.hooks.sequence_parallel import apply_sequence_parallel
    from vllm_omni.diffusion.models.z_image import z_image_transformer
    from vllm_omni.platforms import current_omni_platform

    paddings: list[int] = []
    head_padding = z_image_transformer._ulysses_head_padding

    def recorded_head_padding(num_heads: int) -> int:
        paddings.append(head_padding(num_heads))
        return paddings[-1]

    z_image_transformer._ulysses_head_padding = recorded_head_padding

    device = torch.device(f"{current_omni_platform.device_type}:{rank}")
    current_omni_platform.set_device(device)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device=current_omni_platform.device_type))):
        init_distributed_environment(
            world_size=world_size, rank=rank, local_rank=rank, distributed_init_method=init_method
        )
        try:
            initialize_model_parallel(ulysses_degree=world_size)
            od_config = OmniDiffusionConfig(
                parallel_config=DiffusionParallelConfig(ulysses_degree=world_size),
                diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
            )
            with set_current_diffusion_config(od_config), set_forward_context(omni_diffusion_config=od_config):
                model = z_image_transformer.ZImageTransformer2DModel(**_CONFIG).to(device).eval()
            torch.manual_seed(7)
            with torch.no_grad():
                for _, param in sorted(model.named_parameters()):
                    param.copy_(torch.randn_like(param) * 0.05)
            if world_size > 1:
                apply_sequence_parallel(model, SequenceParallelConfig(ulysses_degree=world_size), model._sp_plan)
            with torch.no_grad(), set_forward_context(omni_diffusion_config=od_config):
                get_forward_context().sp_plan_hooks_applied = world_size > 1
                (output,), _ = model(*_make_inputs(device))
            queue.put(dict(rank=rank, output=output.float().cpu().clone(), paddings=paddings))
        finally:
            destroy_distributed_env()


def _run(world_size: int, rendezvous: Path) -> list[dict]:
    ctx = torch.multiprocessing.get_context("spawn")
    with ctx.Manager() as manager:
        queue = manager.Queue()
        torch.multiprocessing.spawn(_worker, args=(world_size, rendezvous.as_uri(), queue), nprocs=world_size)
        return sorted((queue.get() for _ in range(world_size)), key=lambda report: report["rank"])


@pytest.mark.core_model
@pytest.mark.diffusion
@pytest.mark.parallel
@pytest.mark.parametrize("world_size", [pytest.param(2, marks=_TWO_CARD)])
def test_z_image_strict_ulysses2_with_padded_heads_matches_one_rank(world_size: int, tmp_path: Path):
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    (baseline,) = _run(1, tmp_path / "baseline")
    reports = _run(world_size, tmp_path / "parallel")
    refiner_calls = 2 * _N_REFINER_LAYERS
    assert baseline["paddings"] == [0] * (refiner_calls + _N_LAYERS)
    for report in reports:
        rank = report["rank"]
        assert report["paddings"] == [0] * refiner_calls + [1] * _N_LAYERS, f"[rank {rank}] padding"
        torch.testing.assert_close(report["output"], baseline["output"], rtol=2e-3, atol=2e-3, msg=f"[rank {rank}]")
